"""Real-checkpoint capture parity and fused loading, enabled on the connected GPU."""

import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

STEPS = 24
SLOTS = 9


def _checkpoint() -> str:
    path = os.environ.get("MINIINFER_MODEL_PATH")
    if not path or not torch.cuda.is_available():
        pytest.skip("Requires the cached Qwen checkpoint and CUDA")
    return path


def _report(name: str, payload: dict) -> None:
    target = os.environ.get("O2_PARITY_REPORT")
    if target:
        # One file per check: all three gates run in a single pytest session.
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name(f"{path.stem}-{name}{path.suffix}").write_text(
            json.dumps({"check": name, **payload}, indent=2)
        )


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o2_graph_replay_matches_eager_forward():
    """Capture at real shapes and compare every replayed step with the eager path."""
    from transformers import AutoTokenizer

    from miniinfer.chat import prompt_ids
    from miniinfer.graphs import DecodeGraphs
    from miniinfer.model import QwenModel

    path = _checkpoint()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = QwenModel.from_pretrained(path, "cuda", torch.float16)
    texts = [
        "Compute 143 minus 87.",
        "Explain why seasons change.",
        "Keep track of each quantity. " * 170 + "What is twelve times eleven?",
        "Translate the word ‘water’ into French.",
        "Name three prime numbers between ten and thirty.",
    ]
    prompts = [prompt_ids(tok, [{"role": "user", "content": t}]) for t in texts]
    live = len(prompts)
    width = max(map(len, prompts))
    pad = SLOTS - 1
    assert live < pad
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts], device="cuda")
    lengths = torch.tensor(list(map(len, prompts)), device="cuda")
    starts = torch.zeros(live, dtype=torch.long, device="cuda")

    capacity = width + STEPS + 2
    eager = model.allocate_cache(SLOTS, capacity, decode_kv="view")
    graphed = model.allocate_cache(SLOTS, capacity, decode_kv="view")
    logits = model(ids, eager, torch.arange(live, device="cuda"), starts, lengths)
    graphed.keys.copy_(eager.keys)
    graphed.values.copy_(eager.values)
    tokens = logits.argmax(-1).tolist()

    graphs = DecodeGraphs(model, graphed, pad_slot=pad, keep_logits=True, max_graphs=8)
    rows = list(range(live)) + [pad] * (SLOTS - live)
    worst_logit = 0.0
    mismatches = []
    for step in range(STEPS):
        position = width + step
        expected = model(
            torch.tensor(tokens, device="cuda")[:, None],
            eager,
            torch.arange(live, device="cuda"),
            torch.full((live,), position, device="cuda"),
            torch.ones(live, dtype=torch.long, device="cuda"),
        )
        replay = graphs.decode(rows, [position] * live + [0] * (SLOTS - live),
                               tokens + [0] * (SLOTS - live))
        if replay is None:
            assert graphs.failed is None
            actual = model(
                torch.tensor(tokens, device="cuda")[:, None], graphed, torch.arange(live),
                torch.full((live,), position), torch.ones(live, dtype=torch.long),
            )
            picked = actual.argmax(-1).tolist()
        else:
            actual = graphs.last_logits[:live]
            picked = replay[:live].tolist()
        delta = (actual - expected).abs().max().item()
        worst_logit = max(worst_logit, delta)
        expected_tokens = expected.argmax(-1).tolist()
        if picked != expected_tokens:
            mismatches.append({"step": step, "graph": picked, "eager": expected_tokens,
                               "max_abs_logit_delta": delta})
        tokens = picked

    assert graphs.captures >= 1
    assert graphs.replays >= 1 and graphs.replays + graphs.fallbacks == STEPS, graphs.metrics()
    keys_delta = (graphed.keys[:, :live].float() - eager.keys[:, :live].float()).abs().max().item()
    values_delta = (graphed.values[:, :live].float() - eager.values[:, :live].float()).abs().max().item()
    payload = {
        "steps": STEPS,
        "prompt_tokens": width,
        "live_rows": live,
        "slots": SLOTS,
        "captures": graphs.captures,
        "cached_widths": graphs.metrics()["graph_widths"],
        "fallbacks": graphs.fallbacks,
        "replays": graphs.replays,
        "worst_max_abs_logit_delta": worst_logit,
        "cache_keys_max_abs_delta": keys_delta,
        "cache_values_max_abs_delta": values_delta,
        "token_mismatches": mismatches,
    }
    _report("graph_replay", payload)
    # Replay reads a wider, fully masked window than the eager step, so the
    # softmax reduction tree can differ by a few ulps. A capture that reused a
    # slot, position or stale input would move logits by orders of magnitude
    # more than this, and would disagree on nearly every greedy token.
    assert worst_logit < 0.05, payload
    assert keys_delta < 1e-3 and values_delta < 1e-3, payload
    assert len(mismatches) <= 1, payload


def _projection_options():
    from miniinfer.model import ModelOptions

    raw = os.environ.get("MINIINFER_FINAL_OPTIONS")
    if raw is None:
        return ModelOptions(fused_qkv=True, fused_mlp=True)
    options = json.loads(raw)
    return ModelOptions(**{key: options.get(key, False) for key in ("fused_norm", "fused_qkv", "fused_mlp")})


def _check_packed_slices(model, path):
    """Check independent, architecture-defined spans against the on-disk source."""
    from safetensors import safe_open

    config = model.config
    q_width = config.num_attention_heads * config.head_dim
    kv_width = config.num_key_value_heads * config.head_dim
    index = path / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    report = {"runtime_dtype": str(model.dtype), "options": asdict(model.options), "layers": len(model.model.layers),
              "source_dtypes": set(), "slices": 0, "values_changed_by_cast": 0, "mismatches": []}

    def check(name, actual):
        shard = mapping[name] if mapping else "model.safetensors"
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            source = handle.get_tensor(name)
            expected = source.to(model.dtype)
            report["source_dtypes"].add(str(source.dtype))
            report["values_changed_by_cast"] += int((expected.to(source.dtype) != source).sum())
            # Compare bits after conversion, including signed zero, and check
            # the shape before flattening. The loader's row map is not the oracle.
            actual = actual.cpu().contiguous()
            if (actual.shape != source.shape or actual.dtype != expected.dtype
                    or not torch.equal(actual.view(torch.uint8), expected.contiguous().view(torch.uint8))):
                report["mismatches"].append(name)
            report["slices"] += 1

    for i, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{i}"
        if model.options.fused_qkv:
            for field in ("weight", "bias"):
                packed = getattr(layer.self_attn.qkv_proj, field)
                parts = packed.split((q_width, kv_width, kv_width))
                for proj, part in zip(("q_proj", "k_proj", "v_proj"), parts, strict=True):
                    check(f"{prefix}.self_attn.{proj}.{field}", part)
        if model.options.fused_mlp:
            parts = layer.mlp.gate_up_proj.weight.split((config.intermediate_size, config.intermediate_size))
            for proj, part in zip(("gate_proj", "up_proj"), parts, strict=True):
                check(f"{prefix}.mlp.{proj}.weight", part)
    report["source_dtypes"] = sorted(report["source_dtypes"])
    return report


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o2_fused_checkpoint_slices_match_the_source_tensors():
    from miniinfer.model import QwenModel

    path = Path(_checkpoint())
    options = _projection_options()
    model = QwenModel.from_pretrained(path, "cuda", torch.float16, options)
    report = _check_packed_slices(model, path)
    _report("fused_slices", report)
    assert report["slices"] == (6 * options.fused_qkv + 2 * options.fused_mlp) * model.config.num_hidden_layers > 0
    assert not report["mismatches"], report


def _check_projection_forward(reference, fused, prompts, steps):
    # Width-one, multi-row padded prefill, and decode on distinct lengths.
    # The slot permutation also exercises restoration of sorted decode rows.
    device = reference.device
    rows = len(prompts)
    width = max(map(len, prompts))
    slots = torch.arange(rows, 0, -1, device=device)
    lengths = torch.tensor(list(map(len, prompts)), device=device)
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts], device=device)
    starts = torch.zeros_like(lengths)
    caches = [m.allocate_cache(rows + 1, width + steps, decode_kv="view") for m in (reference, fused)]
    records = []
    for step in range(steps + 1):
        expected, actual = [m(ids, c, slots, starts, lengths) for m, c in
                            zip((reference, fused), caches, strict=True)]
        target, observed = expected.argmax(-1), actual.argmax(-1)
        etop, atop = expected.float().topk(2), actual.float().topk(2)
        delta = (actual.float() - expected.float()).abs()
        record = {
            "step": step, "input_shape": list(ids.shape), "slots": slots.tolist(),
            "starts": starts.tolist(), "lengths": lengths.tolist(),
            "input_ids": [row[:length] for row, length in zip(ids.tolist(), lengths.tolist(), strict=True)],
            "eager_ids": target.tolist(), "packed_ids": observed.tolist(),
            "eager_top2_ids": etop.indices.tolist(), "packed_top2_ids": atop.indices.tolist(),
            "eager_margins": (etop.values[:, 0] - etop.values[:, 1]).tolist(),
            "packed_margins": (atop.values[:, 0] - atop.values[:, 1]).tolist(),
            "max_abs_logit_delta": delta.amax(-1).tolist(),
            "logits_close": torch.allclose(actual, expected, atol=0.15, rtol=0.025),
        }
        for field in ("keys", "values"):
            left, right = (getattr(c, field) for c in caches)
            # All cache positions, layers and slots, including padding and the unused slot.
            record[f"{field}_max_abs_by_layer"] = (left.float() - right.float()).abs().flatten(1).amax(1).tolist()
            record[f"{field}_close"] = torch.allclose(right, left, atol=0.15, rtol=0.025)
        records.append(record)
        ids = target[:, None]
        starts = starts + lengths
        lengths = torch.ones_like(lengths)
    return records


def _assert_projection_records(records):
    for row in records:
        assert row["logits_close"] and max(row["max_abs_logit_delta"]) < 0.25, row
        assert row["keys_close"] and row["values_close"], row
        assert row["eager_ids"] == row["packed_ids"], row


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o2_fused_forward_matches_the_original_graph():
    from transformers import AutoTokenizer

    from miniinfer.chat import prompt_ids
    from miniinfer.model import ModelOptions, QwenModel

    path = _checkpoint()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    texts = ("Compute 143 minus 87.", "Explain why seasons change.", "Name three colours.")
    prompts = [prompt_ids(tok, [{"role": "user", "content": text}]) for text in texts]
    options = _projection_options()
    reference = QwenModel.from_pretrained(path, "cuda", torch.float16, ModelOptions(fused_norm=options.fused_norm))
    fused = QwenModel.from_pretrained(path, "cuda", torch.float16, options)
    cases = {}
    for name, rows in (("singleton", prompts[:1]), ("mixed", prompts)):
        cases[name] = _check_projection_forward(reference, fused, rows, 12)
    _report("fused_forward", {"options": asdict(options), "cases": cases})
    for records in cases.values():
        _assert_projection_records(records)


@pytest.mark.parametrize("source_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("qkv", "mlp"), [(True, False), (False, True), (True, True)])
@torch.inference_mode()
def test_packed_checkpoint_dtype_conversion_and_decode(tmp_path, source_dtype, qkv, mlp):
    from safetensors.torch import save_file

    from miniinfer.model import ModelConfig, ModelOptions, QwenModel

    config = ModelConfig(73, 32, 48, 3, 4, 2, 32)
    with torch.random.fork_rng():
        torch.manual_seed(621)
        source = QwenModel(config).to(source_dtype)
    # BF16/FP32 represent values smaller than the FP16 minimum subnormal.
    # Distinct, nonzero biases also expose swapped Q/K/V bias slices.
    for i, layer in enumerate(source.model.layers):
        layer.self_attn.q_proj.weight[0, 0] = 2 ** -30
        layer.mlp.gate_proj.weight[0, 0] = -(2 ** -30)
        for j, proj in enumerate((layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)):
            proj.bias.fill_((3 * i + j + 1) / 128)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", **asdict(config)}))
    # Split each layer across two shards to exercise lookup through the index.
    weights = source.state_dict()
    shards = {name: f"part-{i % 2}.safetensors" for i, name in enumerate(weights)}
    for filename in sorted(set(shards.values())):
        save_file({k: v for k, v in weights.items() if shards[k] == filename}, tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
    fused = QwenModel.from_pretrained(tmp_path, dtype=torch.float16,
                                      options=ModelOptions(fused_qkv=qkv, fused_mlp=mlp))
    report = _check_packed_slices(fused, tmp_path)
    assert report["slices"] == 3 * (6 * qkv + 2 * mlp) and not report["mismatches"], report
    assert report["source_dtypes"] == [str(source_dtype)]
    assert (report["values_changed_by_cast"] > 0) == (source_dtype != torch.float16)
    reference = QwenModel.from_pretrained(tmp_path, dtype=torch.float16)
    for prompts in ([[3]], [[1, 4, 7, 2], [5], [6, 1]]):
        _assert_projection_records(_check_projection_forward(reference, fused, prompts, 4))
