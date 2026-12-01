"""Real-checkpoint capture parity and fused loading, enabled on the connected GPU."""

import json
import os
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
        assert replay is not None, graphs.failed
        actual = graphs.last_logits[:live]
        delta = (actual - expected).abs().max().item()
        worst_logit = max(worst_logit, delta)
        picked = replay[:live].tolist()
        expected_tokens = expected.argmax(-1).tolist()
        if picked != expected_tokens:
            mismatches.append({"step": step, "graph": picked, "eager": expected_tokens,
                               "max_abs_logit_delta": delta})
        tokens = picked

    assert graphs.captures >= 1
    assert graphs.fallbacks == 0, graphs.failed
    keys_delta = (graphed.keys[:, :live].float() - eager.keys[:, :live].float()).abs().max().item()
    values_delta = (graphed.values[:, :live].float() - eager.values[:, :live].float()).abs().max().item()
    payload = {
        "steps": STEPS,
        "prompt_tokens": width,
        "live_rows": live,
        "slots": SLOTS,
        "captures": graphs.captures,
        "cached_widths": sorted(graphs._graphs),
        "fallbacks": graphs.fallbacks,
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


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o2_fused_checkpoint_slices_match_the_source_tensors():
    """The packed projections must hold exactly the original checkpoint rows."""
    from safetensors import safe_open

    from miniinfer.model import ModelOptions, QwenModel

    path = Path(_checkpoint())
    options = ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True)
    model = QwenModel.from_pretrained(path, "cuda", torch.float16, options)
    config = model.config
    query, kv = config.num_attention_heads * config.head_dim, config.num_key_value_heads * config.head_dim
    index = path / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.is_file() else None

    def tensor(name):
        shard = mapping[name] if mapping else "model.safetensors"
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            return handle.get_tensor(name)

    attention = model.model.layers[0].self_attn
    packed = attention.qkv_proj.weight
    spans = {
        "q_proj.weight": (0, query),
        "k_proj.weight": (query, query + kv),
        "v_proj.weight": (query + kv, query + 2 * kv),
    }
    for leaf, (start, stop) in spans.items():
        source = tensor(f"model.layers.0.self_attn.{leaf}")
        assert torch.equal(packed[start:stop].cpu(), source)
    for leaf, (start, stop) in {
        "q_proj.bias": (0, query),
        "k_proj.bias": (query, query + kv),
        "v_proj.bias": (query + kv, query + 2 * kv),
    }.items():
        source = tensor(f"model.layers.0.self_attn.{leaf}")
        assert torch.equal(attention.qkv_proj.bias[start:stop].cpu(), source)
    gate_up = model.model.layers[0].mlp.gate_up_proj.weight
    intermediate = config.intermediate_size
    assert torch.equal(gate_up[:intermediate].cpu(), tensor("model.layers.0.mlp.gate_proj.weight"))
    assert torch.equal(gate_up[intermediate:].cpu(), tensor("model.layers.0.mlp.up_proj.weight"))
    _report("fused_slices", {"checked_layer": 0, "query_width": query, "kv_width": kv,
                             "intermediate_size": intermediate})


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o2_fused_forward_matches_the_original_graph():
    """Fusion must not move greedy tokens on the real checkpoint and prompt mix."""
    from transformers import AutoTokenizer

    from miniinfer.chat import prompt_ids
    from miniinfer.model import ModelOptions, QwenModel

    path = _checkpoint()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = [
        prompt_ids(tok, [{"role": "user", "content": text}])
        for text in ("Compute 143 minus 87.", "Explain why seasons change.", "Name three colours.")
    ]
    width = max(map(len, prompts))
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts], device="cuda")
    lengths = torch.tensor(list(map(len, prompts)), device="cuda")

    reference = QwenModel.from_pretrained(path, "cuda", torch.float16)
    expected_cache = reference.allocate_cache(4, width + 2, decode_kv="view")
    expected = reference(ids, expected_cache, torch.arange(3, device="cuda"),
                         torch.zeros(3, dtype=torch.long, device="cuda"), lengths)
    del reference
    torch.cuda.empty_cache()

    fused = QwenModel.from_pretrained(
        path, "cuda", torch.float16, ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True)
    )
    actual_cache = fused.allocate_cache(4, width + 2, decode_kv="view")
    actual = fused(ids, actual_cache, torch.arange(3, device="cuda"),
                   torch.zeros(3, dtype=torch.long, device="cuda"), lengths)
    delta = (actual - expected).abs().max().item()
    agreement = actual.argmax(-1).tolist() == expected.argmax(-1).tolist()
    _report("fused_forward", {"max_abs_logit_delta": delta, "argmax_match": agreement})
    # Packing changes only the order of the same multiply-adds, so a wrong
    # slice or a swapped projection moves logits by whole units. One fp16
    # near-tie can still flip a greedy token on this single prefill.
    assert delta < 0.25, delta
    assert agreement, "fused projections changed a greedy token on the same prompt"
