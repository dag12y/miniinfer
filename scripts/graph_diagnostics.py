# SPDX-License-Identifier: Apache-2.0
"""Teacher-forced CUDA graph qualification and isolated T4 attention timings."""

import argparse
import hashlib
import json
import os
import statistics
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from miniinfer.chat import load_tokenizer, prompt_ids
from miniinfer.graphs import DEFAULT_WIDTH_BUCKETS, DecodeGraphs
from miniinfer.model import KVCache, QwenModel

TEXTS = (
    "Compute 143 minus 87.",
    "Explain why seasons change.",
    "Keep track of each quantity. " * 170 + "What is twelve times eleven?",
    "Translate the word ‘water’ into French.",
    "Name three prime numbers between ten and thirty.",
)


def _snapshot(scores, cache, slots, offsets):
    # Advanced indexing orders the selected rows before the layer dimension.
    return (scores.detach().cpu().clone(),
            cache.keys[:, slots, :, offsets].transpose(0, 1).cpu().clone(),
            cache.values[:, slots, :, offsets].transpose(0, 1).cpu().clone())


def compare(left, right):
    worst = {"logits": 0.0, "keys": 0.0, "values": 0.0}
    first_tensor = first_token = None
    token_mismatches = 0
    for step, (a, b) in enumerate(zip(left, right, strict=True)):
        deltas = [(x.float() - y.float()).abs() for x, y in zip(a, b, strict=True)]
        for name, delta in zip(worst, deltas, strict=True):
            value = delta.max().item()
            if not torch.isfinite(delta).all():
                raise ValueError(f"Nonfinite {name} at decode step {step}")
            worst[name] = max(worst[name], value)
        if first_tensor is None and any(d.any() for d in deltas):
            by_layer = torch.stack([d.flatten(1).amax(1) for d in deltas[1:]], dim=1)
            changed = by_layer.nonzero()
            location = {"tensor": "logits"}
            if changed.numel():
                layer, field = changed[0].tolist()
                location = {"tensor": ("keys", "values")[field], "layer": layer,
                            "layer_max_abs_delta": by_layer[layer, field].item()}
            first_tensor = {"step": step, **location, "logits_max_abs_delta": deltas[0].max().item()}
        left_ids, right_ids = a[0].argmax(-1), b[0].argmax(-1)
        rows = (left_ids != right_ids).nonzero().flatten().tolist()
        token_mismatches += len(rows)
        if rows and first_token is None:
            row = rows[0]
            first_token = {"step": step, "row": row}
            for name, scores in (("left", a[0]), ("right", b[0])):
                top = scores[row].float().topk(2)
                first_token[name] = {"top2_tokens": top.indices.tolist(), "logits": top.values.tolist(),
                                     "margin": (top.values[0] - top.values[1]).item()}
    return {"max_abs_delta": worst, "first_changed_tensor": first_tensor,
            "first_token_mismatch": first_token, "token_mismatches": token_mismatches}


def _qualified(diff):
    worst = diff["max_abs_delta"]
    return (diff["token_mismatches"] == 0 and worst["logits"] < 0.05
            and worst["keys"] < 0.001 and worst["values"] < 0.001)


@torch.inference_mode()
def parity(model, prompts, *, uniform, steps=24, max_graphs=None):
    live = len(prompts)
    width = max(map(len, prompts))
    capacity = width + steps + 2
    # Replay every historical failure offset, including steps 12, 19, 20 and 22.
    if max_graphs is None:
        max_graphs = steps if uniform else 8
    rows = live + 4
    pad = rows - 1
    live_ids = list(range(live))
    lengths = list(map(len, prompts))
    source = model.allocate_cache(live, capacity)
    initial = model(torch.tensor([p + [0] * (width - len(p)) for p in prompts]), source,
                    torch.arange(live), torch.zeros(live, dtype=torch.long), torch.tensor(lengths))
    forced = [initial.argmax(-1).tolist()]
    record = {}
    graph_metrics = {}
    for mode in ("gather", "view", "exact", "exact_bool", "padded_rows", "padded_width",
                 "compact_static", "capture", "repeat_capture"):
        if mode != "repeat_capture":
            cache = model.allocate_cache(rows, capacity, decode_kv="gather" if mode == "gather" else "view")
        else:
            # Same graph objects, shared buffers and physical addresses, new requests.
            cache.keys.zero_()
            cache.values.zero_()
        cache.keys[:, :live].copy_(source.keys)
        cache.values[:, :live].copy_(source.values)
        if mode in {"compact_static", "capture"}:
            graphs = DecodeGraphs(model, cache, pad, width_buckets=(capacity,), keep_logits=True,
                                  backend="eager" if mode == "compact_static" else None, max_graphs=max_graphs)
        start_replays = graphs.replays if mode == "repeat_capture" else 0
        history = []
        for step in range(steps):
            offsets = [n + step for n in ([width] * live if uniform else lengths)]
            exact = max(offsets) + 1
            dense_tokens = forced[step] + [0] * (rows - live)
            dense_slots = live_ids + [pad] * (rows - live)
            dense_offsets = offsets + list(range(live, rows))
            if mode in {"gather", "view"}:
                scores = model(torch.tensor(forced[step])[:, None], cache, torch.arange(live),
                               torch.tensor(offsets), torch.ones(live, dtype=torch.long))
            elif mode in {"compact_static", "capture", "repeat_capture"}:
                out = graphs.decode(dense_slots, dense_offsets, dense_tokens)
                if out is None:
                    if graphs.failed:
                        raise RuntimeError(graphs.failed)
                    scores = model(torch.tensor(forced[step])[:, None], cache, torch.arange(live),
                                   torch.tensor(offsets), torch.ones(live, dtype=torch.long))
                else:
                    scores = graphs.last_logits[:live]
                    if not torch.equal(out[:live], scores.argmax(-1)):
                        raise ValueError(f"Graph argmax disagrees with returned logits at step {step}")
            else:
                count = rows if mode.startswith("padded") else live
                static_cache = KVCache(cache.keys[:, :count], cache.values[:, :count])
                scores = torch.empty(count, model.config.vocab_size, device=model.device, dtype=model.dtype)
                model.decode_static(
                    torch.tensor(dense_tokens[:count], device=model.device),
                    static_cache, torch.tensor(dense_slots[:count], device=model.device),
                    torch.tensor(dense_offsets[:count], device=model.device),
                    capacity if mode == "padded_width" else exact,
                    torch.empty(count, device=model.device, dtype=torch.long), logits=scores,
                    unmasked=mode == "exact" and uniform,
                )
                scores = scores[:live]
            if mode == "gather":
                forced.append(scores.argmax(-1).tolist())
            history.append(_snapshot(scores, cache, live_ids, offsets))
        if mode in {"compact_static", "capture", "repeat_capture"}:
            graph_metrics[mode] = {**graphs.metrics(), "case_replays": graphs.replays - start_replays}
        record[mode] = history
    stages = {}
    for a, b in (("gather", "view"), ("view", "exact"), ("exact", "exact_bool"),
                 ("exact_bool", "padded_rows"), ("padded_rows", "padded_width"),
                 ("view", "compact_static"), ("compact_static", "capture"),
                 ("view", "capture"), ("capture", "repeat_capture")):
        stages[f"{a}_vs_{b}"] = compare(record[a], record[b])
    passed = (_qualified(stages["view_vs_capture"]) and
              stages["capture_vs_repeat_capture"]["first_changed_tensor"] is None and
              stages["compact_static_vs_capture"]["first_changed_tensor"] is None and
              all(m["case_replays"] > 0 for m in graph_metrics.values()))
    return {"passed": passed, "steps": steps, "positions": "uniform" if uniform else "ragged",
            "prompt_lengths": lengths, "physical_slots": live_ids, "cache_capacity": capacity,
            "comparisons": stages, "graph_metrics": graph_metrics}


@torch.inference_mode()
def cache_safety(model):
    rows, pad, capacity = 6, 5, 32
    cache = model.allocate_cache(rows, capacity, decode_kv="view")
    expected = model.allocate_cache(rows, capacity, decode_kv="view")
    # Distinct nonzero canaries make zeroing a supposedly unused region visible.
    for c in (cache, expected):
        for i in range(rows):
            c.keys[:, i].fill_((i + 1) / 8)
            c.values[:, i].fill_(-(i + 1) / 8)
    graph = DecodeGraphs(model, cache, pad, width_buckets=(16, 32), keep_logits=True)
    cases = [
        ([1, 3], [6, 10]), ([1, 3], [7, 11]), ([0, 2, 4], [2, 5, 8]),
        ([1, 3], [0, 12]),  # release slot 1, re-admit with retained stale tail
        ([1, 3], [1, 13]), ([0, 1, 4], [3, 2, 9]),  # fragmented eager fallback
        ([1, 3], [2, 14]), ([1, 3], [3, 15]), ([1, 3], [4, 16]),  # width boundary
    ]
    observations = []
    for step, (live, pos) in enumerate(cases):
        old_k, old_v = cache.keys.clone(), cache.values.clone()
        ids = [(step * 7 + slot * 5 + 1) % model.config.vocab_size for slot in live]
        slots, tokens, offsets = [pad] * rows, [0] * rows, [0] * rows
        for slot, token, offset in zip(live, ids, pos, strict=True):
            slots[slot], tokens[slot], offsets[slot] = slot, token, offset
        def eager(c):
            return model(torch.tensor(ids)[:, None], c, torch.tensor(live),
                         torch.tensor(pos), torch.ones(len(live), dtype=torch.long))
        reference = eager(expected)
        out = graph.decode(slots, offsets, tokens)
        if graph.failed:
            raise RuntimeError(graph.failed)
        took_graph = out is not None
        scores = graph.last_logits[live] if took_graph else eager(cache)
        # Insert the allowed writes into the pre-step snapshot; every other bit
        # must be unchanged across warmup, capture, replay and eager fallback.
        old_k[:, live, :, pos] = cache.keys[:, live, :, pos]
        old_v[:, live, :, pos] = cache.values[:, live, :, pos]
        untouched = torch.equal(old_k, cache.keys) and torch.equal(old_v, cache.values)
        diff = compare([_snapshot(reference, expected, live, pos)], [_snapshot(scores, cache, live, pos)])
        expected_graph = live != [0, 1, 4]
        observations.append({"step": step, "slots": live, "positions": pos,
                             "used_graph": took_graph, "protected_kv_exact": untouched,
                             "passed": untouched and _qualified(diff) and took_graph == expected_graph,
                             "comparison": diff})
    return {"passed": all(r["passed"] for r in observations), "steps": observations,
            "graph_metrics": graph.metrics()}


def _measure(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / 10)
    return {"median_ms": statistics.median(times), "samples_ms": times,
            "temporary_peak_bytes": torch.cuda.max_memory_allocated() - base}


@torch.inference_mode()
def bucket_sweep(model):
    """Pair exact/unmasked and bucketed/masked uniform captures by width."""
    widths = [w for w in (128, 129, 255, 256, 257, 511, 512, 513)
              if w + 2 <= model.config.max_position_embeddings]
    if not widths:
        raise ValueError("Checkpoint context is too short for the graph bucket sweep")
    maximum = max(widths)
    capacity = next(w for w in DEFAULT_WIDTH_BUCKETS if w >= maximum + 1)
    prompt = torch.arange(maximum, device=model.device).remainder(model.config.vocab_size).long()[None, :]
    source = model.allocate_cache(1, capacity, decode_kv="view")
    model(prompt, source, torch.tensor([0]), torch.tensor([0]), torch.tensor([maximum]))
    rows = []
    for width in widths:
        token = int((width * 17 + 3) % model.config.vocab_size)
        expected_cache = model.allocate_cache(1, capacity, decode_kv="view")
        expected_cache.keys.copy_(source.keys)
        expected_cache.values.copy_(source.values)
        expected = model(torch.tensor([[token]], device=model.device), expected_cache,
                         torch.tensor([0]), torch.tensor([width]), torch.tensor([1]))
        paired = {}
        exact_logits = None
        for mode, bucketed in (("exact_unmasked", False), ("bucketed_masked", True)):
            cache = model.allocate_cache(2, capacity, decode_kv="view")
            cache.keys[:, 0:1].copy_(source.keys)
            cache.values[:, 0:1].copy_(source.values)
            graphs = DecodeGraphs(model, cache, 1, width_buckets=DEFAULT_WIDTH_BUCKETS,
                                  max_graphs=1, keep_logits=True, bucket_unmasked=bucketed)
            slots, offsets, tokens = [0, 1], [width, 0], [token, 0]
            out = graphs.decode(slots, offsets, tokens)
            if out is None or graphs.failed:
                raise RuntimeError(f"{mode} graph did not capture/replay at prefix width {width}: {graphs.failed}")
            observed = graphs.last_logits[:1]
            if not bucketed:
                exact_logits = observed.clone()
            delta = float((observed.float() - expected.float()).abs().max().item())
            token_mismatches = int((observed.argmax(-1) != expected.argmax(-1)).sum().item())
            def replay():
                result = graphs.decode(slots, offsets, tokens)
                if result is None:
                    raise RuntimeError("Graph replay fell back during the timing sweep")
            paired[mode] = {"graph_width": graphs.metrics()["graph_widths"][0],
                            "extra_prefix_columns": graphs.metrics()["graph_widths"][0] - (width + 1),
                            "logits_max_abs_delta": delta, "token_mismatches": token_mismatches,
                            "capture_s": graphs.metrics()["graph_capture_s"],
                            "replay_upload_latency": _measure(replay),
                            "metrics": graphs.metrics()}
        rows.append({"uniform_prefix_width": width, **paired,
                     "bucket_vs_exact_delta": float((observed - exact_logits).abs().max()),
                     "bucket_vs_exact_replay_ratio": (
                         paired["bucketed_masked"]["replay_upload_latency"]["median_ms"] /
                         paired["exact_unmasked"]["replay_upload_latency"]["median_ms"])})
    passed = all(
        row[mode]["token_mismatches"] == 0 and row[mode]["logits_max_abs_delta"] < 0.05
        for row in rows for mode in ("exact_unmasked", "bucketed_masked")
    )
    return {"passed": passed, "rows": rows, "timing": "CUDA events, 10 replays/sample, 5 samples"}


@torch.inference_mode()
def attention(model):
    cfg = model.config
    group = cfg.num_attention_heads // cfg.num_key_value_heads
    results = []
    for b in (1, 8, 16):
        for width in (256, 1440, 2048):
            def sample(shape):
                return torch.randn(shape, dtype=model.dtype, device=model.device)
            q = sample((b, cfg.num_key_value_heads, group, cfg.head_dim))
            k = sample((b, cfg.num_key_value_heads, width, cfg.head_dim))
            v = sample(k.shape)
            ends = width - 1 - torch.arange(b, device=model.device) * 3
            mask = (torch.arange(width, device=model.device) <= ends[:, None])[:, None, None]
            idx = torch.arange(b, device=model.device)
            def quant(t):
                scale = (t.abs().amax(-1, keepdim=True) / 127).clamp_min(1.e-6)
                return (t / scale).round().clamp(-127, 127).to(torch.int8), scale
            ki, ks = quant(k)
            vi, vs = quant(v)
            def grouped(key, value):
                return F.scaled_dot_product_attention(q, key, value, attn_mask=mask)
            def expanded():
                out = F.scaled_dot_product_attention(q.reshape(b, -1, 1, cfg.head_dim),
                                                     k.repeat_interleave(group, 1),
                                                     v.repeat_interleave(group, 1), attn_mask=mask)
                return out.reshape_as(q)
            baseline = grouped(k, v)
            variants = (
                ("fp16_gqa_view", lambda: grouped(k, v)),
                ("fp16_gqa_gather", lambda: grouped(k.index_select(0, idx), v.index_select(0, idx))),
                ("fp16_expand_kv", expanded),
                ("int8_materialize_fp16", lambda: grouped(ki.to(k.dtype) * ks, vi.to(v.dtype) * vs)),
            )
            for name, fn in variants:
                results.append({"op": name, "rows": b, "width": width,
                                "group_size": group, "fp16_kv_bytes": (k.numel() + v.numel()) * k.element_size(),
                                "int8_with_scales_bytes": ki.numel() + vi.numel() + 2 * (ks.numel() + vs.numel()),
                                "attention_max_abs_delta": (fn() - baseline).abs().max().item(), **_measure(fn)})
    return {"rows": results, "cuda_event_iterations": 10, "samples": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "checkpoint": str(args.model), "torch": torch.__version__,
              "cuda": torch.version.cuda, "dtype": "float16", "checks": {},
              "bucketed_uniform_graphs": os.getenv("MINIINFER_GRAPH_BUCKETS") == "1",
              "head_padding": os.getenv("MINIINFER_PAD_HEAD") == "1"}

    def save():
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
    save()
    try:
        torch.manual_seed(19)
        report["device"] = torch.cuda.get_device_name()
        report["capability"] = torch.cuda.get_device_capability()
        report["config_sha256"] = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
        model = QwenModel.from_pretrained(args.model, "cuda", torch.float16)
        tokenizer = load_tokenizer(args.model)
        prompts = [prompt_ids(tokenizer, [{"role": "user", "content": s}]) for s in TEXTS]
        for name, fn in (
            ("historical_uniform", lambda: parity(model, prompts, uniform=True)),
            ("ragged", lambda: parity(model, prompts, uniform=False)),
            ("cache_safety", lambda: cache_safety(model)),
            ("bucket_sweep", lambda: bucket_sweep(model)),
            ("attention", lambda: attention(model)),
        ):
            try:
                report["checks"][name] = fn()
            except Exception:
                report["checks"][name] = {"error": traceback.format_exc()}
            save()
        checks = report["checks"]
        report["attention_status"] = "failed" if "error" in checks["attention"] else "measured"
        report["status"] = ("pass" if all(checks[n].get("passed") for n in
                                          ("historical_uniform", "ragged", "cache_safety", "bucket_sweep")) else "fail")
    except Exception:
        report.update(status="error", error=traceback.format_exc())
    save()
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
