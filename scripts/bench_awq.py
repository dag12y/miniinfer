# SPDX-License-Identifier: Apache-2.0
"""Time real Qwen layer-0 projections against FP16 on the same T4 stream."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

from miniinfer.awq import (
    AWQ_MODEL_ID,
    AWQ_REVISION,
    AWQ_WEIGHTS_SHA256,
    AWQLinear,
    dequantize,
    verify_pinned_snapshot,
)
from miniinfer.model import ModelOptions, QwenModel

DECODE_ROWS = (1, 2, 4, 8, 12, 16, 24, 32)
PREFILL_ROWS = (64, 128, 256, 512, 1024)


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(path)


def measure(operation, warmups, samples, repeats):
    for _ in range(warmups):
        operation()
    intervals = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            operation()
        stop.record()
        intervals.append((start, stop))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) / repeats for a, b in intervals)


def summarize(records):
    batches = {}
    for batch in DECODE_ROWS:
        subset = [r for r in records if r["rows"] == batch]
        fp16 = sum(r["fp16_ms"] * r["calls_per_step"] for r in subset)
        awq = sum(r["candidate_ms"] * r["calls_per_step"] for r in subset)
        batches[batch] = {"fp16_ms": fp16, "candidate_ms": awq, "speedup": fp16 / awq}
    speedup = sum(r["fp16_ms"] for r in batches.values()) / sum(r["candidate_ms"] for r in batches.values())
    return batches, speedup


# Decode steps on both replicas in the archived V3 fresh FP16 control.
FRESH_COUNTS = (318, 162, 104, 70, 64, 16, 5, 21, 36, 1, 4, 17, 21, 98, 305, 863)


def projection_sequence(model, report, output):
    """Stream all decoder weights once, then project the vocabulary once per step."""
    layers = [(p, dequantize(p.qweight, p.qzeros, p.scales).T.contiguous())
              for layer in model.model.layers for p in
              (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj)]
    records = report["sequence"] = []
    for batch, steps in enumerate(FRESH_COUNTS, 1):
        inputs = {k: torch.randn(batch, k, dtype=torch.float16, device="cuda")
                  for k in {weight.size(1) for _, weight in layers}}
        def dense():
            for p, weight in layers:
                F.linear(inputs[p.in_features], weight, p.bias)
            model.lm_head(inputs[model.config.hidden_size])

        def packed():
            for p, _ in layers:
                p(inputs[p.in_features])
            model.lm_head(inputs[model.config.hidden_size])

        timings = {name: measure(fn, 2, 5, 1) for name, fn in (("fp16_ms", dense), ("candidate_ms", packed))}
        records.append({"rows": batch, "steps": steps, **timings})
        write_report(output, report)
    return (sum(r["fp16_ms"] * r["steps"] for r in records)
            / sum(r["candidate_ms"] * r["steps"] for r in records))


@torch.inference_mode()
def run(args):
    verify_pinned_snapshot(args.model)
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Run the SM75 gate on a T4")
    torch.manual_seed(2026)
    model = QwenModel.from_pretrained(args.model, "cuda", torch.float16,
                                      ModelOptions(awq=True, fused_qkv=True, fused_mlp=True))
    layer = model.model.layers[0]
    layers = model.config.num_hidden_layers
    projections = (
        ("qkv", layer.self_attn.qkv_proj, layers), ("o_proj", layer.self_attn.o_proj, layers),
        ("gate_up", layer.mlp.gate_up_proj, layers), ("down_proj", layer.mlp.down_proj, layers),
        ("lm_head", model.lm_head, 1),
    )
    records = []
    report = {"model": AWQ_MODEL_ID, "revision": AWQ_REVISION, "weights_sha256": AWQ_WEIGHTS_SHA256,
              "hardware": torch.cuda.get_device_name(), "sm": list(torch.cuda.get_device_capability()),
              "torch": torch.__version__, "cuda": torch.version.cuda, "results": records,
              "warmups": args.warmups, "samples": args.samples, "repeats": args.repeats,
              "complete": False, "aggregation": "sum of projection times across seven equally sampled "
              "decode sizes, scaled to 28 decoder layers and one tied FP16 head per step"}
    write_report(args.output, report)
    for name, projection, calls in projections:
        packed = isinstance(projection, AWQLinear)
        if packed:
            weight = dequantize(projection.qweight, projection.qzeros, projection.scales).T.contiguous()
        else:
            weight = projection.weight
        prefill = PREFILL_ROWS
        for batch in (*DECODE_ROWS, *prefill):
            hidden = torch.randn(batch, weight.size(1), device="cuda", dtype=torch.float16)
            expected = F.linear(hidden, weight, projection.bias)
            actual = projection(hidden)
            error = float((actual.float() - expected.float()).abs().max())
            try:
                torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.01)
            except AssertionError as exc:
                report["failure"] = {"projection": name, "rows": batch, "max_abs_error": error,
                                     "reason": str(exc)}
                write_report(args.output, report)
                raise
            fp16_ms = measure(lambda: F.linear(hidden, weight, projection.bias),
                              args.warmups, args.samples, args.repeats)
            # Both paths call the exact same tied FP16 vocabulary projection once.
            ms = measure(lambda: projection(hidden), args.warmups, args.samples, args.repeats) if packed else fp16_ms
            old_ms = None
            if packed and projection.use_marlin:
                projection.use_marlin = False
                try:
                    old_ms = measure(lambda: projection(hidden), 1, 3, 1)
                finally:
                    projection.use_marlin = True
            records.append({"projection": name, "packed": packed, "wmma_ms": old_ms, "rows": batch,
                            "phase": "decode" if batch in DECODE_ROWS else "prefill",
                            "input_features": weight.size(1), "output_features": weight.size(0),
                            "calls_per_step": calls, "fp16_ms": fp16_ms, "candidate_ms": ms,
                            "speedup": fp16_ms / ms, "max_abs_error": error})
            write_report(args.output, report)
    batches, speedup = summarize(records)
    if os.environ.get("MINIINFER_MARLIN") == "1":
        report.update(isolated_decode_speedup=speedup, aggregation="V3 fresh step counts; all layer weights once")
        speedup = projection_sequence(model, report, args.output)
    report.update(complete=True, batches=batches, decode_speedup=speedup)
    write_report(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.warmups, args.samples, args.repeats) <= 0:
        parser.error("Benchmark counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
