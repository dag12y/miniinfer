# SPDX-License-Identifier: Apache-2.0
"""Qualify M=1 to M=2 padding for the vocabulary (lm_head) projection.

Run on target GPU: ``PYTHONPATH=src python scripts/head_probe.py --model
/path/to/checkpoint --out /tmp/head-probe.json``. The output is machine-readable.
"""

import argparse
import hashlib
import json
import statistics
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from miniinfer.graphs import DecodeGraphs
from miniinfer.model import ModelOptions, QwenModel


def _measure(function):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(40):
            function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 40)
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.inference_mode()
def run(model_path: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the performance and capture gates")
    torch.manual_seed(37)
    baseline = QwenModel.from_pretrained(model_path, "cuda", torch.float16,
                                         options=ModelOptions())
    candidate = QwenModel.from_pretrained(model_path, "cuda", torch.float16,
                                          options=ModelOptions(pad_head=True))
    config = baseline.config
    report = {"checkpoint": str(model_path),
              "config_sha256": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
              "device": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
              "torch": torch.__version__, "cuda": torch.version.cuda, "dtype": "float16",
              "experiment": "lm_head M=1 padded to M=2; retain row 0"}

    # Compare complete prompt + autoregressive logits and token choices. This
    # includes the attention path with the same weights and cache contents.
    prompt = torch.randint(0, config.vocab_size, (1, 12), device="cuda")
    slots = torch.tensor([0], device="cuda")
    length = torch.tensor([12], device="cuda")
    left, right = baseline.allocate_cache(1, 32), candidate.allocate_cache(1, 32)
    logits_a = baseline(prompt, left, slots, torch.tensor([0], device="cuda"), length)
    logits_b = candidate(prompt, right, slots, torch.tensor([0], device="cuda"), length)
    decode = []
    for step in range(8):
        token = logits_a.argmax(-1)
        pos = length + step
        logits_a = baseline(token[:, None], left, slots, pos, torch.ones_like(length))
        logits_b = candidate(token[:, None], right, slots, pos, torch.ones_like(length))
        decode.append({"step": step,
                       "logits_max_abs_delta": float((logits_a.float()-logits_b.float()).abs().max().item()),
                       "token_mismatches": int((logits_a.argmax(-1) != logits_b.argmax(-1)).sum().item()),
                       "keys_max_abs_delta": float((left.keys.float()-right.keys.float()).abs().max().item()),
                       "values_max_abs_delta": float((left.values.float()-right.values.float()).abs().max().item())})

    # A one-live-row graph exercises decode_static's M=2 vocabulary projection.
    graph_cache = candidate.allocate_cache(4, 32)
    graph = DecodeGraphs(candidate, graph_cache, 3, keep_logits=True, width_buckets=(16, 32))
    capture_error = None
    try:
        graph_out = graph.decode([0, 3, 3, 3], [12, 0, 0, 0], [7, 0, 0, 0])
    except Exception as exc:  # Keep the numeric and GEMM evidence in the report.
        graph_out = None
        capture_error = f"{type(exc).__name__}: {exc}"
    capture_passed = graph_out is not None and graph.failed is None and graph.captures == 1

    hidden = torch.randn(1, config.hidden_size, device="cuda", dtype=torch.float16)
    weight = candidate.lm_head.weight
    reference = F.linear(hidden, weight)
    padded_hidden = torch.cat((hidden, torch.zeros_like(hidden)), dim=0)
    padded = F.linear(padded_hidden, weight)[:1]
    projection_delta = float((reference.float() - padded.float()).abs().max().item())
    baseline_timing = _measure(lambda: F.linear(hidden, weight))
    padded_timing = _measure(lambda: F.linear(padded_hidden, weight)[:1])
    performance_passed = padded_timing["median_ms"] < baseline_timing["median_ms"]
    numerical_passed = (projection_delta < 0.05 and
                        all(row["logits_max_abs_delta"] < 0.05 and row["token_mismatches"] == 0 and
                            row["keys_max_abs_delta"] < 0.001 and row["values_max_abs_delta"] < 0.001
                            for row in decode))
    report.update({"gates": {"numerical": {"passed": numerical_passed,
                                             "projection_max_abs_delta": projection_delta,
                                             "multistep": decode},
                              "capture": {"passed": capture_passed, "error": capture_error,
                                          "metrics": graph.metrics()},
                              "performance": {"passed": performance_passed,
                                              "baseline_m1": baseline_timing,
                                              "padded_m2": padded_timing}},
                   "status": "pass" if numerical_passed and capture_passed and performance_passed else "fail"})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run(args.model)
    except Exception:
        report = {"status": "error", "checkpoint": str(args.model),
                  "traceback": traceback.format_exc()}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "out": str(args.out)}, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
