"""Offline full-model timing and optional CUDA operator trace on synthetic token IDs."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from miniinfer.engine import Engine, EngineConfig
from miniinfer.hardware import hardware_info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    p.add_argument("--prompt-length", type=int, default=1440)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--decode-kv", choices=("gather", "view"), default="gather")
    p.add_argument("--trace", action="store_true", help="Record a separate decode operator trace")
    args = p.parse_args()
    if min(args.batches) < 1 or args.prompt_length < 1 or args.tokens < 2:
        p.error("Positive batch sizes, prompt length and at least two output tokens are required")
    if not torch.cuda.is_available():
        p.error("CUDA is required for performance measurements")
    engine = Engine.from_pretrained(args.model_dir, "cuda:0",
                                    EngineConfig(max_batch_size=max(args.batches), prefix_capacity=0, decode_kv=args.decode_kv,
                                                 max_context=args.prompt_length + args.tokens,
                                                 prefill_budget=max(args.batches) * args.prompt_length))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"workload": "synthetic offline, zero prefix cache", "model_dir": args.model_dir,
              "decode_kv": args.decode_kv, "environment": hardware_info(), "prompt_length": args.prompt_length,
              "tokens_per_request": args.tokens, "runs": []}
    for batch in args.batches:
        for row in range(batch):
            ids = [(i + row) % engine.model.config.vocab_size for i in range(args.prompt_length)]
            engine.submit(str(row), ids, args.tokens)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = engine.step()
        torch.cuda.synchronize()
        prefill = time.perf_counter() - start
        if len(out) != batch:
            raise RuntimeError("Expected one prefill step")
        decode_steps = []
        while engine.has_work:
            begin = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            decode_steps.append(time.perf_counter() - begin)
        report["runs"].append(dict(batch_size=batch, prefill_s=prefill,
                                   prompt_tok_s=batch * args.prompt_length / prefill,
                                   decode_step_median_s=statistics.median(decode_steps),
                                   decode_tok_s=batch * len(decode_steps) / sum(decode_steps),
                                   peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        (args.output / "profile.json").write_text(json.dumps(report, indent=2))
    if args.trace:
        batch = max(args.batches)
        for i in range(batch):
            engine.submit(str(i), [i % engine.model.config.vocab_size] * args.prompt_length, 3)
        engine.step()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True) as profile:
            while engine.has_work:
                engine.step()
        profile.export_chrome_trace(str(args.output / "decode-trace.json"))
        (args.output / "operators.txt").write_text(profile.key_averages().table(sort_by="self_cuda_time_total"))


if __name__ == "__main__":
    main()
