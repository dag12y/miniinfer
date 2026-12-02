"""Offline full-model timing and optional CUDA operator trace on synthetic token IDs."""
import argparse
import json
import os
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
    p.add_argument("--cuda-graphs", action="store_true", help="Replay captured decode graphs")
    p.add_argument("--fused-norm", action="store_true")
    p.add_argument("--fused-qkv", action="store_true")
    p.add_argument("--compact-decode", action="store_true", help="Share index buffers for eager KV writes")
    p.add_argument("--fused-mlp", action="store_true")
    p.add_argument("--prefill-chunk-size", type=int)
    p.add_argument("--decode-linear-plan", help="FP16 projection plan from scripts.tune_decode")
    p.add_argument("--cublaslt", action="store_true")
    p.add_argument("--awq", action="store_true")
    p.add_argument("--tp2", action="store_true")
    p.add_argument("--work-aware", action="store_true")
    p.add_argument("--trace", action="store_true", help="Record a separate decode operator trace")
    args = p.parse_args()
    if min(args.batches) < 1 or args.prompt_length < 1 or args.tokens < 2:
        p.error("Positive batch sizes, prompt length and at least two output tokens are required")
    if not torch.cuda.is_available():
        p.error("CUDA is required for performance measurements")
    device = "cuda:0"
    if args.tp2:
        import torch.distributed as dist

        rank = int(os.environ["LOCAL_RANK"])
        device = f"cuda:{rank}"
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=torch.device(device), rank=rank, world_size=2,
                                init_method=os.environ["MINIINFER_DIST_INIT"])
        args.output = args.output / f"rank{rank}"
    config = EngineConfig(
        tp2=args.tp2,
        max_batch_size=max(args.batches),
        prefix_capacity=0,
        decode_kv=args.decode_kv,
        max_context=args.prompt_length + args.tokens,
        prefill_budget=max(args.batches) * args.prompt_length,
        prefill_chunk_size=args.prefill_chunk_size,
        cuda_graphs=args.cuda_graphs,
        fused_norm=args.fused_norm,
        fused_qkv=args.fused_qkv,
        fused_mlp=args.fused_mlp,
        decode_linear_plan=args.decode_linear_plan,
        compact_decode=args.compact_decode, awq=args.awq, work_aware=args.work_aware, cublaslt=args.cublaslt,
    )
    engine = Engine.from_pretrained(args.model_dir, device, config)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"workload": "synthetic offline, zero prefix cache", "model_dir": args.model_dir,
              "decode_kv": args.decode_kv, "environment": hardware_info(), "prompt_length": args.prompt_length,
              "tokens_per_request": args.tokens,
              "arm": {"cuda_graphs": args.cuda_graphs, "fused_norm": args.fused_norm,
                      "fused_qkv": args.fused_qkv, "fused_mlp": args.fused_mlp},
              "runs": []}
    for batch in args.batches:
        for row in range(batch):
            ids = [(i + row) % engine.model.config.vocab_size for i in range(args.prompt_length)]
            engine.submit(str(row), ids, args.tokens)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        seen = set()
        while len(seen) < batch and engine.has_work:
            seen.update(event.request_id for event in engine.step())
        torch.cuda.synchronize()
        prefill = time.perf_counter() - start
        if len(seen) != batch or not engine.has_work:
            raise RuntimeError("Expected remaining work after prefill")
        decode_steps = []
        while engine.has_work:
            begin = time.perf_counter()
            engine.step()
            torch.cuda.synchronize()
            decode_steps.append(time.perf_counter() - begin)
        metrics = engine.metrics()
        report["scheduler_and_kv"] = metrics
        report["runs"].append(dict(
            batch_size=batch,
            prefill_s=prefill,
            prompt_tok_s=batch * args.prompt_length / prefill,
            decode_step_median_s=statistics.median(decode_steps),
            decode_step_p90_s=sorted(decode_steps)[int(0.9 * (len(decode_steps) - 1))],
            decode_tok_s=batch * len(decode_steps) / sum(decode_steps),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            steps={key: metrics[key] for key in (
                "model_calls", "batch_utilization", "single_token_view_steps",
                "single_token_gather_steps", "single_token_graph_steps",
                "graph_captures", "graph_capture_s", "graph_replay_steps",
                "graph_fallback_steps", "graph_cached_widths", "graph_failure",
            ) if key in metrics},
        ))
        (args.output / "profile.json").write_text(json.dumps(report, indent=2))
    if args.trace:
        batch = max(args.batches)
        for i in range(batch):
            engine.submit(str(i), [i % engine.model.config.vocab_size] * args.prompt_length, args.tokens)
        seen = set()
        while len(seen) < batch and engine.has_work:
            seen.update(event.request_id for event in engine.step())
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True) as profile:
            while engine.has_work:
                engine.step()
        profile.export_chrome_trace(str(args.output / "decode-trace.json"))
        (args.output / "operators.txt").write_text(profile.key_averages().table(sort_by="self_cuda_time_total"))

    if args.tp2:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
