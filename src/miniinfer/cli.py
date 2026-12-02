"""MiniInfer command line."""

import argparse
import json

from .chat import generate_text
from .engine import EngineConfig
from .hardware import hardware_info


def main():
    parser = argparse.ArgumentParser(prog="miniinfer")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("hardware")
    for name in ("serve", "generate"):
        p = commands.add_parser(name)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--max-context", type=int, default=4096)
        p.add_argument("--batch-size", type=int, default=32 if name == "serve" else 1)
        p.add_argument("--prefix-capacity", type=int, default=8192 if name == "serve" else 0)
        p.add_argument("--prefill-budget", type=int, default=2048)
        p.add_argument("--kv-backend", choices=("contiguous", "paged"), default="contiguous")
        p.add_argument("--decode-kv", choices=("gather", "view"), default="gather")
        p.add_argument("--block-size", type=int, default=32)
        p.add_argument("--fused-norm", action="store_true", help="Use the fused RMSNorm kernel")
        p.add_argument("--fused-qkv", action="store_true", help="Pack query, key and value projections")
        p.add_argument("--compact-decode", action="store_true", help="Share index buffers for eager KV writes")
        p.add_argument("--fused-mlp", action="store_true", help="Pack the gate and up projections")
        p.add_argument("--work-aware", action="store_true", help="Break replica load ties by remaining output budget")
        p.add_argument("--decode-linear-plan", help="FP16 projection plan from scripts.tune_decode")
        p.add_argument("--cublaslt", action="store_true")
        p.add_argument("--awq", action="store_true", help="Use a packed GEMM AWQ checkpoint")
        p.add_argument("--cuda-graphs", action="store_true", help="Replay captured decode graphs")
        p.add_argument("--graph-max-shapes", type=int, default=EngineConfig.graph_max_shapes)
        p.add_argument("--prefill-chunk-size", type=int)
        p.add_argument("--no-instrument", action="store_true", help="Skip per-request latency samples")
        if name == "serve":
            p.add_argument("--tp2", action="store_true", help="Shard one logical replica across two CUDA ranks")
            p.add_argument("--devices", default="cuda:0")
            p.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--host", default="127.0.0.1")
        else:
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--prompt", required=True)
            p.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.command == "hardware":
        print(json.dumps(hardware_info(), indent=2))
        return
    cfg = EngineConfig(
        max_batch_size=args.batch_size,
        max_context=args.max_context,
        prefix_capacity=args.prefix_capacity,
        prefill_budget=args.prefill_budget,
        prefill_chunk_size=args.prefill_chunk_size,
        block_size=args.block_size,
        kv_backend=args.kv_backend,
        decode_kv=args.decode_kv,
        fused_norm=args.fused_norm,
        fused_qkv=args.fused_qkv,
        fused_mlp=args.fused_mlp,
        tp2=getattr(args, "tp2", False),
        decode_linear_plan=args.decode_linear_plan,
        compact_decode=args.compact_decode, awq=args.awq, work_aware=args.work_aware, cublaslt=args.cublaslt,
        cuda_graphs=args.cuda_graphs,
        graph_max_shapes=args.graph_max_shapes,
        instrument=not args.no_instrument,
    )
    if args.command == "serve":
        import uvicorn

        from .serving import create_app

        devices = tuple(device.strip() for device in args.devices.split(","))
        uvicorn.run(
            create_app(args.model_dir, devices, cfg, args.model_name), host=args.host, port=args.port
        )
    else:
        print(generate_text(args.model_dir, args.prompt, args.max_tokens, args.device, cfg))


if __name__ == "__main__":
    main()
