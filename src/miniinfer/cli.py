"""MiniInfer command line."""
import argparse
import json

from .engine import Engine, EngineConfig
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
        p.add_argument("--block-size", type=int, default=32)
        if name == "serve":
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
    cfg = EngineConfig(max_batch_size=args.batch_size, max_context=args.max_context,
                       prefix_capacity=args.prefix_capacity, prefill_budget=args.prefill_budget,
                       block_size=args.block_size, kv_backend=args.kv_backend)
    if args.command == "serve":
        import uvicorn

        from .serving import create_app
        devices = tuple(device.strip() for device in args.devices.split(","))
        uvicorn.run(create_app(args.model_dir, devices, cfg, args.model_name), host=args.host, port=args.port)
    else:
        print(generate_text(args.model_dir, args.prompt, args.max_tokens, args.device, cfg))


def generate_text(model_dir, prompt, max_new_tokens=64, device="cuda:0", config=None):
    from transformers import AutoTokenizer

    from .replicas import _read_eos_ids

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True)
    engine = Engine.from_pretrained(model_dir, device, config or EngineConfig(max_batch_size=1))
    ids, = engine.generate([tokenizer(rendered)["input_ids"]], max_new_tokens, _read_eos_ids(model_dir, tokenizer))
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


if __name__ == "__main__":
    main()
