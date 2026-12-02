"""Untimed T4 investigations, isolated from serving and candidate qualification."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from miniinfer.model import ModelOptions, QwenModel


def measure(fn):
    for _ in range(4):
        fn()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(20):
        fn()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / 20


def microbench(model):
    layer = model.model.layers[0]
    attn, mlp = layer.self_attn, layer.mlp
    groups = {
        "qkv": [attn.q_proj, attn.k_proj, attn.v_proj],
        "gate_up": [mlp.gate_proj, mlp.up_proj],
    }
    results = []
    for group, modules in groups.items():
        weight = torch.cat([m.weight for m in modules])
        bias = torch.cat([m.bias for m in modules]) if modules[0].bias is not None else None
        n, k = weight.shape
        for m in (1, 8, 16, 256):
            x = torch.ones(m, k, device=model.device, dtype=model.dtype)
            results.append(
                dict(
                    group=group,
                    m=m,
                    n=n,
                    k=k,
                    dtype=str(x.dtype),
                    contiguous=x.is_contiguous(),
                    minimum_bytes=2 * (m * k + n * k + m * n),
                    individual_ms=measure(lambda: [op(x) for op in modules]),
                    combined_ms=measure(lambda: F.linear(x, weight, bias)),
                )
            )
    return results


def projection_trace(model):
    """One event pair per module, outside every qualification window."""
    handles, pending, calls = [], {}, []
    phase = "prefill"

    def pre(module, inputs):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        pending[module] = start, time.perf_counter_ns()

    def post(module, inputs, output):
        start, host_ns = pending.pop(module)
        elapsed_us = (time.perf_counter_ns() - host_ns) / 1000
        stop = torch.cuda.Event(enable_timing=True)
        stop.record()
        x = inputs[0]
        m, n, k = x.numel() // x.shape[-1], module.out_features, module.in_features
        calls.append(
            (
                dict(
                    name=names[module],
                    phase=phase,
                    m=m,
                    n=n,
                    k=k,
                    input_stride=x.stride(),
                    dtype=str(x.dtype),
                    output_dtype=str(output.dtype),
                    minimum_bytes=x.element_size() * (m * k + k * n + m * n),
                    instrumented_host_us=elapsed_us,
                ),
                start,
                stop,
            )
        )

    names = {mod: name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    for mod in names:
        handles.extend([mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)])
    try:
        rows, length = 8, 128
        cache = model.allocate_cache(rows, length + 1, decode_kv="view")
        slots = torch.arange(rows)
        ids = torch.arange(rows * length, device=model.device).reshape(rows, length)
        logits = model(ids, cache, slots, slots * 0, torch.full_like(slots, length))
        phase = "decode"
        model(
            logits.argmax(-1)[:, None], cache, slots, torch.full_like(slots, length), torch.ones_like(slots)
        )
        torch.cuda.synchronize()
        return [row | {"device_interval_ms": start.elapsed_time(stop)} for row, start, stop in calls]
    finally:
        for handle in handles:
            handle.remove()


def attention_norm(model):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rows = []
    layer = model.model.layers[0]
    for batch in (1, 8, 16):
        hidden = torch.ones(batch, model.config.hidden_size, dtype=model.dtype, device=model.device)
        rows.append(dict(op="rmsnorm", batch=batch, ms=measure(lambda: layer.input_layernorm(hidden))))
        kv = torch.ones(batch, 2, 1440, 128, dtype=model.dtype, device=model.device)
        q = kv[:, :, :6]
        for backend in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION):
            with sdpa_kernel(backend):
                try:
                    ms = measure(lambda: F.scaled_dot_product_attention(q, kv, kv))
                    rows.append(dict(op="sdpa", backend=str(backend), batch=batch, ms=ms))
                except RuntimeError as exc:
                    rows.append(dict(op="sdpa", backend=str(backend), batch=batch, error=str(exc)))
    return rows


def first_divergence(model, path, divergence_path):
    import bench
    from transformers import AutoModelForCausalLM

    from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids

    reference = (
        AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=model.dtype, attn_implementation="sdpa", local_files_only=True
        )
        .to(model.device)
        .eval()
    )
    tokenizer = load_tokenizer(path)
    eos = stop_ids(path, tokenizer)
    with (bench.find_data_dir() / "dev.csv").open() as handle:
        questions = list(csv.DictReader(handle))
    batched = {}
    if divergence_path.is_file():
        batched = {r["id"]: r["hf_first_divergence"] for r in json.loads(divergence_path.read_text())
                   if r["hf_first_divergence"]}
        questions.sort(key=lambda r: batched.get(r["id"], {}).get("index", 10_000))
    questions = questions[:3]
    results = []
    for row in questions:
        messages = [{"role": "user", "content": row["question"] + "\n\n" + bench.EVAL_INSTRUCTION}]
        prompt = prompt_ids(tokenizer, messages)
        hf_prompt = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if prompt != hf_prompt:
            raise ValueError("Chat template token IDs differ")
        ids = torch.tensor([prompt], device=model.device)
        cache = model.allocate_cache(1, len(prompt) + 320, decode_kv="view")
        history = None
        position = 0
        trace = []
        for _ in range(320):
            teacher = reference(ids, past_key_values=history, use_cache=True)
            history = teacher.past_key_values
            scores = model(
                ids, cache, torch.tensor([0]), torch.tensor([position]), torch.tensor([ids.numel()])
            )
            pair = {}
            for name, logits in [("hf", teacher.logits[:, -1]), ("engine", scores)]:
                vals, idx = logits[0].float().topk(2)
                pair[name] = dict(
                    token=int(logits[0].argmax()), top_ids=idx.tolist(), margin=(vals[0] - vals[1]).item()
                )
            pair["max_logit_delta"] = (teacher.logits[:, -1].float() - scores.float()).abs().max().item()
            trace.append(pair)
            token = pair["hf"]["token"]
            if token != pair["engine"]["token"] or token in eos:
                break
            position += ids.numel()
            ids = torch.tensor([[token]], device=model.device)
        results.append(dict(id=row["id"], prompt_ids=prompt, steps=trace, batched_first=batched.get(row["id"])))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = QwenModel.from_pretrained(args.model_dir, "cuda", torch.float16, ModelOptions(fused_norm=True))
    for name, probe in [
        ("gemm", microbench),
        ("linear_calls", projection_trace),
        ("attention_norm", attention_norm),
        ("dev_divergence", lambda _: first_divergence(
            QwenModel.from_pretrained(args.model_dir, "cuda", torch.float16,
                                      ModelOptions(fused_norm=True, fused_mlp=True, fused_qkv=True)),
            args.model_dir, args.output.parent / "full/dev-fresh-divergence.json")),

    ]:
        (args.output / f"{name}.json").write_text(json.dumps(probe(model), indent=2))


if __name__ == "__main__":
    main()
