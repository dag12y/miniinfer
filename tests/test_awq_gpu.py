# SPDX-License-Identifier: Apache-2.0
"""SM75 kernel and pinned-checkpoint promotion gates."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from torch.nn import functional as F

from miniinfer.awq import AWQLinear, dequantize, verify_pinned_snapshot
from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
from miniinfer.engine import Engine, EngineConfig
from miniinfer.model import ModelConfig, ModelOptions, QwenModel

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def t4():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        pytest.skip("SM75 GPU required")


@pytest.fixture(scope="module")
def snapshot(t4):
    if "MINIINFER_AWQ_MODEL" not in os.environ:
        pytest.skip("Set MINIINFER_AWQ_MODEL to the pinned AWQ snapshot")
    path = Path(os.environ["MINIINFER_AWQ_MODEL"])
    verify_pinned_snapshot(path)
    return path


def kernel_fixture(k, n, bias):
    rng = torch.Generator(device="cuda").manual_seed(83)
    module = AWQLinear(k, n, bias=bias).cuda()
    # Every signed pattern, including sign-bit nibbles, is representable.
    for packed in (module.qweight, module.qzeros):
        packed.random_(-(2**31), 2**31, generator=rng)
    module.scales.uniform_(0.001, 0.03, generator=rng)
    if bias:
        module.bias.uniform_(-0.3, 0.3, generator=rng)
    return module


@pytest.mark.parametrize("m,k,n,bias", [(1, 256, 72, True), (7, 128, 24, False),
                                         (17, 384, 128, True), (32, 1536, 2048, False)])
@torch.inference_mode()
def test_projection_numerics(m, k, n, bias):
    module = kernel_fixture(k, n, bias)
    rng = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=rng)
    expected = F.linear(x, dequantize(module.qweight, module.qzeros, module.scales).T, module.bias)
    torch.testing.assert_close(module(x), expected, rtol=0.005, atol=0.015)


@torch.inference_mode()
def test_projection_graph_replay():
    module = kernel_fixture(1536, 2048, True)
    rng = torch.Generator(device="cuda").manual_seed(92)
    x = torch.randn(8, 1536, device="cuda", dtype=torch.float16, generator=rng)
    module(x)  # compile before stream capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(x)
    weight = dequantize(module.qweight, module.qzeros, module.scales).T
    for _ in range(3):
        x.normal_(generator=rng)
        graph.replay()
        torch.testing.assert_close(out, F.linear(x, weight, module.bias), rtol=0.005, atol=0.015)


def dense_teacher(snapshot):
    """Build ordinary individual FP16 nn.Linears directly from original tensor names."""
    config = ModelConfig.from_pretrained(snapshot, awq=True)
    with torch.device("meta"):
        model = QwenModel(config).half()
    model.to_empty(device="cuda")
    model.lm_head.weight = model.model.embed_tokens.weight
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for name, dest in model.named_parameters():
            if name.endswith("_proj.weight"):
                stem = name.removesuffix("weight")
                packed = [checkpoint.get_tensor(stem + suffix).cuda()
                          for suffix in ("qweight", "qzeros", "scales")]
                dest.copy_(dequantize(*packed).T)
            else:
                dest.copy_(checkpoint.get_tensor(name))
    return model.eval()


@pytest.mark.integration
@torch.inference_mode()
def test_pinned_teacher_forced_logits_kv_and_greedy_engine(snapshot):
    teacher = dense_teacher(snapshot)
    candidate = QwenModel.from_pretrained(snapshot, "cuda", torch.float16,
                                          ModelOptions(awq=True, fused_qkv=True, fused_mlp=True))
    # Compare concatenated Q/K/V and gate/up against individually loaded teacher weights.
    probe = torch.randn(12, candidate.config.hidden_size, device="cuda", dtype=torch.float16)
    ref_layer, packed_layer = teacher.model.layers[0], candidate.model.layers[0]
    for fused, separate in (
        (packed_layer.self_attn.qkv_proj, (ref_layer.self_attn.q_proj, ref_layer.self_attn.k_proj,
                                         ref_layer.self_attn.v_proj)),
        (packed_layer.mlp.gate_up_proj, (ref_layer.mlp.gate_proj, ref_layer.mlp.up_proj)),
    ):
        expected = torch.cat([linear(probe) for linear in separate], dim=-1)
        torch.testing.assert_close(fused(probe), expected, atol=0.025, rtol=0.01)
    tokenizer = load_tokenizer(snapshot)
    prompts = [prompt_ids(tokenizer, [{"role": "user", "content": question}]) for question in
               ("What is 14 plus 8?", "What is the capital city of France? Answer in one word.")]
    lengths = torch.tensor([len(p) for p in prompts])
    tokens = torch.zeros(2, int(lengths.max()), dtype=torch.long)
    for i, prompt in enumerate(prompts):
        tokens[i, :len(prompt)] = torch.tensor(prompt)
    slots = torch.tensor([1, 0])
    models = (teacher, candidate)
    caches = [model.allocate_cache(2, 128, decode_kv="view") for model in models]
    layer_outputs = [[], []]
    def observe(bucket):
        def hook(module, inputs, output):
            bucket.append(output.detach().clone())
        return hook

    handles = [model.model.layers[0].register_forward_hook(observe(bucket))
               for model, bucket in zip(models, layer_outputs, strict=True)]
    audit = []
    for step in range(8):
        start = torch.zeros(2, dtype=torch.long) if step == 0 else lengths + step - 1
        count = lengths if step == 0 else torch.ones(2, dtype=torch.long)
        expected, actual = (model(tokens, kv, slots, start, count)
                            for model, kv in zip(models, caches, strict=True))
        torch.testing.assert_close(layer_outputs[1].pop(), layer_outputs[0].pop(), atol=0.15, rtol=0.025)
        choices = []
        for logits in (expected, actual):
            scores, indices = logits.float().topk(2)
            choices.append({"top2": indices.tolist(), "margin": (scores[:, 0] - scores[:, 1]).tolist()})
        audit.append({"step": step, "reference": choices[0], "candidate": choices[1]})
        if filename := os.environ.get("MINIINFER_AWQ_AUDIT"):
            Path(filename).write_text(json.dumps(audit, indent=2))
        torch.testing.assert_close(actual, expected, atol=0.15, rtol=0.025)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1)), f"Top-1 mismatch at step {step}"
        tokens = expected.argmax(-1, keepdim=True)
    for handle in handles:
        handle.remove()
    for field in ("keys", "values"):
        torch.testing.assert_close(getattr(caches[1], field), getattr(caches[0], field), atol=.20, rtol=.025)
    eos = stop_ids(str(snapshot), tokenizer)
    results = []
    for model in models:
        engine = Engine(model, EngineConfig(max_batch_size=2, max_context=128, prefix_capacity=0,
                                            decode_kv="view", awq=model.options.awq,
                                            fused_qkv=model.options.fused_qkv, fused_mlp=model.options.fused_mlp))
        for i, prompt in enumerate(prompts):
            engine.submit(str(i), prompt, 8, eos)
        events = []
        while engine.has_work:
            events.extend((e.request_id, e.token_id, e.finish_reason) for e in engine.step())
        results.append(events)
    assert results[0] and results[0] == results[1]
