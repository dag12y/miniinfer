# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

from miniinfer.awq import AWQLinear, dequantize, unpack
from miniinfer.model import ModelConfig, ModelOptions, QwenModel


def pack(logical):
    """Model the publisher's write order directly, independently of runtime unpacking."""
    lanes = logical.reshape(*logical.shape[:-1], -1, 8)
    words = torch.zeros(lanes.shape[:-1], dtype=torch.int32)
    for i, source in enumerate((0, 2, 4, 6, 1, 3, 5, 7)):
        words |= lanes[..., source] << (4 * i)
    return words


def test_published_nibble_order_and_zero_point_formula():
    # Signed words with high bit set exercise arithmetic right shifts.
    words = torch.tensor([[0xFDB9ECA8 - 2**32]], dtype=torch.int32)
    assert unpack(words).tolist() == [[8, 9, 10, 11, 12, 13, 14, 15]]
    lanes = torch.arange(16, dtype=torch.int32)[None, :].expand(256, -1)
    zeros = torch.tensor([[15, 9, 13, 4, 1, 6, 0, 2] * 2, [1, 8, 4, 7, 12, 10, 5, 15] * 2])
    scales = 0.125 * torch.arange(1, 33).half().reshape(2, 16)
    expected = (lanes - zeros.repeat_interleave(128, dim=0)).half() * scales.repeat_interleave(128, dim=0)
    torch.testing.assert_close(dequantize(pack(lanes), pack(zeros.int()), scales), expected, atol=0, rtol=0)


@pytest.fixture
def checkpoint(tmp_path):
    generator = torch.Generator().manual_seed(44)
    config = ModelConfig(80, 128, 256, 1, 8, 2, 24, tie_word_embeddings=True)
    data = dict(model_type="qwen2", **asdict(config), quantization_config={
        "bits": 4, "group_size": 128, "quant_method": "awq", "version": "gemm", "zero_point": True})
    (tmp_path / "config.json").write_text(json.dumps(data))
    teacher = QwenModel(config).half().eval()
    tensors = {}
    for name, tensor in teacher.named_parameters():
        if name.endswith("_proj.weight"):
            stem = name.removesuffix("weight")
            n, k = tensor.shape
            q = torch.randint(0, 16, (k, n), generator=generator, dtype=torch.int32)
            z = torch.randint(2, 14, (k // 128, n), generator=generator, dtype=torch.int32)
            s = (0.0001 + torch.rand(k // 128, n, generator=generator) * 0.003).half()
            tensors.update({stem + "qweight": pack(q), stem + "qzeros": pack(z), stem + "scales": s})
            tensor.data.copy_(((q - z.repeat_interleave(128, 0)).half() * s.repeat_interleave(128, 0)).T)
        else:
            if "layernorm" not in name and "norm.weight" not in name:
                tensor.data.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)
            tensors[name] = tensor.detach().contiguous()
    save_file(tensors, tmp_path / "model.safetensors")
    return tmp_path, teacher, tensors


@pytest.mark.parametrize("fused", [False, True])
@torch.inference_mode()
def test_awq_packed_model_and_fusion_match_dense_checkpoint(checkpoint, fused):
    path, teacher, _ = checkpoint
    model = QwenModel.from_pretrained(path, dtype=torch.float16,
                                      options=ModelOptions(awq=True, fused_qkv=fused, fused_mlp=fused))
    block = model.model.layers[0]
    assert isinstance(block.self_attn.qkv_proj if fused else block.self_attn.q_proj, AWQLinear)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    slots = torch.tensor([2, 0])
    lengths = torch.tensor([3, 2])
    ids = torch.tensor([[11, 12, 13], [14, 15, 0]])
    caches = [m.allocate_cache(3, 12) for m in (teacher, model)]
    for step in range(5):
        start = torch.zeros(2, dtype=torch.long) if step == 0 else lengths + step - 1
        count = lengths if step == 0 else torch.ones(2, dtype=torch.long)
        expected, actual = (m(ids, kv, slots, start, count) for m, kv in zip((teacher, model), caches))
        torch.testing.assert_close(actual, expected, rtol=.002, atol=.002)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        ids = expected.argmax(-1, keepdim=True)
    for name in ("keys", "values"):
        torch.testing.assert_close(getattr(caches[1], name), getattr(caches[0], name), rtol=.002, atol=.002)


def test_loader_validates_packed_dtype_shape_and_config(checkpoint):
    path, _, tensors = checkpoint
    with pytest.raises(ValueError, match="Quantized"):
        QwenModel.from_pretrained(path)
    options = ModelOptions(awq=True, fused_qkv=True)
    with pytest.raises(ValueError, match="FP16"):
        QwenModel.from_pretrained(path, options=options)
    key = "model.layers.0.self_attn.k_proj.qweight"
    for invalid in (tensors[key].short(), tensors[key][:, :-1].contiguous()):
        save_file({**tensors, key: invalid}, path / "model.safetensors")
        with pytest.raises(ValueError, match="Invalid checkpoint tensor"):
            QwenModel.from_pretrained(path, options=options, dtype=torch.float16)
    save_file({k: v for k, v in tensors.items() if k != key}, path / "model.safetensors")
    with pytest.raises(ValueError, match="Missing checkpoint"):
        QwenModel.from_pretrained(path, options=options, dtype=torch.float16)
    config = json.loads((path / "config.json").read_text())
    config["quantization_config"]["version"] = "gemv"
    (path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="GEMM"):
        QwenModel.from_pretrained(path, options=options, dtype=torch.float16)
