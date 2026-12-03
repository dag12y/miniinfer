# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F

from miniinfer.model import ModelConfig, QwenModel
from miniinfer.partition_attention import PartitionMask


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_partition_merge_ragged_and_empty(monkeypatch, device):
    if device == "cuda" and (not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5)):
        pytest.skip("requires SM75")
    if device == "cpu":
        def reference(q, k, v, bias, compute_lse):
            scores = q @ k.transpose(-1, -2) * q.size(-1) ** -0.5 + bias
            return scores.softmax(-1) @ v, scores.logsumexp(-1), None, None
        monkeypatch.setattr(torch.ops.aten, "_scaled_dot_product_efficient_attention", reference)
    torch.manual_seed(132)
    dtype = torch.float16 if device == "cuda" else torch.float32
    rows, heads, groups, dim = 4, 2, 6, 128
    q = torch.randn(rows, heads, groups, dim, device=device, dtype=dtype)
    k, v = [torch.randn(rows, heads, 176, dim, device=device, dtype=dtype) for _ in range(2)]
    pos = torch.tensor([0, 31, 96, 127], device=device)
    col = torch.arange(128, device=device)
    mask = PartitionMask(col, pos, heads, groups, 32, dtype)
    got = mask.attend(q, k, v)
    ref = F.scaled_dot_product_attention(q.float(), k[:, :, :128].float(), v[:, :, :128].float(),
                                         attn_mask=(col <= pos[:, None])[:, None, None])
    torch.testing.assert_close(got.float(), ref, atol=.002 if device == "cuda" else 1e-5, rtol=.002)


def test_grouped_prefill_matches_full_cache_and_next_tokens():
    torch.manual_seed(29)
    model = QwenModel(ModelConfig(97, 48, 64, 2, 6, 2, 64)).eval()
    caches = [model.allocate_cache(4, 64) for _ in range(2)]
    slots = torch.tensor([3, 1])
    offsets = torch.zeros(2, dtype=torch.long)
    for lengths in (torch.tensor([9, 5]), torch.tensor([7, 11]), torch.ones(2, dtype=torch.long)):
        tokens = torch.randint(97, (2, int(lengths.max())))
        scores = []
        for enabled, cache in zip((False, True), caches, strict=True):
            model.grouped_prefill = enabled
            scores.append(model(tokens, cache, slots, offsets, lengths))
        for lhs, rhs in ((scores[0], scores[1]), (caches[0].keys, caches[1].keys),
                         (caches[0].values, caches[1].values)):
            torch.testing.assert_close(lhs, rhs)
        assert torch.equal(scores[0].argmax(-1), scores[1].argmax(-1))
        offsets += lengths
