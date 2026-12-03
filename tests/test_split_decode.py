# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from torch.nn import functional as F


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_split_decode_strided_cache_ragged_masks(rows):
    from miniinfer.split_decode import split_decode

    rng = torch.Generator(device="cuda").manual_seed(43)
    opts = dict(generator=rng, device="cuda", dtype=torch.float16)
    q = torch.randn((rows, 2, 6, 128), **opts)
    k, v = [torch.randn((2 * rows, 2, 192, 128), **opts)[::2] for _ in range(2)]
    positions = torch.arange(rows, device="cuda") * 7
    width = 131
    split_decode(q, k, v, positions, width)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = split_decode(q, k, v, positions, width)
    for offset in (0, 24):
        positions.add_(offset)
        mask = torch.arange(width, device="cuda") <= positions[:, None]
        expected = F.scaled_dot_product_attention(q.float(), k[:, :, :width].float(),
                                                  v[:, :, :width].float(), attn_mask=mask[:, None, None])
        graph.replay()
        torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.003)
