# SPDX-License-Identifier: Apache-2.0
"""Independent address-by-address inverse of the Marlin W4A16 layout."""
import pytest
import torch

from miniinfer.awq import unpack
from miniinfer.marlin import repack


@pytest.mark.parametrize("k,n", [(128, 64), (384, 192)])
def test_recover_all_marlin_codes_zeros_scales(k, n):
    rng = torch.Generator().manual_seed(491)
    weight = torch.randint(-2**31, 2**31, (k, n // 8), dtype=torch.int32, generator=rng)
    zeros = weight[:k // 128].clone()
    scales = torch.randn(k // 128, n, dtype=torch.float16, generator=rng)
    packed, z, s = repack(weight, zeros, scales)
    row, col = torch.arange(k)[:, None], torch.arange(n)
    lane = 4 * (col % 8) + (row % 8) // 2
    warp = (col % 64) // 16
    word = (col // 64) * 128 + lane * 4 + warp
    digit = (row % 2) * 4 + ((col // 8) % 2) * 2 + (row // 8) % 2
    assert torch.equal((packed[row // 16, word] >> (digit * 4)) & 15, unpack(weight))
    scale_index = (col // 64) * 64 + (col % 8) * 8 + (col % 64) // 8
    assert torch.equal(s[:, scale_index], scales)
    assert torch.equal(unpack(z)[:, scale_index], unpack(zeros))
