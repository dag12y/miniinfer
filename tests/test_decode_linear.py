# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from miniinfer.decode_linear import DecodeLinear


@pytest.mark.parametrize("layout", ["kn", "kn_pad8", "nk_pad8"])
@pytest.mark.parametrize("bias", [True, False])
def test_projection_matches_live_rows_and_prefill(layout, bias):
    with torch.random.fork_rng():
        torch.manual_seed(23)
        linear = torch.nn.Linear(16, 32, bias=bias)
        candidate = DecodeLinear(linear, {3: layout})
        for shape in ((3, 1, 16), (3, 16), (2, 1, 16), (3, 5, 16)):
            x = torch.randn(shape)
            torch.testing.assert_close(candidate(x), linear(x))
