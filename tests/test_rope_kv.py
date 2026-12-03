# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from miniinfer.model import _apply_rope

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 16])
def test_rotate_append_graph_and_slot_reuse(rows):
    from miniinfer.rope_kv import rotate_append

    rng = torch.Generator(device="cuda").manual_seed(23)
    kwargs = dict(device="cuda", dtype=torch.float16)
    packed = torch.randn((rows, 1, 2048), generator=rng, **kwargs)
    q, k, v = packed.split((1536, 256, 256), dim=-1)
    cos, sin = [torch.randn((rows, 1, 1, 128), generator=rng, **kwargs) for _ in range(2)]
    slots = torch.arange(rows - 1, -1, -1, device="cuda")
    positions = torch.arange(rows, device="cuda") + 15
    k_store, v_store = [torch.randn((2 * rows, 2, 64, 128), generator=rng, **kwargs) for _ in range(2)]
    k_ref, v_ref = k_store.clone(), v_store.clone()

    def fused():
        return rotate_append(q, k, v, cos, sin, k_store[::2], v_store[::2], slots, positions)

    fused()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused()
    for _ in range(3):
        expected = _apply_rope(q.reshape(rows, 1, 12, 128), cos, sin)
        k_ref[slots * 2, :, positions] = _apply_rope(k.reshape(rows, 1, 2, 128), cos, sin)[:, 0]
        v_ref[slots * 2, :, positions] = v.reshape(rows, 2, 128)
        graph.replay()
        for actual, reference in ((out, expected), (k_store, k_ref), (v_store, v_ref)):
            assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
        packed.normal_(generator=rng)
        positions.add_(1)
        slots.copy_(slots.roll(1))
