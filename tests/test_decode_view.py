import pytest
import torch

from miniinfer.model import ModelConfig, ModelOptions, QwenModel


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "slot_ids,views",
    [([4], True), ([3, 1, 4, 2], True), ([5, 1, 3], True), ([7, 2, 1, 6], True), ([8, 2, 1, 5], False)],
)
def test_decode_matches_gather_for_slot_layouts(slot_ids, views, device, monkeypatch, compact):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(31)
    m = (
        QwenModel(ModelConfig(97, 48, 96, 2, 6, 2, 48), ModelOptions(compact_decode=compact))
        .eval()
        .to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    )
    caches = [m.allocate_cache(9, 48, decode_kv=mode) for mode in ("gather", "view")]
    n = len(slot_ids)
    slots = torch.tensor(slot_ids)
    lengths = torch.arange(8, 8 + n)
    prompt = torch.randint(0, 97, (n, int(lengths.max())))
    for cache in caches:
        m(prompt, cache, slots, lengths * 0, lengths)
    attention = torch.nn.functional.scaled_dot_product_attention
    aliases = []

    def capture(q, k, v, **kwargs):
        aliases.append(
            (
                k.untyped_storage().data_ptr() == caches[1].keys.untyped_storage().data_ptr(),
                v.untyped_storage().data_ptr() == caches[1].values.untyped_storage().data_ptr(),
            )
        )
        return attention(q, k, v, **kwargs)

    ids = torch.arange(n)[:, None]
    for step in range(6):
        rows = list(reversed(range(n))) if step % 2 else None
        args = (slots, lengths + step, torch.ones(n, dtype=torch.long))
        expected = m(ids, caches[0], *args, output_rows=rows)
        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.functional, "scaled_dot_product_attention", capture)
            actual = m(ids, caches[1], *args, output_rows=rows)
        torch.testing.assert_close(
            actual,
            expected,
            atol=1e-3 if device == "cuda" else 1e-6,
            rtol=3e-3 if device == "cuda" else 1e-5,
        )
        assert actual.argmax(-1).tolist() == expected.argmax(-1).tolist()
        ids = torch.randint(0, 97, (n, 1))
    assert aliases and all(pair == (views, views) for pair in aliases)
    assert caches[1].view_steps == (6 if views else 0)
    tol = {"atol": 1e-3, "rtol": 3e-3} if device == "cuda" else {"atol": 1e-6, "rtol": 1e-5}
    torch.testing.assert_close(caches[1].keys, caches[0].keys, **tol)
    torch.testing.assert_close(caches[1].values, caches[0].values, **tol)
