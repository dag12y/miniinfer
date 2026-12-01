import pytest
import torch

from miniinfer.model import ModelConfig, QwenModel
from miniinfer.paged import PagedKV


@pytest.fixture
def model():
    config = ModelConfig(
        vocab_size=47,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=16,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(12)
        return QwenModel(config).eval()


def _forward(model, cache, slots, starts, rows):
    width = max(map(len, rows))
    ids = torch.tensor([list(row) + [-1] * (width - len(row)) for row in rows])
    return model(ids, cache, torch.tensor(slots), torch.tensor(starts), torch.tensor(list(map(len, rows))))


def test_paged_prefix_physically_shared_with_private_tails(model):
    paged = PagedKV(model, slots=3, capacity=8, block_size=2, prefix_capacity=4)
    dense = model.allocate_cache(3, 8)
    first = (1, 2, 3, 4, 5)
    second = (1, 2, 3, 4, 6)
    assert paged.restore(first, 0, paged) == 0
    _forward(model, paged, [0], [0], [first])
    _forward(model, dense, [0, 1], [0, 0], [first, second])
    paged.publish(first, 0, paged, len(first))

    shared = tuple(paged._slots[0].pages[:2])
    before = paged.keys[:, shared].clone()
    before_values = paged.values[:, shared].clone()
    assert paged.restore(second, 1, paged) == 4
    assert tuple(paged._slots[1].pages) == shared
    assert [paged._refs[page] for page in shared] == [3, 3]
    logits = _forward(model, paged, [1], [4], [[6]])
    expected = _forward(model, dense, [2], [0], [second])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    assert paged._slots[0].pages[-1] != paged._slots[1].pages[-1]
    paged.publish(second, 1, paged, len(second))

    logits = _forward(model, paged, [0, 1], [5, 5], [[7, 8], [9]])
    expected = _forward(model, dense, [0, 1], [5, 5], [[7, 8], [9]])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(paged.keys[:, shared], before, atol=0, rtol=0)
    torch.testing.assert_close(paged.values[:, shared], before_values, atol=0, rtol=0)
    paged.release(0)
    paged.release(1)
    assert [paged._refs[page] for page in shared] == [1, 1]
    assert sum(paged._refs) == len(paged.edges) == 2


def test_duplicate_publication_merges_existing_pages(model):
    paged = PagedKV(model, slots=2, capacity=6, block_size=2, prefix_capacity=4)
    prompt = (1, 2, 3, 4, 5)
    for slot in (0, 1):
        assert paged.restore(prompt, slot, paged) == 0
    _forward(model, paged, [0, 1], [0, 0], [prompt, prompt])
    duplicate = list(paged._slots[1].pages[:2])
    assert paged._slots[0].pages != paged._slots[1].pages
    paged.publish(prompt, 0, paged, len(prompt))
    paged.publish(prompt, 1, paged, len(prompt))
    assert paged._slots[0].pages[:2] == paged._slots[1].pages[:2]
    assert all(paged._refs[page] == 0 and page in paged._free for page in duplicate)


def test_eviction_releases_prefix_ref_without_invalidating_active_slot(model):
    paged = PagedKV(model, slots=2, capacity=6, block_size=2, prefix_capacity=2)
    dense = model.allocate_cache(2, 6)
    first = (1, 2, 3)
    second = (4, 5, 6)
    for slot, prompt in enumerate((first, second)):
        assert paged.restore(prompt, slot, paged) == 0
        _forward(model, paged, [slot], [0], [prompt])
        _forward(model, dense, [slot], [0], [prompt])
        paged.publish(prompt, slot, paged, len(prompt))
    old_page = paged._slots[0].pages[0]
    assert paged.evictions == 1
    assert old_page not in paged.edges.values()
    assert paged._refs[old_page] == 1
    assert old_page not in paged._free
    logits = _forward(model, paged, [0, 1], [3, 3], [[7, 8, 9], [10, 11, 12]])
    expected = _forward(model, dense, [0, 1], [3, 3], [[7, 8, 9], [10, 11, 12]])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    paged.release(0)
    assert paged._refs[old_page] == 0
    assert old_page in paged._free
    assert paged.restore(first, 0, paged) == 0
    logits = _forward(model, paged, [0], [0], [[1, 2]])
    expected = _forward(model, dense, [0], [0], [[1, 2]])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)


def test_slot_lifecycle_and_bounded_allocation_without_prefix(model):
    paged = PagedKV(model, slots=2, capacity=5, block_size=2, prefix_capacity=0)
    dense = model.allocate_cache(2, 5)
    assert paged.pages is None
    assert paged.keys.shape[1] == 2 * 3
    with pytest.raises(ValueError, match="active slot"):
        _forward(model, paged, [0], [0], [[1]])
    prompt = (1, 2, 3, 4, 5)
    assert paged.restore(prompt, 0, paged) == 0
    with pytest.raises(ValueError, match="already active"):
        paged.restore(prompt, 0, paged)
    with pytest.raises(ValueError, match="fully computed"):
        paged.publish(prompt, 0, paged, len(prompt))
    with pytest.raises(IndexError):
        _forward(model, paged, [0], [0], [[999]])
    other = tuple(reversed(prompt))
    assert paged.restore(other, 1, paged) == 0
    rows = [prompt, other[:3]]
    logits = _forward(model, paged, [0, 1], [0, 0], rows)
    expected = _forward(model, dense, [0, 1], [0, 0], rows)
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    logits = _forward(model, paged, [1], [3], [other[3:]])
    expected = _forward(model, dense, [1], [3], [other[3:]])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    assert not paged._free
    with pytest.raises(ValueError, match="current length"):
        _forward(model, paged, [1], [0], [[1]])
    paged.release(0)
    paged.release(0)
    paged.release(1)
    assert len(paged._free) == paged.keys.shape[1]
    assert not any(paged._refs)
