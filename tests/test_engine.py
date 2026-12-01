from dataclasses import replace

import pytest
import torch

from miniinfer.engine import Engine, EngineConfig
from miniinfer.model import ModelConfig, QwenModel


@pytest.fixture
def model():
    torch.manual_seed(439)
    return QwenModel(ModelConfig(41, 16, 32, 2, 4, 2, 64)).eval()


@pytest.fixture(params=["contiguous", "view", "paged"])
def cfg(request):
    return EngineConfig(
        max_batch_size=3,
        max_context=32,
        prefill_budget=8,
        block_size=2,
        prefix_capacity=12,
        kv_backend="paged" if request.param == "paged" else "contiguous",
        decode_kv="view" if request.param == "view" else "gather",
    )


def test_batch_prefix_sharing_and_slot_reuse(model, cfg):
    prompts = [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 8], [10, 11], [2]]
    ref = Engine(model, replace(cfg, max_batch_size=1, prefix_capacity=0))
    expected = [ref.generate([p], 4)[0] for p in prompts]
    engine = Engine(model, cfg)
    assert engine.generate(prompts, 4) == expected
    assert engine.metrics()["prefix_tokens_reused"] == 6
    assert engine.metrics()["free_slots"] == 3
    assert engine.generate(prompts[::-1], 4) == expected[::-1]


def test_chunked_prefill_cancellation_and_eos(model, cfg):
    engine = Engine(model, replace(cfg, max_batch_size=2, prefill_budget=2))
    engine.submit("a", [1, 2, 3, 4, 5], 3)
    engine.submit("b", [6, 7, 8], 3)
    engine.submit("c", [9], 2)
    assert engine.step() == []
    assert engine.cancel("c") and engine.cancel("a")
    assert not engine.cancel("missing")
    events = []
    while engine.has_work:
        events.extend(engine.step())
    assert [e.request_id for e in events] == ["b"] * 3
    first = events[0].token_id
    engine.submit("b", [6, 7, 8], 3, [first])
    while engine.has_work:
        last = engine.step()
    assert len(last) == 1 and last[0].finish_reason == "stop"
    assert engine.metrics()["free_slots"] == 2


def test_dynamic_insertion_and_eviction(model, cfg):
    cfg = replace(cfg, prefix_capacity=4)
    engine = Engine(model, cfg)
    reference = Engine(model, replace(cfg, prefix_capacity=0))
    expected = reference.generate([[1, 2, 3, 4, 5, 6]], 5)[0]
    engine.submit("long", [1, 2, 3, 4, 5, 6], 5)
    tokens = [engine.step()[0].token_id]
    engine.submit("new", [9, 8, 7, 6, 5, 4], 1)
    next_events = engine.step()
    assert [e.request_id for e in next_events] == ["long", "new"]
    tokens.append(next_events[0].token_id)
    while engine.has_work:
        tokens.extend(e.token_id for e in engine.step())
    assert tokens == expected
    assert engine.metrics()["prefix_evictions"] >= 1
    assert engine.metrics()["prefix_blocks"] <= 2


def test_admission_bounds_and_batch_rollback(model, cfg):
    engine = Engine(model, replace(cfg, max_queue=2))
    with pytest.raises(ValueError):
        engine.generate([[1], [9] * 32], 1)
    assert not engine.has_work
    for rid in ("a", "b"):
        engine.submit(rid, [1] * 30, 2)
    with pytest.raises(ValueError):
        engine.submit("c", [3], 1)
    with pytest.raises(ValueError):
        engine.submit("a", [3], 1)
    assert engine.cancel("a")
    with pytest.raises(ValueError):
        engine.submit("c", [model.config.vocab_size], 1)
    while engine.has_work:
        engine.step()
    assert engine.metrics()["free_slots"] == 3


@pytest.mark.parametrize(
    "setting",
    [{"max_context": 0}, {"max_batch_size": -1}, {"prefix_capacity": -2}, {"prefill_budget": True}],
)
def test_invalid_config(setting):
    with pytest.raises(ValueError):
        EngineConfig(**setting)


def test_partial_prefill_skips_vocab_projection_and_can_retry(model, cfg, monkeypatch):
    engine = Engine(model, replace(cfg, prefill_budget=2))
    engine.submit("chunks", [1, 2, 3, 4, 5], 1)
    widths = []
    handle = model.lm_head.register_forward_hook(lambda _m, args, _out: widths.append(args[0].shape[0]))
    with monkeypatch.context() as patch:

        def fail(_ids):
            raise RuntimeError("injected forward failure")

        patch.setattr(model.model.embed_tokens, "forward", fail)
        with pytest.raises(RuntimeError, match="injected"):
            engine.step()
    assert engine.step() == [] and engine.step() == []
    assert widths == []
    assert engine.step()[0].finish_reason == "length"
    assert widths == [1]
    handle.remove()
    assert engine.metrics()["free_slots"] == cfg.max_batch_size


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["contiguous", "paged"])
def test_gpu_scheduler_and_prefix_match_single_request(model, backend):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model = model.to(device="cuda", dtype=torch.float16)
    cfg = EngineConfig(max_context=32, max_batch_size=4, prefill_budget=8, block_size=2, prefix_capacity=12)
    prompts = [[5, 1, 2, 3, 4, 6], [5, 1, 2, 3, 8], [19, 3]]
    baseline = Engine(model, replace(cfg, max_batch_size=1, prefix_capacity=0))
    expected = [baseline.generate([prompt], 3)[0] for prompt in prompts]
    engine = Engine(model, replace(cfg, kv_backend=backend))
    assert engine.generate(prompts, 3) == expected
    assert engine.metrics()["prefix_tokens_reused"] >= 4


def test_decode_event_survives_a_subsequent_prefill_failure(model, cfg, monkeypatch):
    engine = Engine(model, cfg)
    engine.submit("finishing", [11], 2)
    assert engine.step()[0].finish_reason is None
    engine.submit("arriving", [15, 2], 1)
    forward = engine._forward

    def fail_on_prefill(batch, rows, output_rows=None):
        if output_rows is not None:
            raise RuntimeError("injected prefill failure")
        return forward(batch, rows)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_forward", fail_on_prefill)
        with pytest.raises(RuntimeError, match="injected"):
            engine.step()
    (last,) = engine.step()
    assert last.request_id == "finishing" and last.finish_reason == "length"
    assert engine.step()[0].request_id == "arriving"
    assert not engine.has_work


def test_prefill_chunk_cap_admits_multiple_long_prompts(model, cfg):
    prompts = [list(range(1, 21)), list(range(20, 40))]
    baseline = Engine(model, replace(cfg, prefix_capacity=0, prefill_budget=16))
    expected = baseline.generate(prompts, 3)
    engine = Engine(model, replace(cfg, prefix_capacity=0, prefill_budget=16, prefill_chunk_size=4))
    for index, prompt in enumerate(prompts):
        engine.submit(str(index), prompt, 3)
    assert engine.step() == []
    assert engine.metrics()["prefill_tokens_computed"] == 8
    assert engine.metrics()["step_series"][-1][3] == 2
    actual = [[], []]
    while engine.has_work:
        for event in engine.step():
            actual[int(event.request_id)].append(event.token_id)
    assert actual == expected
