# SPDX-License-Identifier: Apache-2.0
"""Slot compaction and hybrid AWQ dispatch on deterministic CPU fixtures."""

import pytest
import torch
from test_awq import checkpoint  # noqa: F401  (fixture)

from miniinfer import marlin
from miniinfer.awq import AWQLinear, dequantize
from miniinfer.engine import Engine, EngineConfig
from miniinfer.model import ModelConfig, ModelOptions, QwenModel

# Staggered limits make requests finish out of slot order, which fragments the slot set.
REQUESTS = [([1, 2, 3, 4, 5, 6, 7], 9), ([1, 2, 3, 4, 5, 6, 8], 2), ([10, 11], 6),
            ([2], 1), ([3, 4, 5], 7), ([1, 2, 3, 9], 3), ([7, 7], 5)]


@pytest.fixture
def model():
    torch.manual_seed(439)
    return QwenModel(ModelConfig(41, 16, 32, 2, 4, 2, 64)).eval()


def config(view):
    return EngineConfig(max_batch_size=4, max_context=32, prefill_budget=8, block_size=2,
                        prefix_capacity=12, decode_kv="view" if view else "gather")


def run(engine, requests):
    outputs = {}
    for index, (prompt, limit) in enumerate(requests):
        engine.submit(str(index), prompt, limit)
        outputs[str(index)] = []
    while engine.has_work:
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    return [outputs[str(i)] for i in range(len(requests))]


@pytest.mark.parametrize("view", [False, True])
def test_compaction_keeps_live_slots_contiguous_and_tokens_identical(model, view, monkeypatch):
    expected = run(Engine(model, config(view)), REQUESTS)
    monkeypatch.setenv("MINIINFER_COMPACT_SLOTS", "1")
    engine = Engine(model, config(view))
    original = engine._compact_slots
    snapshots = []

    def checked():
        original()
        live = sorted(req.slot for req in engine._jobs.values() if req.slot >= 0)
        snapshots.append(live)
        assert live == list(range(len(live))), live
        assert sorted(engine._slots, reverse=True) == engine._slots
        assert not set(live) & set(engine._slots)

    monkeypatch.setattr(engine, "_compact_slots", checked)
    assert run(engine, REQUESTS) == expected
    metrics = engine.metrics()
    assert metrics["slot_moves"] > 0 and metrics["slot_move_positions"] > 0
    assert metrics["free_slots"] == 4 and any(len(s) > 1 for s in snapshots)
    # A second batch on the same engine still matches: moved KV and the prefix arena stay valid.
    assert run(engine, REQUESTS[::-1]) == expected[::-1]


def test_compaction_is_off_by_default_and_ignored_for_paged(model, monkeypatch):
    assert not Engine(model, config(True))._compact
    monkeypatch.setenv("MINIINFER_COMPACT_SLOTS", "1")
    paged = EngineConfig(max_batch_size=4, max_context=32, prefill_budget=8, block_size=2,
                         prefix_capacity=12, kv_backend="paged")
    assert not Engine(model, paged)._compact


def test_prewarmed_graphs_with_compaction_cover_decode_and_match_eager(model, monkeypatch):
    base = EngineConfig(max_batch_size=4, max_context=32, prefill_budget=8, block_size=2,
                        prefix_capacity=12, decode_kv="view", graph_width_buckets=(8, 16, 32))
    expected = run(Engine(model, base), REQUESTS)
    for name, value in (("MINIINFER_COMPACT_SLOTS", "1"), ("MINIINFER_GRAPH_PREWARM", "1"),
                        ("MINIINFER_GRAPH_BUCKETS", "1"), ("MINIINFER_GRAPH_PREWARM_WIDTHS", "8,16,32"),
                        ("MINIINFER_GRAPH_PREWARM_ROWS", "4")):
        monkeypatch.setenv(name, value)
    from dataclasses import replace

    engine = Engine(model, replace(base, cuda_graphs=True, graph_max_shapes=64))
    graphs = engine.graphs
    assert graphs.backend == "eager" and graphs.prewarm_mode
    assert graphs.prewarm_captures == 12 and len(graphs._graphs) == 12  # 4 row counts x 3 widths
    assert graphs.replays == graphs.fallbacks == 0  # prewarm traffic is not reported as serving
    assert run(engine, REQUESTS) == expected
    metrics = engine.metrics()
    assert metrics["graph_replay_steps"] > 0 and metrics["slot_moves"] > 0
    assert metrics["graph_captures"] == 12  # every serving shape was already prewarmed
    assert "fragmented" not in metrics["graph_fallback_reasons"]


@pytest.mark.parametrize("fused", [False, True])
@torch.inference_mode()
def test_hybrid_awq_serves_the_same_quantized_model(checkpoint, fused, monkeypatch):  # noqa: F811
    path, teacher, _ = checkpoint
    monkeypatch.setenv("MINIINFER_AWQ_HYBRID", "1")
    model = QwenModel.from_pretrained(path, dtype=torch.float16,
                                      options=ModelOptions(awq=True, fused_qkv=fused, fused_mlp=fused))
    layer = model.model.layers[0]
    attention = [layer.self_attn.qkv_proj] if fused else [layer.self_attn.q_proj, layer.self_attn.k_proj,
                                                         layer.self_attn.v_proj]
    mlp = [layer.mlp.gate_up_proj] if fused else [layer.mlp.gate_proj, layer.mlp.up_proj]
    for module in (*attention, layer.self_attn.o_proj, *mlp, layer.mlp.down_proj):
        assert isinstance(module, AWQLinear) and module.hybrid
        torch.testing.assert_close(module.dense_weight,
                                   dequantize(module.qweight, module.qzeros, module.scales).T, atol=0, rtol=0)
        assert module.marlin_weight is None  # CPU fixture: Marlin needs CUDA
    assert all(m.decode_marlin for m in (*mlp, layer.mlp.down_proj))
    assert not any(m.decode_marlin for m in (*attention, layer.self_attn.o_proj))
    slots, lengths = torch.tensor([2, 0]), torch.tensor([3, 2])
    ids = torch.tensor([[11, 12, 13], [14, 15, 0]])
    caches = [m.allocate_cache(3, 12) for m in (teacher, model)]
    for step in range(5):
        start = torch.zeros(2, dtype=torch.long) if step == 0 else lengths + step - 1
        count = lengths if step == 0 else torch.ones(2, dtype=torch.long)
        expected, actual = (m(ids, kv, slots, start, count) for m, kv in zip((teacher, model), caches))
        torch.testing.assert_close(actual, expected, rtol=.002, atol=.002)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        ids = expected.argmax(-1, keepdim=True)


@torch.inference_mode()
def test_hybrid_dispatch_uses_marlin_only_for_small_row_counts(monkeypatch):
    monkeypatch.setenv("MINIINFER_AWQ_HYBRID", "1")
    monkeypatch.setenv("MINIINFER_MARLIN_MAX_ROWS", "4")
    layer = AWQLinear(128, 64, bias=False)
    generator = torch.Generator().manual_seed(3)
    layer.qweight.copy_(torch.randint(-2**31, 2**31 - 1, layer.qweight.shape, generator=generator, dtype=torch.int64).int())
    layer.qzeros.copy_(torch.randint(-2**31, 2**31 - 1, layer.qzeros.shape, generator=generator, dtype=torch.int64).int())
    layer.scales.copy_((torch.rand(layer.scales.shape, generator=generator) * 0.01).half())
    layer.prepare_marlin()
    calls = []
    layer.marlin_weight = layer.marlin_zeros = layer.marlin_scales = torch.zeros(1)

    def fake_project(rows, packed, bias):
        calls.append(rows.shape[0])
        return torch.zeros(rows.shape[0], 64, dtype=rows.dtype)

    monkeypatch.setattr(marlin, "project", fake_project)
    dense = torch.nn.functional.linear
    small, large = torch.randn(4, 128).half(), torch.randn(5, 128).half()
    assert torch.count_nonzero(layer(small)) == 0 and calls == [4]
    torch.testing.assert_close(layer(large), dense(large, layer.dense_weight), atol=0, rtol=0)
    assert calls == [4]
    # A 3-D decode batch [rows, 1, features] is flattened before dispatch.
    layer(torch.randn(3, 1, 128).half())
    assert calls == [4, 3]


@pytest.mark.parametrize("view", [False, True])
def test_prefill_pad_ratio_bounds_padding_without_changing_tokens(model, view, monkeypatch):
    # Mixed prompt lengths admitted together force wide padding without a cap.
    requests = [([1, 2, 3, 4, 5, 6, 7], 4), ([9], 4), ([10, 11], 4), ([3, 4, 5, 6, 7, 8], 4)]
    plain = Engine(model, config(view))
    expected = run(plain, requests)
    monkeypatch.setenv("MINIINFER_PREFILL_PAD_RATIO", "1.25")
    capped = Engine(model, config(view))
    assert run(capped, requests) == expected
    before, after = plain.metrics(), capped.metrics()
    assert after["prefill_pad_deferrals"] > 0
    assert after["prefill_padded_tokens"] < before["prefill_padded_tokens"]
    assert after["prefill_tokens_computed"] == before["prefill_tokens_computed"]


def test_budget_routing_prefers_less_remaining_output(monkeypatch):
    from types import SimpleNamespace

    from miniinfer.replicas import ReplicaPool

    pool = object.__new__(ReplicaPool)
    pool.config = SimpleNamespace(work_aware=True)
    pool._next_replica = 0
    pool._replicas = [SimpleNamespace(pending=3, remaining=900), SimpleNamespace(pending=4, remaining=200)]
    pick = lambda: min(range(2), key=lambda i: pool._route_key(i, 2))  # noqa: E731
    assert pick() == 0  # default: fewest pending requests
    monkeypatch.setenv("MINIINFER_ROUTE_BUDGET", "1")
    assert pick() == 1  # budget-first: less remaining output work
    pool.config.work_aware = False
    assert pick() == 0  # budget routing needs --work-aware tracking


def run_with_eos(engine, requests, eos):
    outputs = {}
    for index, (prompt, limit) in enumerate(requests):
        engine.submit(str(index), prompt, limit, eos)
        outputs[str(index)] = []
    while engine.has_work:
        for event in engine.step():
            outputs[event.request_id].append((event.token_id, event.finish_reason))
    return [outputs[str(i)] for i in range(len(requests))]


def test_overlap_lookahead_matches_synchronous_tokens_with_eos_and_limits(model, monkeypatch):
    from collections import Counter
    from dataclasses import replace

    base = EngineConfig(max_batch_size=4, max_context=32, prefill_budget=8, block_size=2,
                        prefix_capacity=12, decode_kv="view", graph_width_buckets=(8, 16, 32))
    # Pick an EOS that really occurs mid-sequence so one-step-late stops are exercised.
    plain = run(Engine(model, base), REQUESTS)
    eos = Counter(t for seq in plain for t in seq[1:-1]).most_common(1)[0][0]
    expected = run_with_eos(Engine(model, base), REQUESTS, [eos])
    assert any(reason == "stop" for seq in expected for _, reason in seq)
    for name, value in (("MINIINFER_COMPACT_SLOTS", "1"), ("MINIINFER_GRAPH_PREWARM", "1"),
                        ("MINIINFER_GRAPH_BUCKETS", "1"), ("MINIINFER_GRAPH_PREWARM_WIDTHS", "8,16,32"),
                        ("MINIINFER_GRAPH_PREWARM_ROWS", "4"), ("MINIINFER_OVERLAP", "1")):
        monkeypatch.setenv(name, value)
    engine = Engine(model, replace(base, cuda_graphs=True, graph_max_shapes=64))
    assert engine._overlap
    assert run_with_eos(engine, REQUESTS, [eos]) == expected
    metrics = engine.metrics()
    assert metrics["overlap_launches"] > 0
    assert metrics["overlap_discarded_rows"] > 0  # rows launched past EOS or the length limit
    # The same engine serves a second batch correctly after the pipeline drained.
    assert run_with_eos(engine, REQUESTS[::-1], [eos]) == expected[::-1]
