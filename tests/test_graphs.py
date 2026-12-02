"""Projection fusion, rotary tables and decode graph parity."""

import pytest
import torch

from miniinfer.engine import Engine, EngineConfig
from miniinfer.graphs import DEFAULT_WIDTH_BUCKETS, DecodeGraphs, width_bucket
from miniinfer.model import ModelConfig, ModelOptions, QwenModel


def _tiny():
    return ModelConfig(97, 48, 96, 2, 6, 2, 64)


def _copy_weights(target: QwenModel, source: QwenModel) -> None:
    """Load ``source`` into ``target`` through checkpoint names, as a file would."""
    parameters = dict(target.named_parameters())
    originals = dict(source.named_parameters())
    targets = target.weight_targets()
    assert set(targets) == set(originals)
    for name, (parameter_name, span) in targets.items():
        destination = parameters[parameter_name]
        if span is None:
            destination.data.copy_(originals[name])
        else:
            destination.data[span[0] : span[1]].copy_(originals[name])


@pytest.mark.parametrize("options", [
    ModelOptions(fused_norm=True),
    ModelOptions(fused_qkv=True),
    ModelOptions(fused_mlp=True),
    ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True),
])
def test_fused_variants_match_the_original_graph(options):
    torch.manual_seed(5)
    reference = QwenModel(_tiny()).eval()
    model = QwenModel(_tiny(), options).eval()
    _copy_weights(model, reference)

    ids = torch.randint(5, 97, (4, 13))
    starts = torch.tensor([0, 0, 4, 7])
    lengths = torch.tensor([13, 9, 9, 6])
    caches = [m.allocate_cache(4, 64, decode_kv="gather") for m in (reference, model)]
    expected = reference(ids, caches[0], torch.arange(4), starts, lengths)
    actual = model(ids, caches[1], torch.arange(4), starts, lengths)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert actual.argmax(-1).tolist() == expected.argmax(-1).tolist()
    torch.testing.assert_close(caches[1].keys, caches[0].keys, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(caches[1].values, caches[0].values, atol=1e-6, rtol=1e-5)


def test_fused_checkpoint_names_are_the_original_names():
    reference = QwenModel(_tiny())
    for options in (ModelOptions(fused_qkv=True), ModelOptions(fused_mlp=True)):
        model = QwenModel(_tiny(), options)
        assert set(model.weight_targets()) == set(reference.state_dict())


def test_fused_loading_rejects_a_fused_parameter_name():
    model = QwenModel(_tiny(), ModelOptions(fused_qkv=True))
    targets = model.weight_targets()
    assert "model.layers.0.self_attn.q_proj.weight" in targets
    assert "model.layers.0.self_attn.qkv_proj.weight" not in targets
    destination, span = targets["model.layers.0.self_attn.k_proj.weight"]
    assert destination == "model.layers.0.self_attn.qkv_proj.weight"
    # 6 query heads x 8, then 2 KV heads x 8 packed behind them.
    assert span == (48, 64)
    assert targets["model.layers.0.self_attn.v_proj.weight"][1] == (64, 80)


def test_rope_table_matches_per_call_angles():
    config = _tiny()
    model = QwenModel(config)
    cos, sin = model.rope_tables()
    positions = torch.arange(config.max_position_embeddings, dtype=torch.float32)
    indices = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
    angles = positions[:, None] * (1.0 / (config.rope_theta ** (indices / config.head_dim)))
    angles = torch.cat((angles, angles), dim=-1)
    assert torch.equal(cos, angles.cos().to(model.dtype))
    assert torch.equal(sin, angles.sin().to(model.dtype))
    # A second call reuses the cached table instead of rebuilding it.
    assert model.rope_tables()[0] is cos


@pytest.mark.parametrize("decode_kv", ["gather", "view"])
@pytest.mark.parametrize("active", [1, 3, 5])
@pytest.mark.parametrize("width", [16, 40])
def test_graph_decode_matches_the_eager_forward(active, width, decode_kv):
    torch.manual_seed(7)
    config = _tiny()
    model = QwenModel(config).eval()
    rows = 6
    capacity = 48
    lengths = torch.arange(6, 6 + active)

    torch.manual_seed(3)
    prompt = torch.randint(5, 97, (active, int(lengths.max())))
    base = model.allocate_cache(rows, capacity, decode_kv="gather")
    logits = model(prompt, base, torch.arange(active), lengths * 0, lengths)
    tokens = logits.argmax(-1).tolist()

    eager = model.allocate_cache(rows, capacity, decode_kv=decode_kv)
    eager.keys.copy_(base.keys)
    eager.values.copy_(base.values)
    graphed = model.allocate_cache(rows, capacity, decode_kv="gather")
    graphed.keys.copy_(base.keys)
    graphed.values.copy_(base.values)
    graphs = DecodeGraphs(model, graphed, pad_slot=rows - 1, backend="eager", keep_logits=True,
                          width_buckets=(width,))
    assert graphs.rows == rows

    starts = lengths.tolist()
    for step in range(4):
        positions = [start + step for start in starts] + [0] * (rows - active)
        slots = list(range(active)) + [rows - 1] * (rows - active)
        expected = model(
            torch.tensor(tokens).unsqueeze(1),
            eager,
            torch.arange(active),
            torch.tensor([start + step for start in starts]),
            torch.ones(active, dtype=torch.long),
        )
        replay = graphs.decode(slots, positions, tokens + [0] * (rows - active))
        assert replay is not None
        torch.testing.assert_close(
            graphs.last_logits[:active], expected, atol=1e-6, rtol=1e-5
        )
        assert replay[:active].tolist() == expected.argmax(-1).tolist()
        tokens = replay[:active].tolist()

    assert graphs.replays == 4
    assert graphs.captures == (4 if active == 1 else 1)
    torch.testing.assert_close(graphed.keys[:, :active], eager.keys[:, :active], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(graphed.values[:, :active], eager.values[:, :active], atol=1e-6, rtol=1e-5)
    # Inactive rows never enter the graph.
    assert torch.count_nonzero(graphed.keys[:, rows - 1, :, :active]) == 0
    assert torch.count_nonzero(eager.keys[:, rows - 1]) == 0


def test_graph_padding_never_touches_a_live_slot():
    torch.manual_seed(9)
    model = QwenModel(_tiny()).eval()
    rows = 4
    cache = model.allocate_cache(rows, 32, decode_kv="gather")
    graphs = DecodeGraphs(model, cache, pad_slot=3, backend="eager", width_buckets=(32,))

    model(
        torch.tensor([[7, 11, 13]]),
        cache,
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([3]),
    )
    live = cache.keys[:, :3].clone()
    # Inactive rows must be routed to the scratch slot; only row 0 is live here.
    graphs.decode([0, 3, 3, 3], [3, 0, 0, 0], [19, 0, 0, 0])
    assert not torch.equal(cache.keys[:, 0, :, 3], live[:, 0, :, 3])
    assert torch.equal(cache.keys[:, 1:3], live[:, 1:3])
    assert torch.count_nonzero(cache.keys[:, 3]) == 0
    assert graphs.fallbacks == 0


def test_graph_plan_and_fallback_bounds():
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(5, 48, decode_kv="gather")
    graphs = DecodeGraphs(
        model, cache, pad_slot=4, backend="eager", width_buckets=(8, 16, 32), max_graphs=2
    )
    assert graphs.limit == 32
    assert graphs.plan(1) == 8
    assert graphs.plan(8) == 8
    assert graphs.plan(9) == 16
    assert graphs.plan(32) == 32
    assert graphs.plan(33) is None
    # A whole-slot batch is mandatory: a short vector falls back instead of replaying.
    assert graphs.decode([0, 4], [0, 0], [1, 0]) is None
    assert graphs.fallbacks == 1
    assert width_bucket(600, DEFAULT_WIDTH_BUCKETS, 4096) == 768
    assert width_bucket(5000, DEFAULT_WIDTH_BUCKETS, 4096) is None


def test_bucketed_uniform_shapes_are_keyed_by_width_bucket(monkeypatch):
    monkeypatch.setenv("MINIINFER_GRAPH_BUCKETS", "1")
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(2, 48)
    graphs = DecodeGraphs(model, cache, 1, backend="eager", width_buckets=(16, 32), keep_logits=True)
    for position in (4, 7, 11):
        out = graphs.decode([0, 1], [position, 0], [3, 0])
        assert out is not None
    assert graphs.captures == 1
    assert graphs.metrics()["graph_widths"] == [16]
    assert graphs._graphs[next(iter(graphs._graphs))].layout.unmasked is False


def test_graph_cache_is_bounded_and_reports_metrics():
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(2, 48, decode_kv="gather")
    graphs = DecodeGraphs(
        model, cache, pad_slot=1, backend="eager", width_buckets=(8, 16, 32), max_graphs=2
    )
    for width in (8, 16):
        assert graphs.decode([0, 1], [width - 1, 0], [3, 0]) is not None
    assert graphs.decode([0, 1], [31, 0], [3, 0]) is None
    assert graphs.decode([0, 1], [7, 0], [3, 0]) is not None
    assert graphs.captures == 2
    assert graphs.fallbacks == 1
    metrics = graphs.metrics()
    assert metrics["graph_cached_widths"] == 2
    assert metrics["graph_replay_steps"] == 3
    assert metrics["graph_backend"] == "eager"


def test_capture_body_never_reads_a_device_value(monkeypatch):
    """A host read of a device tensor synchronizes the stream and breaks capture."""
    torch.manual_seed(17)
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(5, 48, decode_kv="view")
    prompt = torch.randint(5, 97, (3, 11))
    model(prompt, cache, torch.arange(3), torch.zeros(3, dtype=torch.long), torch.full((3,), 11))
    graphs = DecodeGraphs(model, cache, pad_slot=4, width_buckets=(16,), backend="eager")

    def forbidden(self):
        raise AssertionError("The captured body read a device value")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    out = graphs.decode([0, 1, 2, 4, 4], [11, 11, 11, 0, 0], [7, 8, 9, 0, 0])
    assert out is not None
    assert out.shape == (5,)
    assert graphs.captures == 1


@pytest.mark.parametrize("decode_kv", ["gather", "view"])
@pytest.mark.parametrize("options", [
    ModelOptions(fused_qkv=True),
    ModelOptions(fused_mlp=True),
    ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True),
])
def test_graph_decode_works_with_fused_projections(decode_kv, options):
    torch.manual_seed(13)
    reference = QwenModel(_tiny()).eval()
    model = QwenModel(_tiny(), options).eval()
    _copy_weights(model, reference)

    rows, capacity = 5, 48
    torch.manual_seed(4)
    prompt = torch.randint(5, 97, (3, 10))
    caches = {name: m.allocate_cache(rows, capacity, decode_kv=decode_kv)
              for name, m in (("plain", reference), ("fused", model))}
    for cache in caches.values():
        reference(prompt, cache, torch.arange(3), torch.zeros(3, dtype=torch.long), torch.full((3,), 10))
    next_tokens = torch.arange(3) + 20

    graphs = DecodeGraphs(model, caches["fused"], pad_slot=rows - 1, backend="eager",
                          width_buckets=(32,), keep_logits=True)
    for step in range(3):
        position = 10 + step
        expected = reference(
            next_tokens.unsqueeze(1),
            caches["plain"],
            torch.arange(3),
            torch.full((3,), position),
            torch.ones(3, dtype=torch.long),
        )
        replay = graphs.decode(
            [0, 1, 2, 4, 4], [position] * 3 + [0, 0], next_tokens.tolist() + [0, 0]
        )
        torch.testing.assert_close(graphs.last_logits[:3], expected, atol=1e-6, rtol=1e-5)
        assert replay[:3].tolist() == expected.argmax(-1).tolist()
        next_tokens = replay[:3].clone()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("decode_kv", ["gather", "view"])
@pytest.mark.parametrize("options", [
    ModelOptions(),
    ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True),
])
def test_engine_graph_serving_matches_eager(device, decode_kv, options):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(11)
    model = QwenModel(_tiny(), options).to(device).eval()
    prompts = [torch.randint(5, 97, (n,)).tolist() for n in (9, 5, 14, 7, 11, 6, 9, 13)]

    def run(graphs):
        config = EngineConfig(
            max_batch_size=8,
            max_context=60,
            prefill_budget=48,
            prefix_capacity=64,
            decode_kv=decode_kv,
            cuda_graphs=graphs,
            graph_width_buckets=(16, 32, 48),
            fused_norm=options.fused_norm,
            fused_qkv=options.fused_qkv,
            fused_mlp=options.fused_mlp,
        )
        engine = Engine(model, config)
        outputs = engine.generate(prompts, 10, eos_token_ids=())
        return outputs, engine.metrics()

    expected, eager = run(False)
    actual, graphed = run(True)
    assert actual == expected
    assert eager["model_calls"] == graphed["model_calls"]
    assert graphed["single_token_graph_steps"] > 0
    assert (graphed["single_token_gather_steps"] + graphed["single_token_view_steps"]
            == graphed["graph_fallback_steps"])
    assert graphed["graph_captures"] >= 1
    assert graphed["graph_backend"] == ("cuda" if device == "cuda" else "eager")


def test_graph_configuration_is_validated():
    with pytest.raises(ValueError, match="contiguous KV"):
        EngineConfig(kv_backend="paged", cuda_graphs=True)
    with pytest.raises(ValueError, match="sorted and unique"):
        EngineConfig(graph_width_buckets=(32, 16))
    with pytest.raises(ValueError, match="positive integers"):
        EngineConfig(graph_width_buckets=(0, 16))
    with pytest.raises(ValueError, match="graph_max_shapes"):
        EngineConfig(graph_max_shapes=0)


def test_engine_reserves_one_scratch_slot_for_graphs():
    model = QwenModel(_tiny()).eval()
    plain = Engine(model, EngineConfig(max_batch_size=4, max_context=32))
    graphed = Engine(model, EngineConfig(max_batch_size=4, max_context=32, cuda_graphs=True))
    assert plain.cache.keys.shape[1] == 4 and plain.pad_slot == -1
    assert graphed.cache.keys.shape[1] == 5 and graphed.pad_slot == 4
    # The scratch slot is never handed to a request.
    graphed.submit("a", [3, 5, 7], 4)
    graphed.step()
    assert graphed.metrics()["free_slots"] == 3


def test_engine_requires_matching_projection_options():
    model = QwenModel(_tiny(), ModelOptions(fused_qkv=True)).eval()
    with pytest.raises(ValueError, match="projections"):
        Engine(model, EngineConfig(max_context=32))
    Engine(model, EngineConfig(max_context=32, fused_qkv=True))


@pytest.mark.parametrize("slots,positions", [
    ([0, 0, 4, 4, 4], [0] * 5),  # row one would write another request
    ([0, 1, 4, 3, 4], [2] * 5),  # multiple KV slices
    ([4] * 5, [0] * 5),
    ([0, 4, 4, 4, 4], [-1, 0, 0, 0, 0]),
])
def test_graph_fallback_preserves_every_cache_cell(slots, positions):
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(5, 16)
    cache.keys.fill_(3)
    cache.values.fill_(5)
    graphs = DecodeGraphs(model, cache, 4)
    assert graphs.decode(slots, positions, [3] * 5) is None
    assert (cache.keys == 3).all() and (cache.values == 5).all()
    assert not graphs.captures


def test_compact_replay_only_writes_live_append_cells_and_reuses_shapes():
    torch.manual_seed(12)
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(6, 32)
    cache.keys.fill_(0.375)
    cache.values.fill_(-0.5)
    eager = model.allocate_cache(6, 32, decode_kv="view")
    eager.keys.copy_(cache.keys)
    eager.values.copy_(cache.values)
    graphs = DecodeGraphs(model, cache, 5, width_buckets=(16, 32), keep_logits=True)
    # A strided physical slice, a shape change, then reuse after a slot reset.
    for slots, pos, ids in [([1, 3], [7, 3], [9, 11]), ([0, 1], [4, 5], [2, 3]),
                            ([1, 3], [0, 4], [12, 8]), ([1, 3], [1, 5], [3, 6])]:
        active, offsets, tokens = [5] * 6, [0] * 6, [0] * 6
        for slot, position, token in zip(slots, pos, ids, strict=True):
            active[slot], offsets[slot], tokens[slot] = slot, position, token
        out = graphs.decode(active, offsets, tokens)
        expected = model(torch.tensor(ids)[:, None], eager, torch.tensor(slots), torch.tensor(pos),
                         torch.ones(len(slots), dtype=torch.long))
        assert out[slots].tolist() == expected.argmax(-1).tolist()
        torch.testing.assert_close(graphs.last_logits[slots], expected)
        torch.testing.assert_close(cache.keys, eager.keys)
        torch.testing.assert_close(cache.values, eager.values)
    assert graphs.captures == 2 and graphs.replays == 4


def test_mixed_batches_can_reclaim_uniform_warmup_capacity():
    model = QwenModel(_tiny()).eval()
    cache = model.allocate_cache(3, 24)
    graph = DecodeGraphs(model, cache, 2, width_buckets=(16,), max_graphs=1)
    assert graph.decode([0, 2, 2], [4, 0, 0], [4, 0, 0]) is not None
    for pos in (5, 6, 7):
        assert graph.decode([0, 1, 2], [pos, pos - 1, 0], [8, 4, 0]) is not None
    assert graph.metrics()["graph_evictions"] == 1
    assert graph.captures == 2 and graph.replays == 4


def test_diagnostics_report_first_layer_and_teacher_forced_token():
    from scripts.graph_diagnostics import compare

    a = (torch.tensor([[7., 3., 6.]]), torch.zeros(3, 1, 2, 4), torch.zeros(3, 1, 2, 4))
    b = tuple(t.clone() for t in a)
    b[0][0, 2] = 9
    b[2][1].fill_(0.125)
    b[1][2].fill_(0.25)
    diff = compare([a, a], [a, b])
    assert diff["first_changed_tensor"] == {
        "step": 1, "tensor": "values", "layer": 1, "layer_max_abs_delta": 0.125,
        "logits_max_abs_delta": 3.0,
    }
    mismatch = diff["first_token_mismatch"]
    assert mismatch["step"] == 1 and mismatch["row"] == 0
    assert mismatch["left"]["top2_tokens"] == [0, 2] and mismatch["left"]["margin"] == 1.0
    assert mismatch["right"]["top2_tokens"] == [2, 0] and mismatch["right"]["margin"] == 2.0


def test_graph_diagnostic_ragged_replays_and_uniform_fallback_on_cpu():
    from scripts.graph_diagnostics import cache_safety, parity

    torch.manual_seed(198)
    model = QwenModel(_tiny()).eval()
    prompts = [[3, 4, 5, 9, 13, 12, 11, 8, 7, 4], [2, 4, 5]]
    for uniform in (False, True):
        result = parity(model, prompts, uniform=uniform, steps=10, max_graphs=8)
        assert result["passed"], result
        graph_metrics = result["graph_metrics"]["capture"]
        assert graph_metrics["graph_fallback_steps"] == (2 if uniform else 0)
        assert graph_metrics["case_replays"] == (8 if uniform else 10)
    assert cache_safety(model)["passed"]
