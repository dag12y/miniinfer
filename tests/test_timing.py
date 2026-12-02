from miniinfer.engine import Engine, EngineConfig
from miniinfer.model import ModelConfig, QwenModel
from miniinfer.timing import Timings, enabled


def test_timing_is_explicitly_opt_in(monkeypatch):
    monkeypatch.delenv("MINIINFER_TIMING", raising=False)
    assert not enabled()
    monkeypatch.setenv("MINIINFER_TIMING", "true")
    assert not enabled()
    monkeypatch.setenv("MINIINFER_TIMING", "1")
    assert enabled()


def test_timing_samples_are_bounded_and_summarized():
    timing = Timings(capacity=3)
    for value in (1, 2, 3, 4):
        timing.record("queue_ms", value)
    metrics = timing.summary()
    assert metrics["queue_ms"] == {"count": 3, "p50": 3.0, "p95": 3.9, "p99": 3.98}
    assert metrics["cuda_events_pending"] == 0
    assert metrics["samples_dropped"] == 1
    assert metrics["cuda_events_dropped"] == 0


def test_engine_exposes_timings_only_when_enabled(monkeypatch):
    model = QwenModel(ModelConfig(17, 8, 16, 1, 2, 2, 32))
    config = EngineConfig(max_batch_size=2, max_context=8, prefill_budget=8,
                          block_size=2, prefix_capacity=0)
    monkeypatch.delenv("MINIINFER_TIMING", raising=False)
    disabled = Engine(model, config)
    disabled.generate([[1, 2]], 2)
    assert "timing" not in disabled.metrics()

    monkeypatch.setenv("MINIINFER_TIMING", "1")
    enabled_engine = Engine(model, config)
    enabled_engine.generate([[1, 2]], 2)
    metrics = enabled_engine.metrics()
    assert metrics["timing"]["prefill_host_ms"]["count"] > 0
    assert metrics["timing"]["decode_host_ms"]["count"] > 0
    assert metrics["prefill_rows_histogram"]
