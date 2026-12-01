import json
from contextlib import nullcontext

import pytest

from scripts import kaggle_run


class Harness:
    def __init__(self):
        self.calls = []
        self.stopped = False

    def start_server(self, command, **kwargs):
        assert "cuda:0,cuda:1" in command
        return object()

    def run_workload(self, url, model, workload, concurrency, warmup=2):
        self.calls.append((workload, concurrency, warmup))
        return {"requests": len(workload)}

    def run_answers(self, url, model, questions):
        return ["1"] * len(questions)

    def agreement(self, pred, answers):
        return float(pred == answers)

    def stop_server(self, proc):
        self.stopped = True


@pytest.mark.parametrize("healthy", [True, False])
def test_trial_audits_completions_and_stops_server(tmp_path, monkeypatch, healthy):
    harness = Harness()
    workload = [{"id": i} for i in range(5)]
    counts = iter([7 if healthy else 5, 12, 13])
    monkeypatch.setattr(kaggle_run, "OUT", tmp_path)
    monkeypatch.setattr(kaggle_run, "collect_gpu_telemetry", lambda path: nullcontext())
    monkeypatch.setattr(
        kaggle_run, "replica_metrics", lambda *args: [{"completed": next(counts), "active": 0}]
    )
    args = (
        harness,
        "/model",
        "revision",
        workload,
        [{"question": "q", "answer": "1"}],
        "cuda:0,cuda:1",
        32,
        True,
        {},
    )
    if healthy:
        kaggle_run.run_trial(*args)
        assert harness.calls == [(workload, 32, 2), (workload, 32, 0)]
        assert json.loads((tmp_path / "replicas-2-c32-dev.json").read_text())["accuracy"] == 1
    else:
        with pytest.raises(RuntimeError, match="completion audit"):
            kaggle_run.run_trial(*args)
        assert not (tmp_path / "replicas-2-c32-fresh.json").exists()
    assert harness.stopped
