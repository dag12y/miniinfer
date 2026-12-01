import json
import sys
import zipfile
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch

from scripts import colab_run as runner
from scripts import kaggle_run


def test_cuda_failure_prevents_experiment_but_exports_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "OUT", tmp_path / "results")
    (tmp_path / "colab-manifest.json").write_text('{"files":{}}')
    stages = []

    def fail(stage, env):
        stages.append(stage)
        (runner.OUT / "probe.log").write_text("fixture failure")
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(runner, "child", fail)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        runner.run()
    assert stages == ["probe"]
    with zipfile.ZipFile(tmp_path / "miniinfer-colab-results.zip") as z:
        assert json.loads(z.read("status.json"))["status"] == "failed"
        assert z.read("probe.log") == b"fixture failure"


def test_single_gpu_sequence(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(kaggle_run, "OUT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/dev.csv").write_text("question,answer\n" + "q,1\n" * 50)
    (tmp_path / "cuda.json").write_text(
        json.dumps(
            {
                "torch": str(torch.__version__),
                "torch_path": torch.__file__,
                "cuda": torch.version.cuda,
            }
        )
    )
    monkeypatch.setitem(sys.modules, "bench", SimpleNamespace(load_jsonl=lambda _: [{}] * 300))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: "/snapshot")
    calls = []

    def parity(module, label, args, env):
        calls.append(label)
        if label == "full-gpu-parity":
            runner.save("agreement.json", {"agreement": 1})

    def trial(bench, model, revision, workload, dev, devices, concurrency, replay, env):
        assert (devices, concurrency, replay) == ("cuda:0", 32, False)
        assert len(workload) == 300 and len(dev) == 50
        calls.append("baseline")
        for name in ("replicas-1-c32-fresh.json", "replicas-1-c32-dev.json"):
            runner.save(name, {})

    monkeypatch.setattr(runner, "gpu_test", parity)
    monkeypatch.setattr(kaggle_run, "run_trial", trial)
    monkeypatch.setattr(kaggle_run, "check", lambda args, name, env: calls.append(name))
    monkeypatch.setattr(runner, "check_port", lambda: None)
    runner.experiment()
    assert calls == ["tiny-gpu", "full-gpu-parity", "baseline", "profile"]


def test_dependency_guard_blocks_gpu_stack(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.md, "version", lambda name: "0")
    calls = []

    def resolve(args, **kw):
        calls.append(args)
        (tmp_path / "pip-plan.json").write_text(
            json.dumps({"install": [{"metadata": {"name": "nvidia-cublas-cu13", "version": "1.0"}}]})
        )

    monkeypatch.setattr(runner.subprocess, "run", resolve)
    with pytest.raises(RuntimeError, match="nvidia-cublas"):
        runner.dependencies()
    assert len(calls) == 1 and "--dry-run" in calls[0]
