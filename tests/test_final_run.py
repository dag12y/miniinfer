"""CPU coverage for competition selection and partial result export."""

import json
from zipfile import ZipFile

from scripts.final_run import select, snapshot


def test_final_selection_uses_latency_accuracy_and_stability(tmp_path):
    def arm(name, latency, throughput, quality=True, stable=True):
        return {"arm": name, "accuracy_pass": quality, "stable": stable, "ttft_pass": latency <= 1.5,
                "phases": {"fresh": {"ttft_p99_s": latency, "output_tok_s": throughput,
                                     "peak_vram_mib": 8000}}}

    summary = {"full_results": [arm("slow", 1.51, 700), arm("inaccurate", 0.7, 600, quality=False),
                                arm("unstable", 1.0, 800, stable=False), arm("best", 1.49, 530),
                                arm("lower", 1.1, 450)]}
    select(summary)
    assert summary["recommendation"] == "best"
    del summary["full_results"][-2:]
    select(summary)
    assert summary["recommendation"] is None
    assert summary["best_available_tradeoff"] == "slow"

    out = tmp_path / "results"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(summary))
    snapshot(out)
    with ZipFile(tmp_path / "miniinfer-final-results.zip") as archive:
        assert json.loads(archive.read("summary.json"))["recommendation"] is None


def test_suite_continues_after_a_candidate_gate_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import final_run as suite
    from scripts.colab_run import REVISION

    model = tmp_path / REVISION
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "fake.safetensors").touch()
    seen = []

    def invoke(stage, arm, base, model, out, env, deadline, suffix):
        seen.append((stage, arm))
        if stage == "gate" and arm == "graphs":
            return {"status": "failed", "error": "simulated CUDA capture failure"}
        if stage == "screen":
            dest = out / arm / "screen"
            dest.mkdir(parents=True)
            suite.write(dest / "screen.json", {"ttft_p99_s": 1.2, "output_tok_s": 400, "peak_vram_mib": 8000})
        if stage == "full":
            dest = out / arm / "full"
            dest.mkdir(parents=True)
            for phase in ("fresh", "warm"):
                suite.write(dest / f"{phase}.json", {
                    "ttft_p99_s": 1.2, "output_tok_s": 450 if arm == "o1" else 400,
                    "peak_vram_mib": 8000,
                })
                suite.write(dest / f"dev-{phase}.json", {"accuracy": 0.48})
        return {"status": "passed"}

    original_load = suite.load
    monkeypatch.setattr(suite, "load", lambda p: {} if p.name == "final-manifest.json" else original_load(p))
    monkeypatch.setattr(suite, "verify", lambda *_: None)
    monkeypatch.setattr(suite, "invoke", invoke)
    out = tmp_path / "results"
    suite.suite(SimpleNamespace(output=out, base=tmp_path, previous=[], model_dir=str(model),
                               minutes=240, mirror=None))
    summary = suite.load(out / "summary.json")
    assert summary["status"] == "complete"
    assert summary["recommendation"] == "o1"
    assert ("screen", "graphs") not in seen
    assert ("profile", "control") in seen and ("profile", "o1") in seen
    assert ("submission", "o1") in seen
