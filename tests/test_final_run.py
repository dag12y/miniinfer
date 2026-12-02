"""Competition selection and partial result recovery on deterministic CPU fixtures."""

import csv
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import final_run as suite
from scripts.colab_run import REVISION


def test_arm_flags_isolate_each_change():
    baseline = {"--decode-kv", "view", "--fused-norm", "--fused-qkv", "--fused-mlp"}
    assert set(suite.flags("control")) == baseline
    for arm, additions in (("tp2", {"--tp2"}), ("awq", {"--awq"}), ("graphs", {"--cuda-graphs"}),
                           ("awq_tp2_graphs", {"--awq", "--tp2", "--cuda-graphs"})):
        assert set(suite.flags(arm)) == baseline | additions


@pytest.mark.parametrize("failure,expected", [
    ("gate", "awq"),
    ("warm_latency", "awq"),
    ("warm_accuracy", "awq"),
    ("repeat", "awq"),
    ("audit", "awq"),
    ("hf_prompt", "awq"),
    ("submission", "awq"),
    ("bad_csv", "awq"),
    ("all_repeats", None),
    ("v4_component_failure", "control"),
])
def test_candidate_failure_recovers_without_promotion(tmp_path, monkeypatch, failure, expected):
    v4 = failure == "v4_component_failure"
    if v4:
        monkeypatch.setattr(suite, "V4", True)
        monkeypatch.setattr(suite, "ARMS", {a: suite.STABLE | ({"awq": True} if a.startswith("marlin") else {})
                          | ({"cuda_graphs": True} if "bucket" in a else {}) for a in suite.V4_ENV})
    model = tmp_path / REVISION
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "fake.safetensors").write_bytes(b"fixture")
    data = tmp_path / "data"
    data.mkdir()
    test_ids = [f"test{i}" for i in range(200)]
    with (data / "test.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id"])
        writer.writerows([i] for i in test_ids)
    seen = []
    rows = [{"id": i, "prediction": str(i), "prompt_hash": str(i), "output_tokens": 2} for i in range(50)]

    dev_audit = [[str(i), 320, [i, 7]] for i in range(50)]

    def invoke(stage, arm, base, model, out, env, deadline, suffix):
        seen.append((stage, arm))
        if v4 and stage in ("awq_correctness", "head_probe"):
            return {"status": "failed", "error": "injected V4 gate failure"}
        if stage == "awq_download":
            suite.write(out / "awq-model.json", {"snapshot": "/fake-awq"})
        if stage == "reference":
            suite.write(out / "hf-dev-raw-token-audit.json", dev_audit)
            suite.write(out / "hf-dev.json", {"accuracy": 0.48, "rows": rows})
        if arm == "tp2" and stage == failure:
            return {"status": "failed", "error": "injected stage failure"}
        if stage == "repro" and (failure == "all_repeats" or (arm == "tp2" and failure == "repeat")):
            if suffix == "-2":
                return {"status": "failed"}
        if stage in ("screen", "full", "repro", "submission"):
            speed = {"tp2": 800, "awq": 790, "graphs": 680}.get(arm, 668)
            dest = out / arm / (stage + suffix)
            dest.mkdir(parents=True)
            metrics = {"requests": 300, "concurrency": 32, "ttft_p99_s": 1.2,
                       "output_tok_s": speed, "peak_vram_mib": 8000, "request_failures": 0}
            if stage == "screen":
                suite.write(dest / "screen.json", metrics)
            elif stage == "submission":
                suite.write(dest.parent / "submission-metrics.json", {"metrics": metrics, "rows": 200, "request_failures": 0})
                with (dest.parent / "submission.csv").open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(["id", "answer", "tok_s", "ttft_p99_s"])
                    writer.writerows([i, "42", speed, 1.2] for i in (test_ids[::-1] if arm == "tp2" and failure == "bad_csv" else test_ids))
            else:
                for phase in (("fresh",) if stage == "repro" else ("fresh", "warm")):
                    bad_warm = arm == "tp2" and phase == "warm"
                    if bad_warm and failure == "warm_latency":
                        metrics["ttft_p99_s"] = 1.501
                    accuracy = 0.42 if bad_warm and failure == "warm_accuracy" else 0.44
                    suite.write(dest / f"{phase}.json", metrics)
                    suite.write(dest / f"dev-{phase}.json", {"accuracy": accuracy, "rows": rows})
                    raw = [[prompt, 319, ids] for prompt, _, ids in dev_audit] if (
                        arm == "tp2" and failure == "hf_prompt"
                    ) else dev_audit
                    suite.write(dest / f"dev-{phase}-raw-token-audit.json", raw)
                    for kind, n in ((phase, 302 if phase == "fresh" else 300), (f"dev-{phase}", 50)):
                        limit = 1 if arm == "tp2" and failure == "audit" else 4
                        suite.write(dest / f"{kind}-token-audit.json", [["prompt", limit, "tokens"]] * n)
        return {"status": "passed"}

    original_load = suite.load
    monkeypatch.setattr(suite, "load", lambda p: {} if p.name == "final-manifest.json" else original_load(p))
    monkeypatch.setattr(suite, "verify", lambda *_: None)
    monkeypatch.setattr(suite, "invoke", invoke)
    out = tmp_path / "results"
    suite.suite(SimpleNamespace(output=out, base=tmp_path, previous=[], model_dir=str(model),
                                minutes=120, mirror=None))
    summary = suite.load(out / "summary.json")
    assert summary["recommendation"] == expected
    if v4:
        assert summary["finalists"] == ["control", "stable", "bucket"]
        assert all(("screen", arm) not in seen for arm in ("marlin", "marlin_bucket", "pad_head"))
        assert ("screen", "timing") in seen and ("full", "timing") not in seen
        assert summary["deployment"] == "control"
    else:
        assert len(summary["finalists"]) == 4 and summary["finalists"][0] == "control"
    if expected:
        assert seen.count(("repro", expected)) == 3
        winner = next(row for row in summary["ranked"] if row["arm"] == expected)
        assert winner["repro_statistics"]["output_tok_s"]["sample_stdev"] == 0
        assert (out / "submission.csv").read_bytes() == (out / expected / "submission.csv").read_bytes()
        assert summary["winning_configuration"]["submission_above_739_8"] == (not v4)
    else:
        assert summary["status"] == "unqualified"
        assert all(stage != "submission" for stage, _ in seen)
    if failure == "gate":
        assert ("screen", "tp2") not in seen
    with ZipFile(tmp_path / "miniinfer-final-results.zip") as archive:
        assert archive.read("summary.json") == (out / "summary.json").read_bytes()


def test_first_dev_divergence_handles_eos_length_and_exact_tokens():
    assert suite.first_divergence([1, 0], [1, 3]) == {"index": 1, "reference": 0, "actual": 3}
    assert suite.first_divergence([1, 0], [1]) == {"index": 1, "reference": 0, "actual": None}
    assert suite.first_divergence([1], [1, 0]) == {"index": 1, "reference": None, "actual": 0}
    assert suite.first_divergence([1], [1]) is None
