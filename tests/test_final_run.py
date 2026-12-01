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
