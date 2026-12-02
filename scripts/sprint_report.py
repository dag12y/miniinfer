"""Small standalone experiment outputs, refreshed at every checkpoint."""
import json
import shlex

from scripts.o2_run import write


def publish(out, summary):
    def read(relative):
        path = out / relative
        return json.loads(path.read_text()) if path.is_file() else {}

    def brief(row):
        return {k: row[k] for k in ("output_tok_s", "ttft_p99_s", "accuracy", "peak_vram_mib",
                                     "tpot_p50_ms", "request_failures", "graph_hit_rate") if k in row}

    arms = {}
    for arm, status in summary["arms"].items():
        info = {k: v for k, v in status.items() if k in ("flags", "rejection", "environment")}
        info["stages"] = {k: v["status"] for k, v in status.items() if isinstance(v, dict) and "status" in v}
        screen = read(f"{arm}/screen/screen.json")
        if screen:
            info["screen"] = brief(screen)
        arms[arm] = info
    for full in summary["full_results"]:
        info = arms[full["arm"]]
        info.update(full={phase: brief(m) for phase, m in full["phases"].items()},
                    accuracy_pass=full["accuracy_pass"], ttft_pass=full["ttft_pass"],
                    repeats=[brief(r["phases"]["fresh"]) | {"pass": r["accuracy_pass"] and r["ttft_pass"]}
                             for r in full.get("repeats", [])],
                    statistics=full.get("repro_statistics"), submission=full.get("measured_submission"))
    report = {k: summary.get(k) for k in ("status", "stage", "recommendation", "qualification", "diagnostic",
                                           "dev_accuracy_floor", "deployment", "winning_configuration", "budget_minutes")}
    report.update(arms=arms, source=read("source.json").get("source_commit"), models={
        "fp16": read("model.json"), "awq": read("awq-model.json")}, environment=read("environment.json"),
        kernel_speedups={name: read(path).get("decode_speedup") for name, path in
                         (("awq", "awq-bench.json"), ("cublaslt", "blas-bench.json"))})
    graph = read("graph-attention.json")
    report["graph_parity"] = graph.get("status")
    report["attention_status"] = graph.get("attention_status", "pending")
    if "error" in graph.get("checks", {}).get("attention", {}):
        report["attention_error"] = graph["checks"]["attention"]["error"]
    for arm in arms:
        trace = read(f"{arm}/profile/trace-summary.json")
        if trace:
            arms[arm]["profile"] = {k: v for k, v in trace.items() if not isinstance(v, (list, dict))}
    winner = report["recommendation"]
    if winner:
        backend = "awq" if "--awq" in arms[winner]["flags"] else "fp16"
        overrides = arms[winner].get("environment", {}).copy()
        if winner == "stable":
            overrides["PYTHONPATH"] = "stable/src"
        report["serve_command"] = shlex.join([*(f"{k}={v}" for k,v in overrides.items()), "python", "-m", "miniinfer.cli", "serve", "--model-dir",
            report["models"][backend]["snapshot"], "--model-name", "Qwen/Qwen2.5-1.5B-Instruct",
            "--devices", "cuda:0,cuda:1", *arms[winner]["flags"]])
    report["stable_fallback"] = {"tag": "stable-t4-654.5", "submission_tok_s": 654.5,
        "command": "PYTHONPATH=stable/src python -m miniinfer.cli serve --model-dir \"$MODEL_DIR\" "
                   "--model-name Qwen/Qwen2.5-1.5B-Instruct --devices cuda:0,cuda:1 "
                   "--decode-kv view --fused-norm --fused-qkv --fused-mlp"}
    write(out / "miniinfer-summary.json", report)
    lines = ["# MiniInfer dual-T4 results", "", f"Status {report['status']} · Stage {report['stage']}",
             "", f"Selected configuration: {winner or 'pending'}", "", report["qualification"], "",
             "| Arm | Screen tok/s | Fresh / warm tok/s | Fresh p99 s | Fresh dev | Submission tok/s |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, arm in arms.items():
        fresh = arm.get("full", {}).get("fresh", {})
        warm = arm.get("full", {}).get("warm", {})
        lines.append(f"| {name} | {arm.get('screen', {}).get('output_tok_s', '—')} | "
                     f"{fresh.get('output_tok_s', '—')} / {warm.get('output_tok_s', '—')} | "
                     f"{fresh.get('ttft_p99_s','—')} | {fresh.get('accuracy','—')} | "
                     f"{(arm.get('submission') or {}).get('output_tok_s','—')} |")
    for name, arm in arms.items():
        if arm.get("rejection"):
            lines.extend(["", f"* {name} — {arm['rejection']}"])
        if arm.get("repeats"):
            lines.extend(["", f"* {name} fresh repeats (tok/s, p99 seconds, dev, guard): " + ", ".join(
                str((r["output_tok_s"], r["ttft_p99_s"], r["accuracy"], r["pass"])) for r in arm["repeats"])])
    if winner:
        lines.extend(["", "```bash", report["serve_command"], "```"])
    if report.get("deployment"):
        lines.extend(["", f"Deployment choice: {report['deployment']}"])
    if winner and min(p["accuracy"] for p in arms[winner]["full"].values()) == 0.44:
        lines.extend(["", "Dev accuracy meets the 44% floor with zero margin."])
    for directory in (out, out.parent):
        target = directory / "miniinfer-final-report.md"
        temp = target.with_suffix(".tmp")
        temp.write_text("\n".join(lines) + "\n")
        temp.replace(target)
    write(out.parent / "miniinfer-summary.json", report)
