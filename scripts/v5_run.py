# SPDX-License-Identifier: Apache-2.0
"""Lean dual-T4 suite: v8 overlap scheduling on hybrid INT4 + prewarmed graphs + slot compaction.

Each arm starts a fresh two-replica server, runs the unmodified harness (300 requests at
concurrency 32 after its two sequential warm-ups), then answers the 50 dev questions on the same
server. The fastest qualifying arm gets two fresh repeats and a separate official run, which
writes submission.csv only when it also beats --export-above.
"""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import httpx  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FP16 = (MODEL, "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
AWQ = (MODEL + "-AWQ", "3ecffa0ceb27851800f45519bab9c457a04405e1")
URL = "http://127.0.0.1:8000"
HARNESS_SHA = "5facd15a8e6f616bb50fc820c75600488b84c990ab868b1581df806b185f0aca"
STABLE = ["--decode-kv", "view", "--fused-norm", "--fused-qkv", "--fused-mlp"]
TTFT_LIMIT = 1.5
DEV_FLOOR = 22
REPEATS = 2
RUN_SECONDS = 420  # budget reserved per fresh server run (startup + timed workload + dev)
COMPACT = {"MINIINFER_COMPACT_SLOTS": "1"}
HYBRID = {"MINIINFER_AWQ_HYBRID": "1"}
# Graphs keyed on (rows, width bucket) with compaction keeping rows at 0..n-1; every expected
# shape is captured at startup into one shared pool, so no timed step pays a capture.
GRAPHS = {"MINIINFER_GRAPH_BUCKETS": "1", "MINIINFER_GRAPH_PREWARM": "1"}
GRAPH_FLAGS = ["--cuda-graphs", "--graph-max-shapes", "192"]
ARMS = {
    "control": dict(awq=False, env={}, control=None,
                    why="stable-t4-654.5 configuration: two FP16 replicas, direct KV views, fused norm, packed QKV and gate/up."),
    "compact": dict(awq=False, env=COMPACT, control="control",
                    why="Keep live requests in the lowest KV slots so every decode step reads one contiguous slice."),
    "hybrid": dict(awq=True, env=HYBRID, control="control",
                   why="AWQ weights: Marlin INT4 for gate/up and down at decode sizes, dense dequantized FP16 elsewhere."),
    "hybrid_compact": dict(awq=True, env=HYBRID | COMPACT, control="hybrid",
                           why="Stack slot compaction on the hybrid INT4 arm."),
    "graphs": dict(awq=False, env=COMPACT | GRAPHS, flags=GRAPH_FLAGS, control="compact",
                   why="Replay prewarmed CUDA graphs for decode: one launch per step instead of ~1,000 "
                       "Python-issued kernels (v5: host enqueue ~23.5 ms vs ~26 ms per step)."),
    "hybrid_graphs": dict(awq=True, env=HYBRID | COMPACT | GRAPHS, flags=GRAPH_FLAGS, control="graphs",
                          why="Hybrid INT4 inside the graphs: Marlin's GPU savings no longer hidden by host overhead."),
}
V6_ARMS = ["compact", "graphs", "hybrid_graphs"]
# v7: one change each against the v6 winner (official 923.4 tok/s).
WINNER = dict(awq=True, env=HYBRID | COMPACT | GRAPHS, flags=GRAPH_FLAGS, control="hybrid_graphs")
ARMS.update({
    "rows64": WINNER | dict(env=WINNER["env"] | {"MINIINFER_MARLIN_MAX_ROWS": "64"},
                            why="Marlin MLP also for prefill calls up to 64 rows (V4 bench: gate/up 1.76x, down 1.23x at 64)."),
    "padcap": WINNER | dict(env=WINNER["env"] | {"MINIINFER_PREFILL_PAD_RATIO": "1.25"},
                            why="Stop adding prefill rows once padding exceeds 25% (v6: 13,338 real vs 19,357 padded)."),
    "budget": WINNER | dict(env=WINNER["env"] | {"MINIINFER_ROUTE_BUDGET": "1"},
                            flags=GRAPH_FLAGS + ["--work-aware"],
                            why="Route by remaining output budget first so both replicas drain together "
                                "(v6: 35% of decode steps had <=5 rows; replicas emitted 10,480 vs 11,216)."),
})
V7_ARMS = ["hybrid_graphs", "rows64", "padcap", "budget"]
# v8: SGLang-style overlap scheduling. Launch decode step N+1 on device-fed tokens before the host
# processes step N, so detokenization, IPC and bookkeeping run while the GPU computes.
ARMS["overlap"] = WINNER | dict(env=WINNER["env"] | {"MINIINFER_OVERLAP": "1"},
                                why="One-step lookahead: the host reads step N while the GPU runs N+1; "
                                    "EOS and length stops are seen one step late and that row is dropped.")
V8_ARMS = ["hybrid_graphs", "overlap"]
COMBO_GAIN = 1.015  # beyond the ~1.5% spread of v6's four hybrid_graphs runs


def combo_arm(rows):
    """Stack every v7 change that beat the control by more than run-to-run noise."""
    by = {r["arm"]: r for r in rows if r["status"] == "complete"}
    control = by.get("hybrid_graphs")
    if control is None:
        return None
    winners = [a for a in ("rows64", "padcap", "budget") if a in by and qualifies(by[a])
               and by[a]["ttft_p99_s"] <= 1.3 and by[a]["output_tok_s"] > control["output_tok_s"] * COMBO_GAIN]
    if len(winners) < 2:
        return None
    env, flags = dict(WINNER["env"]), list(GRAPH_FLAGS)
    for arm in winners:
        env |= ARMS[arm]["env"]
        flags += [f for f in ARMS[arm].get("flags", []) if f not in flags]
    ARMS["combo"] = WINNER | dict(env=env, flags=flags, control=max(winners, key=lambda a: by[a]["output_tok_s"]),
                                  why="Stack " + " + ".join(winners) + ", each of which beat hybrid_graphs alone.")
    return "combo"


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str))
    temp.replace(path)


def checkpoint(repo, revision):
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])


def gpu_memory_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.isdigit()] or [0]


@contextmanager
def server(model_dir, arm, log_path):
    command = [sys.executable, "-m", "miniinfer.cli", "serve", "--model-dir", model_dir, "--model-name", MODEL,
               "--devices", "cuda:0,cuda:1", *STABLE, *(["--awq"] if ARMS[arm]["awq"] else []),
               *ARMS[arm].get("flags", [])]
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", **ARMS[arm]["env"])
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    started = time.monotonic()
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited with {proc.returncode}: {log_path.read_text()[-2000:]}")
            if time.monotonic() - started > 900:
                raise TimeoutError("Server not ready after 900 s")
            try:
                if httpx.get(URL + "/v1/models", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        yield round(time.monotonic() - started, 1)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(timeout=30)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
        for _ in range(60):  # both replicas must release their GPU before the next arm starts
            if max(gpu_memory_mib()) < 1000:
                break
            time.sleep(1)


def replica_summary():
    replicas = httpx.get(URL + "/metrics", timeout=60).json()["replicas"]
    keys = ("completed", "cancelled", "active", "output_tokens", "model_calls", "prefill_batches",
            "prefill_tokens_computed", "prefill_padded_tokens", "single_token_view_steps",
            "single_token_gather_steps", "single_token_graph_steps", "slot_moves", "slot_move_positions",
            "batch_utilization", "prefix_hit_rate", "decode_rows_histogram", "graph_replay_steps",
            "graph_fallback_steps", "graph_fallback_reasons", "graph_captures", "graph_evictions",
            "graph_failure", "graph_prewarm_captures", "graph_prewarm_s", "overlap_launches",
            "overlap_discarded_rows")
    return [{key: replica.get(key) for key in keys} for replica in replicas]


def qualifies(row):
    return (row.get("status") == "complete" and row.get("completed") == 302 and row.get("errors") == 0
            and row["ttft_p99_s"] <= TTFT_LIMIT and row["dev_correct"] >= DEV_FLOOR)


@contextmanager
def capture_rows(bench):
    """Keep the harness's own per-request rows (its _arun return values) without changing it."""
    calls, original = [], bench._arun

    def record(coro):
        rows = original(coro)
        calls.append(rows)
        return rows

    bench._arun = record
    try:
        yield calls
    finally:
        bench._arun = original


def request_stats(rows, concurrency):
    """Percentiles the harness does not report (TPOT p99, E2E) plus the opening-wave TTFT."""
    import numpy as np

    def pct(key, q, scale=1.0, subset=rows):
        return round(float(np.percentile([r[key] for r in subset], q)) * scale, 4)

    return {"ttft_p50_raw_s": pct("ttft", 50), "ttft_p99_raw_s": pct("ttft", 99),
            "tpot_p99_ms": pct("tpot", 99, 1000), "tpot_p50_raw_ms": pct("tpot", 50, 1000),
            "e2e_p99_raw_s": pct("e2e", 99), "opening_ttft_p99_s": pct("ttft", 99, subset=rows[:concurrency])}


def measure(bench, data, models, arm, run_id, out, official=False, export_above=None, concurrency=32):
    dest = out / run_id
    dest.mkdir()
    sweep = run_id.startswith("sweep-")
    row = {"run": run_id, "arm": arm, "control": ARMS[arm]["control"], "why": ARMS[arm]["why"],
           "phase": "official" if official else "sweep" if sweep else ("repeat" if run_id != arm else "screen"),
           "status": "failed"}
    started = time.monotonic()
    try:
        workload = bench.load_jsonl(data / "workload.jsonl")
        dev = list(csv.DictReader((data / "dev.csv").open()))
        model = models["awq" if ARMS[arm]["awq"] else "fp16"]
        with server(model, arm, dest / "server.log") as ready_s:
            with capture_rows(bench) as calls:
                metrics = bench.run_workload(URL, MODEL, workload, concurrency=concurrency)
            timed = calls[-1]
            row.update(request_stats(timed, concurrency))
            write(dest / "requests.json", [{k: v for k, v in r.items() if k != "text"} for r in timed])
            replicas = replica_summary()
            completed = sum(r["completed"] or 0 for r in replicas)
            row.update(metrics, ready_s=ready_s, completed=completed,
                       errors=0 if completed == len(workload) + 2 else len(workload) + 2 - completed)
            write(dest / "replicas.json", replicas)
            if sweep:  # latency/throughput point only; accuracy is checked on the concurrency-32 runs
                dev = []
            answers = bench.run_answers(URL, MODEL, [r["question"] for r in dev]) if dev else []
            correct = [bench.same_number(a, r["answer"]) for a, r in zip(answers, dev, strict=True)]
            row.update(dev_correct=None if sweep else sum(correct), status="complete",
                       gather_steps=sum(r["single_token_gather_steps"] or 0 for r in replicas),
                       view_steps=sum(r["single_token_view_steps"] or 0 for r in replicas),
                       slot_moves=sum(r["slot_moves"] or 0 for r in replicas),
                       graph_replays=sum(r["graph_replay_steps"] or 0 for r in replicas),
                       graph_fallbacks=sum(r["graph_fallback_steps"] or 0 for r in replicas),
                       graph_prewarmed=sum(r["graph_prewarm_captures"] or 0 for r in replicas),
                       graph_failures=[r["graph_failure"] for r in replicas if r["graph_failure"]],
                       overlap_launches=sum(r.get("overlap_launches") or 0 for r in replicas),
                       overlap_discarded=sum(r.get("overlap_discarded_rows") or 0 for r in replicas))
            write(dest / "dev.json", [{"id": r["id"], "answer": r["answer"], "prediction": a, "correct": c}
                                      for r, a, c in zip(dev, answers, correct, strict=True)])
            if official and qualifies(row) and row["output_tok_s"] > export_above:
                test = list(csv.DictReader((data / "test.csv").open()))
                predictions = bench.run_answers(URL, MODEL, [r["question"] for r in test])
                if len(predictions) != 200 or any(not p for p in predictions):
                    raise RuntimeError("Missing official answers")
                with (dest / "submission.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["id", "answer", "tok_s", "ttft_p99_s"])
                    for r, answer in zip(test, predictions, strict=True):
                        writer.writerow([r["id"], answer, metrics["output_tok_s"], metrics["ttft_p99_s"]])
                row["exported"] = True
    except Exception as error:  # keep going: a failed arm is evidence, not a crash
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
        (dest / "error.txt").write_text(traceback.format_exc())
    row["elapsed_s"] = round(time.monotonic() - started, 1)
    write(dest / "result.json", row)
    print(f"{run_id:<22} {row['status']:<8} tok/s={row.get('output_tok_s')} p99={row.get('ttft_p99_s')} "
          f"tpot50={row.get('tpot_p50_ms')} tpot99={row.get('tpot_p99_ms')} dev={row.get('dev_correct')} gather={row.get('gather_steps')} "
          f"moves={row.get('slot_moves')} graphs={row.get('graph_replays')}/{row.get('graph_fallbacks')} overlap={row.get('overlap_launches')}/{row.get('overlap_discarded')} ready={row.get('ready_s')}s elapsed={row['elapsed_s']}s "
          f"{row.get('error', '')[:200]}", flush=True)
    return row


def pick(rows):
    """Fastest qualifying arm; within 1% prefer more dev answers, then lower p99 TTFT."""
    good = sorted((r for r in rows if qualifies(r)), key=lambda r: -r["output_tok_s"])
    if not good:
        return None
    close = [r for r in good if r["output_tok_s"] >= good[0]["output_tok_s"] * 0.99]
    return min(close, key=lambda r: (-r["dev_correct"], r["ttft_p99_s"]))


def suite(out, minutes, export_above, arms, sweep=(), repeats=REPEATS):
    import bench

    out.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + minutes * 60
    if sha256(Path(bench.__file__).read_bytes()).hexdigest() != HARNESS_SHA:
        raise RuntimeError("Harness differs from the competition bench.py")
    data = bench.find_data_dir()
    models = {"fp16": checkpoint(*FP16), "awq": checkpoint(*AWQ)}
    summary = {"export_above": export_above, "models": models, "arms": {n: ARMS[n] for n in arms}, "runs": []}
    rows = summary["runs"]

    def remaining(runs):
        return deadline - time.monotonic() >= runs * RUN_SECONDS

    for arm in arms:
        control = ARMS[arm]["control"]
        if control in arms and not any(r["arm"] == control and r["status"] == "complete" for r in rows):
            continue  # its control failed: nothing to compare against
        if not remaining(1 + repeats + 1):
            break
        rows.append(measure(bench, data, models, arm, arm, out))
        write(out / "summary.json", summary)
    combo = combo_arm(rows) if "hybrid_graphs" in arms else None
    if combo and remaining(1 + repeats + 1):
        summary["arms"]["combo"] = ARMS["combo"]
        rows.append(measure(bench, data, models, combo, combo, out))
        write(out / "summary.json", summary)
    best = pick(rows)
    summary["selected"] = best and best["arm"]
    if best:
        passes = [best]
        for index in range(1, repeats + 1):
            if not remaining(repeats - index + 2):
                break
            row = measure(bench, data, models, best["arm"], f"{best['arm']}-repeat-{index}", out)
            rows.append(row)
            write(out / "summary.json", summary)
            if not qualifies(row):
                break
            passes.append(row)
        summary["repeat_tok_s"] = [r["output_tok_s"] for r in passes]
        if len(passes) == repeats + 1 and remaining(1):
            official = measure(bench, data, models, best["arm"], f"{best['arm']}-official", out,
                               official=True, export_above=export_above)
            rows.append(official)
            summary["official"] = {k: official.get(k) for k in
                                   ("run", "status", "output_tok_s", "ttft_p99_s", "dev_correct", "exported")}
            if official.get("exported"):
                target = Path("/kaggle/working/submission.csv")
                target.write_bytes((out / official["run"] / "submission.csv").read_bytes())
                summary["submission"] = str(target)
        # Throughput-latency curve for the selected configuration (fresh server per point).
        for concurrency in sweep:
            if not remaining(1):
                break
            rows.append(measure(bench, data, models, best["arm"], f"sweep-c{concurrency}", out,
                                concurrency=concurrency))
            write(out / "summary.json", summary)
        summary["sweep"] = [{k: r.get(k) for k in ("run", "concurrency", "status", "output_tok_s", "ttft_p50_s",
                                                   "ttft_p99_s", "tpot_p50_ms", "tpot_p99_ms", "e2e_p99_s")}
                            for r in rows if r["phase"] == "sweep" or r["run"] == f"{best['arm']}-official"]
    write(out / "summary.json", summary)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/v5-results"))
    parser.add_argument("--minutes", type=float, default=75)
    parser.add_argument("--export-above", type=float, default=719.8,
                        help="only write submission.csv when the official run beats this tok/s")
    parser.add_argument("--arms", nargs="+", default=V8_ARMS, choices=list(ARMS))
    parser.add_argument("--sweep", nargs="*", type=int, default=[],
                        help="concurrency levels for the throughput-latency curve of the selected arm")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    try:
        summary = suite(args.output, args.minutes, args.export_above, args.arms, args.sweep, args.repeats)
        print(json.dumps({k: summary.get(k) for k in ("selected", "repeat_tok_s", "official", "submission", "sweep")},
                         indent=2), flush=True)
    finally:
        archive = args.output.parent / "v5-results.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(args.output.rglob("*")):
                if path.is_file():
                    bundle.write(path, path.relative_to(args.output))
        print("Archive:", archive, flush=True)


if __name__ == "__main__":
    main()
