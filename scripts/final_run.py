"""Supervised single-T4 qualification and selection using the stock harness."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.o2_run import verify, write

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
URL = "http://127.0.0.1:8000"
TTFT_LIMIT = 1.5
ACCURACY_TOLERANCE = 0.04
PROJECTIONS = {"fused_qkv": True, "fused_mlp": True}
SCHEDULE = {"prefill_chunk_size": 256}
NORMS = {"fused_norm": True}
GRAPHS = {"cuda_graphs": True}
ARMS = {
    "control": {},
    "projections": PROJECTIONS,
    "graphs": GRAPHS,
    "scheduler": SCHEDULE,
    "norm": NORMS,
    "combined": PROJECTIONS | GRAPHS | SCHEDULE | NORMS,
}
TIMEOUT = {"environment": 60, "reference": 600, "gate": 150, "screen": 170, "full": 450, "profile": 180}


def flags(arm):
    result = ["--decode-kv", "view"]
    for name, value in ARMS[arm].items():
        result.append("--" + name.replace("_", "-"))
        if value is not True:
            result.append(str(value))
    return result


def load(path):
    return json.loads(path.read_text())


def snapshot(out, mirror=None):
    """Publish a usable snapshot after each stage."""
    dest = out.parent / "miniinfer-final-results.zip"
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for file in sorted(out.rglob("*")):
            if file.is_file():
                archive.write(file, file.relative_to(out))
    temp.replace(dest)
    if mirror is not None:
        mirror.mkdir(parents=True, exist_ok=True)
        staged = mirror / "miniinfer-final-results.tmp"
        shutil.copyfile(dest, staged)
        staged.replace(mirror / dest.name)


def invoke(stage, arm, base, model, out, env, deadline, suffix=""):
    dest = out / arm if arm else out
    dest.mkdir(exist_ok=True)
    log_path = dest / f"{stage}{suffix}.log"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"status": "failed", "error": "Overall execution budget exhausted"}
    timeout = min(TIMEOUT[stage], remaining)
    command = [sys.executable, "-u", "-m", "scripts.final_run", "--stage", stage,
               "--base", str(base), "--model-dir", model, "--output", str(out), "--suffix", suffix]
    if arm:
        command += ["--arm", arm]
    print(f"{stage}{suffix} {arm or ''}", flush=True)
    with log_path.open("w") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                              cwd=ROOT, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=timeout)
                error = f"Exit {code}" if code else None
            except subprocess.TimeoutExpired:
                error = f"Timeout after {timeout:.0f}s"
            finally:
                # Every descendant inherits this group, including spawned replicas.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    if error:
        tail = log_path.read_text(errors="replace")[-1400:]
        print(f"{error}\n{tail}", flush=True)
        return {"status": "failed", "error": error, "log": str(log_path.relative_to(out)), "tail": tail}
    return {"status": "passed", "log": str(log_path.relative_to(out))}


@contextmanager
def server(model, arm, log_path):
    import httpx

    command = [sys.executable, "-m", "miniinfer.cli", "serve", "--model-dir", model,
               "--model-name", MODEL, "--devices", "cuda:0", *flags(arm)]
    with log_path.open("w") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, MINIINFER_TOKEN_AUDIT="1")) as proc:
            try:
                for _ in range(60):
                    if proc.poll() is not None:
                        raise RuntimeError(f"Server exited with {proc.returncode}")
                    try:
                        if httpx.get(URL + "/v1/models", timeout=1).status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError("Server readiness timeout")
                yield
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        # Fail this stage so the supervisor sweeps all descendants.
                        raise RuntimeError("Server shutdown timed out") from None


@contextmanager
def capture_rows(bench):
    """Copy harness return values after its original asynchronous call."""
    calls = []
    original = bench._arun

    def record(coro):
        rows = original(coro)
        calls.append(rows)
        return rows

    bench._arun = record
    try:
        yield calls
    finally:
        bench._arun = original


def capture_metrics(bench, kr, workload, phase, dest, warmup, expected, arm, previous):
    import numpy as np

    with kr.collect_gpu_telemetry(dest / f"{phase}-gpu.csv"), capture_rows(bench) as calls:
        metrics = bench.run_workload(URL, MODEL, workload, concurrency=32, warmup=warmup)
    rows = calls[-1]
    replicas = kr.replica_metrics(URL, 1)
    kr.check_completions(replicas, expected)
    if len(rows) != len(workload) or any(not row["out_tokens"] for row in rows):
        raise RuntimeError("Incomplete timed workload")
    for key, unit, scale in (("ttft", "s", 1), ("tpot", "ms", 1000), ("e2e", "s", 1)):
        for p in (50, 95, 99):
            metrics.setdefault(f"{key}_p{p}_{unit}",
                               float(np.percentile([row[key] for row in rows], p)) * scale)
    replica = replicas[0]
    audit = replica.pop("token_audit")[-len(workload):]
    if len(audit) != len(workload):
        raise RuntimeError("Incomplete token audit")
    write(dest / f"{phase}-token-audit.json", audit)
    replay, fallback = (replica.get(key, 0) - previous.get(key, 0)
                        for key in ("graph_replay_steps", "graph_fallback_steps"))
    metrics.update(replicas=replicas, request_failures=0, graph_replay_steps=replay,
                   graph_fallback_steps=fallback, graph_hit_rate=replay / max(1, replay + fallback))
    write(dest / f"{phase}.json", metrics)
    write(dest / f"{phase}-requests.json", [
        {k: v for k, v in row.items() if k != "text"} |
        {"text_sha256": hashlib.sha256(row["text"].encode()).hexdigest()} for row in rows
    ])
    if arm in ("graphs", "combined") and (
        replica.get("graph_failure") or replay <= fallback
    ):
        raise RuntimeError("The workload did not sustain CUDA graph replay")
    return replica


def run_benchmark(bench, kr, model, arm, dest, workload, dev, screening):
    from scripts.o2_run import score

    dest.mkdir(exist_ok=True)
    if screening:
        # First two original requests plus two concurrency waves across the stream.
        workload = workload[:2] + [workload[2 + i * (len(workload) - 2) // 62] for i in range(62)]
        phases = [("screen", 2)]
    else:
        phases = [("fresh", 2), ("warm", 0)]
    expected = 0
    previous = {}
    with server(model, arm, dest / "server.log"):
        for phase, warmup in phases:
            expected += len(workload) + warmup
            previous = capture_metrics(bench, kr, workload, phase, dest, warmup, expected, arm, previous)
    if screening:
        return
    with server(model, arm, dest / "dev-server.log"):
        for idx, phase in enumerate(("fresh", "warm"), 1):
            with capture_rows(bench) as calls:
                predictions = bench.run_answers(URL, MODEL, [row["question"] for row in dev])
            replicas = kr.replica_metrics(URL, 1)
            kr.check_completions(replicas, idx * len(dev))
            write(dest / f"dev-{phase}-token-audit.json", replicas[0]["token_audit"][-len(dev):])
            result = score(bench, dev, predictions)
            for row, raw in zip(result["rows"], calls[-1], strict=True):
                row["output_tokens"] = raw["out_tokens"]
                row["text_sha256"] = hashlib.sha256(raw["text"].encode()).hexdigest()
            write(dest / f"dev-{phase}.json", result)


def reference_dev(bench, model, dev, out):
    import torch
    from transformers import AutoModelForCausalLM

    from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
    from scripts.o2_run import score

    tokenizer = load_tokenizer(model)
    reference = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, local_files_only=True)
    reference = reference.to("cuda").eval()
    eos = stop_ids(model, tokenizer)
    predictions, lengths = [], []
    with torch.inference_mode():
        for row in dev:
            messages = [{"role": "user", "content": row["question"] + "\n\n" + bench.EVAL_INSTRUCTION}]
            ids = torch.tensor([prompt_ids(tokenizer, messages)], device="cuda")
            out_ids = reference.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False,
                max_new_tokens=320, pad_token_id=tokenizer.eos_token_id, eos_token_id=list(eos),
            )[0, ids.shape[1]:]
            lengths.append(out_ids.numel())
            text = tokenizer.decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            predictions.append(bench.last_number(text) or "")
    result = score(bench, dev, predictions)
    for row, length in zip(result["rows"], lengths, strict=True):
        row["output_tokens"] = length
    write(out / "hf-dev.json", result)


def worker(stage, arm, base, model, out, suffix):
    import bench

    from miniinfer.hardware import hardware_info
    from scripts import colab_run as colab
    from scripts import kaggle_run as kr

    if stage == "environment":
        colab.OUT = out
        colab.check_port()
        colab.probe()
        write(out / "environment.json", hardware_info())
        write(out / "packages.json", {key: importlib.metadata.version(key) for key in
                                      ("torch", "transformers", "safetensors", "fastapi", "uvicorn",
                                       "huggingface-hub", "httpx", "numpy", "pytest")})
        return
    if stage == "gate":
        colab.OUT = kr.OUT = out / arm
        test_env = dict(os.environ, MINIINFER_FINAL_MODEL=model,
                        MINIINFER_FINAL_OPTIONS=json.dumps(ARMS[arm]),
                        MINIINFER_FINAL_CONTROL=str(out / "control/gate.pt"),
                        MINIINFER_FINAL_GATE=str(out / arm / "gate.pt"),
                        O2_PARITY_REPORT=str(out / arm / "component.json"),
                        O1_PARITY_REPORT=str(out / arm / "o1-parity.json"))
        colab.gpu_test(kr, "candidate", ["tests/test_final_gpu.py"], test_env)
        if arm == "control":
            colab.gpu_test(kr, "o1", ["tests/test_o1_parity.py"], test_env)
        if arm in ("graphs", "projections"):
            selection = "graph_replay" if arm == "graphs" else "fused_checkpoint"
            colab.gpu_test(kr, "component", ["tests/test_o2_graph_parity.py", "-k", selection], test_env)
        return
    if stage == "profile":
        from scripts.o2_run import trace_stats

        dest = out / arm / "profile"
        dest.mkdir()
        with kr.collect_gpu_telemetry(dest / "gpu.csv"):
            subprocess.run([sys.executable, "scripts/profile_cuda.py", "--model-dir", model,
                            "--output", str(dest), "--batches", "8", "--trace", *flags(arm)], check=True)
        write(dest / "trace-summary.json", trace_stats(dest / "decode-trace.json"))
        return

    workload = bench.load_jsonl(base / "data/workload.jsonl")
    with (base / "data/dev.csv").open() as file:
        dev = list(csv.DictReader(file))
    if len(workload) != 300 or len(dev) != 50:
        raise ValueError("Competition data cardinality mismatch")
    if stage == "reference":
        reference_dev(bench, model, dev, out)
    else:
        phase = stage + suffix
        run_benchmark(bench, kr, model, arm, out / arm / phase, workload, dev, stage == "screen")


def screen_key(out, arm):
    row = load(out / arm / "screen/screen.json")
    ttft = row["ttft_p99_s"]
    return (ttft > TTFT_LIMIT, max(0, ttft - TTFT_LIMIT), -row["output_tok_s"], row["peak_vram_mib"])


def full_result(out, arm, accuracy_floor, suffix=""):
    dest = out / arm / ("full" + suffix)
    phases = {}
    for phase in ("fresh", "warm"):
        timings = load(dest / f"{phase}.json")
        phases[phase] = {key: value for key, value in timings.items() if key != "replicas"}
        grade = load(dest / f"dev-{phase}.json")
        phases[phase]["accuracy"] = grade["accuracy"]
        hf = load(out / "hf-dev.json")["rows"] if (out / "hf-dev.json").is_file() else []
        if hf:
            phases[phase]["hf_prediction_matches"] = sum(
                row["prediction"] == ref["prediction"] for row, ref in zip(grade["rows"], hf, strict=True)
            )
        control = out / "control/full"
        for kind in (phase, f"dev-{phase}"):
            baseline = control / f"{kind}-token-audit.json"
            if baseline.is_file():
                expected = Counter(map(tuple, load(baseline)))
                actual = Counter(map(tuple, load(dest / f"{kind}-token-audit.json")))
                prompts = Counter(tuple(row[:2]) for row in load(baseline))
                if prompts != Counter(tuple(row[:2]) for row in load(dest / f"{kind}-token-audit.json")):
                    raise ValueError(f"Prompt or generation limit mismatch for {arm}/{kind}")
                phases[phase][f"{kind}_exact_token_sequences_matching_control"] = sum(
                    (expected & actual).values()
                )
    # Both phases must preserve quality and requested stability; the official timing is fresh.
    quality = min(row["accuracy"] for row in phases.values())
    fresh, warm = phases["fresh"], phases["warm"]
    return {
        "arm": arm, "flags": flags(arm), "phases": phases, "accuracy_pass": quality >= accuracy_floor,
        "ttft_pass": fresh["ttft_p99_s"] <= TTFT_LIMIT,
        "warm_ttft_pass": warm["ttft_p99_s"] <= TTFT_LIMIT,
        "good_grade_throughput": fresh["output_tok_s"] >= 300,
        "repeat": suffix or None,
    }


def full_key(row):
    fresh = row["phases"]["fresh"]
    latency = fresh["ttft_p99_s"]
    return (not row.get("stable", True), not row["accuracy_pass"], not row["ttft_pass"],
            max(0, latency - TTFT_LIMIT),
            -fresh["output_tok_s"], fresh["peak_vram_mib"])


def select(summary):
    ranked = sorted(summary["full_results"], key=full_key)
    summary["ranked"] = ranked
    control_available = not summary.get("control_failed", False)
    eligible = [r for r in ranked if control_available and r.get("stable", True)
                and r["accuracy_pass"] and r["ttft_pass"]]
    summary["recommendation"] = eligible[0]["arm"] if eligible else None
    summary["best_available_tradeoff"] = ranked[0]["arm"] if ranked else None
    summary["qualification"] = (
        "Single-T4 measurements clear the fresh latency limit and dev accuracy proxy; "
        "hidden accuracy and the required dual-T4 run are unverified."
        if eligible else "No configuration satisfies the measured qualification constraints."
    )


def checkpoint():
    from huggingface_hub import snapshot_download

    from scripts.colab_run import REVISION

    return snapshot_download(MODEL, revision=REVISION, local_files_only=True)


def suite(args):
    out = args.output
    out.mkdir(parents=True)
    base = args.base
    search = [ROOT / "src", ROOT, base, *[path / "deps" for path in args.previous]]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, search)), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    summary = {"status": "running", "stage": "initializing", "arms": {}, "full_results": [],
               "official": {"ttft_p99_s": TTFT_LIMIT, "hidden_accuracy_tolerance": ACCURACY_TOLERANCE,
                            "score_denominator_tok_s": 30, "required_gpus": 2},
               "budget_minutes": args.minutes, "workload": {"full": 300, "screen": 64, "concurrency": 32}}
    started = time.monotonic()
    deadline = started + 60 * args.minutes
    screening_deadline = started + min(21 * 60, 27 * args.minutes)

    def save(stage):
        summary["stage"] = stage
        select(summary)
        write(out / "summary.json", summary)
        snapshot(out, args.mirror)

    def run(stage, arm=None, suffix=""):
        limit = screening_deadline if stage in ("gate", "screen") else deadline
        record = invoke(stage, arm, base, model, out, env, limit, suffix)
        results = summary["arms"][arm] if arm else summary
        results[stage + suffix] = record
        save(stage + suffix)
        return record["status"] == "passed"

    try:
        from scripts.colab_run import REVISION

        manifest = load(ROOT / "final-manifest.json")
        verify(base, manifest)
        write(out / "source.json", manifest)
        model = args.model_dir
        if not model:
            for directory in args.previous:
                metadata = directory / "results/model.json"
                if metadata.is_file() and (snapshot_path := load(metadata).get("snapshot")):
                    candidate = Path(snapshot_path)
                    if candidate.name == REVISION and candidate.is_dir():
                        model = str(candidate)
                        break
        model = model or checkpoint()
        path = Path(model)
        weights = {p.name: p.stat().st_size for p in path.glob("*.safetensors") if p.is_file()}
        if path.name != REVISION or not weights or not (path / "config.json").is_file():
            raise ValueError("Pinned checkpoint missing. Recover its Hugging Face snapshot first.")
        write(out / "model.json", {"model": MODEL, "revision": REVISION, "snapshot": model,
                                  "weights": weights, "precision": "float16"})
        index = path / "model.safetensors.index.json"
        if index.is_file() and set(load(index)["weight_map"].values()) - weights.keys():
            raise ValueError("Pinned checkpoint has missing safetensors shards")
        if not run("environment"):
            raise RuntimeError("Environment validation failed")
        for arm in ARMS:
            summary["arms"][arm] = {"flags": flags(arm)}
        summary["control_failed"] = not run("gate", "control")
        for arm in ARMS:
            if arm != "control":
                run("gate", arm)
        screened = [arm for arm in ARMS if summary["arms"][arm]["gate"]["status"] == "passed"
                    and run("screen", arm)]
        # Retain the control for full comparison even if its short screen failed.
        summary["screen_ranked"] = sorted(screened, key=lambda arm: screen_key(out, arm))
        finalists = [arm for arm in summary["screen_ranked"] if arm != "control"][:2]
        summary["finalists"] = ([] if summary["control_failed"] else ["control"]) + finalists
        # The official HF baseline was 24/50 on the same dev set in competition M2.
        # Recompute on this runtime when possible; keep the stronger of the two floors.
        run("reference")
        current_hf = load(out / "hf-dev.json")["accuracy"] if (out / "hf-dev.json").is_file() else None
        accuracy_floor = round(max(0.48, current_hf or 0) - ACCURACY_TOLERANCE, 3)
        summary["dev_accuracy_floor"] = accuracy_floor
        summary["dev_hf_accuracy"] = current_hf
        for arm in summary["finalists"]:
            if run("full", arm):
                try:
                    summary["full_results"].append(full_result(out, arm, accuracy_floor))
                except (ValueError, OSError) as exc:
                    summary["arms"][arm]["full"] = {"status": "failed", "error": str(exc)}
                save("full")
        summary["control_failed"] |= not any(r["arm"] == "control" for r in summary["full_results"])
        save("full-ranking")
        for arm in summary["finalists"]:
            row = next((r for r in summary["full_results"] if r["arm"] == arm), None)
            if row is None or deadline - time.monotonic() < TIMEOUT["full"] + 2 * TIMEOUT["profile"]:
                continue
            fresh, warm = row["phases"]["fresh"], row["phases"]["warm"]
            borderline = abs(fresh["ttft_p99_s"] - TTFT_LIMIT) <= 0.12
            variable = max(fresh["output_tok_s"], warm["output_tok_s"]) > (
                1.35 * min(fresh["output_tok_s"], warm["output_tok_s"])
            )
            if not (borderline or variable):
                continue
            row["stable"] = False
            if run("full", arm, "-repeat"):
                try:
                    repeat = full_result(out, arm, accuracy_floor, "-repeat")
                except (ValueError, OSError) as exc:
                    summary["arms"][arm]["full-repeat"] = {"status": "failed", "error": str(exc)}
                else:
                    summary["arms"][arm]["repeat_metrics"] = repeat
                    row["accuracy_pass"] &= repeat["accuracy_pass"]
                    row["ttft_pass"] &= repeat["ttft_pass"]
                    row["stable"] = True
            save("repeat")
        select(summary)
        best = next((r["arm"] for r in summary["ranked"] if r["arm"] != "control" and r.get("stable", True)
                     and r["accuracy_pass"]), None)
        for arm in ("control", best) if best else ("control",):
            if any(r["arm"] == arm for r in summary["ranked"]):
                run("profile", arm)
        summary["status"] = "complete" if summary["full_results"] else "incomplete"
    except BaseException:
        summary.update(status="failed", diagnostic=traceback.format_exc())
        raise
    finally:
        save("finished")
        print(out.parent / "miniinfer-final-results.zip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT)
    parser.add_argument("--previous", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--mirror", type=Path, help="Optional persistent results mirror")
    parser.add_argument("--minutes", type=int, default=55)
    parser.add_argument("--stage", choices=TIMEOUT)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if args.minutes < 1:
        parser.error("--minutes must be positive")
    if args.stage:
        worker(args.stage, args.arm, args.base, args.model_dir, args.output, args.suffix)
    else:
        suite(args)


if __name__ == "__main__":
    main()
