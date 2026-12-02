"""Supervised dual-T4 qualification and selection using the stock harness."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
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
from statistics import mean, median, stdev
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.o2_run import verify, write
from scripts.sprint_report import publish

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
URL = "http://127.0.0.1:8000"
TTFT_LIMIT = 1.5
ACCURACY_TOLERANCE = 0.04
STABLE = {"decode_kv": "view", "fused_norm": True, "fused_qkv": True, "fused_mlp": True}
ARMS = {
    "control": STABLE,
    "tp2": STABLE | {"tp2": True},
    "awq": STABLE | {"awq": True},
    "awq_tp2": STABLE | {"awq": True, "tp2": True},
    "graphs": STABLE | {"cuda_graphs": True},
    "tp2_graphs": STABLE | {"tp2": True, "cuda_graphs": True},
    "awq_graphs": STABLE | {"awq": True, "cuda_graphs": True},
    "awq_tp2_graphs": STABLE | {"awq": True, "tp2": True, "cuda_graphs": True},
    "routing": STABLE | {"work_aware": True},
    "awq_routing": STABLE | {"awq": True, "work_aware": True},
    "blaslt": STABLE | {"cublaslt": True},
}
V4 = os.environ.get("MINIINFER_SUITE") == "v4"
V4_ENV = {
    "control": {}, "stable": {}, "timing": {"MINIINFER_TIMING": "1"},
    "bucket": {"MINIINFER_GRAPH_BUCKETS": "1"}, "pad_head": {"MINIINFER_PAD_HEAD": "1"},
    "bucket_head": {"MINIINFER_GRAPH_BUCKETS": "1", "MINIINFER_PAD_HEAD": "1"},
    "marlin": {"MINIINFER_MARLIN": "1"},
    "marlin_bucket": {"MINIINFER_MARLIN": "1", "MINIINFER_GRAPH_BUCKETS": "1"},
}
if V4:
    ARMS = {name: STABLE | ({"awq": True} if name.startswith("marlin") else {})
            | ({"cuda_graphs": True} if "bucket" in name else {}) for name in V4_ENV}

AWQ_MODEL = MODEL + "-AWQ"
AWQ_REVISION = "3ecffa0ceb27851800f45519bab9c457a04405e1"
TIMEOUT = {"environment": 60, "download": 540, "awq_download": 420, "reference": 660,
           "awq_correctness": 480, "awq_bench": 300, "blas_bench": 120, "graph_probe": 240,
           "gate": 300, "screen": 175, "full": 450, "repro": 260, "profile": 180, "submission": 480,
           "diagnostics": 180}
if V4:
    TIMEOUT.update(graph_probe=360, head_probe=180, awq_bench=420, awq_correctness=660, dev_gate=160)

REPRO_RUNS = 3
PREVIOUS_TOK_S = 739.8


def flags(arm):
    result = []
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
               "--model-name", MODEL, "--devices", "cuda:0,cuda:1", *flags(arm)]
    with log_path.open("w") as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              env=dict(os.environ, MINIINFER_TOKEN_AUDIT="1")) as proc:
            try:
                for _ in range(100):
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
def capture_rows(bench, after_first=None):
    """Copy harness return values after its original asynchronous call."""
    calls = []
    original = bench._arun

    def record(coro):
        rows = original(coro)
        calls.append(rows)
        if len(calls) == 1 and after_first is not None:
            after_first()
        return rows

    bench._arun = record
    try:
        yield calls
    finally:
        bench._arun = original


def graph_measurement(arm, replicas, before):
    if ARMS[arm].get("cuda_graphs"):
        deltas = [r.get("graph_replay_steps", 0) - before.get(i, 0) for i, r in enumerate(replicas)]
        if any(r.get("graph_failure") for r in replicas) or not all(n > 0 for n in deltas):
            raise RuntimeError(f"Graph arm failed or did no timed replay on a worker: {deltas}")


def capture_metrics(bench, kr, workload, phase, dest, warmup, expected, arm, previous):
    import numpy as np

    count = 1 if ARMS[arm].get("tp2") else 2
    before = {i: r.get("graph_replay_steps", 0) for i, r in previous.items()}

    def after_warmup():
        before.update({i: r.get("graph_replay_steps", 0) for i, r in enumerate(kr.replica_metrics(URL, count))})

    phase_start = time.monotonic()
    with kr.collect_gpu_telemetry(dest / f"{phase}-gpu.csv"), capture_rows(bench, after_warmup if warmup else None) as calls:
        metrics = bench.run_workload(URL, MODEL, workload, concurrency=32, warmup=warmup)
    rows = calls[-1]
    replicas = kr.replica_metrics(URL, 1 if ARMS[arm].get("tp2") else 2)
    kr.check_completions(replicas, expected)
    if len(rows) != len(workload) or any(not row["out_tokens"] for row in rows):
        raise RuntimeError("Incomplete timed workload")
    for key, unit, scale in (("ttft", "s", 1), ("tpot", "ms", 1000), ("e2e", "s", 1)):
        for p in (50, 95, 99):
            metrics.setdefault(f"{key}_p{p}_{unit}",
                               float(np.percentile([row[key] for row in rows], p)) * scale)
    audit = []
    raw_audit = []
    next_previous = {}
    for i, replica in enumerate(replicas):
        sequence = replica.pop("token_audit")
        start = len(previous.get(i, {}).get("token_audit", []))
        audit.extend(sequence[start:])
        raw_audit.extend(replica.pop("raw_token_audit")[start:])
        delta = replica.get("output_tokens", 0) - previous.get(i, {}).get("output_tokens", 0)
        replica["phase_tok_s_including_warmup"] = delta / (time.monotonic() - phase_start)
        next_previous[i] = {"output_tokens": replica.get("output_tokens", 0), "token_audit": sequence, "graph_replay_steps": replica.get("graph_replay_steps", 0),
                            "graph_fallback_steps": replica.get("graph_fallback_steps", 0),
                            "completed": replica.get("completed", 0)}
    if len(audit) != len(workload) + warmup or len(raw_audit) != len(audit):
        raise RuntimeError("Incomplete token audit")
    write(dest / f"{phase}-token-audit.json", audit)
    write(dest / f"{phase}-raw-token-audit.json", raw_audit)
    replay = sum(replica.get("graph_replay_steps", 0) - previous.get(i, {}).get("graph_replay_steps", 0)
                 for i, replica in enumerate(replicas))
    fallback = sum(replica.get("graph_fallback_steps", 0) - previous.get(i, {}).get("graph_fallback_steps", 0)
                   for i, replica in enumerate(replicas))
    counts = [replica.get("completed", 0) - previous.get(i, {}).get("completed", 0)
              for i, replica in enumerate(replicas)]
    metrics.update(replicas=replicas, request_failures=0, graph_replay_steps=replay,
                   graph_fallback_steps=fallback, graph_hit_rate=replay / max(1, replay + fallback),
                   replica_utilization={str(i): count / max(1, sum(counts))
                                        for i, count in enumerate(counts)})
    write(dest / f"{phase}.json", metrics)
    graph_measurement(arm, replicas, before)
    write(dest / f"{phase}-requests.json", [
        {k: v for k, v in row.items() if k != "text"} |
        {"text_sha256": hashlib.sha256(row["text"].encode()).hexdigest()} for row in rows
    ])
    if any(count <= 0 for count in counts):
        raise RuntimeError("A replica served no requests in the timed phase")
    return next_previous


def run_benchmark(bench, kr, model, arm, dest, workload, dev, stage):
    from scripts.o2_run import score

    dest.mkdir(exist_ok=True)
    if stage == "screen":
        # First two original requests plus two concurrency waves across the stream.
        workload = workload[:2] + [workload[2 + i * (len(workload) - 2) // 62] for i in range(62)]
        phases = [("screen", 2)]
    else:
        phases = [("fresh", 2)] if stage == "repro" else [("fresh", 2), ("warm", 0)]
    expected = 0
    previous = {}
    with server(model, arm, dest / "server.log"):
        for phase, warmup in phases:
            expected += len(workload) + warmup
            previous = capture_metrics(bench, kr, workload, phase, dest, warmup, expected, arm, previous)
    if stage == "screen":
        return
    with server(model, arm, dest / "dev-server.log"):
        previous_audits = {}
        for idx, (phase, _) in enumerate(phases, 1):
            with capture_rows(bench) as calls:
                predictions = bench.run_answers(URL, MODEL, [row["question"] for row in dev])
            replicas = kr.replica_metrics(URL, 1 if ARMS[arm].get("tp2") else 2)
            kr.check_completions(replicas, idx * len(dev))
            audit, raw_audit = [], []
            for i, replica in enumerate(replicas):
                sequence = replica.get("token_audit", [])
                start = len(previous_audits.get(i, []))
                audit.extend(sequence[start:])
                raw_audit.extend(replica["raw_token_audit"][start:])
                previous_audits[i] = sequence
            if len(audit) != len(dev) or len(raw_audit) != len(dev):
                raise RuntimeError("Incomplete dev token audit")
            write(dest / f"dev-{phase}-token-audit.json", audit)
            write(dest / f"dev-{phase}-raw-token-audit.json", raw_audit)
            result = score(bench, dev, predictions)
            for row, raw in zip(result["rows"], calls[-1], strict=True):
                row["output_tokens"] = raw["out_tokens"]
                row["text_sha256"] = hashlib.sha256(raw["text"].encode()).hexdigest()
            if any(row["output_tokens"] <= 0 for row in result["rows"]):
                raise RuntimeError("Incomplete dev responses")
            write(dest / f"dev-{phase}.json", result)


def reference_dev(bench, model, dev, out):
    import torch
    from transformers import AutoModelForCausalLM

    from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
    from miniinfer.replicas import _token_digest
    from scripts.o2_run import score

    tokenizer = load_tokenizer(model)
    reference = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, local_files_only=True)
    reference = reference.to("cuda").eval()
    eos = stop_ids(model, tokenizer)
    predictions, audit = [], []
    with torch.inference_mode():
        for row in dev:
            messages = [{"role": "user", "content": row["question"] + "\n\n" + bench.EVAL_INSTRUCTION}]
            ids = torch.tensor([prompt_ids(tokenizer, messages)], device="cuda")
            out_ids = reference.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False,
                max_new_tokens=320, pad_token_id=tokenizer.eos_token_id, eos_token_id=list(eos),
            )[0, ids.shape[1]:]
            audit.append([_token_digest(ids[0].tolist()), 320, out_ids.tolist()])
            text = tokenizer.decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            predictions.append(bench.last_number(text) or "")
    result = score(bench, dev, predictions)
    write(out / "hf-dev-raw-token-audit.json", audit)
    for row, (prompt, _, tokens) in zip(result["rows"], audit, strict=True):
        row.update(prompt_hash=prompt, output_tokens=len(tokens))
    write(out / "hf-dev.json", result)


def check_stream(bench, kr, model, arm, dest):
    from miniinfer.chat import load_tokenizer, stop_ids
    from miniinfer.replicas import _Decoding

    tokenizer = load_tokenizer(model)
    eos = stop_ids(model, tokenizer)
    text = "café 東京 🧩 ሰላም"
    ids = tokenizer.encode(text, add_special_tokens=False)
    state = _Decoding()
    chunks = [state.event(tokenizer, token, None, eos).text for token in ids]
    end = state.event(tokenizer, next(iter(eos)), "stop", eos)
    if "".join(chunks) + end.text != text or end.completion_tokens != len(ids) + 1:
        raise ValueError("Unicode streaming fixture or EOS accounting failed")
    messages = [{"role": "user", "content": "Repeat exactly: " + text}]
    with server(model, arm, dest / "stream-server.log"):
        row = bench._arun(bench._run(URL, MODEL, [{"messages": messages, "max_tokens": 24}], 1, None))[0]
        replicas = kr.replica_metrics(URL, 2)
        kr.check_completions(replicas, 1)
        (audit,) = [entry for replica in replicas for entry in replica["raw_token_audit"]]
        decoded = tokenizer.decode(audit[2], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if decoded != row["text"] or row["out_tokens"] != len(audit[2]) or audit[1] != 24:
            raise ValueError("Dual-replica SSE text or usage diverged from the raw token audit")
    write(dest / "unicode-stream.json", {"raw_token_audit": audit, "chunks": chunks, "response": row})


def worker(stage, arm, base, model, out, suffix):
    import bench

    from miniinfer.hardware import hardware_info
    from scripts import colab_run as colab
    from scripts import kaggle_run as kr

    if stage == "environment":
        colab.OUT = out
        colab.check_port()
        hardware = hardware_info()
        devices = hardware["cuda_devices"]
        if len(devices) != 2 or any(device["capability"] != [7, 5] or "T4" not in device["name"]
                                    for device in devices):
            raise RuntimeError(f"Expected two Tesla T4 devices (SM 7.5), found {devices}")
        topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True)
        hardware["topology"] = topology.stdout
        write(out / "environment.json", hardware)
        write(out / "packages.json", {key: importlib.metadata.version(key) for key in
                                      ("torch", "transformers", "safetensors", "fastapi", "uvicorn",
                                       "huggingface-hub", "httpx", "numpy", "pytest")})
        return
    if stage in ("download", "awq_download"):
        quantized = stage == "awq_download"
        from scripts.colab_run import REVISION
        path = Path(checkpoint(AWQ_MODEL if quantized else MODEL, AWQ_REVISION if quantized else REVISION))
        write(out / ("awq-model.json" if quantized else "model.json"), {
            "model": AWQ_MODEL if quantized else MODEL, "revision": AWQ_REVISION if quantized else REVISION,
            "snapshot": str(path), "weights": {p.name: p.stat().st_size for p in path.glob("*.safetensors")}})
        if path.name != (AWQ_REVISION if quantized else REVISION) or not list(path.glob("*.safetensors")):
            raise RuntimeError("Missing pinned checkpoint")
        return
    if stage == "head_probe":
        subprocess.run([sys.executable, "-m", "scripts.head_probe", "--model", model,
                        "--out", str(out / "head-probe.json")], check=True)
        return
    if stage in ("awq_bench", "blas_bench", "graph_probe"):
        command = {"awq_bench": ["scripts.bench_awq", "--model", model, "--output", str(out / "awq-bench.json")],
                   "blas_bench": ["scripts.bench_blas", "--model", model, "--out", str(out / "blas-bench.json")],
                   "graph_probe": ["scripts.graph_diagnostics", "--model", model, "--out", str(out / "graph-attention.json")]}
        if V4 and stage == "awq_bench":
            command[stage] += ["--warmups", "2", "--samples", "3", "--repeats", "2"]
        subprocess.run([sys.executable, "-m", *command[stage]], check=True)
        if stage == "graph_probe" and load(out / "graph-attention.json")["status"] != "pass":
            raise ValueError("Graph numerical diagnostic failed")
        if stage != "graph_probe":
            path = out / ("awq-bench.json" if stage == "awq_bench" else "blas-bench.json")
            speed = load(path)["decode_speedup"]
            if not math.isfinite(speed) or speed <= (1.05 if V4 else 1.0):
                raise ValueError(f"Measured projection speedup {speed} did not exceed 1")
        return
    if stage == "awq_correctness":
        colab.OUT = kr.OUT = out
        colab.gpu_test(kr, "awq-correctness", ["tests/test_awq_gpu.py", *(["tests/test_marlin_layout.py"] if V4 else []), "-k", "not graph"],
                       dict(os.environ, MINIINFER_AWQ_MODEL=model))
        return
    if stage == "gate":
        if V4 and arm not in ("timing", "marlin", "marlin_bucket"):
            check_stream(bench, kr, model, arm, out / arm)
        colab.OUT = kr.OUT = out / arm
        test_env = dict(os.environ, MINIINFER_FINAL_MODEL=model, MINIINFER_MODEL_PATH=model,
                        MINIINFER_AWQ_MODEL=model, MINIINFER_FINAL_OPTIONS=json.dumps(ARMS[arm]),
                        MINIINFER_FINAL_CONTROL=str(out / "control/gate.pt"),
                        MINIINFER_FINAL_GATE=str(out / arm / "gate.pt"),
                        O2_PARITY_REPORT=str(out / arm / "component.json"),
                        O1_PARITY_REPORT=str(out / arm / "o1-parity.json"))
        if ARMS[arm].get("tp2"):
            colab.gpu_test(kr, "tp2", ["tests/test_tp2.py", "-k", "tp2_checkpoint"], test_env)
            return
        if ARMS[arm].get("awq"):
            if ARMS[arm].get("cuda_graphs"):
                colab.gpu_test(kr, "awq-graph", ["tests/test_awq_gpu.py", "-k", "graph"], test_env)
            colab.gpu_test(kr, "awq-serving", ["tests/test_awq_serving.py"], test_env)
            if V4:
                check_stream(bench, kr, model, arm, out / arm)
            return
        if ARMS[arm].get("cuda_graphs"):
            colab.gpu_test(kr, "graph", ["tests/test_o2_graph_parity.py", "-k", "graph_replay"], test_env)
        colab.gpu_test(kr, "candidate", ["tests/test_final_gpu.py"], test_env)
        if arm == "control":
            colab.gpu_test(kr, "o1", ["tests/test_o1_parity.py"], test_env)
        if arm == "control":
            colab.gpu_test(kr, "projection", ["tests/test_o2_graph_parity.py", "-k", "fused_"], test_env)
        return
    if stage == "diagnostics":
        dest = out / arm / "diagnostics"
        dest.mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-m", "scripts.sprint_diagnostics", "--model-dir", model,
                        "--output", str(dest)], check=True)
        return
    if stage == "profile":
        from scripts.o2_run import trace_stats

        dest = out / arm / "profile"
        dest.mkdir()
        with kr.collect_gpu_telemetry(dest / "gpu.csv"):
            if ARMS[arm].get("tp2"):
                subprocess.run([sys.executable, "-m", "scripts.tp_launch", "scripts.profile_cuda", "--model-dir", model,
                                "--output", str(dest), "--trace", "--batches", "8", *flags(arm)], check=True)
                write(dest / "trace-summary.json", trace_stats(dest / "rank0/decode-trace.json"))
                return
            subprocess.run([sys.executable, "scripts/profile_cuda.py", "--model-dir", model,
                            "--output", str(dest), "--batches", "8", "--trace", *flags(arm)], check=True)
        write(dest / "trace-summary.json", trace_stats(dest / "decode-trace.json"))
        return

    workload = bench.load_jsonl(base / "data/workload.jsonl")
    with (base / "data/dev.csv").open() as file:
        dev = list(csv.DictReader(file))
    if len(workload) != 300 or len(dev) != 50:
        raise ValueError("Competition data cardinality mismatch")
    if stage == "dev_gate":
        dest = out / arm
        with server(model, arm, dest / "dev-gate-server.log"):
            predictions = bench.run_answers(URL, MODEL, [row["question"] for row in dev])
            replicas = kr.replica_metrics(URL, 2)
            kr.check_completions(replicas, len(dev))
            from scripts.o2_run import score
            grade = score(bench, dev, predictions)
            write(dest / "dev-gate.json", grade)
            write(dest / "dev-gate-raw-token-audit.json", [r["raw_token_audit"] for r in replicas])
            if len(predictions) != 50 or grade["accuracy"] < .44:
                raise ValueError("Packed checkpoint dev gate failed")
    elif stage == "reference":
        reference_dev(bench, model, dev, out)
    elif stage == "submission":
        test = list(csv.DictReader((base / "data/test.csv").open()))
        if len(test) != 200 or not {"id", "question"} <= set(test[0]):
            raise ValueError("Competition test.csv does not match the 200-row starter schema")
        dest = out / arm
        with server(model, arm, dest / "submission-server.log"):
            before = {}
            count = 1 if ARMS[arm].get("tp2") else 2

            def after_warmup():
                before.update({i: r.get("graph_replay_steps", 0) for i, r in enumerate(kr.replica_metrics(URL, count))})

            with kr.collect_gpu_telemetry(dest / "submission-gpu.csv"), capture_rows(bench, after_warmup) as calls:
                measured = bench.run_workload(URL, MODEL, workload, concurrency=32, warmup=2)
            replicas = kr.replica_metrics(URL, 1 if ARMS[arm].get("tp2") else 2)
            graph_measurement(arm, replicas, before)
            kr.check_completions(replicas, len(workload) + 2)
            if (len(calls[-1]) != len(workload) or any(r["out_tokens"] <= 0 for r in calls[-1])
                    or not (0 < measured["ttft_p99_s"] <= TTFT_LIMIT)
                    or not (0 < measured["output_tok_s"] < math.inf)
                    or any(r.get("failure") or r.get("completed", 0) <= 0 for r in replicas)):
                raise RuntimeError("Submission workload failed the original timing gate")
            with capture_rows(bench) as answer_calls:
                answers = bench.run_answers(URL, MODEL, [row["question"] for row in test])
            if (len(answers) != len(test) or any(not answer.strip() for answer in answers)
                    or any(r["out_tokens"] <= 0 for r in answer_calls[-1])):
                raise RuntimeError("Incomplete test responses")
            kr.check_completions(kr.replica_metrics(URL, 1 if ARMS[arm].get("tp2") else 2), len(workload) + 2 + len(test))
        with (dest / "submission.tmp").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("id", "answer", "tok_s", "ttft_p99_s"))
            writer.writeheader()
            writer.writerows({"id": row["id"], "answer": answer,
                              "tok_s": measured["output_tok_s"], "ttft_p99_s": measured["ttft_p99_s"]}
                             for row, answer in zip(test, answers, strict=True))
        (dest / "submission.tmp").replace(dest / "submission.csv")
        write(dest / "submission-metrics.json", {"metrics": measured, "rows": len(answers),
              "workload": "original", "request_failures": 0, "replicas": replicas})
    else:
        phase = stage + suffix
        run_benchmark(bench, kr, model, arm, out / arm / phase, workload, dev, stage)


def screen_key(out, arm):
    row = load(out / arm / "screen/screen.json")
    ttft = row["ttft_p99_s"]
    return (ttft > TTFT_LIMIT, max(0, ttft - TTFT_LIMIT), -row["output_tok_s"],
            ttft > 1.3, ttft, row["peak_vram_mib"])


def first_divergence(reference, actual):
    for index, (left, right) in enumerate(zip(reference, actual)):
        if left != right:
            return {"index": index, "reference": left, "actual": right}
    end = min(len(reference), len(actual))
    if len(reference) != len(actual):
        return {"index": end, "reference": reference[end] if end < len(reference) else None,
                "actual": actual[end] if end < len(actual) else None}
    return None


def compare_dev_tokens(out, dest, phase, hf, grade):
    audit = f"dev-{phase}-raw-token-audit.json"

    def by_prompt(path):
        rows = load(path)
        indexed = {(prompt, limit): tokens for prompt, limit, tokens in rows}
        if len(rows) != 50 or len(indexed) != len(rows) or any(not tokens for tokens in indexed.values()):
            raise ValueError(f"Missing or ambiguous dev token audit in {path.name}")
        return indexed

    reference = by_prompt(out / "hf-dev-raw-token-audit.json")
    control = by_prompt(out / "control/full" / audit)
    observed = by_prompt(dest / audit)
    expected = {(r["prompt_hash"], 320) for r in hf}
    if not reference.keys() == control.keys() == observed.keys() == expected:
        raise ValueError(f"Dev prompt hash or generation limit differs from the pinned HF reference for {phase}")
    result = []
    for teacher, candidate in zip(hf, grade["rows"], strict=True):
        key = teacher["prompt_hash"], 320
        actual = observed[key]
        if len(actual) != candidate["output_tokens"] or len(reference[key]) != teacher["output_tokens"]:
            raise ValueError(f"Dev token audit length mismatch for {candidate['id']}")
        result.append({"id": candidate["id"], "prompt_hash": key[0], "limit": key[1],
                       "output_tokens": len(actual), "hf_tokens": len(reference[key]),
                       "control_tokens": len(control[key]), "hf_first_divergence": first_divergence(reference[key], actual),
                       "control_first_divergence": first_divergence(control[key], actual)})
    write(dest / f"dev-{phase}-divergence.json", result)
    return sum(r["hf_first_divergence"] is None for r in result)


def full_result(out, arm, accuracy_floor, suffix=""):
    stage = "repro" if suffix else "full"
    dest = out / arm / (stage + suffix)
    phases = {}
    hf = load(out / "hf-dev.json")["rows"]
    for phase in (("fresh",) if suffix else ("fresh", "warm")):
        timings = load(dest / f"{phase}.json")
        phases[phase] = row = {key: value for key, value in timings.items() if key != "replicas"}
        grade = load(dest / f"dev-{phase}.json")
        row["accuracy"] = grade["accuracy"]
        if (row["requests"] != 300 or row["concurrency"] != 32 or row["request_failures"] != 0
                or len(grade["rows"]) != 50 or len(hf) != 50
                or [r["id"] for r in hf] != [r["id"] for r in grade["rows"]]):
            raise ValueError(f"Incomplete harness evidence for {arm}/{phase}")
        if any(not math.isfinite(row[k]) or row[k] <= 0
               for k in ("ttft_p99_s", "output_tok_s", "peak_vram_mib")):
            raise ValueError(f"Invalid timing or memory evidence for {arm}/{phase}")
        row["dev_exact_token_sequences_matching_hf"] = compare_dev_tokens(out, dest, phase, hf, grade)
        row["hf_prediction_matches"] = sum(
            r["prediction"] == ref["prediction"] for r, ref in zip(grade["rows"], hf, strict=True)
        )
        for kind, count in ((phase, 302 if phase == "fresh" else 300), (f"dev-{phase}", 50)):
            name = f"{kind}-token-audit.json"
            expected = Counter(map(tuple, load(out / "control/full" / name)))
            actual = Counter(map(tuple, load(dest / name)))
            prompts = Counter()
            for (prompt, limit, _), n in expected.items():
                prompts[prompt, limit] += n
            observed = Counter()
            for (prompt, limit, _), n in actual.items():
                observed[prompt, limit] += n
            if actual.total() != count or prompts != observed:
                raise ValueError(f"Prompt or generation limit mismatch for {arm}/{kind}")
            row[f"{kind}_exact_token_sequences_matching_control"] = (expected & actual).total()
    return {
        "arm": arm, "flags": flags(arm), "phases": phases,
        "accuracy_pass": all(r["accuracy"] >= accuracy_floor for r in phases.values()),
        "ttft_pass": all(r["ttft_p99_s"] <= TTFT_LIMIT for r in phases.values()),
        "repeat": suffix or None,
    }


def verify_submission(base, dest):
    measured = load(dest / "submission-metrics.json")
    metrics = measured["metrics"]
    with (base / "data/test.csv").open() as file:
        expected = [row["id"] for row in csv.DictReader(file)]
    with (dest / "submission.csv").open() as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if (reader.fieldnames != ["id", "answer", "tok_s", "ttft_p99_s"]
            or len(set(expected)) != 200 or len(rows) != 200 or [r["id"] for r in rows] != expected
            or measured["rows"] != 200 or measured["request_failures"] != 0
            or metrics["requests"] != 300 or metrics["concurrency"] != 32
            or not (0 < metrics["ttft_p99_s"] <= TTFT_LIMIT) or not (0 < metrics["output_tok_s"] < math.inf)
            or any(not r["answer"].strip() or float(r["tok_s"]) != metrics["output_tok_s"]
                   or float(r["ttft_p99_s"]) != metrics["ttft_p99_s"] for r in rows)):
        raise ValueError("Submission rows or timing fields differ from the official workload evidence")
    return metrics


def full_key(row):
    fresh = row["phases"]["fresh"]
    return (not row["accuracy_pass"], not row["ttft_pass"], -fresh["output_tok_s"],
            fresh["ttft_p99_s"] > 1.3, fresh["ttft_p99_s"], fresh["peak_vram_mib"])


def select(summary):
    ranked = sorted(summary["full_results"], key=full_key)
    summary["ranked"] = ranked
    eligible = [r for r in ranked if not summary.get("control_failed", True)
                and r["accuracy_pass"] and r["ttft_pass"] and r.get("reproducible")
                and r.get("submission_verified")]
    if eligible:
        fastest = max(r["measured_submission"]["output_tok_s"] for r in eligible)
        if V4:
            eligible.sort(key=lambda r: -r["measured_submission"]["output_tok_s"])
        else:
            eligible.sort(key=lambda r: (r["measured_submission"]["output_tok_s"] < fastest * 0.995,
                                     r["repro_statistics"]["ttft_p99_s"]["max"] >= 1.3,
                                     -r["measured_submission"]["output_tok_s"]))
    summary["recommendation"] = eligible[0]["arm"] if eligible else None
    summary["best_available_tradeoff"] = ranked[0]["arm"] if ranked else None
    summary["qualification"] = (
        "Dual-T4 full, fresh-process repeats and submission pass measured gates. Hidden accuracy is unverified."
        if eligible else "No configuration has completed qualification and submission."
    )


def checkpoint(repo, revision):
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])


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
    # Protect the independent fresh processes and test generation before spending time on screens.
    submission_deadline = deadline - 60
    reproduction_deadline = submission_deadline - TIMEOUT["submission"]
    full_deadline = reproduction_deadline - REPRO_RUNS * TIMEOUT["repro"]
    screening_deadline = full_deadline - 4 * TIMEOUT["full"]
    model = args.model_dir or ""
    quantized_model = ""

    def save(stage):
        summary["stage"] = stage
        select(summary)
        write(out / "summary.json", summary)
        publish(out, summary)
        snapshot(out, args.mirror)

    def run(stage, arm=None, suffix=""):
        limit = {"gate": screening_deadline, "screen": screening_deadline, "reference": screening_deadline,
                 "diagnostics": deadline, "full": full_deadline, "repro": reproduction_deadline,
                 "submission": submission_deadline}.get(stage, deadline)
        stage_start = time.monotonic()
        if stage in ("awq_correctness", "awq_bench", "graph_probe", "blas_bench", "awq_download", "download"):
            limit = screening_deadline
        path = quantized_model if ARMS.get(arm, {}).get("awq") or stage in ("awq_correctness", "awq_bench") else model
        worker_env = dict(env, MAX_JOBS="1", TORCH_CUDA_ARCH_LIST="7.5")
        if V4:
            worker_env.update(V4_ENV.get(arm, {}))
            if arm == "stable":
                worker_env["PYTHONPATH"] = str(ROOT / "stable/src") + os.pathsep + env["PYTHONPATH"]
            if stage in ("awq_correctness", "awq_bench"):
                worker_env.update(MINIINFER_MARLIN="1", MINIINFER_AWQ_AUDIT=str(out / "awq-margins.json"))
            if stage == "graph_probe":
                worker_env["MINIINFER_GRAPH_BUCKETS"] = "1"
            if stage == "head_probe":
                worker_env["MINIINFER_PAD_HEAD"] = "1"
            if stage in ("head_probe", "dev_gate"):
                limit = screening_deadline
        if stage in ("download", "awq_download"):
            worker_env["HF_HUB_OFFLINE"] = "0"
        record = invoke(stage, arm, base, path, out, worker_env, limit, suffix)
        record.update(stage=stage, arm=arm, suffix=suffix, elapsed_s=round(time.monotonic() - stage_start, 2))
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
        model = model or ""
        if not run("environment"):
            raise RuntimeError("Environment validation failed")
        if not model:
            if not run("download"):
                raise RuntimeError("Pinned FP16 download failed")
            model = load(out / "model.json")["snapshot"]
        path = Path(model)
        weights = {p.name: p.stat().st_size for p in path.glob("*.safetensors") if p.is_file()}
        if path.name != REVISION or not weights or min(weights.values()) <= 0 or not (path / "config.json").is_file():
            raise ValueError("Pinned checkpoint missing. Recover its Hugging Face snapshot first.")
        write(out / "model.json", {"model": MODEL, "revision": REVISION, "snapshot": model,
                                  "weights": weights, "precision": "float16"})
        if V4:
            digests = {}
            for shard in sorted(path.glob("*.safetensors")):
                with shard.open("rb") as f:
                    digests[shard.name] = hashlib.file_digest(f, "sha256").hexdigest()
            write(out / "fp16-weights-sha256.json", digests)
        index = path / "model.safetensors.index.json"
        if index.is_file() and set(load(index)["weight_map"].values()) - weights.keys():
            raise ValueError("Pinned checkpoint has missing safetensors shards")
        for arm in ARMS:
            summary["arms"][arm] = {"flags": flags(arm), "environment": V4_ENV.get(arm, {}) if V4 else {}}
        summary["control_failed"] = not run("gate", "control")
        if summary["control_failed"]:
            raise RuntimeError("Stable control failed correctness validation")

        if not run("reference"):
            raise RuntimeError("Pinned reference dev evaluation failed")
        current_hf = load(out / "hf-dev.json")["accuracy"]
        accuracy_floor = 0.44 if V4 else round(max(0.48, current_hf) - ACCURACY_TOLERANCE, 3)
        summary.update(dev_accuracy_floor=accuracy_floor, dev_hf_accuracy=current_hf)
        # Independent eligibility: a slow replica AWQ kernel can still benefit from the TP2 shard shapes.
        awq_ok = run("awq_download")
        if awq_ok:
            quantized_model = load(out / "awq-model.json")["snapshot"]
            awq_ok = run("awq_correctness")
        awq_fast = awq_ok and run("awq_bench")
        graph_ok = run("graph_probe")
        head_fast = run("head_probe") if V4 else False
        blas_fast = False if V4 else run("blas_bench")
        screened = []
        gated = set()
        for arm, config in ARMS.items():
            reason = None
            if V4 and arm == "bucket_head" and not {"bucket", "pad_head"}.issubset(screened):
                reason = "Independent graph and vocabulary screens required"
            elif V4 and arm == "bucket_head" and not load(out / "head-probe.json")["gates"]["capture"]["passed"]:
                reason = "Padded vocabulary graph replay failed"
            elif V4 and arm == "pad_head" and not head_fast:
                reason = "Vocabulary numerical or performance gate failed"
            elif V4 and arm == "marlin_bucket" and not {"bucket", "marlin"}.issubset(screened):
                reason = "Independent Marlin and graph screens required"
            elif config.get("awq") and not awq_ok:
                reason = "AWQ checkpoint or packed numerical gate failed"
            elif config.get("awq") and not config.get("tp2") and not awq_fast:
                reason = "Packed replica projection benchmark did not qualify"
            elif config.get("cuda_graphs") and not graph_ok:
                reason = "Graph diagnostic failed"
            elif config.get("cublaslt") and not blas_fast:
                reason = "cuBLASLt projection benchmark did not qualify"
            elif config.get("tp2") and arm != "tp2" and "tp2" not in gated:
                reason = "FP16 TP2 correctness failed"
            elif arm == "awq_tp2_graphs" and "awq_tp2" not in gated:
                reason = "Packed TP2 eager correctness failed"
            if reason:
                summary["arms"][arm]["rejection"] = reason
                continue
            if arm != "control" and not run("gate", arm):
                summary["arms"][arm]["rejection"] = "Candidate correctness gate failed"
                continue
            if V4 and config.get("awq") and not run("dev_gate", arm):
                summary["arms"][arm]["rejection"] = "Packed dev accuracy gate failed"
                continue
            gated.add(arm)
            if run("screen", arm):
                if screen_key(out, arm)[0]:
                    summary["arms"][arm]["rejection"] = "Screen p99 exceeded the latency guard"
                else:
                    screened.append(arm)
        summary["screen_ranked"] = sorted(screened, key=lambda arm: screen_key(out, arm))
        finalists = [arm for arm in summary["screen_ranked"] if arm != "control"][:3]
        if V4:
            arms = summary["arms"]
            if all(arms[name].get("screen", {}).get("status") == "passed" for name in ("control", "timing")):
                speeds = [load(out / name / "screen/screen.json")["output_tok_s"] for name in ("control", "timing")]
                write(out / "instrumentation-overhead.json", {"control_tok_s": speeds[0], "timed_tok_s": speeds[1],
                      "relative_throughput_change": speeds[1] / speeds[0] - 1, "requests": 64,
                      "design": "two fresh processes, one screen each; includes run variance"})
            finalists = [a for a in summary["screen_ranked"] if a not in ("control", "stable", "timing")]
            finalists = (["stable"] if "stable" in gated else []) + finalists[:2]
        summary["finalists"] = ["control", *finalists]

        def evaluate(arm, suffix=""):
            stage = "repro" if suffix else "full"
            if run(stage, arm, suffix):
                try:
                    return full_result(out, arm, accuracy_floor, suffix)
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    summary["arms"][arm][stage + suffix].update(status="failed", error=str(exc))
            return None

        for arm in summary["finalists"]:
            result = evaluate(arm)
            if result:
                summary["full_results"].append(result)
            if arm == "control" and not result:
                summary["control_failed"] = True
                raise RuntimeError("Stable control full workload or evidence failed")
            save("full-ranking")
        select(summary)
        for row in (summary["ranked"] if V4 else sorted(summary["ranked"], key=lambda r: r["arm"] != "control")):
            if not row["accuracy_pass"] or not row["ttft_pass"]:
                continue
            arm = row["arm"]
            repeats = []
            row["repeats"] = repeats
            for index in range(REPRO_RUNS):
                repeat = evaluate(arm, f"-{index + 1}")
                if repeat:
                    repeats.append(repeat)
                if not repeat or not repeat["ttft_pass"] or not repeat["accuracy_pass"]:
                    break
            row["reproducible"] = (len(repeats) == REPRO_RUNS and all(
                r["ttft_pass"] and r["accuracy_pass"] for r in repeats
            ))
            if row["reproducible"]:
                row["repro_statistics"] = {}
                for metric in ("output_tok_s", "ttft_p99_s", "accuracy", "peak_vram_mib"):
                    values = [r["phases"]["fresh"][metric] for r in repeats]
                    row["repro_statistics"][metric] = {
                        "mean": mean(values), "median": median(values), "min": min(values),
                        "max": max(values), "sample_stdev": stdev(values),
                    }
                row["median_repro_tok_s"] = row["repro_statistics"]["output_tok_s"]["median"]
                row["median_above_739_8"] = row["median_repro_tok_s"] > PREVIOUS_TOK_S
                if run("submission", arm):
                    try:
                        measured = verify_submission(base, out / arm)
                    except (ValueError, OSError, TypeError, KeyError) as exc:
                        summary["arms"][arm]["submission"].update(status="failed", error=str(exc))
                        save("submission-validation")
                        continue
                    row["submission_verified"] = True
                    row["measured_submission"] = measured
                    select(summary)
                    winner = summary["recommendation"]
                    selected = next(r for r in summary["ranked"] if r["arm"] == winner)
                    actual = selected["measured_submission"]
                    shutil.copyfile(out / winner / "submission.csv", out / "submission.csv")
                    summary["winning_configuration"] = {
                        "arm": winner, "flags": flags(winner), "submission_tok_s": actual["output_tok_s"],
                        "submission_above_739_8": actual["output_tok_s"] > PREVIOUS_TOK_S,
                    }
                    save("submission-verified")
                    if reproduction_deadline - time.monotonic() < REPRO_RUNS * TIMEOUT["repro"]:
                        break
            save("repeat")
        select(summary)
        winner = summary["recommendation"]
        if not winner:
            summary["winning_configuration"] = None
        if winner:
            shutil.copyfile(out / "submission.csv", out.parent / "submission.csv")
        for arm in dict.fromkeys(("control", winner)):
            if arm and deadline - time.monotonic() > TIMEOUT["profile"] + 30:
                run("profile", arm)
        if deadline - time.monotonic() > TIMEOUT["diagnostics"] + 30:
            run("diagnostics", "control")
        if V4:
            actual = (summary.get("winning_configuration") or {}).get("submission_tok_s", 0)
            summary["deployment"] = winner if actual > 654.5 else "stable-t4-654.5"
        summary["status"] = "complete" if winner else "unqualified"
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
    parser.add_argument("--minutes", type=int, default=120)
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
