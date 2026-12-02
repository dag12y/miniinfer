"""Run inside the bundled Kaggle notebook. Preserve the stock benchmark and record provenance."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = Path("/kaggle/working/miniinfer-results")


def save(name, data):
    target = OUT / name
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(target)


def check(args, name, env=None):
    with (OUT / f"{name}.log").open("w") as log:
        result = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    tail = (OUT / f"{name}.log").read_text()[-4000:]
    print(name, tail, flush=True)
    if result.returncode:
        raise RuntimeError(f"{name} exited with {result.returncode}")


def replica_metrics(url, expected):
    response = httpx.get(url + "/metrics", timeout=60)
    response.raise_for_status()
    replicas = response.json()["replicas"]
    if len(replicas) != expected or any(not replica["ready"] for replica in replicas):
        raise RuntimeError("A requested replica is unavailable")
    return replicas


def check_completions(replicas, expected):
    completed = sum(r.get("completed", 0) for r in replicas)
    if completed != expected or any(r.get("cancelled", 0) or r["active"] for r in replicas):
        raise RuntimeError(f"Replica completion audit failed: expected {expected}, completed {completed}")


@contextmanager
def collect_gpu_telemetry(path):
    with path.open("w") as log:
        poller = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.memory",
                "--format=csv",
                "--loop-ms=1000",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            yield
        finally:
            poller.terminate()
            poller.wait()


def run_trial(bench, model_dir, sha, workload, dev, devices, concurrency, replay, env):
    replica_count = len(devices.split(","))
    label = f"replicas-{replica_count}-c{concurrency}"
    command = [
        sys.executable,
        "-m",
        "miniinfer.cli",
        "serve",
        "--model-dir",
        model_dir,
        "--devices",
        devices,
        "--model-name",
        MODEL,
    ]
    url = "http://127.0.0.1:8000"
    proc = bench.start_server(shlex.join(command), log=str(OUT / f"{label}-server.log"), env=env)
    try:
        with collect_gpu_telemetry(OUT / f"{label}-gpu.csv"):
            # Preserve the starter's two real warmup requests and its timed call.
            result = bench.run_workload(url, MODEL, workload, concurrency=concurrency)
        expected = len(workload) + 2
        replicas = replica_metrics(url, replica_count)
        check_completions(replicas, expected)
        result.update(
            status="completed",
            request_failures=0,
            model_revision=sha,
            command=command,
            workload="original",
            phase="fresh-server/starter-warmup",
            replicas=replicas,
        )
        save(f"{label}-fresh.json", result)
        if replay:
            warm = bench.run_workload(url, MODEL, workload, concurrency=concurrency, warmup=0)
            expected += len(workload)
            check_completions(replica_metrics(url, replica_count), expected)
            save(f"{label}-replay.json", warm)
        if concurrency == 32:
            pred = bench.run_answers(url, MODEL, [r["question"] for r in dev])
            check_completions(replica_metrics(url, replica_count), expected + len(dev))
            if len(pred) != len(dev):
                raise RuntimeError("Development answer count mismatch")
            save(
                f"{label}-dev.json",
                {"accuracy": bench.agreement(pred, [r["answer"] for r in dev]), "requests": len(pred)},
            )
    finally:
        bench.stop_server(proc)


def main(mode, revision, model_dir):
    import bench
    import torch
    from huggingface_hub import HfApi, snapshot_download

    from miniinfer.hardware import hardware_info

    OUT.mkdir(exist_ok=True, parents=True)
    save("source.json", json.loads((ROOT / "source-manifest.json").read_text()))
    hw = hardware_info()
    save("environment.json", hw)
    if len(hw["cuda_devices"]) != 2 or any(
        d["capability"] != [7, 5] or "T4" not in d["name"] for d in hw["cuda_devices"]
    ):
        raise RuntimeError(f"Expected two T4 GPUs, got {hw['cuda_devices']}")
    check(["nvidia-smi"], "nvidia-smi")
    save(
        "packages.json",
        {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
    )
    env = dict(
        os.environ, OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
    )
    check(
        [sys.executable, "-m", "pytest", "-q", "-m", "not integration"],
        "tiny-cpu",
        dict(env, CUDA_VISIBLE_DEVICES=""),
    )

    def require_gpu_tests(name, *selection, environment):
        junit = OUT / f"{name}.xml"
        check([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}", *selection], name, environment)
        cases = ET.parse(junit).findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            raise RuntimeError(f"Expected every selected GPU test to execute in {name}")

    require_gpu_tests("tiny-gpu", "-m", "gpu and not integration", environment=env)
    if model_dir is None:
        sha = HfApi().model_info(MODEL, revision=revision).sha
        model_dir = snapshot_download(
            MODEL, revision=sha, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
        )
    else:
        sha = None  # An attached directory need not be an HF snapshot.
    model_dir = str(Path(model_dir).resolve())
    save(
        "model.json",
        dict(
            model=MODEL,
            revision=sha,
            model_dir=model_dir,
            requested_revision=revision,
            weights={p.name: p.stat().st_size for p in Path(model_dir).glob("*.safetensors")},
        ),
    )
    require_gpu_tests(
        "full-gpu-parity",
        "tests/test_real_model.py",
        environment=dict(
            env, MINIINFER_MODEL_PATH=model_dir, MINIINFER_PARITY_REPORT=str(OUT / "agreement.json")
        ),
    )
    if mode == "validate":
        return
    data = bench.find_data_dir()
    workload = bench.load_jsonl(data / "workload.jsonl")
    with (data / "dev.csv").open() as f:
        dev = list(csv.DictReader(f))
    if len(workload) != 300 or len(dev) != 50:
        raise ValueError("Competition data cardinality mismatch")
    save(
        "workload.json",
        {n: hashlib.sha256((data / n).read_bytes()).hexdigest() for n in ("workload.jsonl", "dev.csv")},
    )
    for devices in ("cuda:0,cuda:1", "cuda:0"):
        levels = [32] if mode == "competition" else [32, 1, 4, 8, 16]
        for concurrency in levels:
            run_trial(bench, model_dir, sha, workload, dev, devices, concurrency, mode == "matrix", env)
    torch.cuda.empty_cache()
    check(
        [
            sys.executable,
            "scripts/profile_cuda.py",
            "--model-dir",
            model_dir,
            "--output",
            str(OUT),
            "--batches",
            "1",
            "16",
            "--trace",
        ],
        "profile",
        env,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--revision", default="main")
    p.add_argument("--mode", choices=("validate", "competition", "matrix"), default="competition")
    p.add_argument("--model-dir", default=os.environ.get("MINIINFER_MODEL_PATH"))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    started = time.time()
    try:
        main(**vars(args))
    except Exception as exc:
        save("status.json", dict(status="failed", error=str(exc), elapsed_s=time.time() - started))
        raise
    else:
        save("status.json", dict(status="complete", elapsed_s=time.time() - started))
