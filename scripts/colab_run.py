"""Use the connected Colab Python and GPU. All writes stay in the extracted run directory or HF cache."""

import csv
import hashlib
import importlib.metadata as md
import json
import os
import shutil
import socket
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DEPS = ROOT / "deps"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2))


def child(stage, env):
    command = [sys.executable, "-u", __file__, stage]
    with (
        (OUT / f"{stage}.log").open("w") as log,
        subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process,
    ):
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if process.wait():
            raise RuntimeError(f"{stage} failed. See {stage}.log")


def probe():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device")
    p = torch.cuda.get_device_properties(0)
    if (p.major, p.minor) != (7, 5) or "T4" not in p.name:
        raise RuntimeError(f"Expected Tesla T4 SM 7.5, found {p.name}")
    x = torch.ones((32, 32), device="cuda:0", dtype=torch.float16)
    y = x @ x
    torch.cuda.synchronize()
    if not y.is_cuda or y.dtype != torch.float16 or not torch.all(y == 32).item():
        raise RuntimeError("CUDA FP16 matrix multiplication failed")
    result = {
        "name": p.name,
        "capability": [p.major, p.minor],
        "memory_bytes": p.total_memory,
        "torch": str(torch.__version__),
        "torch_path": torch.__file__,
        "cuda": torch.version.cuda,
        "fp16_matmul": "passed",
    }
    save("cuda.json", result)
    print(result, flush=True)
    with (OUT / "nvidia-smi.log").open("w") as log:
        subprocess.run(["nvidia-smi"], stdout=log, stderr=subprocess.STDOUT, check=True)


def dependencies():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    # Accept supported installed versions. Prefer the Kaggle reference version if Transformers is missing.
    specs = [
        "transformers>=4.48,<6",
        "safetensors>=0.4.5",
        "huggingface-hub>=0.26",
        "fastapi>=0.115",
        "pydantic>=2.6",
        "uvicorn>=0.30",
        "httpx>=0.27,<0.29",
        "numpy>=1.26",
        "pytest>=8",
    ]
    missing = []
    for spec in specs:
        req = Requirement(spec)
        try:
            if md.version(req.name) in req.specifier:
                continue
        except md.PackageNotFoundError:
            pass
        missing.append("transformers==4.57.6" if req.name == "transformers" else spec)
    if not missing:
        print("Existing runtime satisfies the required package versions.", flush=True)
        save("dependencies.json", {"installed_in_overlay": []})
        return

    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install"]
    report = ROOT / "pip-plan.json"
    subprocess.run([*pip, "--dry-run", "--report", str(report), *missing], check=True)
    plan = json.loads(report.read_text())["install"]
    install = []
    for item in plan:
        meta = item["metadata"]
        name = canonicalize_name(meta["name"])
        if name.startswith(("torch", "nvidia-", "cuda-", "triton")):
            raise RuntimeError(f"Dependency resolution requested a change to {name}")
        install.append(f"{name}=={meta['version']}")
    save("dependencies.json", {"installed_in_overlay": install})
    if install:
        subprocess.run([*pip, "--no-deps", "--no-compile", "--target", str(DEPS), *install], check=True)


def gpu_test(kr, label, args, env):
    junit = OUT / f"{label}.xml"
    kr.check([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}", *args], label, env)
    cases = ET.parse(junit).findall(".//testcase")
    if not cases or any(case.find("skipped") is not None for case in cases):
        raise RuntimeError(f"{label} did not execute all selected GPU tests")


def check_port():
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 8000))


def experiment():
    import bench
    import torch
    from huggingface_hub import snapshot_download

    from miniinfer.hardware import hardware_info
    from scripts import kaggle_run as kr

    kr.OUT = OUT
    before = json.loads((OUT / "cuda.json").read_text())
    if (str(torch.__version__), torch.__file__, torch.version.cuda) != (
        before["torch"],
        before["torch_path"],
        before["cuda"],
    ):
        raise RuntimeError("Runtime PyTorch identity changed")
    save("environment.json", hardware_info())
    env = os.environ.copy()
    check_port()
    print("Running tiny FP16 CUDA tests", flush=True)
    gpu_test(kr, "tiny-gpu", ["tests/test_model.py", "tests/test_engine.py", "-m", "gpu"], env)
    print("Loading pinned Qwen snapshot", flush=True)
    path = snapshot_download(
        kr.MODEL, revision=REVISION, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
    )
    save("model.json", {"model": kr.MODEL, "revision": REVISION, "snapshot": path, "precision": "float16"})
    print("Running full-checkpoint FP16 parity", flush=True)
    gpu_test(
        kr,
        "full-gpu-parity",
        ["tests/test_real_model.py"],
        dict(env, MINIINFER_MODEL_PATH=path, MINIINFER_PARITY_REPORT=str(OUT / "agreement.json")),
    )
    workload = bench.load_jsonl(ROOT / "data/workload.jsonl")
    with (ROOT / "data/dev.csv").open() as f:
        dev = list(csv.DictReader(f))
    if (len(workload), len(dev)) != (300, 50):
        raise ValueError("Unexpected competition inputs")
    print("Starting single-T4 baseline: 300 requests at concurrency 32, then 50 dev questions", flush=True)
    kr.run_trial(bench, path, REVISION, workload, dev, "cuda:0", 32, False, env)
    for name in ("replicas-1-c32-fresh.json", "replicas-1-c32-dev.json", "agreement.json"):
        print(name, (OUT / name).read_text(), flush=True)
    print("Profiling synthetic batch sizes 1 and 16 after baseline shutdown", flush=True)
    kr.check(
        [
            sys.executable,
            "scripts/profile_cuda.py",
            "--model-dir",
            path,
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


def run():
    OUT.mkdir(exist_ok=False)
    try:
        manifest = json.loads((ROOT / "colab-manifest.json").read_text())
        for name, digest in manifest["files"].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Corrupt source bundle member {name}")
        save("source.json", manifest)
        search = [str(DEPS), str(ROOT / "src"), str(ROOT)]
        if inherited := os.environ.get("PYTHONPATH"):
            search.append(inherited)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(search),
            OMP_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        for stage in ("probe", "dependencies", "experiment"):
            print(stage, flush=True)
            child(stage, env)
    except BaseException:
        save("status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise
    else:
        save("status.json", {"status": "complete", "replicas": 1, "dual_gpu": "skipped"})
    finally:
        print(shutil.make_archive(str(ROOT / "miniinfer-colab-results"), "zip", OUT), flush=True)


if __name__ == "__main__":
    {"probe": probe, "dependencies": dependencies, "experiment": experiment, "run": run}[
        sys.argv[1] if len(sys.argv) > 1 else "run"
    ]()
