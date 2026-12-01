"""Paired, offline single-T4 decode-KV experiment on the previous Colab runtime."""

import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
MODES = ("gather", "view")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def trace_stats(path):
    events = json.loads(path.read_text())["traceEvents"]
    ops = {
        e["args"]["External id"]: e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }
    kernels = [e for e in events if e.get("cat") == "kernel"]
    times = {}
    kv_us = 0.0
    kv_count = 0
    for event in kernels:
        op = ops.get(event.get("args", {}).get("External id"), {})
        name = op.get("name", "unattributed")
        times[name] = times.get(name, 0.0) + event["dur"]
        if name == "aten::index_select" and len(op["args"]["Input Dims"][0]) == 4:
            kv_us += event["dur"]
            kv_count += 1
    return {
        "device_kernel_events": len(kernels),
        "cudaLaunchKernel_calls": sum(e.get("name") == "cudaLaunchKernel" for e in events),
        "total_kernel_ms": sum(e["dur"] for e in kernels) / 1000,
        "kv_index_select_ms": kv_us / 1000,
        "kv_index_select_count": kv_count,
        "kernel_ms_by_cpu_op": {k: v / 1000 for k, v in times.items()},
    }


@contextmanager
def server(bench, kr, model_path, mode, dest, env):
    cmd = [
        sys.executable,
        "-m",
        "miniinfer.cli",
        "serve",
        "--model-dir",
        model_path,
        "--model-name",
        kr.MODEL,
        "--devices",
        "cuda:0",
    ]
    if mode == "view":
        cmd.extend(["--decode-kv", mode])
    proc = bench.start_server(shlex.join(cmd), log=str(dest), env=env)
    try:
        yield
    finally:
        bench.stop_server(proc)


def score(bench, dev, answers):
    if len(answers) != len(dev):
        raise ValueError("Dev output count mismatch")
    return {
        "accuracy": bench.agreement(answers, [r["answer"] for r in dev]),
        "rows": [
            {"id": r["id"], "prediction": a, "correct": bench.same_number(a, r["answer"])}
            for r, a in zip(dev, answers, strict=True)
        ],
    }


def trial(bench, kr, model_path, mode, workload, dev, env, source_root):
    dest = OUT / mode
    dest.mkdir()
    url = "http://127.0.0.1:8000"
    origin = subprocess.check_output(
        [sys.executable, "-c", "import miniinfer;print(miniinfer.__file__)"], env=env, cwd=ROOT, text=True
    ).strip()
    if Path(origin).resolve() != source_root / "src/miniinfer/__init__.py":
        raise RuntimeError(f"Wrong engine for {mode}: {origin}")
    result = {"engine_path": origin}
    with server(bench, kr, model_path, mode, dest / "server.log", env):
        expected = 0
        for phase, warmup in (("fresh", 2), ("warm", 0)):
            with kr.collect_gpu_telemetry(dest / f"{phase}-gpu.csv"):
                metrics = bench.run_workload(url, kr.MODEL, workload, concurrency=32, warmup=warmup)
            expected += len(workload) + warmup
            replicas = kr.replica_metrics(url, 1)
            kr.check_completions(replicas, expected)
            metrics.update(replicas=replicas, failures=0)
            write(dest / f"{phase}.json", metrics)
            result[phase] = metrics
            print(mode, phase, metrics["output_tok_s"], "tok/s", metrics["ttft_p99_s"], "s p99", flush=True)
    # A fresh server allows cold and replayed dev accuracy without disturbing timed cache states.
    with server(bench, kr, model_path, mode, dest / "dev-server.log", env):
        for i, phase in enumerate(("fresh", "warm"), 1):
            predictions = bench.run_answers(url, kr.MODEL, [r["question"] for r in dev])
            kr.check_completions(kr.replica_metrics(url, 1), i * len(dev))
            grade = score(bench, dev, predictions)
            write(dest / f"dev-{phase}.json", grade)
            result[phase]["accuracy"] = grade["accuracy"]
    kr.OUT = dest
    kr.check(
        [
            sys.executable,
            str(source_root / "scripts/profile_cuda.py"),
            "--model-dir",
            model_path,
            "--output",
            str(dest),
            "--batches",
            "1",
            "16",
            "--trace",
            *(["--decode-kv", mode] if mode == "view" else []),
        ],
        "profile",
        env,
    )
    result["trace"] = trace_stats(dest / "decode-trace.json")
    write(dest / "trace-summary.json", result["trace"])
    result["offline_runs"] = json.loads((dest / "profile.json").read_text())["runs"]
    return result


def hf_dev(bench, path, dev):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    answers = []
    with torch.inference_mode():
        for start in range(0, len(dev), 8):
            messages = [
                [{"role": "user", "content": f"{r['question']}\n\n{bench.EVAL_INSTRUCTION}"}]
                for r in dev[start : start + 8]
            ]
            prompts = [
                tok.apply_chat_template(row, tokenize=False, add_generation_prompt=True) for row in messages
            ]
            data = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            tokens = model.generate(
                input_ids=data.input_ids,
                attention_mask=data.attention_mask,
                do_sample=False,
                max_new_tokens=320,
                pad_token_id=tok.pad_token_id,
            )
            texts = tok.batch_decode(
                tokens[:, data.input_ids.shape[1] :],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            answers.extend(bench.last_number(text) or "" for text in texts)
    return score(bench, dev, answers)


def compare(results):
    out = {}
    for phase in ("fresh", "warm"):
        out[phase] = {
            key: results["view"][phase][key] - results["gather"][phase][key]
            for key in (
                "output_tok_s",
                "ttft_p50_s",
                "ttft_p99_s",
                "peak_vram_mib",
                "accuracy",
                "output_tokens",
                "tpot_p50_ms",
            )
        }
    out["trace"] = {
        k: results["view"]["trace"][k] - results["gather"]["trace"][k]
        for k in (
            "kv_index_select_count",
            "kv_index_select_ms",
            "total_kernel_ms",
            "device_kernel_events",
            "cudaLaunchKernel_calls",
        )
    }
    return out


def experiment(base):
    import bench

    from miniinfer.hardware import hardware_info
    from scripts import colab_run as colab
    from scripts import kaggle_run as kr

    env = os.environ.copy()
    kr.OUT = colab.OUT = OUT
    colab.check_port()
    colab.child("probe", env)
    write(OUT / "environment.json", hardware_info())
    model = json.loads((base / "results/model.json").read_text())
    path = model["snapshot"]
    if model["revision"] != colab.REVISION or Path(path).name != colab.REVISION or not Path(path).is_dir():
        raise ValueError("The pinned checkpoint from the previous run is missing")
    write(OUT / "model.json", model)
    colab.gpu_test(kr, "o1-gpu", ["tests/test_decode_view.py", "-m", "gpu"], env)
    colab.gpu_test(
        kr,
        "expanded-parity",
        ["tests/test_o1_parity.py"],
        dict(env, MINIINFER_MODEL_PATH=path, O1_PARITY_REPORT=str(OUT / "parity.json")),
    )
    workload = bench.load_jsonl(base / "data/workload.jsonl")
    with (base / "data/dev.csv").open() as f:
        dev = list(csv.DictReader(f))
    results = {}
    for mode in MODES:
        source_root = base if mode == "gather" else ROOT
        arm_env = dict(env, PYTHONPATH=str(source_root / "src") + os.pathsep + env["PYTHONPATH"])
        results[mode] = trial(bench, kr, path, mode, workload, dev, arm_env, source_root)
        write(OUT / "arms.json", results)
    write(OUT / "view-minus-gather.json", compare(results))
    print(json.dumps(compare(results), indent=2), flush=True)
    reference = hf_dev(bench, path, dev)
    write(OUT / "hf-dev.json", reference)
    for phase in ("fresh", "warm"):
        grades = [json.loads((OUT / mode / f"dev-{phase}.json").read_text())["rows"] for mode in MODES]
        differences = []
        for a, b, h in zip(*grades, reference["rows"], strict=True):
            if not (a["prediction"] == b["prediction"] == h["prediction"]):
                differences.append({"id": h["id"], "gather": a, "view": b, "hf": h})
        write(OUT / f"dev-differences-{phase}.json", differences)


def main(base):
    OUT.mkdir()
    try:
        manifest = json.loads((ROOT / "o1-manifest.json").read_text())
        for folder, entries in ((ROOT, manifest["files"]), (base, manifest["baseline_inputs"])):
            for name, digest in entries.items():
                if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Digest mismatch: {name}")
        write(OUT / "source.json", manifest)
        search = [str(ROOT / "src"), str(ROOT), str(base / "deps"), str(base)]
        if original := os.getenv("PYTHONPATH"):
            search.append(original)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(search),
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        )
        with (
            (OUT / "experiment.log").open("w") as log,
            subprocess.Popen(
                [sys.executable, "-u", __file__, str(base), "--worker"],
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as proc,
        ):
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            if proc.wait():
                raise RuntimeError("Experiment failed; see experiment.log")
        write(OUT / "status.json", {"status": "complete"})
    except BaseException:
        write(OUT / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        print(shutil.make_archive(str(ROOT / "miniinfer-o1-results"), "zip", OUT), flush=True)


if __name__ == "__main__":
    previous = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--worker"]:
        experiment(previous)
    else:
        main(previous)
