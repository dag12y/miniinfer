"""Paired single-T4 decode-graph and projection-fusion experiment.

Every arm runs the same original harness, checkpoint and request stream on the
same runtime; only engine flags differ. Arms are written incrementally so a
partial run still yields usable evidence.
"""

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
DECODE = ["--decode-kv", "view"]
FUSED = ["--fused-norm", "--fused-qkv", "--fused-mlp"]
ARMS = (
    ("control", []),
    ("graphs", ["--cuda-graphs"]),
    ("fused", list(FUSED)),
    ("combined", ["--cuda-graphs", *FUSED]),
)
PHASES = (("fresh", 2), ("warm", 0))
DELTA_KEYS = (
    "output_tok_s",
    "req_s",
    "wall_s",
    "ttft_p50_s",
    "ttft_p99_s",
    "tpot_p50_ms",
    "e2e_p50_s",
    "e2e_p99_s",
    "peak_vram_mib",
    "accuracy",
    "output_tokens",
)


def write(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def trace_stats(path):
    events = json.loads(path.read_text())["traceEvents"]
    ops = {
        e["args"]["External id"]: e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }
    kernels = [e for e in events if e.get("cat") == "kernel"]
    times = {}
    for event in kernels:
        op = ops.get(event.get("args", {}).get("External id"), {})
        name = op.get("name", "unattributed")
        times[name] = times.get(name, 0.0) + event["dur"]
    return {
        "device_kernel_events": len(kernels),
        "cudaGraphLaunch_calls": sum(e.get("name") == "cudaGraphLaunch" for e in events),
        "cudaLaunchKernel_calls": sum(e.get("name") == "cudaLaunchKernel" for e in events),
        "total_kernel_ms": sum(e["dur"] for e in kernels) / 1000,
        "kernel_ms_by_cpu_op": {k: v / 1000 for k, v in times.items()},
    }


@contextmanager
def server(bench, kr, model_path, flags, dest, env):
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
        *DECODE,
        *flags,
    ]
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


def screen(kr, paths, model_path, name, flags, dest, env):
    """Offline decode step time per batch size: the cheapest graph/fusion signal."""
    kr.OUT = dest
    args = [sys.executable, str(paths["profile"]), "--model-dir", model_path,
            "--output", str(dest), "--batches", "1", "8", "16", "32", *DECODE, *flags]
    kr.check(args, "screen", env)
    runs = json.loads((dest / "profile.json").read_text())["runs"]
    report = {
        "decode_step_median_ms": {r["batch_size"]: round(r["decode_step_median_s"] * 1000, 3) for r in runs},
        "decode_tok_s": {r["batch_size"]: round(r["decode_tok_s"], 1) for r in runs},
        "peak_vram_mib": {r["batch_size"]: round(r["peak_allocated_bytes"] / 2**20) for r in runs},
        "graph": runs[0]["steps"],
    }
    write(dest / "screen-summary.json", report)
    print(name, "screen", report["decode_step_median_ms"], flush=True)
    return report


def trial(bench, kr, model_path, name, flags, workload, dev, env):
    dest = OUT / name
    dest.mkdir()
    url = "http://127.0.0.1:8000"
    print(name, "flags", flags, flush=True)
    origin = subprocess.check_output(
        [sys.executable, "-c", "import miniinfer;print(miniinfer.__file__)"], env=env, cwd=ROOT, text=True
    ).strip()
    if Path(origin).resolve() != ROOT / "src/miniinfer/__init__.py":
        raise RuntimeError(f"Wrong engine for {name}: {origin}")
    result = {"engine_path": origin, "flags": flags}
    with server(bench, kr, model_path, flags, dest / "server.log", env):
        expected = 0
        for phase, warmup in PHASES:
            with kr.collect_gpu_telemetry(dest / f"{phase}-gpu.csv"):
                metrics = bench.run_workload(url, kr.MODEL, workload, concurrency=32, warmup=warmup)
            expected += len(workload) + warmup
            replicas = kr.replica_metrics(url, 1)
            kr.check_completions(replicas, expected)
            metrics.update(replicas=replicas, failures=0)
            write(dest / f"{phase}.json", metrics)
            result[phase] = metrics
            print(name, phase, round(metrics["output_tok_s"], 1), "tok/s",
                  metrics["ttft_p99_s"], "s p99", flush=True)
    # A fresh server scores dev without disturbing either timed cache state.
    with server(bench, kr, model_path, flags, dest / "dev-server.log", env):
        for i, (phase, _) in enumerate(PHASES, 1):
            predictions = bench.run_answers(url, kr.MODEL, [r["question"] for r in dev])
            kr.check_completions(kr.replica_metrics(url, 1), i * len(dev))
            grade = score(bench, dev, predictions)
            write(dest / f"dev-{phase}.json", grade)
            result[phase]["accuracy"] = grade["accuracy"]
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
    control = results["control"]
    control_screen = control.get("screen", {}).get("decode_step_median_ms", {})
    for name in [n for n, _ in ARMS if n in results]:
        out[name] = {
            phase: {
                key: round(results[name][phase][key] - control[phase][key], 4)
                for key in DELTA_KEYS
                if key in results[name][phase] and key in control[phase]
            }
            for phase, _ in PHASES
        }
        screen_ms = results[name].get("screen", {}).get("decode_step_median_ms", {})
        out[name]["screen_decode_step_median_ms"] = {
            str(batch): round(screen_ms[str(batch)] - control_screen[str(batch)], 3)
            for batch in (1, 8, 16, 32)
            if str(batch) in screen_ms and str(batch) in control_screen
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
    paths = {"profile": str(ROOT / "scripts/profile_cuda.py")}
    colab.gpu_test(
        kr,
        "o2-gpu",
        ["tests/test_graphs.py", "tests/test_o2_graph_parity.py", "-m", "gpu"],
        dict(env, MINIINFER_MODEL_PATH=path, O2_PARITY_REPORT=str(OUT / "graph-parity.json")),
    )
    colab.gpu_test(
        kr,
        "o1-regression",
        ["tests/test_o1_parity.py"],
        dict(env, MINIINFER_MODEL_PATH=path, O1_PARITY_REPORT=str(OUT / "o1-parity.json")),
    )
    workload = bench.load_jsonl(base / "data/workload.jsonl")
    with (base / "data/dev.csv").open() as f:
        dev = list(csv.DictReader(f))
    results = {}
    for name, flags in ARMS:
        kr.OUT = OUT / name
        results[name] = trial(bench, kr, path, name, flags, workload, dev, env)
        write(OUT / "arms.json", results)
        # Time the offline decode step afterwards, so a screening failure on one
        # batch size cannot discard an arm's timed passes.
        try:
            results[name]["screen"] = screen(kr, paths, path, name, flags, OUT / name, env)
        except Exception:
            results[name]["screen"] = {"error": traceback.format_exc()[-2000:]}
            print(name, "screen failed; kept the timed evidence", flush=True)
        write(OUT / "arms.json", results)
    write(OUT / "arm-deltas.json", compare(results))
    print(json.dumps(compare(results), indent=2), flush=True)
    reference = hf_dev(bench, path, dev)
    write(OUT / "hf-dev.json", reference)
    for phase, _ in PHASES:
        grades = {
            name: json.loads((OUT / name / f"dev-{phase}.json").read_text())["rows"]
            for name, _ in ARMS
        }
        differences = []
        for index, h in enumerate(reference["rows"]):
            predictions = {name: rows[index]["prediction"] for name, rows in grades.items()}
            if len({*predictions.values(), h["prediction"]}) > 1:
                differences.append({"id": h["id"], **predictions, "hf": h})
        write(OUT / f"dev-differences-{phase}.json", differences)


def verify(base, manifest):
    for name, digest in manifest["files"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundled digest mismatch: {name}")
    for name, digest in manifest["harness"].items():
        target = base / name
        if not target.is_file():
            raise ValueError(f"Missing original harness input: {name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"The original harness input changed: {name}")


def main(base):
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; extract the bundle into a clean directory and rerun")
    OUT.mkdir()
    try:
        manifest = json.loads((ROOT / "o2-manifest.json").read_text())
        verify(base, manifest)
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
        print(shutil.make_archive(str(ROOT / "miniinfer-o2-results"), "zip", OUT), flush=True)


if __name__ == "__main__":
    previous = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--worker"]:
        experiment(previous)
    else:
        main(previous)
