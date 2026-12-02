"""Package the working source and unchanged supplied harness into a private notebook."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
HARNESS_SHA = "5facd15a8e6f616bb50fc820c75600488b84c990ab868b1581df806b185f0aca"

FINAL_INPUTS = {
    "bench.py": "5facd15a8e6f616bb50fc820c75600488b84c990ab868b1581df806b185f0aca",
    "data/workload.jsonl": "38a1539db26cdbb96ce969e6c7966b4baf3136ac94f1267eb7f96ebdd66ac0e9",
    "data/dev.csv": "baea2677a341853cd7bcc9cfa5f5d2c546b37ec2b2e1a527751b862b8ec637a5",
    "data/test.csv": "251c09feece4977c2584b5b5d378c4ef41a00c7c21300fe45dea68a4e119d4f6",
    "data/sample_submission.csv": "96f691cde8bc88a52a54087dd69b414869493217fe7beeefb2a7cf798f560e94"
}


def build(owner, harness, output, revision, mode):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle owner")
    harness_bytes = harness.read_bytes()
    if hashlib.sha256(harness_bytes).hexdigest() != HARNESS_SHA:
        raise ValueError("Expected the untouched competition results/m2/bench.py")
    if mode in ("final", "v4"):
        build_final(owner, harness, output, revision, v4=mode == "v4")
        return
    files = [
        ROOT / "pyproject.toml",
        ROOT / "LICENSE",
        ROOT / "README.md",
        ROOT / "scripts/kaggle_run.py",
        ROOT / "scripts/profile_cuda.py",
        ROOT / "scripts/bench_http.py",
        ROOT / "examples/synthetic.jsonl",
    ]
    files += sorted((ROOT / "src/miniinfer").glob("*.py")) + [
        ROOT / "tests" / ("test_" + name + ".py")
        for name in ("hardware", "model", "engine", "paged", "serving", "real_model")
    ]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:

        def add(name, data):
            # Stable entry timestamps also make the encoded notebook reproducible.
            member = zipfile.ZipInfo(str(name))
            archive.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED)

        for path in files:
            add(path.relative_to(ROOT), path.read_bytes())
        add("bench.py", harness_bytes)
        head = dirty = None
        if (ROOT / ".git").exists():
            head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
            dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True))
        manifest = {
            "git_head": head,
            "working_tree_modified": dirty,
            "harness_sha256": HARNESS_SHA,
            "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        }
        add("source-manifest.json", json.dumps(manifest, indent=2))
    encoded = base64.b64encode(buffer.getvalue()).decode()
    setup = f"""import base64, io, os, pathlib, subprocess, sys, zipfile
root = pathlib.Path('/kaggle/working/miniinfer-src')
root.mkdir(exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(root)
os.chdir(root)
py = sys.executable
subprocess.run([py, '-m', 'pip', 'install', '--disable-pip-version-check', '-e', '.[serve,bench]', 'pytest>=8',
                'transformers==4.57.6'], check=True)
"""
    run = f"""subprocess.run([py, 'scripts/kaggle_run.py', '--revision', {revision!r}, '--mode', {mode!r}], check=True)
"""

    def cell(source):
        return dict(
            cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True)
        )

    notebook = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        cells=[cell(setup), cell(run)],
    )
    output.mkdir(exist_ok=True, parents=True)
    (output / "miniinfer.ipynb").write_text(json.dumps(notebook))
    metadata = dict(
        id=f"{owner}/miniinfer-t4-validation",
        title="MiniInfer T4 Validation",
        code_file="miniinfer.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=True,
        machine_shape="NvidiaTeslaT4",
        enable_internet=True,
        competition_sources=["llm-inference-sprint-2026"],
        dataset_sources=[],
        kernel_sources=[],
        model_sources=[],
    )
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Built {output} for {metadata['id']} ({len(buffer.getvalue())} bytes zipped)")


def build_final(owner, harness, output, revision, v4=False):
    """Build the final dual-T4 experiment into the existing private kernel."""
    if revision != MODEL_REVISION:
        raise ValueError("Final qualification requires the pinned FP16 checkpoint")
    competition = harness.parents[2]
    starter = competition / "llm-inference-sprint-2026-starter.ipynb"
    data = competition / "data"
    required = {"bench.py": harness, **{f"data/{name}": data / name for name in
                ("workload.jsonl", "dev.csv", "test.csv", "sample_submission.csv")}}
    harness_files = {name: path.read_bytes() for name, path in required.items()}
    notebook_raw = starter.read_bytes()
    original = json.loads(notebook_raw)
    rules = "".join(original["cells"][0]["source"])
    for required_text in ("Qwen2.5-1.5B-Instruct", "GPU T4 ×2", "300 requests",
                          "32 in flight", "≤ 1.5 s", "Do not edit `bench.py`", "submission.csv"):
        if required_text not in rules:
            raise ValueError(f"Competition starter is missing expected constraint: {required_text}")
    if hashlib.sha256(notebook_raw).hexdigest() != "7c5bbc2826a1b25fea4fdfa8096a37ebbf0554d936c6512336224cdbc1b5a79f":
        raise ValueError("Official starter digest changed")
    test_rows = list(csv.DictReader((data / "test.csv").open()))
    sample_rows = list(csv.DictReader((data / "sample_submission.csv").open()))
    if len(test_rows) != 200 or len(sample_rows) != 200 or list(sample_rows[0]) != [
        "id", "answer", "tok_s", "ttft_p99_s"
    ]:
        raise ValueError("Competition test and sample submission schema changed")
    paths = [
        *sorted((ROOT / "src/miniinfer").glob("*.py")),
        ROOT / "src/miniinfer/awq_sm75.cu",
        *(ROOT / f"scripts/{name}.py" for name in
          ("final_run", "o2_run", "kaggle_run", "colab_run", "profile_cuda", "sprint_diagnostics",
           "graph_diagnostics", "bench_awq", "bench_blas", "tp_probe", "tp_launch", "sprint_report")),
        *(ROOT / f"tests/{name}.py" for name in
          ("test_final_gpu", "test_o1_parity", "test_o2_graph_parity", "test_awq_gpu", "test_awq_serving", "test_tp2")),
        ROOT / "pyproject.toml", ROOT / "LICENSE", ROOT / "README.md",
    ]
    paths.extend(p for p in sorted((ROOT / "src/miniinfer/marlin_sm75").rglob("*")) if p.is_file())
    if v4:
        paths.extend((ROOT / "scripts/head_probe.py", ROOT / "tests/test_marlin_layout.py"))
    source_files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    manifest = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "checkpoint_revision": revision,
        "competition_starter_sha256": hashlib.sha256(notebook_raw).hexdigest(),
        "competition_rules_checked": ["Qwen2.5-1.5B-Instruct", "2x T4", "unchanged bench.py",
                                       "300 requests at concurrency 32", "p99 TTFT <= 1.5 s",
                                       "200-row submission.csv"],
        "harness": {name: hashlib.sha256(raw).hexdigest() for name, raw in harness_files.items()},
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in source_files.items()},
    }
    original_names = tuple(source_files)
    if v4:
        stable = "79a840793750c53f7d1208d8e79fad3fcad336e3"
        if subprocess.check_output(["git", "rev-parse", "stable-t4-654.5"], cwd=ROOT, text=True).strip() != stable:
            raise ValueError("Stable tag changed")
        stable_paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", stable, "src/miniinfer"],
                                               cwd=ROOT, text=True).splitlines()
        for name in stable_paths:
            data = subprocess.check_output(["git", "show", f"{stable}:{name}"], cwd=ROOT)
            source_files["stable/" + name] = data
            manifest["files"]["stable/" + name] = hashlib.sha256(data).hexdigest()
        manifest["stable_commit"] = stable
    expected_ids = [row["id"] for row in sample_rows]
    if len(set(expected_ids)) != 200 or expected_ids != [row["id"] for row in test_rows]:
        raise ValueError("Sample submission IDs differ from the original test set")
    if manifest["harness"] != FINAL_INPUTS:
        raise ValueError("Qualification inputs differ from the verified dual-T4 run")
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *original_names], cwd=ROOT)
    if dirty.returncode or any(subprocess.run(["git", "ls-files", "--error-unmatch", "--", name],
                                               cwd=ROOT, capture_output=True).returncode for name in original_names):
        raise ValueError("Commit the bundled source before recording a qualification revision")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in source_files.items():
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
        for name, raw in (("bench.py", harness_files["bench.py"]), ("final-manifest.json", json.dumps(manifest, indent=2))):
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    setup = f"""import base64, io, pathlib, shutil, subprocess, sys, time, zipfile
started = time.monotonic()
import torch
cuda_torch = str(torch.__version__)
root = pathlib.Path('/kaggle/working/miniinfer-src')
root.mkdir(parents=True, exist_ok=False)
zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(root)
sys.path.insert(0, str(root))
constraint = root / 'torch-constraint.txt'
constraint.write_text('torch==' + cuda_torch)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '-c', str(constraint), '-e', str(root) + '[serve,bench]', 'pytest==8.4.2', 'transformers==4.57.6',
                'ninja==1.11.1.4', 'tokenizers==0.22.2', 'safetensors==0.8.0', 'huggingface-hub==0.36.2',
                'httpx==0.28.1', 'numpy==2.1.3', 'fastapi==0.141.1', 'uvicorn==0.54.0'], check=True, timeout=420)
subprocess.run([sys.executable, '-c', "import torch; assert torch.__version__ == " + repr(cuda_torch)], check=True)
assert torch.cuda.device_count() == 2 and all(torch.cuda.get_device_capability(i) == (7, 5)
    and 'T4' in torch.cuda.get_device_name(i) for i in range(2)), 'Expected dual Tesla T4'
import bench
source = bench.find_data_dir()
base = pathlib.Path('/kaggle/working/miniinfer-input')
(base / 'data').mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / 'bench.py', base / 'bench.py')
for name in ('workload.jsonl', 'dev.csv', 'test.csv', 'sample_submission.csv'):
    shutil.copyfile(source / name, base / 'data' / name)
"""
    run = """subprocess.run([sys.executable, '-u', '-m', 'scripts.final_run', '--base', str(base),
                '--output', '/kaggle/working/miniinfer-results', '--minutes', str(max(1, int(120 - (time.monotonic() - started) / 60)))],
               cwd=root, check=True)
print('Incremental archive:', '/kaggle/working/miniinfer-final-results.zip')
"""

    def cell(source):
        return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True))

    if v4:
        run = "import os\nos.environ['MINIINFER_SUITE'] = 'v4'\n" + run

    # Preserve setup failures too (including GPU allocation and package resolution).
    from textwrap import indent

    setup = ("try:\n" + indent(setup, "    ") + """
except Exception:
    import json, pathlib, traceback, zipfile
    working = pathlib.Path('/kaggle/working')
    out = working / 'miniinfer-results'
    out.mkdir(exist_ok=True)
    failure = dict(status='failed', stage='setup', diagnostic=traceback.format_exc())
    for p in (out / 'summary.json', out / 'miniinfer-summary.json', working / 'miniinfer-summary.json'):
        p.write_text(json.dumps(failure, indent=2))
    for p in (out / 'miniinfer-final-report.md', working / 'miniinfer-final-report.md'):
        p.write_text('# Setup failure\\n\\n' + failure['diagnostic'])
    with zipfile.ZipFile(working / 'miniinfer-final-results.zip', 'w') as z:
        for p in out.iterdir():
            if p.is_file():
                z.write(p, p.name)
    raise
""")
    notebook = dict(nbformat=4, nbformat_minor=4,
                    metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                              "language": "python"}},
                    cells=[cell(setup), cell(run)])
    output.mkdir(exist_ok=True, parents=True)
    (output / "miniinfer.ipynb").write_text(json.dumps(notebook))
    metadata = dict(id=f"{owner}/miniinfer-t4-validation", title="MiniInfer T4 Validation",
                    code_file="miniinfer.ipynb", language="python", kernel_type="notebook",
                    is_private=True, enable_gpu=True, machine_shape="NvidiaTeslaT4", enable_internet=True,
                    competition_sources=["llm-inference-sprint-2026"], dataset_sources=[],
                    kernel_sources=[], model_sources=[])
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Built final experiment for {metadata['id']} (starter sha256 "
          f"{manifest['competition_starter_sha256']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--owner", required=True)
    p.add_argument("--harness", type=Path, default=ROOT.parent / "llm-Inference/results/m2/bench.py")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/kaggle")
    p.add_argument(
        "--revision", default=MODEL_REVISION, help="HF revision, resolved and recorded before loading"
    )
    p.add_argument("--mode", choices=("validate", "competition", "matrix", "final", "v4"), default="competition")
    options = p.parse_args()
    build(**vars(options))
