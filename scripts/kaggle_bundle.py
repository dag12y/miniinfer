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


def build(owner, harness, output, revision, mode):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
        raise ValueError("Invalid Kaggle owner")
    harness_bytes = harness.read_bytes()
    if hashlib.sha256(harness_bytes).hexdigest() != HARNESS_SHA:
        raise ValueError("Expected the untouched competition results/m2/bench.py")
    if mode == "final":
        build_final(owner, harness, output, revision)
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


def build_final(owner, harness, output, revision):
    """Build the final dual-T4 experiment into the existing private kernel."""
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
    test_rows = list(csv.DictReader((data / "test.csv").open()))
    sample_rows = list(csv.DictReader((data / "sample_submission.csv").open()))
    if len(test_rows) != 200 or len(sample_rows) != 200 or list(sample_rows[0]) != [
        "id", "answer", "tok_s", "ttft_p99_s"
    ]:
        raise ValueError("Competition test and sample submission schema changed")
    paths = [
        *sorted((ROOT / "src/miniinfer").glob("*.py")),
        *(ROOT / f"scripts/{name}.py" for name in
          ("final_run", "o2_run", "kaggle_run", "colab_run", "profile_cuda")),
        *(ROOT / f"tests/{name}.py" for name in
          ("test_final_gpu", "test_o1_parity", "test_o2_graph_parity")),
        ROOT / "pyproject.toml", ROOT / "LICENSE",
    ]
    source_files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    manifest = {
        "competition_starter_sha256": hashlib.sha256(notebook_raw).hexdigest(),
        "competition_rules_checked": ["Qwen2.5-1.5B-Instruct", "2x T4", "unchanged bench.py",
                                       "300 requests at concurrency 32", "p99 TTFT <= 1.5 s",
                                       "200-row submission.csv"],
        "harness": {name: hashlib.sha256(raw).hexdigest() for name, raw in harness_files.items()},
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in source_files.items()},
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in source_files.items():
            archive.writestr(name, raw)
        archive.writestr("bench.py", harness_files["bench.py"])
        archive.writestr("final-manifest.json", json.dumps(manifest, indent=2))
    encoded = base64.b64encode(buffer.getvalue()).decode()
    setup = f"""import base64, io, pathlib, shutil, subprocess, sys, zipfile
root = pathlib.Path('/kaggle/working/miniinfer-src')
root.mkdir(parents=True, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))).extractall(root)
sys.path.insert(0, str(root))
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '-e', str(root) + '[serve,bench]', 'pytest>=8', 'transformers==4.57.6'], check=True)
import bench
source = bench.find_data_dir()
base = pathlib.Path('/kaggle/working/miniinfer-input')
(base / 'data').mkdir(parents=True, exist_ok=True)
shutil.copyfile(root / 'bench.py', base / 'bench.py')
for name in ('workload.jsonl', 'dev.csv', 'test.csv', 'sample_submission.csv'):
    shutil.copyfile(source / name, base / 'data' / name)
"""
    run = """subprocess.run([sys.executable, '-u', '-m', 'scripts.final_run', '--base', str(base),
                '--output', '/kaggle/working/miniinfer-results', '--minutes', '240'],
               cwd=root, check=True)
print('Incremental archive:', '/kaggle/working/miniinfer-final-results.zip')
"""

    def cell(source):
        return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source.splitlines(True))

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
    p.add_argument("--mode", choices=("validate", "competition", "matrix", "final"), default="competition")
    options = p.parse_args()
    build(**vars(options))
