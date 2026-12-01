"""Package the working source and unchanged supplied harness into a private notebook."""

import argparse
import base64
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--owner", required=True)
    p.add_argument("--harness", type=Path, default=ROOT.parent / "llm-Inference/results/m2/bench.py")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/kaggle")
    p.add_argument(
        "--revision", default=MODEL_REVISION, help="HF revision, resolved and recorded before loading"
    )
    p.add_argument("--mode", choices=("validate", "competition", "matrix"), default="competition")
    options = p.parse_args()
    build(**vars(options))
