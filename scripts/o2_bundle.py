"""Package the CUDA graph and projection fusion sources for the connected Colab runtime."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path("/home/dagm/Downloads/miniinfer-o2-o3-colab.zip")
BASELINE = "docs/reports/colab-460d066/source.json"
HARNESS = ("bench.py", "data/workload.jsonl", "data/dev.csv")


def package(bundle, manifest_name, paths, harness_inputs=None, provenance=None):
    baseline = json.loads((ROOT / BASELINE).read_text())
    files = {str(p.relative_to(ROOT)): p.read_bytes() for p in paths}
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    for name, raw in files.items():
        if raw != subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{name}"]):
            raise ValueError(f"Commit the source first: {name}")
    harness = {name: baseline["files"][name] for name in HARNESS}
    if harness_inputs is not None:
        for name, digest in harness.items():
            raw = harness_inputs[name]
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Original harness digest mismatch: {name}")
            files[name] = raw
    manifest = {
        "baseline_commit": baseline["engine_commit"],
        "candidate_commit": commit,
        "harness": harness,
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        **(provenance or {}),
    }
    files[manifest_name] = json.dumps(manifest, indent=2).encode()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle, "w") as archive:
        for name, raw in files.items():
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    print(bundle, bundle.stat().st_size, hashlib.sha256(bundle.read_bytes()).hexdigest())


def build():
    paths = [
        *sorted((ROOT / "src/miniinfer").glob("*.py")),
        *(ROOT / f"scripts/{name}.py" for name in ("o2_run", "kaggle_run", "colab_run", "profile_cuda")),
        *(ROOT / f"tests/{name}.py" for name in ("test_graphs", "test_o2_graph_parity", "test_o1_parity")),
        ROOT / "pyproject.toml",
        ROOT / "LICENSE",
    ]
    package(BUNDLE, "o2-manifest.json", paths)


if __name__ == "__main__":
    build()
