"""Package O1 sources for the existing offline Colab experiment."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    baseline = json.loads((ROOT / "docs/reports/colab-460d066/source.json").read_text())
    paths = [
        *sorted((ROOT / "src/miniinfer").glob("*.py")),
        *(ROOT / f"scripts/{name}.py" for name in ("o1_run", "kaggle_run", "colab_run", "profile_cuda")),
        ROOT / "tests/test_o1_parity.py",
        ROOT / "tests/test_decode_view.py",
        ROOT / "pyproject.toml",
        ROOT / "LICENSE",
    ]
    files = {str(p.relative_to(ROOT)): p.read_bytes() for p in paths}
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    for name, raw in files.items():
        if raw != subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{name}"]):
            raise ValueError(f"Commit the source first: {name}")
    manifest = {
        "baseline_commit": baseline["engine_commit"],
        "candidate_commit": commit,
        "baseline_inputs": {
            n: h
            for n, h in baseline["files"].items()
            if n.startswith(("src/", "data/")) or n in ("bench.py", "scripts/profile_cuda.py")
        },
        "files": {n: hashlib.sha256(raw).hexdigest() for n, raw in files.items()},
    }
    files["o1-manifest.json"] = json.dumps(manifest, indent=2).encode()
    path = ROOT / "artifacts/colab/miniinfer-o1.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n, raw in files.items():
            z.writestr(zipfile.ZipInfo(n), raw, compress_type=zipfile.ZIP_DEFLATED)
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
