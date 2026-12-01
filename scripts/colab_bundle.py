"""Adapt the verified 460d066 Kaggle payload for a manual single-T4 Colab upload."""

import argparse
import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAD = "460d0667ba76b942d85726890687f65e00a86ae8"
PAYLOAD_SHA = "c95225290e9a4a3b3686a80acd013ec8717fba3a4b85016ad115b51f15cd4dab"
DATA_SHA = {
    "workload.jsonl": "38a1539db26cdbb96ce969e6c7966b4baf3136ac94f1267eb7f96ebdd66ac0e9",
    "dev.csv": "baea2677a341853cd7bcc9cfa5f5d2c546b37ec2b2e1a527751b862b8ec637a5",
}


def build(notebook, data, output):
    cell = json.loads(notebook.read_text())["cells"][0]
    calls = [
        n
        for n in ast.walk(ast.parse("".join(cell["source"])))
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "b64decode"
    ]
    (decode,) = calls
    payload = base64.b64decode(ast.literal_eval(decode.args[0]), validate=True)
    if hashlib.sha256(payload).hexdigest() != PAYLOAD_SHA:
        raise ValueError("Expected the original Kaggle bundle for commit 460d066")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files["source-manifest.json"])
    if manifest["git_head"] != HEAD or manifest["working_tree_modified"]:
        raise ValueError("Source manifest does not match the pinned clean checkout")
    for name, expected in DATA_SHA.items():
        raw = (data / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Competition data digest mismatch for {name}")
        files[f"data/{name}"] = raw
    files["scripts/colab_run.py"] = (ROOT / "scripts/colab_run.py").read_bytes()
    files["colab-manifest.json"] = json.dumps(
        {
            "engine_commit": HEAD,
            "kaggle_payload_sha256": PAYLOAD_SHA,
            "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        },
        indent=2,
    ).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w") as archive:
        for name, raw in files.items():
            archive.writestr(zipfile.ZipInfo(name), raw, compress_type=zipfile.ZIP_DEFLATED)
    print(output.resolve(), output.stat().st_size, "bytes", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=ROOT / "artifacts/kaggle/miniinfer.ipynb")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "llm-Inference/data")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/colab/miniinfer-460d066-colab.zip")
    build(**vars(parser.parse_args()))
