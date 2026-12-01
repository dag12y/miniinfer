import ast
import base64
import hashlib
import io
import json
import zipfile

import pytest

from scripts import kaggle_bundle


def test_private_bundle_roundtrip(tmp_path, monkeypatch):
    harness = tmp_path / "bench.py"
    harness.write_bytes(b"# unchanged fixture\n")
    monkeypatch.setattr(kaggle_bundle, "HARNESS_SHA", hashlib.sha256(harness.read_bytes()).hexdigest())
    output = tmp_path / "bundle"
    kaggle_bundle.build("fixture-owner", harness, output, "main", "validate")
    meta = json.loads((output / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["machine_shape"] == "NvidiaTeslaT4"
    cells = json.loads((output / meta["code_file"]).read_text())["cells"]
    setup = ast.parse("".join(cells[0]["source"]))
    encoded = max(
        (n.value for n in ast.walk(setup) if isinstance(n, ast.Constant) and isinstance(n.value, str)),
        key=len,
    )
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as package:
        assert package.read("bench.py") == harness.read_bytes()
        manifest = json.loads(package.read("source-manifest.json"))
        for path, digest in manifest["files"].items():
            assert hashlib.sha256(package.read(path)).hexdigest() == digest
            if path.endswith(".py"):
                compile(package.read(path), path, "exec")
    before = (output / meta["code_file"]).read_bytes()
    kaggle_bundle.build("fixture-owner", harness, output, "main", "validate")
    assert (output / meta["code_file"]).read_bytes() == before
    assert meta["id"] == "fixture-owner/miniinfer-t4-validation"
    with pytest.raises(ValueError, match="untouched"):
        harness.write_text("changed")
        kaggle_bundle.build("fixture-owner", harness, output, "main", "validate")
