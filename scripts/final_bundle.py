"""Build the final Colab upload from committed code and the original harness."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from scripts.o2_bundle import HARNESS, ROOT, package


def build(competition, output):
    notebook = competition / "llm-inference-sprint-2026-starter.ipynb"
    raw = notebook.read_bytes()
    (source,) = (text.split("\n", 1)[1] for cell in json.loads(raw)["cells"]
                 if (text := "".join(cell["source"])).startswith("%%writefile bench.py\n"))
    harness = {name: (competition / name).read_bytes() for name in HARNESS if name != "bench.py"}
    harness["bench.py"] = (source + "\n").encode()
    commit = subprocess.check_output(["git", "-C", str(competition), "rev-parse", "HEAD"], text=True).strip()
    paths = [
        *sorted((ROOT / "src/miniinfer").glob("*.py")),
        *(ROOT / f"scripts/{name}.py" for name in
          ("final_run", "o2_run", "kaggle_run", "colab_run", "profile_cuda")),
        *(ROOT / f"tests/{name}.py" for name in ("test_final_gpu", "test_o1_parity", "test_o2_graph_parity")),
        ROOT / "pyproject.toml",
        ROOT / "LICENSE",
    ]
    package(output, "final-manifest.json", paths, harness,
            {"competition_commit": commit, "starter_notebook_sha256": hashlib.sha256(raw).hexdigest()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", type=Path, default=ROOT.parent / "llm-Inference")
    parser.add_argument("--output", type=Path, default=Path.home() / "Downloads/miniinfer-final-colab.zip")
    build(**vars(parser.parse_args()))
