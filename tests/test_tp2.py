import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def launch(path, options, output, tiny=False):
    args = [sys.executable, "-m", "scripts.tp_launch", "scripts.tp_probe", "--model", path, "--options", json.dumps(options), "--out", str(output)]
    subprocess.run([*args, *(["--tiny"] if tiny else [])], check=True, timeout=210)
    assert json.loads(output.read_text())["status"] == "passed"


def test_tp2_tiny_gqa_generation(tmp_path):
    launch("", {"tp2": True, "fused_qkv": True, "fused_mlp": True}, tmp_path / "tp.json", tiny=True)


@pytest.mark.gpu
def test_tp2_checkpoint():
    if not os.environ.get("MINIINFER_FINAL_MODEL") or torch.cuda.device_count() != 2:
        pytest.skip("Requires two T4 devices and the pinned checkpoint")
    launch(os.environ["MINIINFER_FINAL_MODEL"], json.loads(os.environ["MINIINFER_FINAL_OPTIONS"]),
           Path(os.environ["MINIINFER_FINAL_GATE"]).with_name("tp2.json"))
