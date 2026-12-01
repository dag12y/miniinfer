# Single-T4 Colab run for engine commit 460d066

Upload `artifacts/colab/miniinfer-460d066-colab.zip` to your connected Colab runtime using the cells below. The private bundle contains the original 300-request workload and 50-question development set. The weights download on Colab at model revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The server uses loopback port 8000.

**Cell 1 — Upload and extract**

```python
from google.colab import files
from pathlib import Path
import hashlib, io, subprocess, sys, tempfile, zipfile

(raw,) = files.upload().values()
assert hashlib.sha256(raw).hexdigest() == "2930f88e5b2a2b10fe4dc6e4e6d654f3cc01152fafa010fd082d5dfac78241d1"
run_dir = Path(tempfile.mkdtemp(prefix="miniinfer-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall(run_dir)
```

**Cell 2 — Validate, benchmark and profile**

```python
subprocess.run([sys.executable, "-u", "scripts/colab_run.py"], cwd=run_dir, check=True)
```

The first subprocess runs and checks an FP16 CUDA matrix multiplication on the T4. Dependency setup accepts compatible installed packages and places required additions in a run-local Python import directory. A pip planning step rejects changes to the GPU stack. The subsequent process verifies PyTorch's version, CUDA build and import path against the probe.

Tiny CUDA tests precede the full-weight HF parity check. The parity test covers two prompts and eight positions each, checks greedy IDs and compares vocabulary logits. Successful validation starts a fresh single-replica server, runs the untouched competition harness at concurrency 32 with its two standard warmup requests, then evaluates dev accuracy with the original scoring code. Dual-GPU trials are skipped. A separate synthetic profile at batch sizes 1 and 16 follows server shutdown.

**Cell 3 — Download results (also works after a reported failure)**

```python
files.download(str(run_dir / "miniinfer-colab-results.zip"))
```

Look for `replicas-1-c32-fresh.json` for output tokens/s, p50/p99 TTFT and peak VRAM, `agreement.json` for token and logit comparisons, and `replicas-1-c32-dev.json` for dev accuracy. The ZIP also holds status, environment, stage logs, GPU telemetry, timings, operator table and decode trace for completed stages. A failed gate preserves diagnostics and ends the run before further stages.

To regenerate the upload from the original 460d066 Kaggle notebook payload and sibling competition checkout, run `python scripts/colab_bundle.py` in MiniInfer. The builder checks the embedded payload and input digests before packaging. The output remains under ignored artifact storage.
