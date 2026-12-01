# MiniInfer final Colab experiment

Use a single-T4 runtime with the original pinned checkpoint. The suite has a
55-minute experiment budget. Each stage updates `miniinfer-final-results.zip`.
The upload contains the original public harness, workload and dev data.

## Cell 1 · Locate artifacts, upload and verify

Use the SHA-256 printed by the bundle builder or supplied with the bundle.

```python
from google.colab import files
from pathlib import Path
import hashlib, io, subprocess, sys, tempfile, zipfile

root = Path("/content")
previous_dirs = []
for key in ("run_dir", "previous", "o1"):
    value = globals().get(key)
    if isinstance(value, (str, Path)) and Path(value).is_dir():
        previous_dirs.append(Path(value).resolve())
previous_dirs += [p.parent.parent for p in root.glob("*/results/model.json")]
previous_dirs = list(dict.fromkeys(previous_dirs))
print("Previous runs:", previous_dirs)

expected_sha = input("Bundle SHA-256: ").strip().lower()
raw = files.upload()["miniinfer-final-colab.zip"]
assert hashlib.sha256(raw).hexdigest() == expected_sha
final_dir = Path(tempfile.mkdtemp(prefix="miniinfer-final-", dir=root))
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall(final_dir)
```

## Cell 2 · Run all stages

To preserve results across VM reclamation, mount Google Drive before this cell
with `from google.colab import drive; drive.mount("/content/drive")` using
separate Python lines. If already mounted, the cell creates a unique mirror.

```python
cmd = [sys.executable, "-u", "-m", "scripts.final_run", "--minutes", "55"]
for directory in previous_dirs:
    cmd += ["--previous", str(directory)]
if globals().get("recovered_model"):
    cmd += ["--model-dir", str(recovered_model)]
drive_root = Path("/content/drive/MyDrive")
if drive_root.is_dir():
    cmd += ["--mirror", str(drive_root / final_dir.name)]
run = subprocess.run(cmd, cwd=final_dir)
print("Runner exit code", run.returncode)
```

## Cell 3 · Download results

```python
files.download(str(final_dir / "miniinfer-final-results.zip"))
```

## Recover an expired runtime

If variables are missing, Cell 1 finds prior run metadata and Cell 2 also
looks in the Hugging Face cache. If the VM was replaced and the cache is
empty, restore the pinned snapshot on Colab after Cell 1.

```python
from huggingface_hub import snapshot_download

recovered_model = snapshot_download(
    "Qwen/Qwen2.5-1.5B-Instruct",
    revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
```

If a new VM is missing compatible dependencies, use the existing safe
overlay installer below. It accepts installed packages and aborts if the
resolver proposes changes to PyTorch or the GPU stack. Then run Cell 2.

```python
(final_dir / "results").mkdir(exist_ok=True)
subprocess.run([sys.executable, "scripts/colab_run.py", "dependencies"],
               cwd=final_dir, check=True)
print((final_dir / "results/dependencies.json").read_text())
(final_dir / "results").rename(final_dir / "dependency-setup")
previous_dirs.insert(0, final_dir)
```

After an interrupted run, download the current ZIP or retrieve the last stage
snapshot from Drive. For a fresh retry on the same VM, upload and extract into
a new directory and reuse the existing cache and dependency overlay. The
runner keeps successful arm results and diagnostics when another arm fails.
