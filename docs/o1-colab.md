# O1 single-T4 A/B

The prior Colab run validated engine 460d066. Its fresh measured 324.7 output tokens/s and 1.981 s p99 TTFT with 23/50 dev answers correct. The source archive contains aggregates only. The net gap versus the historical 24/50 score cannot identify which items differed. [Baseline evidence](reports/colab-460d066/README.md)

O1 is selectable with `--decode-kv view`; the default is `gather`. At width one, the view path orders rows by slot once and passes basic strided K/V slices to PyTorch SDPA. A single regularly spaced run or two contiguous runs avoid copying historical K/V. Other layouts fall back to the gather implementation. Request slots and their KV ownership stay fixed; caller order is restored before vocabulary projection. Grouped query heads, causal bounds and precision follow the baseline. The cache metrics count single-token view and gather steps. A paged cache uses its existing reference implementation.

## Existing Colab notebook

Use the original notebook variable `run_dir` from the successful measurement. If the variable was lost, set it to the directory containing the original extracted `bench.py`, `data`, and `results/model.json`. Upload the locally generated `artifacts/colab/miniinfer-o1.zip`.

```python
from google.colab import files
from pathlib import Path
import io, subprocess, sys, tempfile, zipfile

previous = Path(run_dir).resolve()
assert (previous / "results/model.json").is_file()
(raw,) = files.upload().values()
o1 = Path(tempfile.mkdtemp(prefix="miniinfer-o1-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall(o1)
```

```python
subprocess.run([sys.executable, "-u", "scripts/o1_run.py", str(previous)], cwd=o1, check=True)
```

```python
files.download(str(o1 / "miniinfer-o1-results.zip"))
```

The runner verifies the bundle, baseline source and original inputs, activates offline model loading and tests CUDA before timing. It compares 128 teacher-forced positions using the gathered path, the candidate and HF. The check records per-step maximum logit differences, top-token agreement and the HF top-two margin at the first candidate/HF disagreement. Any candidate/control token mismatch on that fixture stops the benchmark.

Both arms use the same runtime and checkpoint. The control loads the original 460d066 engine and profiler from the previous directory. The candidate uses O1 with views enabled. Each arm gets a new server, the original two warmup requests, the timed 300-request pass at concurrency 32 and one timed replay with zero extra warmup. An independent fresh server scores the 50 dev questions twice with the original scorer. This keeps dev traffic out of both workload timing windows. Synthetic profiles cover batch sizes 1 and 16, with two traced batch-16 decode steps. An independent batched HF greedy pass scores the same 50 questions after timing.

Inspect `view-minus-gather.json` for absolute deltas, `arms.json` for both measurements and `dev-differences-{fresh,warm}.json` for paired predictions and correctness. Each arm retains logs, VRAM and utilization samples, usage counters, the operator table and the raw trace. Fixed-order, single-pair measurements can be sensitive to thermal and load variation. Use repeat measurements before promoting the candidate to default.
