# O2/O3 single-T4 graphs and fusion

O1 left one decisive number: a decode step costs 27.71 ms at batch 1 and 28.59 ms
at batch 16 on the view path, so 16x the arithmetic buys 3.2% more time. The step
is bound by roughly 1,285 kernel launches per forward, not by the GPU. [O1 measured
evidence](reports/o1-evidence/README.md)

O2 captures the single-token step into a CUDA graph so a step becomes one replay.
O3 packs the query/key/value projection and the gate/up projection and uses the
fused RMSNorm kernel, cutting launches without changing the arithmetic. Both are
opt-in and both fall back to the untouched eager path.

## Why one graph serves every batch size

`scaled_dot_product_attention` aligns the query batch axis with the key batch
axis, so a captured decode graph can only hand SDPA a basic slice of KV. Selecting
live rows with `index_select` would reintroduce the per-layer gather that O1
removed. Instead a graph covers the whole slot axis: row `i` always reads and
writes cache slot `i`. Rows with no live request point at one reserved scratch
slot and use a mask that admits a single column, so they cannot corrupt a live
cache line. Only the attended prefix width is bucketed, because it appears in
tensor shapes.

The engine therefore reserves one extra KV slot when graphs are enabled. `max_batch_size`
stays 32, so the cache holds 33 slots and slot 32 is the scratch slot, which is
never assigned to a request.

Graphs are captured lazily on first use, share one graph pool, and are evicted
least-recently-used past `--graph-max-shapes` (default 16). A capture failure
records `graph_failure`, sets `graph_fallback_steps` and uses the eager forward
for the rest of the run, so a hostile runtime costs speed and not correctness.

## Existing Colab notebook

Reuse the `run_dir` from the successful O1 measurement. It must be the directory
containing the original `bench.py`, `data`, `deps` and `results/model.json`. Do not
restart the runtime, reinstall packages or re-download the checkpoint.

Upload the bundle from `/home/dagm/Downloads/miniinfer-o2-o3-colab.zip`.

### Cell 1 · upload and print the digest

```python
from google.colab import files
import hashlib

(raw,) = files.upload().values()
print(len(raw), "bytes")
print(hashlib.sha256(raw).hexdigest())
```

The runner re-verifies every bundled source against `o2-manifest.json`, so a
truncated or edited bundle stops before any model work starts.

### Cell 2 · extract

```python
from pathlib import Path
import io, tempfile, zipfile

previous = Path(run_dir).resolve()
assert (previous / "results/model.json").is_file()
assert (previous / "bench.py").is_file()

o2 = Path(tempfile.mkdtemp(prefix="miniinfer-o2-", dir="/content"))
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    archive.extractall(o2)
print(o2, sorted(p.name for p in o2.iterdir()))
```

### Cell 3 · run

```python
import subprocess, sys

subprocess.run([sys.executable, "-u", "scripts/o2_run.py", str(previous)], cwd=o2, check=True)
```

Roughly half an hour on a T4. Progress streams one line per arm and phase. Each arm
is written to `results/arms.json` as soon as it finishes, so an interrupted run
still leaves usable evidence. The runner refuses to start if the extracted
directory already contains a `results/`; extract the bundle again for a clean rerun.

### Cell 4 · download

```python
from google.colab import files

files.download(str(o2 / "miniinfer-o2-results.zip"))
```

## What the run does

Before timing anything it binds port 8000, probes the GPU (exactly one visible
device, Tesla T4, SM 7.5, fp16 matmul), and writes `cuda.json`. Then two gates
must pass with no skipped test:

- `tests/test_graphs.py tests/test_o2_graph_parity.py -m gpu` — real capture at the
  real width against nine slots with five live rows, every replayed step compared
  with the eager forward including K/V, packed projection slices read straight out
  of the safetensors shards, and fused versus unfused logits on real weights.
- `tests/test_o1_parity.py` — the O1 teacher-forced comparison, re-run because
  `model.py` was refactored. It must still report the same single fp16 logit tie.

Then four arms run the unchanged original harness on the same runtime and
checkpoint. Every arm uses `--decode-kv view`, which O1 measured as the faster
layout:

| arm | flags |
| --- | --- |
| `control` | none |
| `graphs` | `--cuda-graphs` |
| `fused` | `--fused-norm --fused-qkv --fused-mlp` |
| `combined` | all four |

Each arm gets a fresh server, the original two warmup requests, the timed
300-request pass at concurrency 32, one timed replay with no extra warmup, and a
separate fresh server that scores the 50 dev questions twice. After the timed
passes each arm also profiles an offline decode step at batch 1, 8, 16 and 32.

An independent batched HF greedy pass scores the same 50 questions afterwards.

## What to read

- `arm-deltas.json` — every arm against `control`, for both phases, plus the
  offline decode-step delta per batch size. This is the headline file.
- `arms.json` — each arm's absolute numbers, flags, replica counters and screen.
- `<arm>/screen-summary.json` — decode step median and tokens/s per batch size, plus
  `graph_captures`, `graph_capture_s`, `graph_fallback_steps` and `graph_failure`.
- `graph-parity-graph_replay.json`, `graph-parity-fused_slices.json`,
  `graph-parity-fused_forward.json`, `o1-parity.json` — the capture and numerics
  gates. A replay gate reports its worst logit delta, the cache deltas and any
  greedy mismatch; the repair path is visible there rather than only in a pass.
- `dev-differences-{fresh,warm}.json` — paired predictions where any arm, another
  arm and HF disagree.
- `source.json` — the bundle manifest, including the original `bench.py` and
  dev/workload digests.

## How to judge it

A capture that silently failed is visible as a non-zero `graph_failure` or a large
`graph_fallback_steps` with no drop in decode step time; treat such an arm as
unmeasured rather than as a regression. An arm whose offline screen could not run
keeps its timed numbers and records `screen.error` instead, and its entry is then
missing from `screen_decode_step_median_ms`. A real graph win shows up first in
`decode_step_median_ms` at batch 1, because that batch carries almost no
arithmetic.

Promote graphs only if replay removes at least two thirds of the batch-1 step time
and `combined` throughput exceeds `control` in both phases with accuracy within one
dev question. If `fused` alone is flat, keep it: the fusion is what lowers the
per-step kernel count once launches stop dominating, and it should be re-measured
on top of graphs rather than judged alone.

Accuracy is not a pass/fail signal here. Graph replay reproduced the eager forward
to one float32 ulp locally, so any dev difference is the same greedy tie effect
that already separates O1 from HF.
