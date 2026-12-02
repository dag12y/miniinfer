# MiniInfer

MiniInfer is a small GPU inference engine for **Qwen2.5-1.5B-Instruct** (FP16 or its AWQ 4-bit checkpoint) on **Tesla T4s (SM 7.5)**. It serves an OpenAI-compatible streaming API through independent per-GPU replicas, with continuous batching, a block prefix cache, compacted KV slots, prewarmed decode CUDA graphs and hybrid INT4 projections. On the competition workload (two T4s, 300 requests at concurrency 32) it measured **923.4 output tok/s** (results and mechanisms: [docs/reports/v5-v6-hybrid-graphs.md](docs/reports/v5-v6-hybrid-graphs.md)).

## Installation

Use Python 3.11 or newer. For GPU serving, install a CUDA-enabled PyTorch build
with support for your GPU. The custom AWQ kernels also require a matching CUDA
toolkit with `nvcc` and a C++ compiler.

```bash
python -m pip install miniinfer-engine
miniinfer hardware
miniinfer serve --model-dir /path/to/Qwen2.5-1.5B-Instruct --devices cuda:0
```

To upgrade, run `python -m pip install --upgrade miniinfer-engine`. Pin the version
with `python -m pip install miniinfer-engine==0.1.0` for reproducible environments.

## How a request flows

1. **`serving.py`** exposes `/v1/chat/completions` (SSE streaming with usage) and `/metrics`.
2. **`replicas.py`** runs one worker process per GPU. A new request goes to the replica with the fewest pending requests; the worker tokenizes with the model's chat template, steps the engine, detokenizes incrementally and streams events back.
3. **`engine.py`** owns admission, the per-replica **prefix cache** (`prefix.py`: 32-token blocks in a radix-style tree with leaf eviction), chunked prefill under a token budget, and decode for every live request on each step.
4. **`model.py`** is a self-contained Qwen2 forward pass (no Transformers model code): packed QKV and gate/up, fused RMSNorm, RoPE tables, direct KV views, and a static decode path for graph capture.
5. **`graphs.py`** captures decode steps per (live rows, width bucket) and replays them.
6. **`awq.py` / `marlin.py` / `marlin_sm75/`** load the AWQ GEMM checkpoint, repack it for an SM75 Marlin kernel, and dispatch per projection and row count.

## Switches

CLI flags (`miniinfer serve --help`): `--devices cuda:0,cuda:1`, `--decode-kv view`, `--fused-norm`, `--fused-qkv`, `--fused-mlp`, `--awq`, `--cuda-graphs`, `--graph-max-shapes N`, `--work-aware`, `--prefill-budget`, `--batch-size`, `--max-context`.

Environment switches (all default off; the final configuration sets the first four):

| Variable | Effect |
|---|---|
| `MINIINFER_COMPACT_SLOTS=1` | Between steps, move the highest live request into the lowest free slot, so decode always reads one contiguous KV slice |
| `MINIINFER_GRAPH_PREWARM=1` | Capture every (rows 1..`MINIINFER_GRAPH_PREWARM_ROWS`, width in `MINIINFER_GRAPH_PREWARM_WIDTHS`) decode shape at startup into one shared graph pool |
| `MINIINFER_GRAPH_BUCKETS=1` | Bucket uniform-offset batches too, so all decode shapes share the masked layout |
| `MINIINFER_AWQ_HYBRID=1` | Marlin INT4 for gate/up and down at ≤ `MINIINFER_MARLIN_MAX_ROWS` (32) rows; dense dequantized FP16 for everything else |
| `MINIINFER_OVERLAP=1` | One-step lookahead: launch decode N+1 on device-fed tokens before the host reads step N (experimental) |
| `MINIINFER_PREFILL_PAD_RATIO=1.25` | Stop adding prefill rows once padding would exceed the ratio (lowers p99 TTFT) |
| `MINIINFER_ROUTE_BUDGET=1` | Route by remaining output budget first (measured −5%; kept for the record) |
| `MINIINFER_TIMING=1` | Per-stage host and CUDA timings in `/metrics` (adds overhead) |

## Tests

Tests use tiny deterministic CPU fixtures; GPU-only tests skip without CUDA.

```bash
python -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e '.[serve,bench]' pytest
.venv/bin/python -m pytest -q
```

`tests/test_hybrid.py` covers slot compaction, prewarmed graphs, hybrid dispatch, the padding cap, routing and overlap scheduling. Each new mode is checked token-for-token against the plain engine, including mid-sequence EOS and length limits.

## Kaggle

`scripts/v5_run.py` runs the measurement suite on Kaggle. Each arm gets a fresh server, the unmodified competition `bench.py` and the dev questions. The winner gets fresh repeats and an official run that writes `submission.csv`, and `--sweep` adds a concurrency sweep. The archived submission includes `llm-inference-sprint/build_notebook.py`. The extracted final notebook and benchmark results are in `artifacts/dagi-submission/`. Other tools: `scripts/bench_awq.py` (per-projection INT4 vs FP16 timings), `scripts/graph_diagnostics.py` (graph and eager parity), and `scripts/tp_launch.py` / `tp_probe.py` (TP2 parity probe).

## Reports

`docs/reports/` holds every stage with its evidence:

- `colab-460d066/` and `o1-evidence/`: V1 baseline and O1 direct KV views.
- `dual-t4-sprint.md`: two replicas and fused RMSNorm.
- `final-t4-sprint-analysis.md` and `experiment-results.md`: V2 packing and the V3/V4 suites.
- `graph-attention.md`: graph parity.
- `v5-v6-hybrid-graphs.md`: compaction, graphs, hybrid INT4, v7 tuning and v8 overlap.

`docs/research/` contains the V4 performance model and kernel research.

License: Apache-2.0 for original source; `src/miniinfer/marlin_sm75/` carries its own NOTICE.
