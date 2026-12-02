# Architectural sprint decisions and implementation

## Verified starting point

Kaggle dual Tesla T4, SM75, PyTorch 2.11.0+cu130, Python 3.13.16. The FP16 snapshot is `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The archived 24 source digests matched Git commit `79a840793750c53f7d1208d8e79fad3fcad336e3`, tagged locally as `stable-t4-654.5`. The original ZIP is in `artifacts/sprint-v2-results/` and has SHA-256 `0edd488d376b84f8bc52fe33e07411d391b49e54ce17cc4d6af63566dc3e1962`. The builder checks the starter and all five input digests before packaging.

```bash
python -m miniinfer.cli serve --model-dir "$FP16_MODEL" --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --devices cuda:0,cuda:1 --decode-kv view --fused-norm --fused-qkv --fused-mlp
```

Stock 300-request submission measurement 654.5 tok/s, p99 TTFT 1.170 s, zero failures, 200 rows. Fresh/warm 649.6/655.6 tok/s, 46% dev. Three fresh repeats gave 649.7, 657.8 and 656.1 tok/s. Peak summed VRAM 14,510 MiB. All 50 fresh batched dev generations eventually diverged from the HF sequence, although the 12-step teacher-forced gate matched top-1 throughout. Three archived singleton dev probes reached EOS without a token mismatch. The new diagnostic repeats singleton teacher forcing on the earliest actual batched divergences, with top-two scores and exact prompt IDs. The origin of every batched mismatch remains unresolved.

## Optimization decisions

| Candidate | Empirical motivation | Acceptance evidence |
| --- | --- | --- |
| TP2 | Supplied vLLM measurements were 581.08 tok/s for replicas, 607.73 for FP16 TP2 and 670.17 for AWQ TP2. PCIe cost and crossover depend on the implementation. | Local two-rank FP32 fixture, then real-model per-layer, KV, greedy and prefix tests. Save topology, NCCL timings, workload measurements and rank profiles. |
| Packed AWQ | Dense GEMM consumed 76% of the archived device-kernel time. Original Apache-2.0 WMMA kernel consumes packed words directly, with group-aligned input shards and independent output splits per fused component. | Pinned publisher hash, known signed-word fixture, dense AWQ oracle, timings by projection and independent dev grades. TP2 uses different local matrix shapes and receives its own screen. |
| CUDA graphs | Numerical drift arose when inactive rows changed batch geometry. | Same-size eager/compact/capture ladder, cache canaries, repeated replay, unchanged numerical thresholds and real serving hit rate. |
| Work-aware routing | The stable replicas emitted 11,919 and 10,817 tokens including warmups, while serving 149 and 153 requests. | Compare a bounded change to tie breaking by outstanding requested output budget. Live token counts reduce this estimate. Both eligible workers retain natural prefix-cache admission. |
| cuBLASLt | Batch 16 was the most common dense decode shape on each replica. BLAS heuristics vary by shape. | Isolated projection timings and numeric checks, then gated serving. |
| Compressed KV | FP16 KV uses 28 KiB/token. Measured attention accounted for 14.4% of profiled kernel time. | Record standalone FP16 and INT8 materialization timings. Defer production compressed attention and TurboQuant pending a fused kernel and evidence of benefit. |

The quantized weights are the publisher's GEMM W4 checkpoint at `3ecffa0ceb27851800f45519bab9c457a04405e1`. Packed signed int32 words hold eight channels, scales cover groups of 128 input channels, and zero points are subtracted before scaling. The license for MiniInfer's original CUDA source is Apache-2.0. It uses the CUDA toolkit WMMA API and PyTorch's extension build support. Ninja is a build dependency under Apache-2.0. No serving-engine implementation is embedded. [Publisher configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-AWQ/blob/3ecffa0ceb27851800f45519bab9c457a04405e1/config.json) · [AutoAWQ checkpoint packer](https://github.com/casper-hansen/AutoAWQ/blob/main/awq/modules/linear/gemm.py) · [PyTorch BLAS preference](https://docs.pytorch.org/docs/2.11/backends.html#torch.backends.cuda.preferred_blas_library)

## Qualification

The notebook reserves time for a control and three finalists, independent fresh server starts and the original submission simulation. It applies a dev floor of max(44%, observed HF dev minus four percentage points). The official accuracy guard uses hidden labels. Among fully qualified submissions within 0.5% of the best measured throughput, the selector prefers candidates whose three p99 measurements are all below 1.3 seconds. All scored windows use the stock request order, concurrency and warmups. Diagnostic profiling is separate. Candidate failure retains stage logs, partial evidence and the stable control.

Local verification uses Intel Core i5-1235U and synthetic checkpoints without CUDA. GPU kernel compilation, collective performance, graph parity, full-weight accuracy, warm/fresh official timings and the new submission require Kaggle. See the [graph and KV investigation](graph-attention.md).

Independent review checked AWQ nibble order, WMMA indexing and barriers, rank-local GQA/KV partitioning, the scheduler command stream, graph fallback evidence, setup recovery and harness fairness. Review changes require positive replay deltas on every logical worker during a graph-labeled timed window, export setup failures, and report attention diagnostics independently. Both ranks inherit the supervised stage process group so a timeout can reclaim both GPUs.

The integrated CPU suite passed 134 tests with 33 hardware or checkpoint skips. Ruff and dependency checks passed. The wheel includes the CUDA source required for JIT compilation. This local milestone used synthetic checkpoints and two CPU Gloo ranks.
