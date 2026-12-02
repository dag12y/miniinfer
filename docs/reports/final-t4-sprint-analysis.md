# MiniInfer final dual-T4 sprint analysis

## 1. Final performance

**Combined QKV and MLP gate/up packing won.** It measured **649.6 tok/s fresh, 655.6 tok/s warm, and 654.5 tok/s in the submission-producing run**. The submission improved on MiniInfer’s previous submission by **8.78%** and trailed the official vLLM AWQ submission by **2.04%**, with **19.70% lower p99 TTFT**. MiniInfer passed the measured timing and dev gates. Hidden accuracy and an actual leaderboard score remain unverified.

| Winner run | Output tok/s | Output tokens | Wall time (s) | TTFT p50 / p99 (s) | TPOT p50 / p99 (ms) | Dev accuracy | Peak total VRAM (MiB) | Timed failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full fresh | 649.6 | 22,656 | 34.9 | 0.105 / 1.002 | 34.8 / 49.0 | 23/50 (46%) | 14,510 | 0/300 |
| Full warm | 655.6 | 22,610 | 34.5 | 0.107 / 1.058 | 35.1 / 47.6 | 23/50 (46%) | 14,510 | 0/300 |
| Submission | 654.5 | 22,630 | 34.6 | 0.102 / 1.170 | 34.9 / — | Hidden labels unavailable | 14,510 | 0/300 |

Fresh starts new replica processes and runs two untimed stock warmups before timing all 300 requests at concurrency 32. Warm immediately repeats the same workload on the resident server with zero extra warmups. Dev accuracy uses a separate server and the 50 labeled questions. Submission throughput comes from a separate fresh harness run before generating the 200 test answers. The stock harness reports median TPOT only, and the submission stage did not export per-request TPOT. VRAM is the harness’s sampled maximum of the sum across both GPUs. Reported wall time is rounded, and throughput uses the unrounded elapsed time. See `both/full/{fresh,warm}.json`, phase request records and dev grades, and `both/submission-metrics.json`.

### Historical comparison

Deltas use the listed historical throughput as the denominator. The experiment and submission columns preserve the distinction between the two measurement types.

| Historical reference | Output tok/s | Winner fresh delta | Winner warm delta | Winner submission delta |
|---|---:|---:|---:|---:|
| MiniInfer previous experiment, fresh | 624.5 | +4.02% | +4.98% | +4.80% |
| MiniInfer previous submission | 601.7 | +7.96% | +8.96% | **+8.78%** |
| vLLM FP16 replicas, experiment | 581.08 | +11.79% | +12.82% | +12.64% |
| vLLM FP16 TP2, experiment | 607.73 | +6.89% | +7.88% | +7.70% |
| vLLM AWQ TP2, official submission | 668.1 | −2.77% | −1.87% | **−2.04%** |
| Stretch target | 1,000 | −35.04% | −34.44% | −34.55% |

Against the previous MiniInfer submission, p99 TTFT rose **53 ms (+4.74%)** from 1.117 s, median TPOT fell from 38.3 to 34.9 ms, and sampled peak VRAM fell 102 MiB. Against the official AWQ submission, p99 TTFT fell **287 ms (−19.70%)** from 1.457 s, median TPOT fell from 42.2 to 34.9 ms, and sampled peak VRAM was 14,510 vs 26,278 MiB. These are observed cross-run differences. The FP16 vLLM figures are from its own 300-request screen at concurrency 32. The vLLM AWQ submission uses a distinct quantized checkpoint and TP2. Generated lengths, batch composition, scheduling, caches, and runtime differ across runs. The in-sprint control is the strongest comparison for the packing change, and only the winner was repeated. See [historical MiniInfer report](dual-t4-sprint.md), prior archived `norm/submission-metrics.json`, and the sibling `llm-Inference/results/combined/combined/20261201T204613226230Z/` files `results.csv` and `official-awq/official-metrics.json`.

## 2. Optimization comparison

Every arm adds its listed option to `--decode-kv view --fused-norm`. All seven passed their pinned-checkpoint JUnit candidate test and the focused teacher-forced gate with **12/12 top-1 matches to both HF and control**. QKV, gate/up and combined packing also each passed both projection JUnit tests. The 64-request screen used a deterministic subset of the original ordered workload at concurrency 32. Selection promoted control and the three fastest alternatives that passed the 1.5 s screen latency gate. Screen failures were zero for every arm.

| Candidate and added flags | Gate | Screen tok/s (vs control) | Screen p99 TTFT (s) | Screen median TPOT (ms) | Outcome |
|---|---|---:|---:|---:|---|
| `control` | Pass | 415.5 | 1.281 | 36.0 | Reference. Third in full ranking by fresh throughput. |
| `qkv` · `--fused-qkv` | Pass + projection | 360.8 (−13.17%) | 1.271 | 36.3 | Last in screen. No full run. |
| `gate_up` · `--fused-mlp` | Pass + projection | 432.5 (+4.09%) | 1.253 | 35.0 | First in screen, second in full. Small fresh gain and slower fresh p99 than control. |
| `both` · `--fused-qkv --fused-mlp` | Pass + projection | 429.2 (+3.30%) | 1.302 | 34.6 | First in both full throughput phases. Passed repeat and submission checks. |
| `decode_metadata` · `--compact-decode` | Pass | 425.6 (+2.43%) | 1.130 | 37.1 | Best screen p99, fourth in full. Fresh throughput and p99 regressed against control. |
| `chunk512` · `--prefill-chunk-size 512` | Pass | 415.1 (−0.10%) | 1.350 | 36.1 | Outside promotion slots. Slower screen and worse p99 than control. No full run. |
| `chunk1024` · `--prefill-chunk-size 1024` | Pass | 369.4 (−11.10%) | 1.248 | 37.9 | Outside promotion slots. Throughput loss outweighed lower screen p99 in the ranking. No full run. |

| Full finalist | Fresh / warm tok/s | Fresh / warm p99 TTFT (s) | Fresh / warm TPOT p50 (ms) | Fresh / warm TPOT p99 (ms) | Fresh / warm dev | Fresh / warm peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Control | 622.6 / 623.6 | 1.057 / 0.972 | 36.7 / 37.2 | 48.8 / 45.7 | 46% / 48% | 14,612 / 14,612 |
| Gate/up | 624.6 / 642.6 | 1.238 / 0.981 | 35.9 / 36.0 | 52.2 / 43.3 | 48% / 48% | 14,502 / 14,690 |
| Both | **649.6 / 655.6** | 1.002 / 1.058 | **34.8 / 35.1** | 49.0 / 47.6 | 46% / 46% | 14,510 / 14,510 |
| Decode metadata | 617.1 / 630.9 | 1.160 / 1.012 | 37.1 / 37.2 | 56.9 / 47.1 | 46% / 50% | 14,612 / 14,614 |

All eight full timed phases had zero failures and passed both gates. Gate/up gained **0.32% fresh / 3.05% warm** over control. Compact metadata changed throughput **−0.88% fresh / +1.17% warm**. Chunking split the gate’s 1,109-token probe into three prefills at 512 and two at 1,024, versus one for control. Graphs ran as a diagnostic, and INT4 AWQ had no MiniInfer arm. There is no current sprint screen or full workload result for either. See `summary.json`, `*/{candidate.xml,gate.json,screen/screen.json}`, finalist `full/` results and archived `scripts/final_run.py`.

## 3. Winning configuration

The archived launch used the following command with `MODEL_DIR` set to the pinned local snapshot and `MINIINFER_TOKEN_AUDIT=1`.

```bash
MINIINFER_TOKEN_AUDIT=1 python -m miniinfer.cli serve \
  --model-dir "$MODEL_DIR" --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --devices cuda:0,cuda:1 --decode-kv view --fused-norm --fused-qkv --fused-mlp
```

Two process-isolated FP16 model replicas each serve one Tesla T4 through a single streaming HTTP frontend. The router selects the fewest pending requests, with rotating ties. Each replica uses continuous batching, a contiguous KV cache with direct views on eligible single-token steps and gather for other steps, and prefix caching. Runtime defaults include 32 batch slots and an 8,192-token prefix cache per replica, 4,096-token context, 2,048-token prefill budget and 32-token cache blocks. Packed QKV and gate/up each use one projection call per group. The runtime uses MiniInfer’s model implementation with PyTorch GEMM and SDPA, and uses the checkpoint tokenizer, chat template and EOS configuration. CUDA graphs, compact metadata, explicit prefill chunk caps and INT4 are disabled.

The combined arm beat control by **4.34% fresh and 5.13% warm** and had the lowest median TPOT in both full phases. Its fresh p99 TTFT was 55 ms lower than control’s, and its warm p99 was 86 ms higher. Both phases cleared the latency threshold. Ranking put throughput first among arms passing the dev and latency gates. This arm then passed all three fresh validation runs and the submission integrity check, which ended selection. See `summary.json`, `source.json`, archived `cli.py`, `engine.py`, `model.py` and `replicas.py`.

## 4. Reproducibility

Each repeat started a new server and used the two stock warmups. The initial full fresh result and the submission run are separate from these three repeats.

| Repeat | Output tok/s | Output tokens | TTFT p99 (s) | TPOT p50 / p99 (ms) | Dev | Peak MiB | Timed failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 649.7 | 22,655 | 1.142 | 35.4 / 57.1 | 23/50 | 14,510 | 0/300 |
| 2 | 657.8 | 22,675 | 0.987 | 35.4 / 49.1 | 23/50 | 14,510 | 0/300 |
| 3 | 656.1 | 22,800 | 1.220 | 34.9 / 58.6 | 23/50 | 14,510 | 0/300 |

| Repeat statistic | Mean | Minimum | Maximum | Sample SD |
|---|---:|---:|---:|---:|
| Throughput (tok/s) | 654.53 | 649.7 | 657.8 | 4.27 |
| p99 TTFT (s) | 1.1163 | 0.987 | 1.220 | 0.1186 |
| Median TPOT (ms) | 35.23 | 34.9 | 35.4 | 0.29 |
| p99 TPOT (ms) | 54.93 | 49.15 | 58.57 | 5.06 |
| Dev accuracy | 46% | 46% | 46% | 0 pp |
| Peak VRAM (MiB) | 14,510 | 14,510 | 14,510 | 0 |

Throughput median was 656.1 tok/s, the 8.1 tok/s range was 1.24% of the mean, and the sample coefficient of variation was 0.65%. TTFT p99 varied by 233 ms across repeats. The maximum p99 retained 280 ms of headroom. All three repeats occurred within one Kaggle sprint, so this tests restart variability on that allocation. See `both/repro-{1,2,3}/` and `summary.json`.

## 5. Correctness and unresolved issues

- **Projection packing.** Across 28 layers, all 168 QKV, 56 gate/up and 224 combined packed slices exactly matched their source tensors after BF16→FP16 conversion. The combined conversion changed 134,035 values relative to source precision, explaining why a direct comparison against BF16 had failed previously. Singleton and mixed/ragged prefill-plus-decode probes passed logit and layer KV tolerances, with zero top-1 mismatches. Gate/up was exact on these probes. Both and QKV had the same worst mixed-batch absolute deltas versus unpacked eager of 0.06640625 in logits, 0.0625 in keys and 0.115234375 in values. The serve-path gate also exercised cancellation and slot reuse. See `{qkv,gate_up,both}/component-*.json`, `projection.xml` and `gate.json`.
- **CUDA graphs.** The five-live-row, 24-step teacher-forced diagnostic found zero deltas for gather→view, view→static exact, static padded→bucketed and bucketed static→captured replay on that fixture. The exact-static→padded-static transition produced max deltas of 0.0703125 logits, 0.25 keys and 0.04296875 values, with all 120 token decisions matching at each transition. Prior failures and dynamic slot reuse under production traffic remain open. There was no graph-enabled service qualification or performance result, and winning runs recorded zero replay steps. See `control/diagnostics/graph.json` and [prior graph findings](dual-t4-sprint.md).
- **INT4 AWQ.** The sprint ran the pinned FP16 model. It contains no MiniInfer SM75 AWQ kernel validation, packing conversion proof, generation parity, accuracy results or timing for INT4. Historical vLLM AWQ used a separate four-bit checkpoint and TP2 and scored 44–46% dev across its three validation runs. That validates the historical configuration only. See `model.json`, [sprint design record](dual-t4-sprint.md), and the sibling vLLM `results.csv` and `official-awq/plan.json`.
- **Generation parity.** Matching prompt hashes and generation limits were verified for the finalists. The winner matched control on **273/302** fresh workload sequences (includes two warmups), **272/300** warm, and **43/50 fresh / 41/50 warm** dev sequences. The winner’s dev sequences matched serial HF exactly on **0/50** in each phase, with **19/50** extracted predictions matching HF in each phase. Control also matched **0/50** full HF sequences and 18/50 fresh and 19/50 warm extracted predictions. The winner’s three repeats matched 274, 273 and 274 of 302 workload sequences against control. Prompt equality and short component parity coexist with sequence drift under serving. The control’s O1 probe found a first recorded HF top-1 disagreement at a zero HF logit gap. Three separate singleton diagnostic prompts running in FP16 showed no teacher-forced top-1 disagreement with FP16 HF before EOS or the limit. Batched numerical differences, near-ties and divergent histories remain areas to isolate. The archive does not establish the root cause. See the token audits, `dev-*-divergence.json`, `control/o1-parity.json` and `control/diagnostics/dev_divergence.json`.

## 6. GPU profiling

The paired offline profiles used **GPU 0 only**, 8 equal-length requests, 1,440 prompt tokens per request, a 16-token generation limit and a disabled prefix cache. The decode traces cover 15 steps. These measurements describe a fixed synthetic batch. The full service mixes prefill and decode, has two replicas, and usually reuses prefixes.

| Metric | Control | Winner | Change |
|---|---:|---:|---:|
| Offline decode throughput (tok/s) | 335.96 | 379.28 | +12.90% |
| Decode step median / p90 (ms) | 22.54 / 23.87 | 20.78 / 21.12 | −7.81% / −11.52% |
| Offline prefill throughput (prompt tok/s) | 4,914.57 | 4,751.16 | −3.33% |
| Device kernel events | 12,285 | 10,185 | −17.09% |
| `cudaLaunchKernel` API calls | 8,490 | 8,490 | 0 |
| `cudaLaunchKernelExC` API calls | 840 | 0 | −840 |
| `cuLaunchKernel` API calls | 2,955 | 1,695 | −1,260 |
| `cudaGraphLaunch` API calls | 0 | 0 | 0 |
| `mm` + `addmm` operator calls | 2,955 | 1,695 | −42.64% |
| Summed device kernel time (ms) | 269.49 | 267.12 | −0.88% |
| `mm` + `addmm` device time (ms) | 206.48 (76.6%) | 203.09 (76.0%) | −1.64% |
| Efficient attention device time (ms) | 38.68 (14.4%) | 38.54 (14.4%) | −0.37% |
| Offline peak PyTorch allocation (MiB) | 3,987 | 4,188 | +201 |

The raw traces show where the launch count changed. The archived summary’s 8,490 counts one API name, while driver and extended runtime launches declined. Device kernel events directly count the recorded kernels. The traces use SM75 FP16 Tensor Core GEMM kernels and CUTLASS efficient attention. Packing eliminated many GEMM calls, while larger packed matrices still did nearly the same device work. Kernel-time sums and the separate offline timing runs measure different things. The synthetic allocation counter is also distinct from the service’s sampled total VRAM. See `{control,both}/profile/{profile.json,decode-trace.json,trace-summary.json,operators.txt}`.

**Isolated FP16 projection timing on one T4.** Each cell gives separate projections → packed projection in milliseconds. These CUDA-event microbenchmarks isolate shapes and have a different scope from the model trace.

| Projection shape (N × K) | M=1 | M=8 | M=16 | M=256 |
|---|---:|---:|---:|---:|
| QKV (2,048 × 1,536) | 0.0784 → 0.0426 | 0.0778 → 0.0498 | 0.0785 → 0.0506 | 0.2022 → 0.1139 |
| Gate/up (17,920 × 1,536) | 0.2983 → 0.2865 | 0.2834 → 0.2743 | 0.3258 → 0.2845 | 0.8021 → 0.7888 |

QKV took 36.0% less time at M=8, while gate/up took 3.2% less. The isolated QKV improvement did not carry over to the standalone QKV service screen. Control’s attention probe at batch 8 measured 0.141 ms for efficient SDPA versus 0.557 ms for math SDPA. The historical projection breakdown identified gate/up, MLP down and the vocabulary head as major costs. This sprint’s winner trace confirms GEMM dominance at the operator level. See `control/diagnostics/{gemm,linear_calls,attention_norm}.json` and the [prior profile breakdown](dual-t4-sprint.md).

**GPU utilization.** Arithmetic means of recorded one-second `nvidia-smi` samples, in GPU 0 / GPU 1 order, were **71.0% / 80.6% → 79.4% / 74.2% fresh** and **81.5% / 70.2% → 82.4% / 82.1% warm**. The corresponding sample counts per GPU were 40 → 38 fresh and 37 → 35 warm. Fresh capture includes stock warmups. Both winner GPUs reached 100% in at least one sample in each full phase. The offline telemetry averaged 20.4% → 24.4% on GPU 0 and 0% on GPU 1 over the entire profiler subprocess, including loading and gaps. These activity readings cannot identify Tensor Core occupancy, DRAM bandwidth, SM occupancy, or the fraction of service time lost to launch overhead. Completion shares and scheduler batch utilization are separate counters. See `{control,both}/full/*-gpu.csv` and `{control,both}/profile/gpu.csv`.

The largest remaining measured device cost is projection GEMM, followed by attention. CPU-side launch and dispatch overhead are plausible contributors given the trace and the gap between summed kernel time and observed step timing, but their service-level cost is unmeasured. The submission replicas reported ~99.3% prefix hit rates and ~30–31% engine batch utilization against their configured slot counts. Those counters and the repeat tail-latency spread support inspecting scheduling, batch shapes and drain time before attributing idle periods to GPU math.

## 7. Competition qualification and integrity

- **Hardware and checkpoint.** The Kaggle run on December 2, 2026 used two Tesla T4s (SM 7.5), Python 3.13.16 and PyTorch 2.11.0+cu130 (CUDA 13.0). Qwen/Qwen2.5-1.5B-Instruct used revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, loaded in FP16. The source manifest records commit `79a840793750c53f7d1208d8e79fad3fcad336e3`. All 24 listed source files and all five harness/data inputs matched their recorded SHA-256 values. The five harness/data inputs and recorded starter notebook hash also matched the read-only copies in the sibling competition repository. The archive records the checkpoint revision and weight file size. It does not include the weight bytes for an independent weight hash. See `environment.json`, `packages.json`, `model.json`, `source.json` and `miniinfer-src/final-manifest.json`.
- **Latency.** Submission p99 TTFT was **1.170 s**, 330 ms below the **≤1.500 s** rule. Full fresh/warm and all three repeats passed too. None of the winner’s 1,500 archived per-request records across full fresh/warm and the repeats exceeded 1.500 s. The separate submission run exports an aggregate p99. See `both/submission-metrics.json`, request records and the sibling competition starter notebook.
- **Accuracy.** Serial pinned HF scored **24/50 (48%)**. The local floor was **22/50 (44%)**. The winner scored **23/50 (46%)** in both full dev passes and every repeat, one answer above that floor. I independently rescored the archived dev predictions against the labeled CSV. The 200 test labels and hidden baseline accuracy are absent. Competition qualification on accuracy therefore remains unverified.
- **Submission.** The archive’s root and winner CSVs are byte-identical with SHA-256 `3685d74c37165ffe8bbaba8096abb12297494df970664f867170575cdef05c7d`. The header matches the sample. All **200 distinct IDs** match test and sample order, all answers are nonempty, and every row carries the measured **654.5** and **1.17**. The server log contains 502 successful chat POSTs, covering 2 warmups, 300 timed requests and 200 test answers. Timing-stage replica completions total 302, split 147/155, and each replica reports zero pending requests and no failure. The runner checked completion again after test generation. See `submission.csv`, `both/submission-{metrics.json,server.log}` and `miniinfer-input/data/{test,sample_submission}.csv`.
- **Projected score.** The verified starter formula gives **654.5 ÷ 30 = 21.82** at two decimals if hidden accuracy qualifies. This meets the starter’s **Excellent** threshold of 20 and is **0.45 points below** the historical vLLM AWQ score of **22.27**. The starter assigns **0** if either eligibility condition fails. The archive establishes the measured submission metrics and local eligibility checks. It contains no leaderboard result for this CSV.

The ZIP passed `unzip -tq` for all 245 entries. Its SHA-256 is `0edd488d376b84f8bc52fe33e07411d391b49e54ce17cc4d6af63566dc3e1962`. Extraction into `artifacts/sprint-v2-results/verified-extract/` matched every file in the pre-existing `miniinfer-results/` mirror byte for byte. No independent published ZIP checksum or signature was supplied. I recomputed token totals and TTFT p99 and TPOT p50/p99 for all 18 archived timed request files, rehashed the output IDs for all 29 raw/digest audit pairs, and recomputed the kernel totals from both raw traces. Evidence paths in this report are relative to the extraction unless another location is named.

Local verification on the Intel Core i5-1235U used tiny CPU fixtures. Ruff passed. The full pytest run stalled entering Starlette’s test client in the first serving test. Bounded follow-up checks confirmed 115 passes and 25 skips across the other test modules and two serving tests. The sprint’s pinned-checkpoint GPU results come from the archived Kaggle tests.

## 8. Highest-value next steps

1. **Evaluate an SM75-native INT4 weight-only GEMM path.** Start with gate/up and down and measure the actual small decode shapes and vocabulary head separately. GEMM occupies 76% of the winner’s traced kernel time. Establish FP16 and trusted AWQ references, verify packing, quantify output and dev accuracy effects, and use GPU counters to distinguish weight traffic from arithmetic and dequantization costs. Historical vLLM AWQ shows a qualifying performance comparison near 668 tok/s, with no evidence for a 1,000 tok/s MiniInfer result.
2. **Qualify bucketed CUDA graph replay and reduce decode dispatch overhead.** The fixed bucket’s replay matched bucketed eager in the probe. Exercise changing batches, slot reuse, width boundaries and long-lived replay before benchmarking. Measure replay hit rate, host scheduling gaps, device allocation and p99 TTFT alongside throughput. The current service is eager and retains 10,185 kernel events in the fixed decode trace.
3. **Improve replica scheduling and effective decode batch size at concurrency 32.** Measure token-weighted load, batch shapes, prefill interruptions and the end-of-workload drain under the stock harness. Consider routing on outstanding token work and coordinating prefill/decode to keep both replicas occupied. Check output drift and p99 TTFT alongside throughput. The high prefix hit rate and weak chunk-cap screens make another blanket chunk-size sweep a lower priority.

**1,000 tok/s remains a stretch on dual T4.** The measured submission would need **+52.79% throughput**. At the same 22,630 output tokens, the workload would have to complete in **22.63 s**, about **34.6% less time** than the submission run. The best repeat was 657.8 tok/s. The sprint gives no measured path to the target with FP16 packing, metadata changes or the tested prefill caps. A substantial reduction in projection cost, combined with better dispatch and batching, makes it a research target. Any claimed gain needs the unchanged workload, fresh repeats, p99 TTFT and an accuracy gate.
