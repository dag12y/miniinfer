# v5–v6: slot compaction, hybrid INT4 and prewarmed decode graphs

Kaggle, two Tesla T4s (SM 7.5), the unmodified competition `bench.py` (300 requests at concurrency 32 after two sequential warm-ups), and 50 dev questions on the same server. Every row is a fresh server process. FP16 runs use `Qwen/Qwen2.5-1.5B-Instruct@989aa79`. AWQ runs use `Qwen/Qwen2.5-1.5B-Instruct-AWQ@3ecffa0`. Raw outputs are in the private kernels `dagmyibabe/miniinfer-v5-hybrid` and `dagmyibabe/miniinfer-v6-graphs` (`v5-results.zip`).

## Diagnosis from V4

- **Marlin was routed everywhere.** `awq-bench.json`: Marlin beats FP16 only for gate/up (2.9× at M=16) and down (1.9×) at decode sizes. It is slower for QKV and O at every size, and for every projection at prefill sizes of 128 rows or more. The V4 Marlin screen slowed both TTFT (0.30 → 0.50 s p50) and TPOT (36.3 → 40.8 ms).
- **Fragmented slots cost ~10 ms per step.** The timing arm measured 12–14-row decode steps at 38–39 ms against 26.5 ms for a contiguous 16. Fragmented slot sets fall back to gathered or masked attention.
- **The engine is host-bound.** The V4 timing arm measured ~23.5 ms of Python kernel issue per decode step against ~26 ms of GPU time.

## v5 (commit d952c92)

| Run | tok/s | p99 TTFT (s) | TPOT p50 (ms) | Dev | Gather steps |
|---|---:|---:|---:|---:|---:|
| FP16 control | 663.3 | 0.955 | 34.7 | 23 | 375 |
| compact | 693.5 | 0.954 | 33.4 | 23 | 0 |
| hybrid INT4 | 592.9 | 1.107 | 38.4 | 27 | 286 |
| hybrid + compact | 635.9 | 1.036 | 37.3 | 27 | 0 |
| compact repeats | 681.3, 668.8 | 1.172, 0.948 | | 23 | 0 |
| compact official | 675.6 | 0.998 | 33.9 | 23 | 0 |

Compaction removed every gather step for about +2–4%. Hybrid INT4 lost 11% even though its kernels are faster on the GPU. On a host-bound engine the Marlin wrapper's per-call Python work (device context, stream lookup, workspace cache; 56 calls per step) lengthened every step, and the GPU savings could not show.

## v6 (commit 7d7f833)

Compaction keeps live rows at `0..n-1`, so decode shapes reduce to (rows, width bucket). `MINIINFER_GRAPH_PREWARM=1` captures every shape for rows 1–20 and widths 1,536–2,816 at engine start (240 graphs across both replicas) into one shared memory pool. No timed step pays a capture. V4's lazy capture with a six-shape cap replayed only about 40% of steps.

| Run | tok/s | p99 TTFT (s) | TPOT p50 (ms) | Dev | Graph replays / fallbacks |
|---|---:|---:|---:|---:|---:|
| compact | 683.1 | 0.999 | 34.1 | 23 | — |
| + graphs | 721.3 | 1.062 | 32.3 | 23 | 2,039 / 2 |
| + hybrid INT4 | 931.4 | 1.228 | 25.4 | 28 | 1,966 / 0 |
| repeat 1 | 935.4 | 1.058 | 25.5 | 28 | 1,947 / 2 |
| repeat 2 | 921.0 | 1.041 | 25.7 | 27 | 1,918 / 2 |
| **official** | **923.4** | **1.020** | 25.7 | 27 | 2,112 / 2 |

Graphs alone added 5.6%. They also removed the host bottleneck that had hidden the INT4 kernels, so the same hybrid dispatch that lost 11% in v5 gained 29% inside graphs. The official run wrote a valid 200-row submission (923.4 tok/s = 30.78× the 30 tok/s baseline) but was not submitted. Every hybrid run scored 27–28 dev answers against 23 for FP16. Dev is a proxy; the hidden test guard is checked by Kaggle.

## Where the remaining time goes (v6 official, 23.4 s wall)

- Each replica ran ~1,000–1,100 decode steps and ~105–117 prefill calls.
- 35% of decode steps carried 5 rows or fewer, mostly in the end-of-run drain when the longest answers (up to 512 tokens) finish nearly alone. The replicas emitted 10,480 and 11,216 tokens, so one waited on the other.
- Prefill padding turned 13,338 real tokens into 19,357 computed ones.

## v7 plan (one change each against the v6 winner)

| Arm | Change |
|---|---|
| rows64 | `MINIINFER_MARLIN_MAX_ROWS=64`: Marlin MLP for prefill calls up to 64 rows (V4 bench: gate/up 1.76×, down 1.23× at 64) |
| padcap | `MINIINFER_PREFILL_PAD_RATIO=1.25`: stop adding prefill rows once padding would exceed 25% |
| budget | `MINIINFER_ROUTE_BUDGET=1` with `--work-aware`: route by remaining output budget before pending count |
| combo | stack every change that beat the control by more than 1.5% with p99 ≤ 1.3 s, if at least two did |

Local verification on an Intel Core i5-1235U (Windows, torch 2.15 CPU): `tests/test_hybrid.py` covers compaction invariants and token equality, prewarmed graphs on the eager backend, hybrid dispatch, the padding cap and budget routing. Engine, graphs, AWQ, model, paged, decode-view, Marlin-layout and serving suites pass. `test_sharded_untied_checkpoint` fails only because Windows refuses unprivileged symlinks.

## v7 results (commit 62dbfba)

| Run | tok/s | p99 TTFT (s) | TPOT p50 (ms) | Dev |
|---|---:|---:|---:|---:|
| hybrid_graphs (control) | 961.7 | 0.992 | 24.3 | 27 |
| rows64 | 922.8 | 1.016 | 25.6 | 27 |
| padcap | 932.1 | 0.793 | 26.2 | 27 |
| budget | 874.2 | 1.107 | 26.6 | 27 |
| control repeats / official | 902.7 / 909.0 / 899.3 | 1.06–1.27 | ~26.2 | 27 |

The control's 961.7 screen was an outlier. Across all eight v6 and v7 runs, the configuration measures 923 ± 20 tok/s (2.2%), and the v7 session ran 2–3% below v6. rows64 and padcap stayed within that noise. padcap lowered p99 TTFT to 0.79 s, as expected once prefill stops padding rows, but did not raise throughput. Budget-first routing cost 3–5%: ignoring pending counts loaded one replica with more concurrent rows. No combo qualified, and the official run (899.3) did not beat v6, so no submission was written.

## v8: overlap scheduling

Each step ran strictly in sequence: replay the decode graph, block in `.tolist()`, emit events, check stops, free and compact slots, admit, detokenize every token (~0.1 ms each in the V4 timing arm) and send IPC. Only then could the next step launch, so the GPU idled during all host work. SGLang v0.4's zero-overhead scheduler, which reports 1.1× throughput and no GPU idle time across five decode batches, "runs one batch ahead and prepares all the metadata required for the next batch".

`MINIINFER_OVERLAP=1` does the same:

- Graph shapes read input tokens from a persistent per-slot device buffer. After each replay, one copy outside the graph writes the argmax into it, so capture warm-ups never advance the inputs.
- `launch()` replays a prewarmed shape without host tokens and enqueues a non-blocking copy of the sampled tokens into one of two pinned host buffers, followed by a CUDA event. `collect()` waits on that event.
- `step()` launches step N+1, then collects step N, so emission, detokenization, IPC, compaction and admission overlap the GPU.
- Requests that hit EOS or their length limit in step N were already launched in N+1. That row's token is discarded, which keeps live slots contiguous for the captured shapes.
- Positions advance on the host at launch. KV and token moves from compaction, prefix restores and prefill all enqueue after the in-flight step on the same stream. Collection uses launch-time slot maps.
- Steps that need an uncaptured shape fall back to the synchronous path after collecting the in-flight step. Prefill stays synchronous and writes each first token into the device buffer.

`tests/test_hybrid.py::test_overlap_lookahead_matches_synchronous_tokens_with_eos_and_limits` checks identical tokens and finish reasons against the synchronous engine with a mid-sequence EOS and staggered limits. It also checks that launches pipelined, that late rows were discarded, and that a second batch on the same engine still matches.
