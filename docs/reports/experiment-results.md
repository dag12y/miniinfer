# MiniInfer experiment results and handoff

Keep `stable-t4-654.5` as the fallback. Its Kaggle dual-T4 submission simulation measured **654.5 output tok/s, 1.170 s p99 TTFT, and 0/300 timed failures**, with an ordered 200-row CSV. It scored 23/50 on labeled dev. The V3 and V4 suite winners reached 647.2 and 620.3 tok/s in their submission simulations. Hidden test accuracy remains unverified.

## Run history

The FP16 runs used `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The Kaggle runs used two Tesla T4s (SM 7.5), PyTorch 2.11.0+cu130 and the original competition harness for full and submission timings (300 ordered requests, concurrency 32, stock warmups). Read throughput within each phase and suite. Screens use a shorter workload, and the control throughput varies across Kaggle allocations.

| Run and source | What it tested | Measured result and decision |
| --- | --- | --- |
| Colab baseline, one T4, `460d066` | FP16 gather-based KV | 324.7 tok/s, 1.981 s p99 TTFT, 23/50 dev. KV gathering consumed 31.4% of the synthetic decode trace's device time. [Baseline evidence](colab-460d066/README.md) |
| O1, one T4 | Gather vs direct KV views | Views improved fresh 328.7 → 360.4 and warm 301.8 → 366.7 tok/s. Fresh p99 rose from 1.961 to 2.355 s. Both arms scored 25/50 dev. [Paired results](o1-evidence/README.md) |
| O2/O3 and graph diagnostics | CUDA replay and projection fusion | The early dual-T4 graph probe changed top-1 on 4/24 steps. A later parity ladder isolated a 0.0703125 max logit delta and 0.25 max K delta when padding 5 live rows to 9. Capture at identical shapes added zero delta. [Protocol](../o2-colab.md) · [Parity ladder](graph-attention.md) |
| Early dual-T4, `a17b4b0` (`rc-dual-t4-624`) | Gather, direct KV and fused RMSNorm | Fresh throughput progressed 460.8 → 524.9 → 624.5 tok/s. The fused arm measured 601.7 tok/s and 1.117 s p99 in submission. [Release-candidate report](dual-t4-sprint.md) |
| Kaggle V2, `79a840793750c53f7d1208d8e79fad3fcad336e3` | Projection packing, compact metadata and prefill chunk limits | Packing QKV and gate/up together won at 649.6 fresh / 655.6 warm vs 622.6 / 623.6 for control. Three fresh repeats yielded 649.7, 657.8 and 656.1 tok/s. QKV alone fell 13.2% in the screen. The report records every arm, including the chunk limits and compact metadata. [V2 analysis](final-t4-sprint-analysis.md) |
| Kaggle V3, `9dfdae0d3be12a36ebd5357debd4bfdd4fbd64aa` | TP2, packed AWQ, compact graphs, routing and cuBLASLt | Routing won the suite at 647.2 tok/s in submission. See arm results below. |
| Kaggle V4, `fb2f8c3980f4f68f2b8d813f4ce12bd243945b1f` | Timing instrumentation, graph buckets, padded vocabulary head and Marlin AWQ | Graph buckets won the suite at 620.3 tok/s in submission. The runner retained the V2 fallback. |
| FP16 decode trial, notebook version 1 (layout code `eeb74d3`) | Opt-in selection of FP16 projection layouts by shape | The local record shows 140 passed and 33 skipped on an Intel Core i5-1235U with synthetic weights, including the two-rank Gloo fixture. Ruff passed. The notebook was queued when recorded. The local evidence contains no completed GPU result for this trial. [Recovery](../RESUME.md) |

## Kaggle V3 architecture suite

The control uses two independent FP16 replicas with direct KV views, fused RMSNorm, and packed QKV and gate/up. The three completed arms scored 23/50 fresh dev and produced 200-row submissions with zero timed failures.

| Arm | Screen tok/s | Full fresh / warm tok/s | Fresh repeat tok/s | Submission tok/s / p99 |
| --- | ---: | ---: | --- | ---: |
| Control | 390.5 | 664.0 / 661.0 | 644.5, 638.1, 642.0 | 635.8 / 1.138 s |
| Compact CUDA graphs | 384.5 | 669.9 / 670.4 | 665.6, 653.6, 660.9 | 640.8 / 1.111 s |
| Work-aware routing | 434.4 | 649.4 / 650.7 | 658.5, 648.6, 628.7 | 647.2 / 1.140 s |

- **TP2** failed real-checkpoint parity on two NCCL ranks. In the first recorded step, top-1 matched on both rows, but the largest layer delta reached 6.0 and max logit delta was 0.04297. The rank assertions stopped qualification. TP2+graphs, AWQ+TP2 and AWQ+TP2+graphs were blocked by that gate. Start with `tp2/tp2.json` and `tp2/tp2.log`.
- **Packed AWQ** passed five GPU correctness tests against the dequantized checkpoint. The projection benchmark reported 0.605× decode speed versus its dense oracle, blocking AWQ, AWQ+graphs and AWQ+routing before timed serving. See `awq-correctness.log` and `awq-bench.json`.
- **cuBLASLt** reported 0.976× aggregate decode speed versus default BLAS and stopped at the projection benchmark. See `blas-bench.json`.
- **Graphs** led the full fresh and warm phases, with repeat p99 up to 1.347 s. **Routing** had the best submission throughput in V3, with repeat p99 up to 1.194 s. Fresh graph replay rates were 46.2% and 29.1% across the two workers, with six evictions each. See `graphs/full/fresh.json`.

## Kaggle V4 kernel and graph suite

`control` ran the V4 source and `stable` reran the tagged fallback source with the same launch flags. The four arms with full results scored 23/50 fresh dev and produced 200-row submissions with zero timed failures.

| Arm | Screen tok/s | Full fresh / warm tok/s | Fresh repeat tok/s | Submission tok/s / p99 |
| --- | ---: | ---: | --- | ---: |
| Control | 432.7 | 609.4 / 619.2 | 632.9, 610.1, 620.2 | 616.4 / 1.109 s |
| Stable rerun | 455.0 | 600.9 / 618.4 | 617.6, 619.0, 605.4 | 603.3 / 1.275 s |
| Timing instrumentation | 358.0 | — | — | — |
| Graph buckets | 367.1 | 632.8 / 622.1 | 637.5, 611.6, 606.7 | 620.3 / 1.240 s |
| Padded vocabulary head | 358.2 | — | — | — |
| Buckets + padded head | 360.8 | 640.2 / 606.8 | 625.9, 615.0, 617.2 | 606.3 / 1.227 s |
| Marlin AWQ | 278.9 | — | — | — |
| Marlin AWQ + buckets | — | — | — | — |

- **Marlin AWQ** passed seven GPU correctness tests and measured 1.50× isolated and 1.80× aggregate decode projection speed against the dequantized weights. Timed serving still failed the screen at 1.587 s p99, above the 1.5 s guard, so the combined graph arm was blocked. Both AWQ suites used `Qwen/Qwen2.5-1.5B-Instruct-AWQ@3ecffa0ceb27851800f45519bab9c457a04405e1`. See `awq-bench.json`, `awq-correctness.log` and `marlin/screen/screen.json`.
- **Buckets** had the best V4 submission throughput, 3.9 tok/s above the V4 control. Their slowest fresh repeat reached 1.447 s p99. Fresh graph replay rates were 40.5% and 43.5%, with zero evictions on either worker. Slot fragmentation and shape limits accounted for fallback. The best fresh throughput belonged to buckets + padded head, whose warm and submission throughput fell below control. See `bucket/full/fresh.json`.

## Evidence and readings

- Start with `summary.json` inside each completed Kaggle ZIP for arm gates, promotion and selection. Then inspect `<arm>/screen/screen.json`, `<arm>/full/`, `<arm>/repro-{1,2,3}/` and `<arm>/submission-metrics.json`. `source.json`, `model.json` and `environment.json` pin the source, checkpoint and hardware.
- Local archive paths are `artifacts/sprint-v{2,3,4}-results/miniinfer-final-results.zip` (expand the braces). Raw artifacts are Git-ignored. The tables and linked reports carry the results needed for a repo-only handoff. Archived results describe the recorded source snapshots, while current code includes the FP16 layout trial.
- Short greedy parity and dev accuracy can coexist with long-sequence drift. V2 matched HF top-1 on the 12 teacher-forced gate steps, yet its winning arm matched 0/50 full serial HF dev sequences and scored 23/50 by answer. Consult per-token audits before assigning a cause. [V2 correctness investigation](final-t4-sprint-analysis.md#5-correctness-and-unresolved-issues)
