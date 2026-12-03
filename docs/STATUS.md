# MiniInfer status

MiniInfer Engine 0.2.0 packages the fused rotary/KV and overlap configuration. On two Kaggle T4s it recorded 1,122.1 output tok/s on the 300-request screen with 0.883 s p99 TTFT and 27/50 labeled dev accuracy using the pinned AWQ checkpoint at `3ecffa0ceb27851800f45519bab9c457a04405e1`. See the [release configuration](../README.md#reproduce-the-dual-t4-release-configuration).

The fallback is `stable-t4-654.5`. On two Tesla T4s with the pinned Qwen2.5-1.5B-Instruct FP16 checkpoint, it produced a 200-row submission CSV at 654.5 output tok/s and 1.170 s p99 TTFT, with zero timed failures and 46% labeled dev accuracy. Hidden test accuracy remains unverified. [Baseline analysis](reports/final-t4-sprint-analysis.md)

The archived dual-T4 V3 and V4 suites completed. V3 selected work-aware routing at 647.2 tok/s in submission. V4 selected graph buckets at 620.3 tok/s in submission and retained the fallback. The last local record for the separate FP16 decode layout trial shows it queued on Kaggle. [Experiment results](reports/experiment-results.md) · [Recovery](RESUME.md)

The working tree now uses the final submission's MiniInfer engine from commit `2411a06` of the archived submission repository. On 2026-12-02 the imported suite passed on an Intel Core i5-1235U with tiny synthetic CPU fixtures, including two-rank Gloo over loopback (131 passed, 32 skipped). Ruff passed. The archived official dual-T4 run used Qwen/Qwen2.5-1.5B-Instruct-AWQ at `3ecffa0ceb27851800f45519bab9c457a04405e1` and recorded 923.4 output tok/s with 1.020 s p99 TTFT. Its measurements are under `artifacts/dagi-submission/results/miniinfer/v6/hybrid_graphs-official/`.
