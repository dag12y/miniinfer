# MiniInfer status

The fallback is `stable-t4-654.5`. On two Tesla T4s with the pinned Qwen2.5-1.5B-Instruct FP16 checkpoint, it produced a 200-row submission CSV at 654.5 output tok/s and 1.170 s p99 TTFT, with zero timed failures and 46% labeled dev accuracy. Hidden test accuracy remains unverified. [Baseline analysis](reports/final-t4-sprint-analysis.md)

The archived dual-T4 V3 and V4 suites completed. V3 selected work-aware routing at 647.2 tok/s in submission. V4 selected graph buckets at 620.3 tok/s in submission and retained the fallback. The last local record for the separate FP16 decode layout trial shows it queued on Kaggle. [Experiment results](reports/experiment-results.md) · [Recovery](RESUME.md)
