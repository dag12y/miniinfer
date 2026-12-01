# Status · December 1, 2026

**Last verified implementation:** c20ca75. The original engine at 460d066 completed full-model FP16 validation on Colab's single Tesla T4. Its 300-request baseline measured 324.7 output tokens/s, 0.190 s median TTFT, 1.981 s p99 TTFT and 7,305 MiB peak VRAM. There were zero timed request failures, 16/16 HF token matches and 23/50 correct dev answers. [Original evidence](reports/colab-460d066/README.md)

**Current milestone:** O1 addresses historical K/V gathers during single-token contiguous-cache execution. Commit c5ff2d3 adds the opt-in view path. c20ca75 adds an offline paired Colab benchmark and expanded numerical checks. Continuous batching, slot reclamation, prefix reuse and the original gather backend remain supported.

**Verification and remaining work:** Local fixture regression, layout alias checks, original/candidate import checks and trace attribution passed. O1 GPU accuracy, latency, throughput, memory and profiler deltas await execution on the connected notebook. No specific discrepant historical dev item is known. The A/B run records per-ID results and an independent HF comparison. Dual-GPU qualification remains open.

**Next exact task:** Run the three cells in [the O1 guide](o1-colab.md) and inspect the measured view-minus-gather deltas, per-question differences and fallback counts. Local verification uses `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`.
