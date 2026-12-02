# MiniInfer status · December 2, 2026

The verified submission-producing baseline is `stable-t4-654.5` on two Tesla T4 GPUs. It achieved 654.5 tok/s, 1.170 s p99 TTFT, 46% dev accuracy and zero failures. The full baseline archive is under `artifacts/sprint-v2-results/`.

Kaggle notebook version 3 runs the architecture suite with TP2, packed AWQ and compact CUDA graphs. Architecture selection is pending its dual-T4 results. Local verification on the Intel Core i5-1235U used synthetic checkpoints and finished with 134 passed and 33 skipped, including a passing two-rank Gloo fixture. Ruff passed.

[Verification, hardware, checkpoints and optimization decisions](reports/architectural-sprint.md) · [Architecture](architecture.md) · [Recovery](RESUME.md)
