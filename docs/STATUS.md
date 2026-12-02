# MiniInfer status · December 2, 2026

The verified submission-producing baseline is `stable-t4-654.5` on two Tesla T4 GPUs. It achieved 654.5 tok/s, 1.170 s p99 TTFT, 46% dev accuracy and zero failures. The architectural sprint adds opt-in TP2, packed AWQ, compact graphs, a work-aware router and a cuBLASLt screen. New throughput figures require remote qualification.

[Verification, hardware, checkpoints and optimization decisions](reports/architectural-sprint.md) · [Architecture](architecture.md) · [Recovery](RESUME.md)
