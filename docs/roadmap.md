# Roadmap

| Milestone | Implemented and checked locally | Open work |
| --- | --- | --- |
| M0 | Package, hardware inventory, CI definition, fixture tests, independent diagnostic client and unchanged official harness adapter | Run CI on a hosted runner |
| M1–M2 | Independent Qwen, safetensors, HF reference, batched prefill/decode, EOS and greedy equivalence on CPU | Full-checkpoint FP16 agreement on T4 |
| M3 | Exact full-block prompt reuse, capacity bounds, leaf eviction and simultaneous cold admissions | Measure reuse and TTFT on the original workload |
| M4 | Continuous decode, chunked prefill, bounded queue, cancellation, slot reclamation, optional paged KV with shared block ownership | Profile reference gather cost and scheduling policy |
| M5 | Spawned independent replicas, load-aware routing, failure detection, chat, SSE, health and metrics | Run actual single- and dual-T4 servers |
| M6 | Last-position projection, decode GQA without repeated heads, bounded attention workspace and CUDA profiling workflow | Measure kernels, transfers and launch time before choosing a fused kernel or graph experiment |
| M7 | Paged reference path and repeatable workload matrix support controlled experiments | Native paged attention, shared-prefix attention, verified speculation and quantization remain research |
| M8 | Python API, CLI, build artifacts, installation, contributor notes and benchmark handoff | Hardware validation, repeatable target results and release decision |
