# Development delivery · 0.1.0.dev0

## Verified milestones

| Checkpoint | Delivery and verification |
| --- | --- |
| `b9322b0` | Project foundation, hardware inventory and CPU CI definition |
| `f096f49` | Independent Qwen2.5 forward, safetensors and tiny Hugging Face parity |
| `2e13a69` | Batched greedy generation, continuous scheduling and demand-driven prefix reuse |
| `a1ad6b5` | Optional paged KV, full-page sharing, eviction and allocator regression tests |
| `7a3b478` | Process-isolated serving, SSE and disconnect cleanup |
| `1fb2547` through `40bc778` | Kaggle workflow, diagnostic client, per-stage audits and reproducible model revision |
| `075c1c8` and `bd6f125` | EOS consistency in Python and HTTP, event preservation after partial failure, installation and execution handoff |

## Local results

40 tests passed on Python 3.12.15 with CPU PyTorch 2.8.0 and Transformers 4.57.6. Six tests require GPU hardware, including the real checkpoint comparison. One Starlette TestClient deprecation warning remains. The source distribution and wheel built successfully and the installed wheel exposed the public API from an isolated target directory. Ruff and dependency checks passed. The original streaming client consumed a tiny synthetic result over Uvicorn loopback. An independently extracted Kaggle payload passed all 34 of its CPU cases.

The single- and dual-T4 runs, full-weight agreement, development accuracy, throughput and TTFT are pending. The working target remains 600 aggregate output tokens/s and p99 TTFT at or below 1.5 s, with a subsecond investigation. No MiniInfer performance figure or comparison with vLLM has been established.

## Review and release decision

The worker boundary limits GPU ownership to one process per configured device. Duplicate CUDA IDs are rejected. The loader uses local safetensors, checks weight names and dimensions, and disallows shard-index path traversal. The server uses the checkpoint template, rejects unsupported decoding parameters and counts stopping tokens consistently. The bundle includes source digests, a pinned model revision and the unchanged supplied harness. Credentials and model weights are outside the source package.

The HTTP service is scoped to trusted benchmark clients. External deployment would need authentication, payload and slow-client controls, and replica supervision. CUDA graphs, custom CUDA/Triton kernels, quantization, speculative decoding and tensor parallelism remain open. The next experiment is a baseline profile on the two T4s. Consider reducing per-layer KV gathers first if the trace shows they dominate, or graphing stable decode shapes if launch overhead dominates.

**Release decision:** retain the development version and defer the v0.1.0 tag. The competition protocol has a local end-to-end check. Numerical and performance acceptance require the full-model Kaggle run. [Commands and artifact guide](../benchmarking.md)
