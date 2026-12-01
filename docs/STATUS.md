# Status · December 1, 2026

**Last verified implementation commit:** `bd6f125`. Development version `0.1.0.dev0` on local `main`.

| Area | Evidence |
| --- | --- |
| Independent executor | Tiny Qwen checkpoints match Transformers logits and greedy IDs across prefill, mixed lengths, offsets and decode. Safetensors loading supports tied and sharded weights. |
| Scheduling and KV | Contiguous and paged execution, full-block prompt reuse, bounded queues, eviction, cancellation, retries and slot reclamation tested on CPU. |
| Serving | Spawned CPU workers, streaming and non-streaming chat, failure handling and disconnect cleanup tested. The unmodified competition streaming client received the expected three tokens from a tiny checkpoint over loopback. |
| Packaging | Editable installation, wheel, source distribution, independent wheel import, Ruff and dependency checks passed. |
| Full local suite | Python 3.12.15, PyTorch 2.8.0+cpu, Transformers 4.57.6. **40 passed, 6 GPU-gated skips**. One upstream Starlette TestClient deprecation warning. |
| Private notebook | Built for `dagmyibabe/miniinfer-t4-validation`. Extracted payload passed all 34 bundled CPU cases. Harness bytes and source hashes verified. |
| GPU and competition | Pending. Full weights stayed off the laptop. Throughput, p99 latency, dev accuracy, peak VRAM and real-model agreement have no MiniInfer measurements yet. |

**Current milestone:** M5/M6 target validation. The local fast-track is integrated. The dedicated experiment is on hold for the separate M3 run. Before the hold, a private push request was interrupted without a success result. One read-only lookup of the MiniInfer ID could not access a notebook. Remote launch is unconfirmed.

**Known issues and limits:** No known failing CPU test. The paged reference materializes each layer's logical K/V for SDPA. Contiguous prefix hits copy into private slots. Decode has a host-visible selection step, and streaming re-decodes each request's accumulated IDs. Greedy Qwen2 is the supported scope. Production ingress controls and automatic worker replacement remain open.

**Next exact task:** After M3 finishes, launch the prepared private bundle, inspect the parity artifacts, then evaluate both replica topologies using the original workload. Use the trace to determine whether reducing decode KV gathers or launch overhead is the first optimization.

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
python scripts/kaggle_bundle.py --owner dagmyibabe --mode competition
```
