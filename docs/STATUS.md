# Status · December 1, 2026

**Last verified implementation:** a4a47e5. The original engine at 460d066 completed full-model FP16 validation on Colab's single Tesla T4 with 324.7 output tokens/s, 0.190 s median TTFT, 1.981 s p99 TTFT and 7,305 MiB peak VRAM. [Original evidence](reports/colab-460d066/README.md)

**O1 is measured.** On the existing runtime the view path reached 360.4 fresh and 366.7 warm output tokens/s against 328.7 and 301.8 for gather, removed 22.075 ms of per-layer KV copy per traced window, and agreed with gather on all 128 teacher-forced positions. [Measured O1 evidence](reports/o1-evidence/README.md)

**Decode is launch-bound, not arithmetic-bound.** A decode step costs 27.71 ms at batch 1 and 28.59 ms at batch 16, and one forward issues about 1,285 device kernels. That is the basis for the current milestone.

**Current milestone:** O2 captures single-token decode into CUDA graphs; O3 packs the query/key/value and gate/up projections and uses the fused RMSNorm kernel. Both are opt-in, both fall back to the untouched eager path, and both keep the gather and view KV backends selectable. Graph capture covers the whole slot axis, so one graph serves any batch size and one extra slot is reserved as a scratch target.

**Verification and remaining work:** Locally 93 passed and 19 skipped, with `ruff` clean. Fusion matches the original graph to one float32 ulp on CPU, graph replay matches the eager forward to one ulp with identical K/V, engine-level generation is token-identical with graphs on and off for both KV layouts and for unfused and fully fused projections, and a captured-body guard fails on CPU if the graph body ever reads a device value back to the host. The Worker-level test loads two real safetensors checkpoints and serves them with and without graphs. CUDA capture itself is untested here and is the first GPU gate in the O2 run. Dual-GPU qualification and quantization remain open.

**Next exact task:** Run the four cells in [the O2/O3 guide](o2-colab.md) against the existing `run_dir`, then read `arm-deltas.json`. Local verification uses `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`.
