# Decode graph parity and KV economics

## Evidence from the two T4 archives

Kaggle ran two Tesla T4 GPUs (SM 7.5), PyTorch 2.11.0+cu130 and Qwen/Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in FP16. The original component check compared five eager rows against a nine-row graph at width 1,081. It fed both paths the same token at every step. The graph's top choice first changed at step 12 for row 2, from token 2,610 to 33,975. Four of 24 steps differed. Maximum absolute differences reached 0.75 for logits, 0.125 for K and 0.455078125 for V. This fixture used offset 1,055 for all five first decode tokens, leaving zero-filled gaps after the shorter prompts. The short gate still matched all 12 HF teacher-forced tokens. Source files are `graphs/component-graph_replay.json` and `graphs/gate.json` under `artifacts/kaggle-result/miniinfer-results`.

A second 24-step experiment used offsets 31, 29, 1,055, 35 and 33 and a common eager token history. Its recorded deltas isolate the first observable change at layer 0, before deeper layers accumulate error. Source file is `control/diagnostics/graph.json` under `artifacts/sprint-v2-results/verified-extract`.

| Single change | Max logit Δ | Max K Δ | Max V Δ | Top-1 mismatches |
|---|---:|---:|---:|---:|
| Eager gather to direct view | 0 | 0 | 0 | 0 |
| Eager view to static, 5 live rows | 0 | 0 | 0 | 0 |
| Static 5 to 9 rows at exact width | 0.0703125 | 0.25 | 0.04296875 | 0 |
| Wider masked KV window | 0 | 0 | 0 | 0 |
| CUDA capture at identical shapes | 0 | 0 | 0 | 0 |

At step 0 padding already changed layer 0 K by 0.0625 and V by 0.0009765625. The first layer produces K/V before attention, so changing the projection batch shape can introduce error before the softmax. The original uniform-offset test also changed the eager unmasked SDPA into a padded masked call. The archived ragged experiment leaves that second effect unresolved.

## Graph changes and qualification

Graph capture now selects exactly the live rows. A regular sequence of physical slots maps to one basic, possibly strided, KV slice. The capture key includes the slice, its row count, the width and mask mode. Uniform offsets select exact-width unmasked attention, which matches the eager dispatch. Ragged offsets use a per-row boolean mask and a bounded width bucket. Irregular slot sets and exhausted shape capacity return to eager decode. A mixed-length shape can reclaim an entry occupied by singleton warmup. Monitor `graph_cached_shapes`, `graph_fallback_reasons`, `graph_evictions` and actual replay counts in each qualification window.

Pinned input storage holds one token and one offset per live row. An event protects it until the previous asynchronous copy finishes. Warmup uses the actual pending tokens and writes only their current append cells. Replaying the append overwrites those same cells before each layer reads them. Slots outside the active slice, the scratch slot and all older positions retain their contents. A distributed capture exception propagates to the worker supervisor because peers may already have captured collectives.

Run the following on Kaggle with the pinned FP16 checkpoint mounted locally.

```bash
PYTHONPATH=src python scripts/graph_diagnostics.py --model "$MODEL" --out "$RESULTS/graph-attention.json"
MINIINFER_MODEL_PATH="$MODEL" PYTHONPATH=src python -m pytest -q tests/test_o2_graph_parity.py::test_o2_graph_replay_matches_eager_forward
```

The standalone diagnostic loads one model on one T4. It reuses the historic prompts in uniform and valid ragged-offset fixtures. Stage comparisons isolate gather/view, eager/static, mask selection, padded rows, width bucket, compact eager/capture, and a second pass through the same captured graphs after the cache resets. Each pair records the earliest changed KV layer or logits, the first changed greedy row, both top-two scores, and the maximum K/V/logit differences. The compact/graph comparison requires identical values, and repeated runs must be deterministic. The eager/capture gate requires identical token decisions, max logit delta below 0.05 and both cache deltas below 0.001. The standalone uniform ladder allows one shape for each of the 24 offsets, including the four previously failing steps. The separate O2 pytest retains the eight-shape cap and runs a real eager append into the candidate cache on each fallback.

The canary fixture uses different nonzero patterns per slot, changes the active stride, retires and reuses a slot, crosses a width boundary, and exercises a fragmented fallback. It compares every protected KV cell bitwise after every step. All three graph checks must pass for exit zero. The JSON records partial checks and errors alongside hardware, configuration hash and checkpoint path. FP16 qualification of the integrated graph implementation, TP collectives, memory headroom, service hit rate and end-to-end throughput require a new Kaggle result.

## Cache footprint and bandwidth

Qwen has 28 layers, 12 query heads, two KV heads and 128 elements per head. Six query heads share each KV head in decode. The FP16 representation requires `2 × 28 × 2 × 128 × 2 = 28,672` bytes per token across all layers. The grouped SDPA view places six queries on the query-length axis. Expanding KV to 12 heads would multiply its payload sixfold.

| Capacity or decode step | FP16 KV payload |
|---|---:|
| One token, all layers | 28 KiB |
| One 1,440-token context | 39.375 MiB |
| Eight live 1,440-token contexts | 315 MiB read per step, plus 224 KiB appended |
| Sixteen live 1,440-token contexts | 630 MiB read per step, plus 448 KiB appended |
| 32 slots × 4,096 positions per replica | 3.5 GiB |
| 8,192-token prefix arena per replica | 224 MiB |
| Additional reserved graph slot | 112 MiB |

These are logical bytes. Cache hits, repeated reads, SDPA workspace and temporary gathers change physical traffic. The winning historical candidate's fresh counters include two warmup requests. Across 302 requests, 432,032 of 456,532 prompt tokens were restored (94.63%). The following 300-request warm window restored 432,928 of 453,608 (95.44%), computed by subtracting the cumulative fresh counters. Restoring 432,032 tokens copied at least 11.54 GiB of KV payload, with both source reads and destination writes, plus temporary intermediate traffic in the direct prefix implementation. A 1,440-token prefix comprises 45 32-token blocks. Shared immutable pages can eliminate restoring duplicate blocks into every live slot if a paged attention consumer can read those blocks directly. The historical direct layout reads a simple KV slice and restores into private slots. Fresh peak sampled VRAM was 14,510 MiB aggregated over the two devices. Source files are `both/full/{fresh,warm}.json` and `fresh-gpu.csv` in the verified extract.

The archived combined-candidate batch-eight decode trace attributed 38.54 of 267.12 device-kernel ms to efficient attention (14.4%) and 203.09 ms to mm/addmm (76.0%). Holding the rest of this trace fixed, an ideal zero-cost attention operation would take this kernel total to 228.58 ms, a factor of 1.17. This bound applies to this decode trace. Cache capacity, per-request prefill, host launch costs and service throughput require separate measurements. An archived 1,440-position synthetic kernel test measured efficient SDPA at 0.133, 0.141 and 0.122 ms for batches 1, 8 and 16. The math backend took 0.163, 0.557 and 0.907 ms. It used all-one inputs with shared K/V storage. Source files are `both/profile/trace-summary.json` and `control/diagnostics/attention_norm.json`.

## What transfers from KV compression research

TurboQuant randomly rotates vectors, quantizes coordinates with a fixed scalar codebook, and can use a one-bit QJL sketch of the residual to obtain an unbiased inner-product estimator. Its paper reports quality parity at 3.5 bits/channel on its evaluations and small degradation at 2.5 bits. At 3.5 effective bits, MiniInfer's ideal payload would be 6.125 KiB/token and its 3.5 GiB slot arena about 784 MiB, before implementation-specific norms, padding, recent full-precision tokens or workspace. The reported maximum 8× figure uses H100 attention logits, FP32 keys and much longer contexts. Applying it to dual-T4 FP16 end-to-end decode would require new measurements. [TurboQuant paper](https://arxiv.org/abs/2504.19874) · [Google Research evaluation and comparison details](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)

PolarQuant recursively maps coordinate pairs to radii and angles after random preconditioning. A predetermined angle distribution supplies a shared quantizer. QJL stores signs of projected keys and combines them with a higher-precision query projection. Its useful guarantee concerns the inner product in expectation. Attention softmax, value reconstruction, and argmax generation can change under a particular realization. Both transformations need SM75 kernels and a packing layout compatible with the two-head GQA cache, row masks, immutable prefix blocks and cache writes. [PolarQuant paper](https://arxiv.org/abs/2502.02617) · [QJL paper](https://arxiv.org/abs/2406.03482)

The new microbenchmark uses separate random K/V tensors, a ragged row mask, batch sizes 1/8/16 and widths 256/1,440/2,048. It times grouped direct reads, explicit row gathers, repeated KV heads and an INT8 per-vector scale/dequantize-then-SDPA baseline. It records the median of five ten-call CUDA-event samples, temporary peak allocated bytes, payload sizes and output error. The INT8 measurement isolates materializing an FP16 copy and does not implement TurboQuant. A fused compressed-domain kernel would have to recover the measured overhead while meeting per-step and harness gates. Prefix sharing and FP16 GQA already save substantial prefill and KV bytes here. Keep compressed KV as an experiment pending a native T4 kernel and task-level parity.

Local verification used an Intel Core i5-1235U and deterministic synthetic Qwen configurations with 2 layers. The source and fixture checks ran on CPU. All T4 numbers above derive from the archived pinned-checkpoint runs.
