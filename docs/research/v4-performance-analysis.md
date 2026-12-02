# MiniInfer V4 — Independent Deep Performance & Architecture Analysis

---

## Executive Summary: The Three Most Important Actions

MiniInfer already beats vLLM FP16 replicas (**654.5–664.0 tok/s vs 581.1 tok/s**, **+12.6%**) and vLLM FP16 TP2 (**607.7 tok/s**) on dual Tesla T4s, and sits within 2% of vLLM AWQ TP2 (**668.1 tok/s**). However, the V3 sprint missed 800–1,000+ tok/s because **all three major V3 bets misfired**: `awq_sm75.cu` ran at **0.6053×** (slower than FP16), `tp2` failed its intermediate parity gate (`6.0` activation diff), and `graphs` achieved only **19.6–39.1%** replay coverage while bloating VRAM by **+1,132 MiB** (`15,642` vs `14,510 MiB`).

To reliably reach **800–930 tok/s (FP16)** and **1,100–1,400+ tok/s (W4A16)** on dual T4:

1. **Decouple the Worker Loop & Eliminate Host/Graph-Fallback Stalls + Fuse Layer Epilogues + Pack Mixed Prefill/Decode (FP16 target: ~830–930 tok/s [Estimate], zero accuracy risk):**
   - Move `O(L)` synchronous `tokenizer.decode(self.token_ids)` ([`replicas.py#L62,L161`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/replicas.py#L62)) out of the GPU step loop and overlap host scheduling with GPU execution.
   - Replace contiguous-slice `DecodeGraphs` (`graph_max_shapes=6`, unshared pools) with **indirect/paged Split-K decode attention + shared graph memory pool + fixed batch buckets (`1, 2, 4, 8, 12, 16`)**, lifting graph replay from **20–39% to 90–98%** and eliminating the `+7.1 ms` `single_token_gather_steps` penalty (`20%` of decode steps).
   - Fuse **RoPE + KV write**, **ResidualAdd + RMSNorm**, and **SwiGLU** (eliminating ~364 tiny kernels/step), and pack decode + prefill tokens into **one mixed forward** (eliminating ~106 redundant `3.09 GB` weight reloads per replica).
2. **Replace `awq_sm75.cu` with vLLM's Apache-2.0 Marlin SM75 W4A16 Kernel on 2 Independent Replicas (Target: ~1,150–1,400 tok/s [Estimate]):**
   - Stay on **2 Independent Replicas** (NOT TP2 over PCIe PHB). Marlin SM75 (`m16n8k8` + synchronous loads + LOP3 register dequantization) cuts decoder weight traffic **3.85×** (`2,620 MB -> 681 MB`) using a single offline-repacked format across $M=1..256+$, reducing total model weight reads from `3.09 GB` to `1.15 GB` (with FP16 `lm_head`).
3. **Mitigate the Unquantized `lm_head` (`466.75 MB`, 40.7% of W4A16 traffic) & Tail Drain:**
   - Once W4A16 decoder GEMMs drop to `~3.8–4.5 ms/step`, FP16 `lm_head` (`2.0–3.1 ms/step`) becomes the single largest kernel. Fix cuBLAS `M=1` `lm_head` regression (`3.12 -> 1.93 ms`) and evaluate **weight-only INT8 `lm_head`** (`467 -> 233 MB`, `~1.05 ms/step`) against the 44% dev accuracy gate.

---

## 1. Critical Audit of V2/V3 Evidence

| V3 Arm | Measured Fresh / Warm / Sub (tok/s) | Dev Acc | Peak VRAM (MiB) | Critical Diagnosis |
|---|---:|---:|---:|---|
| `control` (`view`, `fused-norm/qkv/mlp`) | `664.0 / 661.0 / 635.8` (repeats `638.1–644.5`) | 46% | 14,510 | Strong baseline (beats vLLM FP16 replicas `581.1` by +14%), but suffers `~20%` gather-KV penalties, `679` kernels/step, `~106` separate prefill weight reloads, and synchronous `O(L)` `tokenizer.decode()` between GPU steps. |
| `graphs` (`--cuda-graphs`) | `669.9 / 670.4 / 640.8` (repeats `653.6–665.6`) | 46% | 15,642 | Mean repeat speedup `+2.9%` (`660.0 vs 641.5`) despite **only 19.6–39.1% replay rate** (`10.3%` on r0 in repro-3!) and **+1,132 MiB VRAM** from 6 unshared `CUDAGraph()` pools. |
| `routing` (`--work-aware`) | `649.4 / 650.7 / 647.2` (repeats `628.7–658.5`) | 46% | 14,510 | **False winner in V3:** [`replicas.py#L349`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/replicas.py#L349) only uses `remaining` as a tie-breaker when `pending` is equal, and `remaining` uses noisy `max_tokens` (`mean=190.5` vs actual `75.6`). Repeat mean (`645.3`, stdev `15.2`) is statistically indistinguishable from `control` (`641.5`). |
| `awq` (`awq_sm75.cu`) | Rejected (`0.6053×` bench) | — | — | Naive WMMA kernel with 4B strided loads, 2-way SMEM bank conflicts, scalar `__int2half_rn`, 2 barriers per `K=16`, and `BM=16` weight reloads (`0.10×` at $M=256$). |
| `blaslt` (`--cublaslt`) | Rejected (`0.9762×` bench) | — | — | Helped `lm_head` at $M=1$ (`3.27 -> 2.37 ms`) but regressed at $M=16$ (`2.02 -> 2.37 ms`, [`blas-bench.json#L365-L372`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/blas-bench.json#L365-L372)). |
| `tp2` | Failed gate (`6.0` max layer diff) | — | — | Failed `tp_probe.py` intermediate parity check despite `0.043` logit error and matching top-1 tokens. |

---

## 2. Tensor Parallelism (TP2) Investigation

### 2.1 Root Cause of the `6.0` Intermediate Activation Difference

In [`tp2/tp2.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/tp2/tp2.json) and [`tp2/tp2.log`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/tp2/tp2.log#L110-L112):
- `layer_errors`: `[0.005859375, 2.0, 4.0, 4.0, ..., 6.0, 4.5]` across layers `0..27`.
- `assert_close(a, b, atol=0.15, rtol=0.025)` failed at [`tp_probe.py#L79`](file:///home/dagm/Projects/MiniInfer/scripts/tp_probe.py#L79) on **12 / 33,792 elements (`0.0%`)**, with:
  - `Greatest absolute difference: 6.0 at index (1, 0, 609)`
  - `Greatest relative difference: 1.0 at index (0, 0, 609)`
- Yet `max_logit_error = 0.04296875`, and `top1 = [4999, 19]` matched `expected = [4999, 19]`!

**Forensic Diagnosis:**
1. **Why is the error ONLY at `(0, 0, 609)` and `(1, 0, 609)` (position `0`, channel `609`) with exact powers-of-two deltas (`2.0, 4.0, 6.0`), while logits only differ by `0.043`?**
   - **Position `0` activation-sink / massive-outlier cancellation + FP16 partial-sum truncation:** In Qwen2.5-1.5B, token position `0` develops a massive activation spike (magnitude `~2,000–8,000+` in specific residual channels such as `609`, where FP16 ULP = `2.0` on `[2048, 4096)` and `4.0` on `[4096, 8192)`).
   - Look at [`RowParallel.forward`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/tensor_parallel.py#L61-L64):
     ```python
     result = self.local(hidden).contiguous()  # rounded to FP16 on each rank!
     dist.all_reduce(result)                   # FP16 + FP16 addition!
     ```
     In the unsharded reference, `o_proj` and `down_proj` accumulate across the entire `K` dimension (`1536` or `8960`) in **FP32** inside SM75 Tensor Cores before rounding **once** to FP16.
     In TP2, rank 0 and rank 1 each compute a `K/2` partial dot product (`part0`, `part1`), **round each partial to FP16** (introducing up to `±2.0` to `±4.0` rounding error when a partial has magnitude `4096–8192`), and then sum two FP16 tensors via NCCL `all_reduce`.
   - **Why `rel_diff = 1.0` at `(0, 0, 609)`?** When rank 0 and rank 1 produce large opposing partial sums (`part0 ≈ +4096`, `part1 ≈ -4094`, true residual sum `≈ 2.0`), truncating `part0` and `part1` to FP16 before addition yields `4096 - 4096 = 0.0` or `4096 - 4092 = 4.0` instead of `2.0`, producing `|a - b| / |b| = 1.0`! Meanwhile, for layers `1..25` where `|b| >= 160`, `atol=0.15 + 0.025 * |b| >= 4.15 > 4.0` passed, until layer 26 where `6.0 > 0.15 + 0.025 * |b|` (or `(0, 0, 609)` cancelled to small `|b|`) triggered the failure!
   - **Why `max_logit_error = 0.043`?** [`model.py#L765-L768`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/model.py#L765-L768) extracts `last_hidden` at positions `10` and `7` (NOT position `0`!) before `lm_head`. Position `0`'s `6.0` outlier error is mostly invisible in later positions' attention outputs!
2. **Are weight sharding, GQA ordering, fused projections, or KV state wrong?**
   **No.** [`tests/test_tp2.py::test_tp2_tiny_gqa_generation`](file:///home/dagm/Projects/MiniInfer/tests/test_tp2.py#L17-L18) verifies the exact same `partition()` logic ([`tensor_parallel.py#L92-L115`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/tensor_parallel.py#L92-L115)) with `fused_qkv=True, fused_mlp=True` on CPU FP32 within `1e-5`.

### 2.2 Diagnostic Experiment Sequence

To confirm this 100% on dual T4 in <5 minutes:
1. **Print `(a[1, 0, 609], b[1, 0, 609], a[0, 0, 609], b[0, 0, 609])` and pre-reduction `part0, part1`** inside `tp_probe.py` at layers `0, 1, 26`. Confirm `|part0|, |part1| >> |part0 + part1|` at channel `609`.
2. **Test FP32 `RowParallel` reduction:** Temporarily compute `self.local(hidden)` using `torch.mm` / `F.linear` in FP32 (`hidden.float() @ weight.float().T`) -> `dist.all_reduce(FP32)` -> `.half()`. Confirm `layer_errors` drop from `6.0` to `<0.05`.
3. **Isolate `o_proj` vs `down_proj`:** Run step 2 only on `down_proj` vs only on `o_proj` to identify which projection causes the `2.0 / 4.0 / 6.0` jump at layer 1.
4. **Measure `cublasGemmEx` (`FP16 × FP16 -> FP32`) + FP32 `all_reduce`:** Avoids losing Tensor Cores (unlike `.float()`).
5. **Check `step > 0` decode parity** once layer boundary assertions pass.

### 2.3 FP32 Reduction Cost & Why Independent Replicas Beat TP2 on This Workload

**Cost of 56 All-Reduces/Step over PCIe `PHB`:**
- Each layer performs 2 `all_reduce`s (`o_proj`, `down_proj`) $\implies$ **56 `all_reduce`s/forward** + 1 `VocabParallel.all_gather` ([`tensor_parallel.py#L87`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/tensor_parallel.py#L87)).
- On PCIe 3.0 x16 via CPU Host Bridge (`PHB`, `~10–12 GB/s` effective bidirectional, `~30–50 µs` NCCL small-message latency):
  - **Decode (`B=16` or `32`):** Payload is `32 × 1536 × 2 = 98 KB` FP16 (`196 KB` FP32). Latency dominates: `56 × 30–50 µs ≈ 1.7–2.8 ms/step` (FP32 adds only `~0.5–1.0 ms` bandwidth time in decode, **but doubles prefill `all_reduce` traffic** to `56 × 6.3 MB / 10 GB/s = ~35 ms` at `M=1024`!).

**Architectural Comparison (Dual T4, Concurrency 32, Qwen2.5-1.5B):**

| Architecture | Model/KV Read per GPU | Inter-GPU Comm / Step | Measured / Projected Dual-T4 Throughput | Verdict |
|---|---|---|---|---|
| **2 Independent Replicas (FP16)** | `3,087 MB` + `16× KV` | **0** | **654.5–664.0 tok/s** measured (`830–930` w/ V4 runtime **[Est.]**) | **Winner for FP16** (zero comm, beats vLLM TP2 `607.7`) |
| **FP16 TP2** | `1,544 MB` + `32× (KV/2)` | 56 `AllReduce` + 1 `AllGather` (`~2–3 ms` decode, `~20 ms` prefill) | `607.7 tok/s` measured in vLLM (`~700–850` **[Est.]**) | Inferior to V4 FP16 replicas + fails parity without FP32 reduction |
| **2 Independent Replicas (W4A16 Marlin-SM75)** | `1,148 MB` (`681` dec + `467` head) | **0** | **1,150–1,400+ tok/s [Estimate]** | **Overall Optimal Architecture** |
| **W4A16 TP2** | `574 MB` (`340` dec + `233` head) | `~2–3 ms` decode (`>50%` of compute savings!) | `668.1 tok/s` measured in vLLM (`~1,000–1,200` **[Est.]**) | **Diminishing returns:** PCIe PHB `all_reduce` (`~2–3 ms`) eats the `~2.4 ms` weight-read savings, and halving `K` (`4480` -> `35` groups) hurts split-K alignment! |
| **Pipeline Parallelism (PP2, 14 layers/GPU)** | `1,544 MB` / GPU | 2 point-to-point `Send/Recv` / microbatch | `~600–750 tok/s` **[Est.]** | **Rejected:** Requires 2 microbatches/GPU to avoid 50% pipeline bubble (`B=8` per microbatch!), halves effective GEMM batch size, doubles scheduling complexity. |

---

## 3. CUDA Graphs & Attention Analysis

### 3.1 Why Graph Replay Coverage Was Only 19.6–39.1%

Inspecting [`graphs.py#L159-L214`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/graphs.py#L159-L214) and `graphs/full/fresh.json` reveals three fatal design bottlenecks:
1. **Arithmetic-progression slot constraint (`fragmented`: 248–431 fallbacks/run):**
   [`graphs.py#L167-L169`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/graphs.py#L167-L169) rejects any active slot set `live` that is not an exact arithmetic progression (`live == range(live[0], live[-1]+1, step)`). With `out_tokens` varying from `7` to `512`, requests finish asynchronously and leave holes (e.g., slots `[0..15] \ {4}`), forcing immediate eager fallback AND causing `single_token_gather_steps` (`+7.1 ms` penalty!).
2. **`graph_max_shapes = 6` (`shape_limit`: 308–667 fallbacks/run):**
   [`EngineConfig.graph_max_shapes = 6`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/engine.py#L52), yet `_Layout` keys on `(start, step, count, width, unmasked)`! With `count = 1..16`, multiple `start` offsets, and width buckets (`1792, 2048, 2304`), there are dozens of active shapes. Once 6 mixed shapes (`unmasked=False`) fill `_graphs`, eviction (`if victim is None: return self._fallback("shape_limit")`) permanently stops capturing new shapes!
3. **Unshared CUDA Graph Memory Pools (`+1,132 MiB` VRAM):**
   [`graphs.py#L85`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/graphs.py#L85) instantiates `torch.cuda.CUDAGraph()` **without passing a shared `pool=`**, giving each of the 6 graphs per GPU its own private workspace pool (`~94 MiB/graph × 12 = 1,132 MiB`).

### 3.2 Graph-Compatible Indirect / Paged Attention Architecture

To raise graph replay coverage from **20–39% to 90–98%** with **<200 MiB** pool overhead:
1. **Decouple Batch Row Index from Physical Slot Index:**
   - Replace `keys[physical, :, :width]` slicing with an **indirect / paged Split-K decode attention kernel** (Triton `3.6.0` Flash-Decoding) that reads `slot_ids[B_bucket]` (or `block_table[B_bucket, max_blocks]`) and `seq_lens[B_bucket]` from static device buffers.
   - Inactive padded rows (`B .. B_bucket - 1`) point to `pad_slot` with `seq_len = 0` (or `1` masked out), so they do zero attention work and never mutate live KV state.
   - **Zero KV gather (`index_select`), zero boolean `[B, 1, 1, width]` mask tensor allocation (`columns <= positions`)!**
2. **Fixed Batch-Size Buckets + Shared Memory Pool:**
   - Capture ONLY `B_bucket` $\in \{1, 2, 4, 8, 12, 16\}$ (only **6 graphs total** per replica — or `{1, 2, 4, 6, 8, 12, 14, 16}` = 8 graphs!) because `seq_lens[i]` handles **all sequence lengths (`1..4096`) dynamically inside the SAME graph** without width buckets!
   - Pass `pool=self._mem_pool` (`torch.cuda.graph_pool_handle()`) across all captured batch buckets so intermediate buffers share one `~100–150 MiB` allocation.
3. **Throughput Impact [Estimate]:**
   - Eliminates `~3.2 ms/step` eager CPU/PyTorch dispatch gap across the ~65% of steps that previously fell back (`~2.1 ms/step` avg saved = **`~2.2 s`**), AND eliminates all `single_token_gather_steps` (`~1.5 s`), yielding **+10–14% throughput** even in FP16, and **+20–30%** when paired with Marlin-SM75 (where 10 ms/step without graphs would lose ~30% to eager CPU launch overhead!).

---

## 4. Scheduler, Prefix Cache, Routing & Packed Mixed Execution

### 4.1 Current Scheduling & Host Inefficiencies

1. **Separate Decode & Prefill Weight Reloads ([`engine.py#L367-L411`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/engine.py#L367-L411)):**
   `Engine.step()` runs `self._decode_tokens()` (reading all model weights) and THEN runs `self._forward(batch, chunks)` for prefill (reading all model weights **a second time**). Across `~106.5` prefill batches/replica, that wastes **`~2.0–2.5 s`** of pure weight-reload bandwidth + extra Python/sync overhead.
2. **Synchronous `O(L)` `tokenizer.decode()` in GPU Worker ([`replicas.py#L57-L73,L161`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/replicas.py#L57)):**
   On every step, `_work()` synchronously calls `tokenizer.decode(self.token_ids)` from token `0..L` for every active request (`O(L^2)` total work across a 512-token response) while the GPU sits completely idle.
3. **Synchronous `.tolist()` GPU-CPU Barrier Every Step ([`engine.py#L331`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/engine.py#L331)):**
   `logits.argmax(-1).tolist()` blocks the worker thread until the GPU finishes, preventing CPU metadata construction, `PrefixCache` lookup, and `incoming.get()` from overlapping with GPU execution.
4. **Prefix Cache Copy Tax (`11.54 GiB` in `control fresh`):**
   `PrefixCache.restore()` ([`prefix.py#L38-L51`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/prefix.py#L38)) copies `45` blocks (`1,440` tokens × `28 KiB` = `39.4 MiB`) per request via `index_select` + `copy_`. True **Paged KV with shared block tables** (`paged.py`, paired with a native paged Triton attention kernel instead of `PagedBatch.gather()`) eliminates 100% of `restore()` and `publish()` device copies!

### 4.2 Packed Mixed Prefill / Decode Design

Instead of two separate `model()` calls per step:
1. **Ragged 1D Token Buffer:** Pack $N_{dec}$ decode tokens (`1` token/req) + $N_{pref}$ prefill chunk tokens into a single `[T, H]` tensor (`T = N_dec + N_pref`, **zero prefill padding waste** — recovering the `47.4%` padding waste seen in `36,106` vs `24,500` tokens!).
2. **Shared Linear Projections + Fused RoPE/KV Write:** Run `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj` once on all $T$ tokens (`weight` read **once** per step!). Fused RoPE+KV kernel uses `token_slot_ids[T]` and `token_positions[T]` to write every token's K/V directly to its cache slot/page.
3. **Split Attention Dispatch:**
   - First `N_dec` queries (`[N_dec, 12, D]`) $\to$ **Indirect/Paged Split-K Decode Attention** (fast, memory-bound).
   - Remaining `N_pref` queries (`varlen` chunked prefill) $\to$ **xFormers/CUTLASS varlen causal attention** (`cu_seqlens_q`, `cu_seqlens_k` or per-request SDPA loop over the `1–2` admitted prefills per step).
   - Concatenate `[N_dec, H]` and `[N_pref, H]` $\to$ `o_proj` + `MLP`.
4. **Selective `lm_head`:** Slice `hidden` to `[N_dec + len(ready_prefills), H]` before `RMSNorm` + `lm_head` so intermediate prefill chunk tokens skip the `467 MB` vocabulary projection.
5. **Caveat on CUDA Graphs:** Mixed prefill+decode steps have variable `T`, so mixed steps run eager (saving a full `14 ms` FP16 / `6 ms` W4A16 weight reload!), while pure decode steps (`~90%` of steps!) hit the captured decode CUDA graph.

### 4.3 Continuous Batching, Async Overlap & Routing Improvements

- **Decoupled Incremental Tokenizer:** Send raw `token_id` integers over `mp.Pipe` (or decode in a worker background thread / parent FastAPI loop using incremental 2-token/byte-fallback buffering instead of `O(L)` full-history `tokenizer.decode()`).
- **1-Step CPU/GPU Async Overlap:** Issue `step(t)` GPU kernels + `copied.record()`, build/admit requests and prepare `step(t+1)` metadata on CPU while GPU executes `step(t)`, and only read `out_tokens_pinned` right before launching `step(t+1)` (or use non-blocking DtoH into pinned host memory).
- **Routing (`replicas.py`):** Rather than tie-breaking on noisy `max_tokens`, route on `(active_decode_slots + pending_prefill_tokens / 128)` with tie-breaking; during tail drain, avoid stacking two `max_tokens=512` requests on one GPU if the other GPU has shorter queues (note: `max_tokens` is the only valid request-local signal — do NOT assume output lengths).
