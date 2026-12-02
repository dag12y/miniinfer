# MiniInfer V4 — Kernel, Attention, and Unconventional Alternatives Research

---

## 1. Deep Audit of `src/miniinfer/awq_sm75.cu` (`0.6053x` Speedup vs FP16)

In [`awq-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json), MiniInfer's [`AWQLinear`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq.py#L68-L94) and [`awq_sm75.cu`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L22-L137) measured **0.6053x** aggregate decode speedup (`18.8–47.6 GB/s` effective weight bandwidth vs `122–244 GB/s` FP16 cuBLAS), degrading to **0.10x** at `M=256`. Every line of `project_tile` explains why:

### 1.1 Exact Hardware & Structural Bottlenecks in `awq_sm75.cu`

1. **Un-coalesced narrow global loads (`4 B/thread` across 4 rows/warp):**
   In [`awq_sm75.cu#L49-L52`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L49-L52), `k_local = tid / 8`, `n_local = (tid % 8) * 8`, reading **one `uint32_t` (4 bytes)** per thread per `K=16` step. Within one 32-thread warp (`k_local = 0..3`), 8 threads touch only **32 bytes** per row across 4 strided rows (stride `N/2` bytes, e.g., `8,960 B` for `gate_up`), preventing 128-byte coalesced `LDG.E.128` (`uint4`) bursts and multiplying memory transaction overhead.
2. **2-way Shared-Memory Bank Conflicts on `b[16][BN + 8]`:**
   `b` has row stride `(64 + 8) * 2 = 144` bytes (`36` 4-byte banks, `36 mod 32 = 4` banks per row) ([`awq_sm75.cu#L26`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L26)). During unpacking ([`awq_sm75.cu#L55-L59`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L55-L59)), `tid=1` (`k_local=0, n_local=8`) writes byte `16` (**bank 4**), while `tid=8` (`k_local=1, n_local=0`) writes byte `144` (`36 % 32` = **bank 4**). Every lane write suffers systematic **2-way SMEM bank conflicts** across warp quarters (`tid=1/8`, `2/16`, `3/24`), plus unvectorized 16-bit `STS.U16` writes instead of `STS.128` (`half2` / `int4`).
3. **Expensive Scalar Nibble Unpacking (`__int2half_rn` + `__hmul`):**
   Lines `55–59` unpack 8 nibbles via scalar bit shifts (`4 * (lane / 2 + (lane & 1) * 4)`), integer subtraction, **`__int2half_rn(diff)` (`I2F.F16.S32` on the XU/FP32 pipeline)**, and scalar `__hmul`. Proven W4A16 kernels (Marlin, FasterTransformer, AutoAWQ) instead keep weights packed in registers and convert **4 nibbles in parallel** using `lop3.b32` + IEEE-754 FP16 exponent bit-injection (`0x64006400` / `fma.rn.f16x2`), avoiding integer-to-float conversion completely and operating on `half2` pairs (`__hsub2`, `__hmul2`).
4. **Excessive Synchronization & Zero Latency Hiding (`2× __syncthreads()` per `K=16`):**
   Lines `45`, `66`, and `72` insert **two `__syncthreads()` per `K=16` tile** plus one per `K=128` group. For `down_proj` (`K=8960`), even with `splits=8` (`1120 / 16 = 70` iterations), each CTA executes **149 barriers** doing only **one** `wmma::mma_sync(16x16x16)` per barrier! There is **zero double-buffering / register prefetching** (`LDG` -> `STS` -> `__syncthreads()` -> `wmma::load_matrix_sync` -> `mma` -> `__syncthreads()`), exposing the full ~400-cycle GDDR6 latency on every `K=16` step.
5. **WMMA 16×16×16 Waste at Small `M` + Tile Reload Collapse at `M >= 24`:**
   `BM=16` ([`awq_sm75.cu#L16`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L16)) pads 15 of 16 rows with `0.0` at `M=1` (93.75% wasted Tensor Core compute) and still stores/loads `a[16][24]`. Worse, at `M=24`, `mb = ceil(24/16) = 2`, which **reloads the entire weight matrix twice** (`gate_up` jumps `0.344 -> 0.697 ms`), and at `M=1024`, `mb=64` reloads weights **64×** (`21.59 ms` vs FP16 `2.48 ms`)!
6. **Split-K Heuristic Collapse & Dynamic Allocator Overhead:**
   Line `115` sets `splits = min({k/128, 8, max(1, 160 / (nb * mb))})`.
   - For `gate_up` (`nb=280`), `splits` is **always 1** (even though `280` CTAs leave wave quantization tail: `280 % 40 = 0`, wait at `M=24`, `mb=2` cuts `qkv` from `splits=5` to `splits=2`, causing `qkv` latency to nearly double from `0.096 -> 0.178 ms`!).
   - When `splits > 1`, `project()` calls **`at::empty({splits, m, n}, at::kFloat)`** on every projection call (`112+` dynamic allocator calls/step!) and launches a separate `reduce_splits` kernel ([`awq_sm75.cu#L88-L95`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L88-L95), [`L120-L135`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq_sm75.cu#L120-L135)), adding extra DRAM traffic and kernel launch latency.
7. **Register Pressure / Occupancy:**
   4 warps/CTA (`128` threads) with `wmma` fragments + 8-lane unrolled `int` variables + `a` loop likely yields moderate occupancy while barriers stall warp schedulers so latency cannot be hidden.

---

## 2. SM75-Compatible W4A16 Alternatives (Verified Compatibility & Licenses)

Turing (`sm_75`) **supports** `mma.sync.aligned.m16n8k8.f32.f16.f16.f32`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `lop3.b32`, and FP16/INT4 Tensor Cores (INT4 Tensor Cores accumulate into `int32` only, not FP16). Turing **lacks** Ampere (`sm_80`) `cp.async` and `mma.sync.aligned.m16n8k16`.

| Candidate | Repo & Exact Source Paths | License | SM75 Status & Mechanism | Supported Weight Layout | CUDA / Build Deps | Fit for MiniInfer |
|---|---|---|---|---|---|---|
| **vLLM Marlin SM75** (`gptq_marlin` / `awq_marlin`) | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) — `csrc/quantization/marlin/` (`marlin.cuh`, `marlin_mma.h`, `gptq_marlin.cu`, `repack.cu`; SM75 PR [#35593](https://github.com/vllm-project/vllm/pull/35593)) | **Apache-2.0** | **Verified SM75:** replaces `cp.async` with synchronous global->SMEM loads, emulates `m16n8k16` via double-stacked `m16n8k8` (`mma.m16n8k8.f32.f16.f16.f32`), LOP3 register dequant, parallel split-K + atomic/tree reduction in-place | Offline-repacked Marlin 16×8 tiled `int32` (exact same byte count as AutoAWQ, zero duplication); converts AutoAWQ `qweight`/`qzeros`/`scales` once at load via `awq_marlin_repack` | CUDA >= 11.x (Kaggle has CUDA 13.0 + Ninja), Torch C++ ext | **#1 Choice:** Matches Apache-2.0, handles $M=1..256+$ with a single weight layout, already battle-tested on Qwen2.5-AWQ |
| **LMDeploy TurboMind W4A16** | [`InternLM/lmdeploy`](https://github.com/InternLM/lmdeploy) — `src/turbomind/kernels/gemm/` & `src/turbomind/kernels/gemm_s_f16/gemm_s4_f16.cu` | **Apache-2.0** | **Verified SM75:** Turing-native W4A16 kernels, register unpacking, warp-specialized tiling & split-K | TurboMind offline-repacked `s4` tiled layout (converted at load from AWQ) | Heavy CMake / C++ template codebase inside TurboMind | **#2 Choice:** Very fast on T4, but heavier C++ template extraction than Marlin SM75 |
| **AutoAWQ `gemv_cuda.cu` / `gemm_cuda_gen.cu`** | [`casper-hansen/AutoAWQ_kernels`](https://github.com/casper-hansen/AutoAWQ_kernels) / [`mit-han-lab/llm-awq`](https://github.com/mit-han-lab/llm-awq) | **MIT** | **Partial SM75:** `gemv_cuda.cu` runs on SM75 (`M=1..8` CUDA-core warp-dot), **HOWEVER `gemm_cuda_gen.cu` FAILS to compile on SM75** (`mma.sync.aligned.m16n8k16` requires `sm_80`+)! | `gemv` requires `[N, K//8]` (`int32` K-contiguous); `gemm` requires `[K, N//8]` | CUDA + PyTorch ext | **Rejected for GEMM** (`sm_80` only); `gemv` only useful for $M \le 4$ and incompatible layout with `[K, N//8]` |
| **TensorRT-LLM / FasterTransformer `fpA_intB_gemm`** | [`NVIDIA/TensorRT-LLM`](https://github.com/NVIDIA/TensorRT-LLM) (`cutlass_extensions/kernels/fpA_intB_gemm/`) | **Apache-2.0** | **SM75 via CUTLASS `Sm75`:** warp-level register dequant + `m16n8k8` / WMMA | Custom interleaved CUTLASS `uint4b_t` layout (`permute_B_rows_for_mixed_gemm`) | Deep CUTLASS header dependency tree | **#3 Choice:** High integration friction (large CUTLASS 2.x/3.x fork headers) vs standalone Marlin SM75 |
| **ExLlamaV2 (`q_gemm.cu`)** | [`turboderp/exllamav2`](https://github.com/turboderp/exllamav2) | **MIT** | Primarily EXL2/GPTQ tuned for SM80+/Ada; archived (`ExLlamaV3` successor); awkward AWQ zero-point interleave | EXL2 / GPTQ | CUDA + PyTorch ext | **Rejected:** Archived, EXL2/GPTQ-centric, suboptimal AWQ fit |

### 2.1 Shape-Aware Hybrid Execution & Memory Footprint Analysis

Evaluating three weight-representation strategies on T4 (`14.56 GiB` VRAM/GPU; model + `3.5 GiB` KV + `224 MiB` prefix ≈ `~6.8 GiB` FP16 / `~4.9 GiB` AWQ):

| Strategy | Extra Weight VRAM / GPU | Pros | Cons / Verdict |
|---|---:|---|---|
| **1. Single Repacked Format (Marlin SM75 or TurboMind `s4`)** | **0 MB** (`680.7 MB` total decoder INT4) | Handles $M=1..128+$ via unified `M`-tile (`16`/`32`/`64`) + split-K; zero duplicate weight storage; fast repacking once at startup | Requires load-time `awq_marlin_repack` (~0.3 s); at huge prefill $M \ge 256$, slightly lower TFLOPS than pure FP16 cuBLAS |
| **2. Dual INT4 (`[N, K//8]` GEMV + `[K, N//8]` GEMM)** | `+680.7 MB` (`1,361.4 MB` total) | Uses warp-dot GEMV at $M=1..4$ | Redundant because Marlin SM75 with `thread_k/split-k` already saturates GDDR6 at $M=1..16$, and AutoAWQ `gemm_cuda_gen.cu` doesn't even compile on SM75 |
| **3. Cached FP16 Weights for Prefill ($M \ge 64$)** | `+2,620.4 MB` (`3,301.1 MB` total) | Native cuBLAS FP16 (`25–30 TFLOPS`) for large prefill | **Unnecessary bloat:** Total prefill across the entire 300-req workload is only `24,500` tokens (`~12k/GPU`, ~2.5s total). **Better alternative:** if `M >= 128` ever bottlenecks, dequantize layer-by-layer into ONE **55 MiB** `[17920, 1536]` FP16 scratch buffer (`0.055 GiB`, not `2.62 GiB`!) — and remember exact FP16 prefill vs INT4 dequantized prefill only matters if Marlin SM75 is slower at `M=256`. |

**Verdict:** **Integrate vLLM's Apache-2.0 Marlin SM75 kernel (`csrc/quantization/marlin/` + `awq_marlin_repack`)** as a standalone PyTorch CUDA extension compiled for `-gencode arch=compute_75,code=sm_75` (matching MiniInfer's Apache-2.0 license, zero vLLM runtime dependency).

**Integration Requirements into MiniInfer (without replacing MiniInfer):**
1. Vendor minimal Apache-2.0 Marlin SM75 sources (`marlin.cuh`, `marlin_mma.h`, `marlin_dtypes.cuh`, `gptq_marlin.cu`, `repack.cu`, stripping FP8/SM80/SM89/SM90 template instantiations to keep compile time `<20s`!).
2. In [`awq.py`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq.py), add `awq_marlin_repack(qweight, qzeros, scales)` called once at model load (`from_pretrained`), plus `workspace = torch.empty(40 * 4, dtype=torch.int32, device=device)` (for lock-free Marlin split-K reduction; **zero per-call `at::empty`!**).
3. Verify numerical equivalence against [`dequantize()`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/awq.py#L50-L53) using [`tests/test_awq_gpu.py`](file:///home/dagm/Projects/MiniInfer/tests/test_awq_gpu.py) BEFORE any timed run (per `AGENTS.md`).

---

## 3. T4-Compatible Attention, Graph-Compatible Attention & Layer Fusions

### 3.1 Attention Kernel Reality on SM75

- **FlashAttention-2 (`flash-attn >= 2.0`) is INCOMPATIBLE with T4 (`sm_75`)** — it requires `sm_80`+ (Ampere).
- **PyTorch SDPA** on T4 dispatches to `fmha_cutlassF_f16_aligned_32x128_rf_sm75` (CUTLASS memory-efficient attention for SM75), which achieved **0.093–0.145 ms/layer** (`fp16_gqa_view` at `w=1440`, $B=1..16$) in [`graph-attention.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/graph-attention.json).
- **Why SDPA fails us in two places:**
  1. When physical slots are non-contiguous (`fragmented`, ~20% of steps), `model.py:238-239` executes `index_select`, forcing a full KV copy (`fp16_gqa_gather` jumps **2.76× slower**: `0.145 -> 0.400 ms/layer`, i.e., **11.2 ms/step** across 28 layers!).
  2. `fmha_cutlassF` parallelizes primarily over `(batch, kv_heads)` = `16 × 2 = 32` blocks on 40 SMs (at $B=8$, only `16` blocks for `40` SMs — **60% of SMs idle**!), and requires contiguous `[B, kv_heads, width, D]` tensors, breaking CUDA graph capture on arbitrary active slot sets!

### 3.2 Ranked Kernel & Graph-Attention Optimizations (Ranked by Measured Impact / Effort)

1. **Rank 1 — Indirect / Paged Split-K Decode Attention (Triton `3.6.0` or FlashInfer SM75):**
   - *Design:* Maintain KV cache as `[layers, max_slots, kv_heads, max_ctx, D]` (or true paged `[layers, num_pages, kv_heads, block_size, D]`), and pass a **fixed-size device `slot_table[B]` (or `block_table[B, max_blocks]`) + `seq_lens[B]`** to a **Triton 3.6.0 Split-K (Flash-Decoding) kernel** (using `tl.load` with `slot_id = tl.load(slot_ptr + pid_b)` — **zero `index_select`, zero KV gather, zero boolean `attn_mask` tensor**!).
   - *Graph impact:* Because slot mapping is indirected via device tensors (`slot_table` / `block_table`, `seq_lens`), **ANY arbitrary subset of active slots** uses the **exact same CUDA graph** for bucketed `(B_bucket, width_bucket)`! Eliminates `fragmented` fallbacks (`248–431` steps/run), eliminates `shape_limit` (`308–667` steps/run), eliminates `single_token_gather_steps` (`+7.1 ms/step` penalty), and (if paged) eliminates `PrefixCache.restore()` (`11.54 GiB` copy)!
   - *SM75 note:* Keep Triton tile sizes within Turing's 64 KiB SMEM (`BLOCK_M=16` for GQA 6 query heads padded to 16, `BLOCK_N=32` or `64`, `num_warps=4`).
2. **Rank 2 — Fused RoPE + Direct KV Cache Write (1 Triton/CUDA kernel/layer):**
   - *Current cost ([`decode-trace.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/control/profile/decode-trace.json)):* `neg` (56×) + `cat` (28×) + `mul` (112×) + `add` (56×) + `_index_put_impl_` (56×) = **~308 kernel launches/step** (`~0.83 ms` GPU + `~1.2 ms` CPU launch gap!).
   - *Fix:* One fused kernel takes `(q, k, v, cos, sin, slots, pos, k_cache, v_cache)` (or indirect `block_table`) and rotates `q`/`k` in registers and writes `k`/`v` directly into `k_cache`/`v_cache` in-place. Eliminates **280 kernel launches/step**.
3. **Rank 3 — Fused Residual-Add + RMSNorm (1 kernel/layer):**
   - *Current cost:* `28× add` + `28× _fused_rms_norm` (+ 28× second add/norm) = **112 kernels/step** (`~0.4 ms` GPU + `~0.4 ms` CPU). Fusing `residual += attn_out; norm_out = rms_norm(residual, w)` halves global memory round-trips of `hidden` and eliminates **56 kernel launches/step**.
4. **Rank 4 — Fused SwiGLU (`silu(gate) * up`) (1 kernel/layer):**
   - *Current cost:* `gate_up_proj` writes `[B, 17920]`, then `chunk(2)` + `silu` (`28×`) + `mul` (`28×`) reads/writes `[B, 8960]` repeatedly. One fused kernel reading `[B, 17920]` -> writing `[B, 8960]` saves 28 kernel launches and 1/3 of MLP intermediate memory traffic.

---

## 4. Unconventional Alternatives & Google TurboQuant Assessment

### 4.1 Google TurboQuant (`arXiv:2504.19874`) — Rigorous Verdict for T4

We reviewed [Google Research's TurboQuant blog](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) and papers (**PolarQuant** `arXiv:2502.02617` + **QJL** `arXiv:2406.03482`, 2.5–3.5 bits/value).
- **Verdict: REJECT for Competition Sprint; DEFER indefinitely for 1.5B on T4.**
- **Quantitative proof why TurboQuant does NOT help this workload:**
  1. **VRAM is NOT constrained:** Each T4 has `14.56 GiB`, and MiniInfer uses only `~7.1 GiB` per GPU (`14,510 MiB` total). Shrinking the `3.5 GiB` KV arena to `~784 MiB` frees unneeded VRAM.
  2. **KV bandwidth is NOT the dominant bottleneck:** With 2-head GQA (`28 KiB/tok`), even at $B=16, L=1440$, KV read is `630 MiB/step` (`14.4%` of profiled device time in `decode-trace.json`; `0.145 ms/layer` in `graph-attention.json`). By contrast, weights are `3,087 MB` (FP16) or `1,148 MB` (W4A16). Even an impossible **0-ms attention** caps speedup at **1.17×** in FP16 (`267.1 -> 228.6 ms` in `final-t4-sprint-analysis.md#L52`), and practically **<1.08×**.
  3. **Dequantization overhead kills gains on SM75:** TurboQuant's "up to 8× attention speedup" benchmarked FP32/long-context (40k+) attention on H100 (`sm_90`). On T4 at `L=1440`, [`graph-attention.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/graph-attention.json) already proved that even simple INT8 dequantize-before-SDPA is **5.0× SLOWER** (`0.732 ms` vs `0.145 ms` at $B=16, w=1440$)! Implementing a custom SM75 fused PolarQuant (random orthogonal Hadamard/Walsh rotation + polar codebook lookup) + 1-bit QJL residual kernel risks accuracy loss (the dev accuracy floor is tight at `44%` vs `46%` observed) for at best `<3–5%` net wall-time upside.

### 4.2 Other Unconventional Alternatives

| Technique | Verdict | Hardware & Quantitative Reasoning |
|---|---|---|
| **Vocabulary Projection Optimization (`INT8 lm_head` + M=1 fix)** | **INVESTIGATE / IMPLEMENT IF TIME PERMITS** | In W4A16, FP16 `lm_head` (`466.75 MB`) is **40.7% of total weight traffic** (`2.0–3.1 ms/step`). Weight-only INT8 `lm_head` (per-channel scales, or Marlin/W8A16) halves `lm_head` to `233 MB` (**~0.9–1.5 ms/step saved**, +7–10% on W4A16!) — requires dev accuracy check since `lm_head` is sensitive. Separately, fixing `M=1` cuBLAS GEMV (`3.12 -> 1.93 ms`) saves `~1.2 ms` on all `318` `B=1` tail steps (`~0.38 s`) with zero accuracy change! |
| **Asynchronous Scheduling & Decoupled Streaming Tokenizer** | **IMPLEMENT (SPRINT A)** | [`replicas.py#L62,L161`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/replicas.py#L62) runs `O(L)` `tokenizer.decode(self.token_ids)` synchronously for all ~16 requests between every GPU step while the GPU idles. Moving incremental token-to-text decoding off the GPU worker loop + double-buffering `step(N)` async DtoH/schedule overlap recovers **~2–4 s** cleanly with **zero mathematical risk**. |
| **Weight Prepacking** | **IMPLEMENT (via Marlin-SM75)** | Offline repacking of AWQ weights into Marlin's 16×8 tiled layout (`awq_marlin_repack`) is the foundation of fast SM75 W4A16. |
| **Layer Fusion (RoPE+KV, Res+Norm, SwiGLU)** | **IMPLEMENT (SPRINT A)** | Eliminates ~364 tiny kernels/step (`~1.0 ms` GPU + `~1.5 ms` CPU eager launch gap; also speeds up CUDA graph capture/memory). |
| **GPU-Resident Generation Loop / Multi-step Sampling** | **DEFER (Long-Term)** | Eliminates per-step host loop (`engine.step()`), **but** conflicts with streaming TTFT/TPOT measurement (`bench.py` measures SSE arrival time per token!) and concurrency-32 continuous batching admission every step. Better achieved via 1-step CPU-GPU async overlap. |
| **Persistent Megakernel (single-kernel 28-layer decode)** | **REJECT (Sprint) / DEFER** | Qwen2.5-1.5B weights (`1.15–3.09 GB`) far exceed T4 L2 (`4 MiB`), so a megakernel does not save DRAM weight traffic; CUDA graphs already capture the 28-layer launch sequence (`~10–30 µs` total launch!) without sacrificing Tensor Core CUTLASS/Marlin occupancy. |
| **Speculative Decoding (N-gram / Draft / EAGLE)** | **REJECT** | **Empirically disproven on this exact workload:** vLLM `ngram` speculation in [`results.csv`](file:///home/dagm/Projects/llm-Inference/results/combined/combined/20261201T204613226230Z/results.csv) crashed throughput from **670.2 → 413.9 tok/s (−38.2%)** and raised TPOT `42.3 → 73.0 ms` because at concurrency=32 (`B=16/GPU`), verification batch `B × (1+k)` pushes GEMMs into compute-bound inefficiency while the shared system prompt rarely matches generated reasoning chains. |
| **Exact Greedy Early-Exit** | **REJECT** | Mathematically invalid for exact greedy parity: skipping later layers changes logits/top-1 unless a strict Lipschitz bound over remaining layers (`28 - l`) guarantees margin dominance, which cannot hold reliably across Qwen2.5's residual norms without breaking the 44% dev accuracy floor. |
