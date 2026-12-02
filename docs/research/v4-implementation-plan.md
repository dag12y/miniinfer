# MiniInfer V4 — Actionable Engineering Plan & Astra High Handoff

> **Deadline Reality Check:** Current time is **December 2, 2026 (~13:00 EAT)**; the competition deadline is **December 3, 2026, 23:59 EAT (~35 hours remaining)**. Plan A is engineered strictly around high-ROI, testable milestones that can be implemented, CPU-tested, and Kaggle dual-T4 qualified before deadline without risking regression from `stable-t4-654.5`.

---

## 1. Challenging Previous V2/V3 Roadmap Assumptions

1. **Assumption challenged #1: "TP2 is faster than 2 Replicas on Dual T4."**
   *Evidence:* Over PCIe `PHB` (no NVLink), 56 NCCL `all_reduce`s cost `~1.7–3.0 ms/step`. In vLLM, FP16 TP2 (`607.7 tok/s`) barely beat FP16 replicas (`581.1`), and **MiniInfer FP16 replicas (`654.5–664.0`) already beat both**. Worse, under W4A16 (`681 MB` decoder weights), TP2 saves `~1.4–2.4 ms` while paying `~1.8–3.0 ms` in PCIe `all_reduce` + `VocabAllGather` + prefill stalls (`~20 ms`). **2 Independent Replicas** with zero inter-GPU communication is faster and far lower risk.
2. **Assumption challenged #2: "Any SM75 WMMA INT4 kernel beats FP16 cuBLAS."**
   *Evidence:* `awq_sm75.cu` measured **0.6053×** (`0.10×` at $M=256$) because naive 4B loads, SMEM bank conflicts, scalar `__int2half_rn`, double barriers per `K=16`, and `BM=16` reloading lose to CUTLASS Tensor Core FP16. Only register-level LOP3 dequantization + `m16n8k8` (`mma.sync`) + parallel split-K (Marlin SM75 / TurboMind) beats FP16.
3. **Assumption challenged #3: "Contiguous-slice CUDA graphs + `--work-aware` tie-breaking cover the serving gap."**
   *Evidence:* Contiguous-slice graphs hit only **19.6–39.1%** due to slot holes (`fragmented`) and `graph_max_shapes=6` (`shape_limit`), while bloating VRAM `+1,132 MiB`. `--work-aware` only breaks `pending` ties and gave statistically zero repeat gain (`645.3 vs 641.5 tok/s`).
4. **Assumption challenged #4: "All remaining time is inside GPU GEMMs."**
   *Evidence:* `decode-trace.json` + `profile.json` + `replicas.py` show **~12–15 s** of the `34.2 s` serving wall time sits in CPU/Python launch gaps, synchronous `O(L)` `tokenizer.decode()` between GPU steps, `~20%` `single_token_gather_steps`, `~106` redundant prefill weight reloads, and tail replica drain.

---

## 2. Comprehensive Optimization Evaluation Matrix (Ranked by ROI)

*(All throughput gains below are **[Estimate]** anchored to [`perf_model.py`](file:///home/dagm/Projects/MiniInfer/docs/research/perf_model.py) and V3 measurements.)*

| Rank | Optimization | Exact Bottleneck Addressed | Evidence (Code / Measurements) | Proposed Implementation | Files & Functions Affected | Est. Gain Range **[Estimate]** | SM75 Compat | Complexity | Correctness Risks | Dependencies | Validation Methodology | Why It Might Fail | Pre-Deadline? |
|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Decoupled Incremental Tokenizer + Async Step Overlap** | Synchronous `O(L)` `tokenizer.decode(self.token_ids)` for ~16 reqs/step + `.tolist()` stall while GPU idles | [`replicas.py#L57-L73,L159-L174`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/replicas.py#L57), [`engine.py#L331`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/engine.py#L331) | Send raw `token_id`s to parent/thread for incremental delta decoding (or `decode(last_few)` with UTF-8/space carry); overlap `step(t+1)` CPU prep & `incoming.get()` with `step(t)` GPU run via pinned DtoH buffer. | `replicas.py` (`_Decoding.event`, `_work`, `_read`), `engine.py` (`step`, `_decode_tokens`) | **+8% to +14%** (`~55–90 tok/s`) | 100% (CPU/host) | **Low** (2–3 hrs) | UTF-8 multi-byte / space prefix mismatch vs `tokenizer.decode(self.token_ids)` | None | Bitwise SSE text equivalence test on `dev.csv` & UTF-8 boundary tests vs `_Decoding.event` | If `tokenizers` incremental edge cases rewrite spacing (`_Decoding.event` line 70), keep a 2-token suffix window fallback | **YES (Must Do)** |
| **2** | **Indirect Decode Attention (Triton 3.6.0 Split-K) + Shared-Pool Bucketed Graphs (`>=90%` hit)** | `fragmented` & `shape_limit` graph fallbacks (`61–80%`), `+7.1 ms` `gather` penalty (`20%` steps), `+1,132 MiB` pool bloat, `3.17 ms/step` launch gap | [`graphs.py#L85,L167-L190`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/graphs.py#L85), [`graph-attention.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/graph-attention.json) | Write Triton 3.6.0 Split-K decode kernel indexing `keys[slot_ids[b]]` & `seq_lens[b]` directly (no `index_select`, no boolean mask). Capture `B_bucket in {1,2,4,8,12,16}` sharing one `graph_pool_handle()`. | New `src/miniinfer/triton_ops.py`, `graphs.py` (`DecodeGraphs`, `_Shape`), `model.py` (`decode_static`, `_Attention.decode`) | **+12% to +18%** FP16 (`~80–120 tok/s`); **+20–30%** w/ AWQ | 100% (`triton==3.6.0` on Kaggle T4; tune `BLOCK_N<=64` for 64 KiB SMEM) | **Medium** (5–7 hrs) | Softmax reduction order vs PyTorch SDPA; Triton SM75 shared mem / mask edge case at `seq_len=0` padding rows | `triton==3.6.0` (verified in `packages.json`) | `graph_diagnostics.py` + `test_o2_graph_parity.py` + `test_final_gpu.py` + verify `graph_hit_rate >= 0.90` on 64-req screen | Triton compilation latency on capture or subtle numerical tie flips (`dev` accuracy check required) | **YES (Must Do)** |
| **3** | **Fused RoPE+KV Write, Fused Residual+RMSNorm, Fused SwiGLU (Triton 3.6.0)** | `538` small kernels/step (`1.64 ms/step` GPU + `~1.5 ms` eager CPU launch + extra graph capture nodes/VRAM) | [`decode-trace.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/control/profile/decode-trace.json), [`model.py#L145,L154,L214,L328`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/model.py#L154) | 3 small Triton kernels: (a) `fused_rope_kv_write` (in-place Q/K rotation + direct K/V cache write), (b) `fused_add_rmsnorm`, (c) `fused_swiglu`. | `src/miniinfer/triton_ops.py`, `model.py` (`_Attention`, `_MLP`, `_DecoderLayer`) | **+4% to +7%** FP16; **+8–12%** w/ AWQ | 100% (`triton==3.6.0` SM75) | **Low–Med** (3–4 hrs) | RoPE half-dim pairing (`[0..63, 64..127]`) & FP32 RMSNorm variance precision | `triton==3.6.0` | Unit parity against eager `_apply_rope`, `_RMSNorm`, `_MLP` (`atol<=1e-3` FP16) | Marginal gain inside CUDA graph if Triton kernel isn't carefully coalesced | **YES (Must Do)** |
| **4** | **Marlin-SM75 W4A16 Kernel (`vllm` Apache-2.0) on 2 Independent Replicas** | `3.09 GB` FP16 weights (`14.2 ms/step` GEMM = `76%` of GPU decode time) + slow `0.605x` `awq_sm75.cu` | [`awq-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json), `Qwen2.5-1.5B-Instruct-AWQ` | Vendor minimal Apache-2.0 Marlin SM75 (`csrc/quantization/marlin/` + PR `#35593` synchronous loads + `m16n8k8`) as Torch ext; run `awq_marlin_repack` once at load; keep `lm_head` FP16 initially. | `src/miniinfer/marlin_sm75/` (`.cu/.cuh`), `src/miniinfer/awq.py`, `src/miniinfer/model.py` | **+35% to +55%** over optimized FP16 (`~1,150–1,400+ tok/s` total) | **Verified SM75** (no `cp.async`, uses `m16n8k8`) | **Med–High** (6–9 hrs) | **Dev accuracy risk:** vLLM AWQ scored `44–46%` dev (at the `44%` floor!); repacking index bugs | CUDA 13.0 + Ninja (present on Kaggle) | `test_awq.py`, `test_awq_gpu.py` (vs `dequantize()`), `bench_awq.py` (must beat FP16 across `M=1..32`!), `dev.csv` fresh+warm `>= 44%` | Hidden accuracy drops >4% below baseline, or extraction/compile error in Kaggle JIT | **YES (Stage 2 Sprint)** |
| **5** | **Packed Mixed Prefill + Decode Forward** | `~106.5` separate prefill forwards/replica reloading `3.09 GB` weights (`~2.0–2.6 s`) + `47.4%` prefill padding waste | [`engine.py#L367-L411`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/engine.py#L367), `control/full/fresh.json` | Concatenate `[N_dec + sum(prefill_chunks), H]` ragged 1D tensor for shared `qkv`, `o_proj`, `gate_up`, `down`, split attention between decode & prefill rows, project `lm_head` only on final tokens. | `engine.py` (`step`), `model.py` (`forward`) | **+5% to +8%** (`~40–60 tok/s`, also cuts TTFT jitter) | 100% | **Medium** (4–6 hrs) | Ragged KV write offset indexing & prefix publish alignment | Rank 2/3 kernels make this clean | `test_o2_graph_parity.py` + `test_final_gpu.py` mixed prefill/decode parity | Mixed prefill+decode changes GEMM batch `M`, causing 1-ULP logit tie shifts | **YES (If time allows after #1–#4)** |
| **6** | **INT8 Weight-Only `lm_head` + `M=1` cuBLAS Fix** | Under W4A16, FP16 `lm_head` (`467 MB`) is **40.7%** of weight traffic (`2.0–3.1 ms/step`) | [`awq-bench.json#L534-L623`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json#L534) | Per-row INT8 quantization of `lm_head` weight copy (`233 MB`) with simple Triton/CUDA INT8×FP16 GEMV/GEMM (or padded `M=2` dummy row at `M=1` to bypass `3.12->1.93 ms` cuBLAS bug!). | `model.py` (`lm_head`), `triton_ops.py` | **+5% to +8%** on top of W4A16 (`+0.3–1.2 ms/step`); `M=1` fix alone = `+1%` w/ 0 risk | 100% | **Low** (INT8) / **Trivial** (`M=1` pad) | Quantizing tied `lm_head` directly impacts top-1 margin & 44% dev floor | Marlin-SM75 working first | `dev.csv` accuracy + `test_final_gpu.py` logit delta | INT8 `lm_head` drops dev accuracy below 44% | **Only `M=1` fix in Sprint; INT8 optional if dev >= 46%** |
| **7** | **True Paged Attention (Zero-Copy Prefix Cache)** | `PrefixCache.restore()` copies `11.54 GiB` (`~0.2–0.5 s` + `3.5 GiB` + `224 MiB` static arena) | [`prefix.py#L38-L51`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/prefix.py#L38), [`paged.py`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/paged.py) | Upgrade Rank 2 indirect Triton kernel to read `block_table[B, max_blocks]` directly from `PagedKV` pages, eliminating `restore()` and `publish()` copies. | `paged.py`, `triton_ops.py`, `engine.py`, `graphs.py` | **+1% to +3%** (`~0.3–0.6 s` saved, reduces VRAM) | 100% | **Medium** (4–5 hrs) | Block refcount / eviction race or stale block reads | Rank 2 Triton decode kernel | `test_paged.py` + `graph_diagnostics.py` canary test | Small net gain (`~1–3%`) relative to debugging refcounts before deadline | **DEFER (Plan B)** unless trivial extension of Rank 2 |
| **8** | **TP2 with FP32 `RowParallel` + Marlin** | Fixes `6.0` TP2 activation diff; cuts tail-drain per-GPU weights | [`tensor_parallel.py#L61`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/tensor_parallel.py#L61), [`tp2.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/tp2/tp2.json) | `cublasGemmEx` FP32 output -> FP32 `all_reduce` -> FP16. | `tensor_parallel.py` | **Negative to +2%** vs 2 Replicas W4A16 (PCIe PHB cancels gain) | 100% | **High** | Needs NCCL graph capture qualification + AWQ TP2 dev gate | Custom `cublasGemmEx` / CUTLASS epilogue | `tp_probe.py` + full Kaggle run | PCIe PHB `56× AllReduce` latency makes it slower than 2 Replicas | **NO (Reject for Sprint)** |
| **9** | **TurboQuant KV Compression (`arXiv:2504.19874`)** | KV read (`14.4%` of FP16 decode, `0.145 ms/layer`) | [`graph-attention.md#L56-L60`](file:///home/dagm/Projects/MiniInfer/docs/reports/graph-attention.md#L56) | PolarQuant + 1-bit QJL custom SM75 fused attention kernel | New CUDA kernels + `paged.py` | **< +3%** (likely **negative** on T4) | Needs new SM75 kernel | **Very High** | Accuracy degradation on dev (`44%` floor) | Custom CUDA | Full task eval | Dequant/rotation latency > KV savings (`graph-attention.json`: INT8 mat was 5× slower) | **NO (Reject)** |
| **10** | **N-gram / Speculative Decoding** | Autoregressive step count | [`results.csv`](file:///home/dagm/Projects/llm-Inference/results/combined/combined/20261201T204613226230Z/results.csv) | Prompt n-gram or draft model | `engine.py`, `model.py` | **−38% measured** (`670 -> 414 tok/s` in vLLM!) | 100% | Medium | None | — | — | Verification batch pushes GEMMs compute-bound at conc=32 | **NO (Reject)** |

---

## 3. Plan A: Competition Sprint (35 Hours to Deadline)

### Sprint Architecture Principle
**Do NOT gamble everything on a single high-risk change.** Build in **two stacked, independently verifiable releases** on **2 Independent Replicas**, keeping `stable-t4-654.5` as the untouched fallback tag:

### Milestone A1 — FP16 Runtime Breakthrough (Target: **830–930 tok/s [Estimate]**, Zero Quantization Risk)
*Goal:* Beat the `739.8` leader and `800` primary target in pure FP16 (`dev >= 46%`) while building the exact runtime infrastructure that W4A16 needs.

1. **Step 1 (Hours 0–3): Decouple Tokenizer & Async Step Overlap + `M=1` `lm_head` Padding Fix**
   - Move `tokenizer.decode()` out of `_work()`'s critical GPU loop (`replicas.py`: send raw `token_id` + `finish_reason` over `outgoing`, or decode in a dedicated thread/async reader with incremental UTF-8 state matching `_Decoding.event` bit-for-bit).
   - Add 1-step CPU/GPU overlap in `Engine.step()` using pinned host output buffer so `logits.argmax(-1)` DtoH doesn't stall next-step CPU admission/scheduling.
   - In `lm_head` eager/decode at `M=1`, benchmark padding `M=1 -> M=2` (slicing row 0) to bypass cuBLAS's `3.12 ms` `M=1` anomaly (`1.93 ms` at `M=2`).
2. **Step 2 (Hours 3–10): Triton 3.6.0 Fused Ops + Indirect Split-K Decode Attention + 90%+ CUDA Graphs**
   - Implement in `src/miniinfer/triton_ops.py`:
     - `fused_rope_kv_write` (replaces `_apply_rope` + `index_put_`, saving 280 kernels/step).
     - `fused_add_rmsnorm` and `fused_swiglu` (saving 84 kernels/step).
     - `indirect_decode_attention` (Split-K Flash-Decoding over `[layers, slots, kv_heads, ctx, D]` via `slot_ids[B]` and `seq_lens[B]`, eliminating `fragmented` fallbacks, `gather` copies, and boolean masks!).
   - Update `DecodeGraphs` (`graphs.py`) to capture **only `B_bucket` $\in \{1, 2, 4, 8, 12, 16\}$** (or `{1, 2, 4, 6, 8, 12, 16}`) sharing **one `torch.cuda.graph_pool_handle()`**.
3. **Step 3 (Hours 10–14): Packed Mixed Prefill + Decode Forward (optional if A1 already >850 tok/s, or include directly)**
   - Merge prefill + decode linear projections into one ragged `[T, H]` forward in `Engine.step()` / `QwenModel.forward()`.
4. **Gate A1 (Hours 14–18): Kaggle Dual-T4 Qualification Run #1**
   - Run full CPU suite (`.venv/bin/python -m pytest -q && .venv/bin/ruff check .`).
   - Run Kaggle validation (`graph_diagnostics.py`, `test_o2_graph_parity.py`, `test_final_gpu.py`, 64-req screen, fresh/warm/repeats, `dev.csv`). Verify `graph_hit_rate >= 0.90`, `p99_ttft <= 1.2 s`, `dev >= 46%`. **Locks in an ~830–930 tok/s submission candidate!**

### Milestone A2 — Marlin-SM75 W4A16 Acceleration (Target: **1,150–1,400+ tok/s [Estimate]**, Stretch Target)
*Goal:* Stack 3.85× decoder weight-bandwidth reduction onto Milestone A1's 90%+ graph + fused + async runtime.

5. **Step 4 (Hours 18–26): Standalone Apache-2.0 Marlin SM75 Extension**
   - Extract `marlin.cuh`, `marlin_mma.h`, `marlin_dtypes.cuh`, `gptq_marlin.cu`, `repack.cu` from `vllm-project/vllm` (`csrc/quantization/marlin/` with SM75 support PR `#35593`), stripping SM80+/FP8 paths and compiling `-gencode=arch=compute_75,code=sm_75`.
   - Integrate `awq_marlin_repack` into `AWQLinear` (`src/miniinfer/awq.py`) with a single shared workspace buffer (`40 * 4` int32s) so `AWQLinear.forward()` is 100% CUDA-graph-safe with zero dynamic allocations.
6. **Gate A2 (Hours 26–32): Kaggle Dual-T4 Qualification Run #2**
   - Run `tests/test_awq.py` (CPU) + `tests/test_awq_gpu.py` (numerics vs `dequantize()`, graph replay, teacher-forced parity) + `scripts/bench_awq.py` (require **>1.8×–2.5×** speedup over FP16 across $M=1..32$!).
   - Run full fresh/warm/3× repeats + `dev.csv` on `Qwen/Qwen2.5-1.5B-Instruct-AWQ@3ecffa0`.
   - **Strict Accuracy Rule:** Only promote A2 over A1 if `dev >= 44%` (ideally `46%`) AND `p99 TTFT <= 1.35 s` AND zero failures; otherwise submit A1 (`830–930 tok/s` FP16)!
7. **Step 5 (Hours 32–35, Optional Bonus if A2 passes with `>=46%` dev): INT8 `lm_head`**
   - If time and accuracy margin allow (`dev == 46%`), test weight-only INT8 `lm_head` to push from `~1,250–1,400` toward `~1,400–1,550 tok/s` **[Estimate]**.

---

## 4. Plan B: Long-Term MiniInfer V4+ Independent Architecture

1. **Unified Paged KV Engine (Zero-Copy Prefix Sharing):** Fuse `PagedKV` block tables directly into Triton Split-K decode and varlen prefill kernels so prefix cache hits require **0 bytes copied** (eliminating `PrefixCache.restore()` and `publish()`).
2. **Dynamic Work-Stealing / Shared Queue Across Replicas:** Replace static admission-time assignment (`replicas.py`) with a shared queue or pull-based replica workers (or speculative admission cancellation) to eliminate tail-drain imbalance (`delta_warm_idle` `3.79 s`).
3. **Continuous Batching Overlapping C++ / Rust Engine Loop:** Move the scheduler loop, KV block allocator, and streaming incremental detokenizer into a thin C++/pybind11 or Rust-tokenizers background loop to drive host overhead below `50 µs/step`.
4. **Multi-Model & Multi-Quantization Kernel Matrix:** Support SM75/SM80/SM89 Marlin (W4A16, W8A16, FP8), FlashAttention-2/3 dispatch on SM80+, and FP32-reduced Tensor Parallelism (with `cublasGemmEx` FP32 epilogue) for models exceeding single-GPU VRAM (`>= 7B–70B`).

---

## 5. Implementation Handoff Prompt for Astra High

Copy and execute the following prompt directly in a coding session with Astra High:

```markdown
# MiniInfer V4 Competition Sprint Implementation — Execute Plan A

You are implementing Milestone A1 (FP16 830–930 tok/s) followed by Milestone A2 (Marlin-SM75 W4A16 1,150–1,400+ tok/s) in `/home/dagm/Projects/MiniInfer` targeting Kaggle Dual Tesla T4 (SM75, CUDA 13.0, PyTorch 2.11.0, Triton 3.6.0).

## Hard Rules (from AGENTS.md & Competition Constraints)
- Keep fallback tag `stable-t4-654.5` intact; work on a new branch from `final-architecture` (`59d07a3`).
- Preserve Qwen2.5-1.5B-Instruct checkpoint, chat template, EOS IDs, request ordering, and read-only competition harness.
- Keep runtime independent of `transformers` model implementations; Apache-2.0 for all original/vendored source.
- Run `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .` after every milestone. Do NOT push git without authorization.
- Every optimization must pass numerical parity (`test_final_gpu.py`, `test_o2_graph_parity.py`, `graph_diagnostics.py`, `test_awq_gpu.py`, `bench_awq.py`) before timed serving.

## Research Context Already Completed (Do NOT re-analyze)
Read `docs/research/v4-performance-analysis.md`, `docs/research/v4-kernel-research.md`, and `docs/research/v4-implementation-plan.md` only as reference specs. Key findings:
1. Stay on **2 Independent Replicas** (`--devices cuda:0,cuda:1`), NOT TP2 (56 PCIe PHB AllReduces cancel W4A16 savings and TP2 fails intermediate parity due to FP16 RowParallel truncation).
2. `awq_sm75.cu` is 0.6053x slower than FP16 due to 4B uncoalesced loads, SMEM bank conflicts, `__int2half_rn`, 2 barriers/K16, and `BM=16`. Replace with **vLLM Apache-2.0 Marlin SM75**.
3. `DecodeGraphs` only gets 20–39% hit rate and +1.13 GiB VRAM due to `graph_max_shapes=6`, contiguous-slot check (`fragmented`), and unshared `CUDAGraph()` pools.
4. `replicas.py` `_Decoding.event()` runs synchronous `O(L)` `tokenizer.decode(self.token_ids)` for all active requests between every GPU step while GPUs idle.

## Milestone A1 Tasks (Implement & Qualify First)
1. **Decouple Tokenizer & Async Overlap (`src/miniinfer/replicas.py`, `src/miniinfer/engine.py`)**:
   - Move `tokenizer.decode()` out of `_work()`'s synchronous GPU loop (either run detokenization in a dedicated worker thread fed via lock-free/queue `(req_id, token_id, finish_reason)` or in the parent asyncio loop, using incremental decoding with a short carry buffer that matches `_Decoding.event()` character-for-character including UTF-8 `rstrip("\ufffd")`).
   - Add a 1-step CPU/GPU overlap in `Engine.step()` / `_decode_tokens()` using pinned host token output buffers (`non_blocking=True` + event sync only when reading tokens) so `_admit()` / metadata prep runs while the GPU finishes.
   - Fix cuBLAS `M=1` `lm_head` regression (`3.12 ms -> 1.93 ms` in `awq-bench.json`) by padding `M=1` `lm_head` input to `M=2` (slicing row 0) when `hidden.shape[0] == 1` on CUDA.
2. **Triton 3.6.0 Fused Ops & Indirect Split-K Decode Attention (`src/miniinfer/triton_ops.py`, `src/miniinfer/model.py`)**:
   - Implement SM75-safe Triton 3.6.0 kernels (respecting 64 KiB SMEM limit, fallback to PyTorch on CPU for tiny tests):
     - `fused_rope_kv_write(q, k, v, cos, sin, k_cache_layer, v_cache_layer, slots, positions)`: rotates Q & K in registers and writes K & V directly into `[slots, kv_heads, ctx, head_dim]`.
     - `fused_add_rmsnorm(residual, delta, weight, eps)` and `fused_swiglu(gate_up)`: single-pass elementwise fusions.
     - `indirect_gqa_decode_attention(q, k_cache_layer, v_cache_layer, slots, seq_lens, sm_scale)`: Split-K Flash-Decoding supporting GQA (`6` query heads per KV head), arbitrary non-contiguous `slots[B]`, and per-row `seq_lens[B]` (treating `seq_lens[b] == 0` padded rows safely as zeros, zero `index_select`, zero boolean mask tensor).
3. **Bucketed Shared-Pool CUDA Graphs (`src/miniinfer/graphs.py`)**:
   - Replace `_Layout(start, step, count, width, unmasked)` with fixed batch buckets `(1, 2, 4, 8, 12, 16)` (and arbitrary `slots[B_bucket]` + `seq_lens[B_bucket]` via `indirect_gqa_decode_attention`).
   - Share ONE `torch.cuda.graph_pool_handle()` across all captured graphs (`torch.cuda.CUDAGraph()` with `pool=...`).
   - Keep `graph_diagnostics.py` and `test_o2_graph_parity.py` passing (`graph_hit_rate >= 0.90`).
4. **Packed Mixed Prefill + Decode Forward (`src/miniinfer/engine.py`, `src/miniinfer/model.py`)**:
   - When both `decoding` and `prefill` rows exist in `Engine.step()`, pack them into one ragged `[N_dec + N_pref, H]` tensor so linear projections (`qkv`, `o`, `gate_up`, `down`) run once per layer instead of reloading weights twice, routing `[:N_dec]` to `indirect_gqa_decode_attention` and `[N_dec:]` to causal/varlen SDPA, and slicing only `[N_dec + ready_prefills]` for `lm_head`.
   - Pure-decode steps continue hitting the captured CUDA graph (`>=90%` of steps).
5. **Validate Milestone A1**:
   - Run `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`.
   - Build Kaggle bundle (`scripts/kaggle_bundle.py`) and run Milestone A1 Kaggle qualification (`control` vs `v4_fp16`). Target: `>= 800 tok/s`, `p99 TTFT <= 1.3 s`, `dev >= 46%`.

## Milestone A2 Tasks (Implement After A1 Passes Local Tests)
1. **Vendor Apache-2.0 Marlin SM75 Kernel (`src/miniinfer/marlin_sm75/`, `src/miniinfer/awq.py`)**:
   - Vendor vLLM's Apache-2.0 Marlin SM75 W4A16 files (`marlin.cuh`, `marlin_mma.h`, `marlin_dtypes.cuh`, `gptq_marlin.cu`, `repack.cu` from `vllm-project/vllm` `csrc/quantization/marlin/` with Turing SM75 support from PR `#35593`). Strip SM80+/FP8 instantiations so JIT compilation (`extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75"]`) is fast and clean on Kaggle CUDA 13.0.
   - Repack AutoAWQ `[K, N//8]` `qweight`/`qzeros`/`scales` once during `QwenModel.from_pretrained` via `awq_marlin_repack`, and allocate one static `workspace` buffer (`40 * 4` int32s) so `AWQLinear.forward()` is 100% CUDA-graph-compatible with zero per-call `at::empty`.
   - Keep CPU fallback in `AWQLinear` using `dequantize()` for tiny local tests.
2. **Validate Milestone A2**:
   - Run `tests/test_awq.py` locally.
   - On Kaggle dual-T4: run `tests/test_awq_gpu.py` (exact parity vs `dequantize()` + graph capture replay + 8-step teacher-forced parity) and `scripts/bench_awq.py` (confirm `decode_speedup > 1.8x` across `M=1..32` before serving).
   - Run full fresh/warm/3x repeats + `dev.csv` + submission check on `Qwen/Qwen2.5-1.5B-Instruct-AWQ@3ecffa0`. Promote A2 over A1 only if `dev >= 44%`, `p99 TTFT <= 1.35 s`, and 0/300 failures.
```
