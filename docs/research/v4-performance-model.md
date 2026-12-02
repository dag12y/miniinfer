# MiniInfer V4 — Hardware-Level Performance Model (Dual Tesla T4 / SM75)

> **Scope & Epistemic Hygiene:** All hardware specs, benchmark timings, trace events, and serving telemetry cited below come directly from verified Kaggle Dual-T4 runs in [`artifacts/sprint-v3-results/miniinfer-results/`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/miniinfer-summary.json), [`artifacts/sprint-v2-results/`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v2-results/miniinfer-results/summary.json), sibling vLLM runs in [`results.csv`](file:///home/dagm/Projects/llm-Inference/results/combined/combined/20261201T204613226230Z/results.csv), and analytical calculations in [`perf_model.py`](file:///home/dagm/Projects/MiniInfer/docs/research/perf_model.py). Any projected numbers are explicitly marked **[Estimate]**.

---

## 1. Hardware & Model Physical Envelope

### 1.1 Target Hardware: Dual NVIDIA Tesla T4 (`sm_75`, Turing)

From [`environment.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/environment.json):
- **GPUs:** 2× NVIDIA Tesla T4 (TU104), Compute Capability `7.5` (`sm_75`), 40 SMs (2,560 CUDA cores, 320 Turing Tensor Cores).
- **Usable VRAM:** `15,636,037,632` bytes per GPU (**14.56 GiB** / ~15.64 GB).
- **Memory Bandwidth:** **300.0 GB/s** peak GDDR6 per GPU. Measured sustained FP16 GEMM bandwidth in [`awq-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json) reaches **230–244 GB/s** (`~80%` of peak) on large matrices (`gate_up`, `down_proj`, `lm_head` at $M \ge 2$) and drops to **122–150 GB/s** on smaller shapes (`qkv`, `lm_head` at $M=1$).
- **Peak FP16 Tensor Core Compute:** **65.0 TFLOPS** per GPU (`300 GB/s` peak $\implies$ **Ridge Point = 216.7 FLOP/byte**).
- **Shared Memory & L2:** 64 KiB max SMEM/SM (configurable up to 64 KiB), 4 MiB L2 cache (weights cannot stay L2-resident across layers or steps).
- **Interconnect:** `nvidia-smi topo -m` reports **`PHB`** (PCIe 3.0 x16 traversing CPU PCIe Host Bridge, NUMA 0, CPU affinity `0-3`). **No NVLink, no direct PXB/PIX P2P**.
- **Software stack:** Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`, Triton `3.6.0`, Transformers `4.57.6`.

### 1.2 Model Anatomy: `Qwen/Qwen2.5-1.5B-Instruct`

Architecture dimensions ([`model.py`](file:///home/dagm/Projects/MiniInfer/src/miniinfer/model.py), [`awq-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json)):
- $L = 28$ layers, $H = 1536$, $I = 8960$ (SwiGLU), $N_q = 12$ query heads, $N_{kv} = 2$ KV heads (GQA 6:1), $d_{head} = 128$, $V = 151,936$ (tied embeddings in MiniInfer).
- **Safetensors sizes** ([`model.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/model.json), [`awq-model.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-model.json)):
  - FP16 (`989aa79`): `3,087,467,144` bytes (`3.087 GB` / `2.875 GiB`).
  - AWQ (`3ecffa0`, group_size=128): `1,614,553,840` bytes on disk (stores both `embed_tokens` and `lm_head` in FP16), **`1,147.7 MB` live GPU weights** when `tie_word_embeddings=True` shares `embed_tokens` and `lm_head`.

| Component (all 28 layers + head) | Parameters | FP16 Bytes | W4A16 (g=128) Bytes | % of FP16 | % of W4A16+FP16h |
|---|---:|---:|---:|---:|---:|
| `qkv_proj` ($1536 \to 2048$) × 28 | 88,080,384 | 176.16 MB | 45.76 MB | 5.71% | 3.99% |
| `o_proj` ($1536 \to 1536$) × 28 | 66,060,288 | 132.12 MB | 34.32 MB | 4.28% | 2.99% |
| `gate_up_proj` ($1536 \to 17920$) × 28 | 770,703,360 | 1,541.41 MB | 400.40 MB | 49.93% | 34.89% |
| `down_proj` ($8960 \to 1536$) × 28 | 385,351,680 | 770.70 MB | 200.20 MB | 24.96% | 17.44% |
| **Decoder Linear Subtotal** | **1,310,195,712** | **2,620.39 MB** | **680.69 MB** | **84.87%** | **59.31%** |
| `lm_head` (tied FP16, $1536 \to 151936$) | 233,373,696 | 466.75 MB | 466.75 MB | 15.12% | **40.67%** |
| Biases & RMSNorms | 145,408 | 0.29 MB | 0.29 MB | 0.01% | 0.03% |
| **Total Read Per Forward Step** | **1,543,714,816** | **3,087.43 MB** | **1,147.72 MB** | **100%** | **100%** |
| *Alternative: W4A16 + INT8 `lm_head`* | *1,543,714,816* | *—* | *914.65 MB* | *—* | *`lm_head` = 25.5%* |

> **Critical Insight:** In AWQ W4A16 with a tied FP16 `lm_head`, the **unquantized `lm_head` alone represents 40.7% of total weight traffic** (`466.75 MB` out of `1,147.72 MB`). Quantizing the decoder alone only shrinks total weight traffic by **2.69×** (not 4×)!

### 1.3 KV-Cache Payload

With GQA ($N_{kv} = 2$, $d_{head} = 128$, $L = 28$):
$$\text{FP16 KV bytes/token} = 2 \times 28 \times 2 \times 128 \times 2 = 28,672\text{ B} = 28.0\text{ KiB/token}$$
- **Per-request context (1,440 prompt + ~76 avg output = 1,516 tokens):** `43.5 MB` (`41.5 MiB`).
- **Batch = 16 decode step (1 replica at ~1,500 seqlen):** `16 × 43.0 MB = 688 MB` KV read per step (`22%` of FP16 weight traffic, `60%` of W4A16+FP16h weight traffic).
- **Static allocation per replica** (`max_batch_size=32`, `max_context=4096`, `prefix_capacity=8192`): `3.50 GiB` slot arena + `224 MiB` prefix arena (+ `112 MiB` scratch graph slot when `--cuda-graphs` is enabled). Total model + KV allocation is ~`6.8 GiB` per GPU (leaving ~`7.7 GiB` headroom out of `14.56 GiB`).

---

## 2. Roofline & Microbenchmark Analysis

For matrix multiply $[M, K] \times [K, N]$:
$$\text{AI}_{\text{FP16}} = \frac{2MNK}{2(MK + KN + MN)} \approx M\text{ FLOP/B}, \qquad \text{AI}_{\text{W4A16}} \approx \frac{2MNK}{0.5195\,KN + 2(MK+MN)} \approx 3.85\,M\text{ FLOP/B}$$

Computed arithmetic intensities (from `perf_model.py`) vs T4 ridge point (**216.7 FLOP/byte**):

| Projection ($K \times N$) | $M=1$ (FP16 / W4) | $M=8$ | $M=16$ | $M=32$ | $M=64$ | $M=256$ |
|---|---:|---:|---:|---:|---:|---:|
| `qkv` ($1536 \times 2048$) | 1.0 / 3.8 | 7.9 / 29.8 | 15.7 / 57.6 | 30.9 / 108.0 | 59.7 / 192.4 | 198.2 / 464.2 |
| `o_proj` ($1536 \times 1536$) | 1.0 / 3.8 | 7.9 / 29.6 | 15.7 / 57.0 | 30.7 / 106.2 | 59.1 / 186.5 | 192.0 / 431.6 |
| `gate_up` ($1536 \times 17920$) | 1.0 / 3.8 | 8.0 / 30.1 | 15.8 / 59.0 | 31.3 / 113.3 | 61.2 / 209.8 | 216.8 / 580.9 |
| `down_proj` ($8960 \times 1536$) | 1.0 / 3.8 | 8.0 / 30.1 | 15.8 / 58.8 | 31.2 / 112.6 | 61.0 / 207.4 | 214.2 / 562.6 |
| `lm_head` ($1536 \times 151936$) | 1.0 / 3.8 | 8.0 / 30.2 | 15.8 / 59.2 | 31.3 / 114.0 | 61.4 / 212.0 | 219.1 / 598.0 |

**Implications:**
1. Every decode batch ($M \in [1, 16]$ per replica) in both FP16 ($\le 15.8$ FLOP/B) and W4A16 ($\le 59.2$ FLOP/B) is **strictly memory-bandwidth bound** on T4. Tensor Core compute utilization at $M=16$ in FP16 is only **~5.5%** (`3.6 TFLOPS / 65 TFLOPS` on `gate_up`/`down_proj` in `awq-bench.json`).
2. Only prefill ($M \ge 256$) enters the compute-bound regime (`25–30 TFLOPS` measured in `awq-bench.json`).
3. **Measured `lm_head` M=1 anomaly:** In both [`awq-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/awq-bench.json#L541-L556) and [`blas-bench.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/blas-bench.json#L334-L345), FP16 `lm_head` takes **3.12–3.27 ms at $M=1$** (`149.6 GB/s`), whereas at $M=2$ it drops to **1.93–1.96 ms** (`242 GB/s`). cuBLAS selects an under-occupied GEMV heuristic at $M=1$ (cuBLASLt drops it to `2.37 ms` at $M=1$ while regressing at $M=16$: `2.37 vs 2.02 ms`).

### 2.1 Measured Single-T4 Theoretical Decode Ceilings (`seq_len = 1500`, `240 GB/s` practical BW)

Assuming pure bandwidth floor `(Weights + B × 43 MB KV) / 240 GB/s` (zero attention/norm/CPU overhead):

| Batch $B$ / GPU | FP16 Ceiling (1 GPU) | W4A16 + FP16 Head (1 GPU) | W4A16 + INT8 Head (1 GPU) | Ideal 2-Replica W4A16+FP16h |
|---:|---:|---:|---:|---:|
| 1 | 13.04 ms (77 tok/s) | 4.96 ms (202 tok/s) | 3.99 ms (251 tok/s) | 403 tok/s |
| 4 | 13.58 ms (295 tok/s) | 5.50 ms (728 tok/s) | 4.53 ms (884 tok/s) | 1,455 tok/s |
| 8 | 14.30 ms (560 tok/s) | 6.21 ms (1,287 tok/s) | 5.24 ms (1,526 tok/s) | 2,575 tok/s |
| 12 | 15.01 ms (799 tok/s) | 6.93 ms (1,731 tok/s) | 5.96 ms (2,014 tok/s) | 3,463 tok/s |
| 16 | 15.73 ms (1,017 tok/s) | 7.65 ms (2,092 tok/s) | 6.68 ms (2,396 tok/s) | 4,185 tok/s |

*(Note: Adding ~2.6–4.0 ms/step of attention + norms + RoPE/KV writes + launch overhead shifts 2-replica FP16 @ $B=16$ from `2,034` to `~1,620 tok/s` peak steady-state, and W4A16+FP16h @ $B=16$ to `~2,750 tok/s` peak steady-state. Yet actual end-to-end throughput is **654.5–664.0 tok/s**. Section 3 explains every millisecond of that 2.5× gap.)*

---

## 3. Why MiniInfer Currently Achieves ~650 tok/s (End-to-End Decomposition)

### 3.1 Real Workload & Batch Distribution (`control/full/fresh.json` & `fresh-requests.json`)

From the 300-request workload (`concurrency=32`, shared 1,436-token system prompt):
- **Output lengths:** `22,685` total tokens; `min=7`, `p50=42`, `mean=75.6`, `p90=192`, `max=512`. That extreme right-skew (`max = 12× p50`) governs end-to-end dynamics.
- **Prefix caching:** `432,032 / 456,532` prompt tokens reused (**94.63%**); only `24,500` prompt tokens actually computed across **213 prefill batches** (`36,106` padded tokens $\implies$ **47.4% padding waste**).
- **Decode batch distribution across both replicas (`2,105` total decode steps):**
  - `batch = 16`: `863` steps (**41.0%**); `batch = 14..15`: `403` steps (**19.1%**); `batch = 5..13`: `185` steps (**8.8%**).
  - **`batch <= 4`: `654` steps (31.1%!)**, of which **`batch == 1`: `318` steps (15.1%!)**.
  - Weighted mean decode batch per replica: **`10.67`**.
- **Tail drain phenomenon:** From `step_series` in `control/full/fresh.json`:
  - Replica 0 (`1,044` steps): `last_prefill_step = 677` $\implies$ **367 steps (35.2%)** are pure tail drain after the last request enters!
  - Replica 1 (`1,065` steps): `last_prefill_step = 633` $\implies$ **432 steps (40.6%)** are pure tail drain (`230` steps at `B=1`)!
  - Even though `B=1..4` steps produce almost no tokens, they still read **3.09 GB of FP16 weights per step** (~`8–10 seconds` of wall time)!

### 3.2 Kernel-Level Trace Breakdown (`decode-trace.json`, Batch=8, 15 Steps)

From [`operators.txt`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/control/profile/operators.txt) and [`decode-trace.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/control/profile/decode-trace.json):
- **Unprofiled offline step median** ([`profile.json`](file:///home/dagm/Projects/MiniInfer/artifacts/sprint-v3-results/miniinfer-results/control/profile/profile.json#L52)): **`20.91 ms/step`** (`373.2 tok/s` at $B=8$).
- **Summed GPU kernel time** (`266.07 ms / 15 steps`): **`17.74 ms/step`** (`679` kernels/step!):
  - `113` CUTLASS FP16 GEMMs (`wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_tn_align8`, split-K=8): **`13.54 ms`** (`76.3%`).
    - `28× qkv`: `0.97 ms` (`34.8 µs`)
    - `56× o_proj + down_proj`: `4.03 ms` (`72.0 µs` avg)
    - `28× gate_up`: `6.58 ms` (`234.8 µs`)
    - `1× lm_head`: `1.96 ms`
  - `28` `fmha_cutlassF_f16_aligned_32x128_rf_sm75`: **`2.56 ms`** (`14.4%`, `91.5 µs` avg).
  - **`538` small elementwise/indexing/norm kernels**: **`1.64 ms`** (`9.2%`):
    - `140× mul` (`0.39 ms`), `112× add` (`0.19 ms`), `56× neg` (`0.15 ms`), `28× cat` (`0.08 ms`), `28× direct_copy` (`0.08 ms`), `56+1× index_put_/index` (`0.32 ms`), `57× rms_norm` (`0.21 ms`), `28× silu` (`0.13 ms`), `1× argmax` (`0.02 ms`).
- **Offline CPU launch/dispatch gap (`20.91 - 17.74`) = `3.17 ms/step` (`15.2%`)** with `566` `cudaLaunchKernel` + `113` `cuLaunchKernel` + `4,095` `aten::empty` + `12,615` `aten::as_strided` + `10` `cudaMemcpyAsync` per step!

### 3.3 Full Serving Wall-Time Budget (`34.2 s` Fresh / `35.6 s` Submission)

Why does **actual serving TPOT** average **`34.92 ms`** (`control/full/fresh-requests.json`) vs `20.91 ms` offline? Because **each GPU replica spends `34.2 s` across `~1,052` decode steps + `~106.5` separate prefill batches + host/IPC/imbalance stalls**:

| Cost Bucket (per replica over `34.2 s` wall time) | Time (s) | % Wall | Primary Measured Evidence |
|---|---:|---:|---|
| 1. Decode GEMMs (`~1,052` steps @ `13.9–14.3 ms`) | `14.9 s` | 43.6% | `awq-bench.json` + `decode-trace.json` |
| 2. Decode Attention (`~846` view @ `~3.2 ms` + `~206` gather @ `~8–11 ms`) | `~4.2 s` | 12.3% | `graph-attention.json`: gather at $B=16$ is `0.400 ms/layer = 11.2 ms` vs `4.07 ms` view (`+7.1 ms` penalty!) |
| 3. `538` small decode kernels/step (`RoPE`, `KV write`, `RMSNorm`, `SwiGLU`) | `~1.7 s` | 5.0% | `decode-trace.json`: `1.64 ms/step` |
| 4. PyTorch eager launch/CPU metadata prep + `.tolist()` sync (`~3.2–4.0 ms/step`) | `~3.8 s` | 11.1% | `profile.json` (`20.91 - 17.74 = 3.17 ms/step`) + `model.py:656-720` (`.cpu()`, `argsort`, 5 non-pinned `.to()`) |
| 5. Separate prefill forwards (`~106.5` batches reloading 3.09 GB weights + prefill compute) | `~2.6 s` | 7.6% | `control/full/fresh.json`: `105–108` prefill batches/replica (`engine.py:399` runs after decode) |
| 6. Synchronous `O(L)` `tokenizer.decode()` + `Pipe` IPC + `PrefixCache` restore/publish + replica tail imbalance | `~7.0 s` | 20.5% | `replicas.py:62,161` re-decodes full `token_ids` per active req/step while GPU sits idle; `warm` `delta_warm_idle` = `1.07s` / `3.79s`; `restore()` copies `11.54 GiB` |
| **Total Wall Time (`22,685` tokens)** | **34.2 s** | **100%** | **`664.0 tok/s` fresh (`635.8` submission)** |

> **Why vLLM was slower in FP16 (`581.1 tok/s`) and barely faster in AWQ TP2 (`668.1 tok/s`):**
> In [`results.csv`](file:///home/dagm/Projects/llm-Inference/results/combined/combined/20261201T204613226230Z/results.csv), vLLM's heavier Python scheduler (`tpot_p50=44.3 ms` FP16 replicas) loses to MiniInfer's lightweight loop (`34.7 ms`). Even with AWQ TP2, vLLM's `56` PCIe PHB `all_reduce`s + SM75 AWQ overhead yielded `tpot_p50=42.2 ms` (`668.1 tok/s`).

---

## 4. Quantitative Targets: 800, 1,000, and 1,200 tok/s

At `22,650` output tokens across 300 requests, aggregate throughput targets demand wall times of:
- **800 tok/s:** `<= 28.3 s` (save `>= 5.9 s` vs `34.2 s`; average step-equivalent `<= 26.9 ms`).
- **1,000 tok/s:** `<= 22.65 s` (save `>= 11.55 s`; average step-equivalent `<= 21.5 ms`).
- **1,200 tok/s:** `<= 18.9 s` (save `>= 15.3 s`; average step-equivalent `<= 17.9 ms`).

| Target Regime | Required Effective Step Time (incl. amortized prefill/host/tail) | Credible Path on Dual T4 **[Estimate]** |
|---|---|---|
| **800–930 tok/s** | `24.3–28.3 ms` | **Achievable in FP16 alone:** Paged/indexed graph attention (`>=90%` graph hit rate, eliminating `gather` & launch gap) + fused RoPE/KV/Norm/SwiGLU + decoupled async incremental tokenizer + packed mixed prefill/decode (eliminates ~106 weight reloads) + overlap CPU/GPU step. |
| **1,000–1,400 tok/s** | `16.2–22.6 ms` | **Requires W4A16 (SM75 Marlin/TurboMind)** cutting decoder weight traffic `2,620 MB -> 681 MB` (step GEMMs drop from `14.2 ms` to **`~5.7–6.5 ms`** with FP16 `lm_head`, or **`~4.9–5.5 ms`** with INT8 `lm_head`), stacked on top of the graph/fusion/async runtime. |
| **1,200–1,500+ tok/s** | `15.1–18.9 ms` | Above + INT8 `lm_head` (`467 MB -> 233 MB`, fixing `M=1` `3.12 ms` anomaly) + better replica work balance / tail-drain mitigation. |
