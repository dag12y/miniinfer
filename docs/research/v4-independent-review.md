# MiniInfer V4 — Independent Review of the V4 Research Package

Reviewer stance: adversarial. Everything below is either reproduced from a file in this repository or explicitly labelled **[inference]**.
Date of review: 2026-12-02, 13:24 EAT (deadline 2026-12-03 23:59 EAT). Reviewed commit: `a8f7ede` on `research/v4-analysis`.

## 0. Scope and method

Read in full: `docs/research/v4-implementation-plan.md`, `v4-performance-analysis.md`, `v4-kernel-research.md`, `v4-performance-model.md`, `perf_model.py`, plus `docs/STATUS.md`, `docs/reports/graph-attention.md`, `docs/reports/final-t4-sprint-analysis.md`, and the V2/V3 artifact trees. Cross-checked against `src/miniinfer/{model,engine,graphs,replicas,awq,prefix}.py`, `scripts/{final_run,bench_awq,kaggle_run}.py`, and the JSON evidence the research cites.

- `docs/research/v4-final-feasibility.md` **does not exist** in the working tree or in any branch of this repository. If a fifth document is being planned, it is not part of the reviewed package.
- I re-ran `perf_model.py`. Every projection in the package reduces to that script; it is analysed in §3.1.
- No inference code was modified, no GPU run was launched, no weights downloaded, `stable-t4-654.5` untouched.
- This host has **no GPU and no Triton**: `.venv` is `torch 2.8.0+cpu`, `import triton` fails. Every GPU experiment therefore costs a full Kaggle cycle (upload + queue + dual-T4 run ≈ 1.5–2.5 h). That single constraint invalidates most of the 35-hour schedule.

## 1. Executive verdict

1. **Do not execute Plan A as written.** It is not a 35-hour plan for the time remaining; it is a ~3-day plan compressed into one, and it front-loads the two changes with the *smallest* measured upside.
2. **The headline FP16 target (830–930 tok/s) is not supported by any measurement in this repository.** It comes from deleting 7.9 ms/step of *invented* host time inside `perf_model.py` (§3.1). The measured evidence bounds the two "must do" items at roughly +2.8 ms/step (graphs, §2.2) and +0.3 ms/step (detokenizer, §2.3).
3. **The real problem is not in the kernels and not in the launch path.** The same code, offline at B=8, spends 16.60 ms in kernels out of a 20.91 ms step (`control/profile/profile.json`, `trace-summary.json`). Serving spends 34.7 ms/step at a mean batch of 11.2 (`miniinfer-summary.json`, `control/full/fresh.json`). **~13 ms/step exists only in the serving loop and nobody has attributed it.** No proposal in the package measures it.
4. **Only 4-bit decoder weights have a mechanism to exceed 800 tok/s** (13.5 ms of the ~17 ms GPU step is FP16 weight traffic at 228 GB/s, i.e. already at practical peak). The package ranks this 4th, behind two items whose combined measured ceiling is ~9%.
5. **Marlin on SM75 is more feasible than the package claims and less profitable.** It is already in vLLM `main` (the cited PR `#35593` does not exist); vendoring scope is 9–10 files, not 5. Realistic result is **~930–960 tok/s alone, ~1,000–1,060 with the cheap FP16 fixes** — not 1,150–1,400, because the ~12 ms step-time residual does not shrink when the GEMMs do.
6. **Recommended order: measure (2 h) → cheap graph fix (3 h, +4–7%) → Marlin (10–12 h) with hard gates → freeze at T−6 h.** Ship `stable-t4-654.5` unless a fresh 300-request run with `dev >= 46%` and zero failures beats it. `P(> 800)` under this plan is roughly 35–45%, essentially all of it coming from Marlin; `P(> 700)` is ~80%.

## 2. Confirmed findings (reproduced from artifacts)

### 2.1 Baseline and V3 arms

| Arm | Fresh tok/s | Wall s | Dev | Peak MiB, both GPUs summed | Graph hit |
|---|---:|---:|---:|---:|---:|
| `control` (`view` + fused n/qkv/mlp) | 664.0 | 34.2 | 46% | 14,510 (~7,255/GPU) | 0 |
| `graphs` (`--cuda-graphs`) | 669.9 | 33.9 | 46% | 15,642 (~7,821/GPU) | 46.2% / 29.1% |
| submission (`stable-t4-654.5`) | 654.5 | — | 46% | — | — |

`peak_vram_mib` is the sum over both replicas (`fresh-gpu.csv` shows ~7,235 MiB per device), so per-GPU headroom on a 14,911 MiB T4 is ~7 GiB, not ~0. The graph arm's "+1,132 MiB" is **+566 MiB per GPU**.

`control/full/fresh.json`: 22,685 output tokens, p99 TTFT 1.022 s, TPOT p50 34.7 ms, mean decode batch **11.2**, 469 of 1,042 steps at B=16, 88 at B=1, **zero steps with a waiting queue** (`step_series` column 1 is 0 for all 1,044 steps). The workload is offer-limited (32 client workers over 2 replicas), not capacity-limited; queue never forms. Reported `graph_fallback_reasons` are 308 `shape_limit` + 248 `fragmented` (r0) and 348 + 404 (r1); 12 captures, 6 live shapes, 6 evictions, 0.80 s of capture time per replica.

### 2.2 Graph replay is worth ~2.3 ms per replayed step, not 3.2 ms/step of "dispatch gap"

The package claims a "3.2 ms/step eager CPU/PyTorch dispatch gap" that raising graph coverage to 90% would recover (`v4-performance-analysis.md` §3.2.3, `+12–18%`). The team's own arm prices it:

- Replays r0 = 477 of 1,033 single-token steps (46.2%); r1 = 308 of 1,060 (29.1%).
- Capture cost is inside the wall: 0.80 s (r0) / 0.77 s (r1) for 12 captures.
- Wall difference vs control: 34.2 → 33.9 s, i.e. −0.3 s.

Solving `0.3 s = replays × x − 0.80 s` gives **x ≈ 2.3 ms per replayed step**. At 100% coverage over ~1,033 steps that is **2.4 s ≈ 7%**, less capture amortisation → **~5–6% net**. That is a real, worthwhile number. It is not 12–18%, and it cannot exceed the host-side cost of the ~531 dispatches plus allocations that replay replaces.

Corollary the package misses: `graph_capture_s = 0.80 s` is a **2.3% tax**. Any proposal to "raise `graph_max_shapes` to 16" without fixing the keying will pay more capture time for the same thrash.

### 2.3 The tokenizer is worth ≤2%, and `perf_model.py` prices it at 4.5 ms/step

Measured on this host with a byte-level BPE tokenizer (GPT-2, `tokenizers` fast, same call signature as `_Decoding.event`):

| completion length | `tokenizer.decode(full)` |
|---:|---:|
| 40 | 9.1 µs |
| 200 | 29.6 µs |
| 1500 | 243.7 µs |

Average completion is 164 tokens (22,685 / 138). At 11.2 requests × 2,105 steps that is **~0.6 s per run ≈ 1.7% of wall** — the exact ceiling for "remove detokenisation entirely". Also measured: naive incremental append (`prev_text + decode(last_token)`) does **not** reproduce `decode(full)` (196/200 trials differ on GPT-2 byte-BPE). The only safe cheap design keeps `decode(full)` and moves it to another thread; that preserves the current text exactly and buys ≤1.7%.

### 2.4 Attention: the gather penalty is real but small at this batch mix

`graph-attention.json`, per layer, 12 query / 2 KV heads:

| rows | width | view | gather | penalty/step (×28) |
|---:|---:|---:|---:|---:|
| 1 | 1440 | 0.093 | 0.106 | +0.37 ms |
| 8 | 1440 | 0.119 | 0.239 | +3.4 ms |
| 16 | 1440 | 0.145 | 0.400 | +7.1 ms |
| 16 | 2048 | 0.217 | 0.580 | +10.2 ms |

Control takes the gather path on 16–23% of steps; weighted penalty ≈ **1.1 ms/step ≈ 3%**. The machinery is consistent: gather copies ~660 MB/step at B=16 (K+V, 28 layers); with the destination writes that is ~5.5 ms at 240 GB/s, plus kernel and allocator overhead.

### 2.5 Prefix-cache copy tax is overstated ~2× and is not worth attacking

197,312 tokens reused × 28 KiB/token = **5.3 GiB**, i.e. ~46 ms of read+write traffic at 240 GB/s ≈ **0.13%** of wall. The package says "11.54 GiB (~0.2–0.5 s)" in two places (`v4-implementation-plan.md` row 7, `v4-performance-analysis.md` §4.1.4). Even reading the 11.54 GiB as "traffic including both sides", the time estimate is 5–10× too high.

### 2.6 The offline run isolates the problem

`control/profile/profile.json`: offline, B=8, prompt 1440, zero prefix cache, 16 steps. Median step 20.91 ms, 373 tok/s, prefill 2.43 s. `trace-summary.json`: 8,490 `cudaLaunchKernel` calls and 10,185 device kernel events over 16 steps → **531 launches/step, 16.60 ms of kernels/step** (`aten::mm` 11.77 ms, `_efficient_attention_forward` 2.38 ms, `addmm` 0.91 ms, everything else 1.54 ms).

So, in the *same runtime with no tokenizer, no pipe, no router and no SSE*, host+launch overhead is **4.31 ms/step (21%)**. Serving is 34.7 ms at B≈11.2, of which kernels are maybe 18–19 ms. **~12–13 ms/step appears only once the serving loop is attached.** That is the number to attack; it is not in any of the four documents.

### 2.7 Marlin SM75 exists upstream; the citation is wrong

- `https://api.github.com/repos/vllm-project/vllm/pulls/35593` → **404**. The PR does not exist.
- `csrc/quantization/marlin/marlin_template.h` on `main` **already contains** `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750` with the comment "Marlin only uses fp16 TensorCore MMA on Turing", plus an fp16-accumulation path and a `< 750` stub. `marlin.cuh`/`marlin.cu` carry the same guard. No PR is needed; the plan's dependency is wrong but the capability is real.
- Vendoring closure is **not 5 files**: `marlin.cuh`, `marlin_dtypes.cuh`, `marlin_mma.h`, `marlin_template.h`, `marlin.cu`, `awq_marlin_repack.cu`, vLLM `csrc/core/scalar_type.hpp` (included by the template) and its transitive includes, plus `torch_utils.h`. `awq_marlin_repack.cu` on `main` now uses torch's **stable ABI** headers (`torch/csrc/stable/*`); the cheapest path is to convert it to the classic `torch/extension.h` form.
- vLLM's Python launcher refuses `< 8.0`, so SM75 is upstream-supported but effectively untested in CI. Treat "verified SM75" as false until `bench_awq.py` says otherwise on the actual T4s.

### 2.8 Triton 3.6.0 is present on Kaggle — but the package cites the wrong file

The plan says "`triton==3.6.0` (verified in `packages.json`)". `packages.json` is generated from a hard-coded tuple at `scripts/final_run.py:331` that **excludes triton**, so it can never contain it. The fact is nonetheless verified elsewhere: `control/profile/profile.json` → `environment.packages.triton = "3.6.0"`, torch 2.11.0+cu130, CUDA 13.0, T4 with 14,911 MiB usable (15,636,037,632 bytes).

The unaddressed consequence: Triton is **not installed locally**, so `triton_ops.py` cannot be imported, let alone tested, before Kaggle. Five new kernels would get exactly one shot per 2-hour cycle, and a Triton kernel must be warmed before graph capture or the capture dies on the compile.

### 2.9 Padded batching changes numerics — "zero accuracy risk" is false

`docs/reports/graph-attention.md`: in the component check, the graph's top choice first changed at **step 12** for row 2 (2,610 → 33,975); **4 of 24 steps differed**; max |Δlogit| 0.75; padding alone changed layer-0 K by 0.0625 before attention. Any packing or re-batching changes logits; that is a dev-accuracy gate, not a free optimisation.

### 2.10 The `lm_head` M=1 anomaly is real and worth ~0.3%

`awq-bench.json`: `lm_head` 3.121 ms at M=1, 1.931 ms at M=2, 2.018 ms at M=16. But only 8.4% of steps run at B=1 (88/1,042), so padding M=1→2 saves ≈1.19 ms × 8.4% ≈ **0.1 ms/step ≈ 0.3%**. The package's own "+1%" is close; it is a 15-minute change, not a milestone.

## 3. Incorrect or unsupported claims

| # | Claim (where) | Verdict | What the evidence says |
|---:|---|---|---|
| 1 | Plan A reaches **830–930 tok/s FP16** (plan §3, performance-analysis §1) | Unsupported | Requires +25–40%. `perf_model.py` gets it by deleting 7.9 ms/step of asserted host time (see §3.1 below). Measured ceiling of the two "must-do" items: +2.8 ms + 0.3 ms/step ≈ **+9%**, before the capture tax. |
| 2 | Async tokenizer + overlap = **+8–14%** (plan rank 1) | Wrong by ~6× | Tokenizer ceiling is 1.7% (§2.3). The `.tolist()` barrier costs the GPU tail, not the tokenizer. |
| 3 | Indirect attention + graphs = **+12–18% FP16** (plan rank 2) | Overstated | Graph replay measured at ~2.3 ms/replay → ~5–7% at full coverage. Gather removal adds ~3%. Bundle ≈ **+8–10%**, not 12–18%. |
| 4 | "**3.2 ms/step** eager CPU dispatch gap" (analysis §3.2.3) | Contradicted | 531 launches/step; the whole offline host+launch budget is 4.31 ms/step including `.tolist()`, tensor building and masking. |
| 5 | `PrefixCache.restore()` copies **11.54 GiB** and costs **0.2–0.5 s** | Arithmetic error | 5.3 GiB, ~46 ms, 0.13% of wall. |
| 6 | Packed prefill/decode saves **2.0–2.6 s / +5–8%** | Overstated 2× | 105–108 prefill batches × ~13 ms weight read = **1.35 s ≈ 4%**, and it forces mixed steps off the graph path, where the 5–7% graph gain lives. Net ≈ 0. |
| 7 | Marlin SM75 **+35–55%** → **1,150–1,400+ tok/s** | Overstated | 13.5 ms of GEMM → 4–7 ms saves 7–9.5 ms/step. With the ~12 ms residual unchanged that is **930–960**; 1,000+ needs the residual to shrink too. 1,400 is arithmetically impossible. |
| 8 | Marlin needs PR **`#35593`** | False citation | PR 404s; SM75 support is in `main`. |
| 9 | `triton==3.6.0` "verified in `packages.json`" | Wrong file | That file cannot contain it (`final_run.py:331`). It is verified in `profile.json`. |
| 10 | "Zero accuracy risk" for A1 (plan §3) | False | Padded/mixed batching changes logits: top-1 flips at step 12 in the component check, 4/24 steps differ (§2.9); INT8/4-bit heads change them more. |
| 11 | `graphs` repeat gain **+2.9%** (`660.0 vs 641.5`) | Cherry-picked framing | Fresh-process comparison is **+0.9%** (669.9 vs 664.0); submission 640.8 vs 635.8. Quietly comparing repeat means across arms overstates the arm. |
| 12 | Root cause of low coverage is `graph_max_shapes=6` | Incomplete | The root cause is `_Layout` keying on **exact** width when `unmasked` (`graphs.py:178`), so uniform batches get a new shape every step, then `shape_limit` + eviction. Raising the cap only buys more captures. |
| 13 | TP2 rejected on "**6.0** layer diff" | Weak evidence | `tp2/tp2.json` has `status: "running"` and exactly **one** step. The conclusion is probably right; the artifact does not support it. |
| 14 | `awq_sm75.cu` "verified 0.6053×" | Confirmed | Also 0.44–0.74× at M=1..16 and 0.10× at M=256; `max_abs_error` 9.8e-4 at M=1. |
| 15 | vLLM FP16 581.1 / TP2 607.7 / AWQ 668.1, leader 739.8 | **Unverifiable here** | Cited to `~/Projects/llm-Inference/results/...`, outside this repository. Do not build a plan on them without re-checking. |

### 3.1 The projections are circular (`perf_model.py`)

`simulate_workload_histogram_speed()` defines `cur_step()` as `gemm + attn + gather_pen + 1.6 + 3.2 + 4.5` and then states "Baseline FP16 (calibrated to 34.2s)". The three trailing constants — 1.6 ms "fused ops", 3.2 ms "CPU", 4.5 ms "tokenizer/sync" — are **hand-tuned until the simulation reproduces the measured wall**, i.e. 7.9 ms/step of unexplained time is *asserted* and then *attributed* to whatever the optimised path removes. `opt_fp16_step()` keeps only 1.4 ms of it, which is where the +32% "A1" projection comes from.

Two further defects in the same function:

- `gather_pen = 0.20 * (0.35 * b * 0.6)` = 0.67 ms at B=16, whereas the measured penalty is **7.1 ms** at B=16/w=1440. The gather cost is understated **10×**.
- The "Marlin" scenarios keep the host constant, which is the one thing that is defensible; but they also assume the decoder GEMM falls to 3.8 ms, and they never charge for the extra `marlin` marshalling or the 44% dev gate.

Net: the scripts are useful as a *sensitivity* tool and worthless as a *forecast*. Do not quote their outputs as targets.

### 3.2 Additional technical challenges

- **1-step CPU/GPU overlap is not free.** The token produced at step *t* is needed immediately by `_emit`, which decides EOS, release and the next batch. Delaying the DtoH read by one step means one extra token is generated and must be discarded, which changes the emitted SSE text and the token digest the audit compares. It also cannot overlap the ~13 ms serving residual unless that residual is *inside* `step()`; if it is in `send`/SSE, the change buys nothing. Do not approve it without a byte-identical text test.
- **Indexed attention and graph memory safety.** `_Attention.decode` writes `keys[slots, :, positions] = ...` with device index tensors; a replay is safe only because `_Shape` owns those buffers and never reallocates. Any indirect/paged variant must keep its `block_table`/`seq_lens` addresses stable and must not allocate inside the capture. Note also that `_Shape.upload()` already does a host-side gather, a pinned `copy_`, an H2D copy and an event sync **per step** — small, but the package's "zero host overhead after graphs" is false by construction.
- **Native CUDA vs Triton.** For the GEMM, vendor native CUDA (Marlin): it is written, guarded for SM75 and already exercised by others. For the elementwise fusions and attention, Triton is the wrong bet *in this window*: it cannot be run locally, it must be warmed before capture, and SM75 masked/paged codegen is exactly where Triton is least tested. The package treats Triton availability as the risk; the real risk is that no Triton kernel here can be validated before it is on the critical path.
- **Shape eviction synchronises.** `graphs.py:188` calls `torch.cuda.synchronize()` on every eviction. Six per run is harmless; the same code with a larger shape cap evicting regularly would add stream stalls exactly when the batch mix is changing.
- **The "tail drain" is not a queue problem.** `waiting_at_admit` p50 is 0 and `step_series` shows no queued work in any of 1,044 steps, with ~21 free slots on average. `idle_wait_s` of 4.7 s / 3.2 s therefore means the replica had nothing to do while the client nominally holds 32 workers — the loss is in dispatch/wave pacing, not in scheduling *inside* the replica, and the two replicas differ by only ~2% in step count. The plan's shared-queue/work-stealing proposal (Plan B item 2) cannot recover it.
- **`EngineConfig.compact_decode` already exists** and is off. It is an eager index-transfer optimisation, not slot densification; do not mistake it for the fix in M3, and do not enable it without a measurement (it reorders rows inside `forward` and restores caller order before `lm_head`, so parity should hold — verify with `test_o2_graph_parity.py` rather than assume).

## 4. Critical blockers

1. **No measurement of the 13 ms.** No per-step CUDA-event/CPU split, no clock or power sampling, no CPU profile of `Engine.step()`. `fresh-gpu.csv` records only `utilization.gpu` and `memory.used`. Until this exists, every plan is a guess, and the two most expensive proposals in the package are aimed at a cost that the graph arm has already bounded.
2. **No local GPU and no local Triton.** `torch 2.8.0+cpu`, `import triton` fails. A 35-hour plan built on five Triton kernels and two new CUDA extensions needs ~10 GPU round-trips; at 1.5–2.5 h each that is 15–25 h of pure waiting, with no parallelism (one agent) and no ability to iterate on a kernel.
3. **Deliverable scope creep in Marlin.** VLLM's SM75 path is real but effectively untested upstream, the vendoring closure is 9–10 files (including vLLM's `ScalarType` header and a stable-ABI conversion), and there is no local compiler or GPU to shake out the extension before Kaggle. VRAM itself is *not* a blocker: ~7 GiB per GPU is free (§2.1), so the shared-pool fix is a 566 MiB/GPU tidy-up rather than a prerequisite.
4. **The 44% dev floor** (`miniinfer-summary.json: dev_accuracy_floor = 0.44`) and control at 46% leave 2 points of margin for a 4-bit decoder plus a quantised head. The package's own vLLM figure is "44–46%". A 10-hour Marlin integration can fail at the last gate.
5. **Deadline arithmetic.** 34.5 h remain, of which realistically ~6 h are Kaggle waits and ~8 h are sleep/queue. Plan A's 35 h of *work* is not 35 h of *elapsed* time, and it has no gate that tells the agent to stop.

## 5. Revised priority ranking (by measured ceiling per hour)

| Rank | Change | Measured/defensible ceiling | Effort | Local test | Verdict |
|---:|---|---|---:|---|---|
| 0 | Instrument the step (CUDA events + CPU split + clocks in the sampler) | 0% direct; decides most of the plan | 1.5–2 h | yes | **MUST, first** |
| 1 | Marlin SM75 W4A16 (decoder only, FP16 head) | −7 to −9.5 ms/step → 930–960 alone, ~1,000–1,060 with #2 | 10–12 h | numerics only | **MUST for >800** |
| 2 | Graph key on bucket width (drop `exact` when unmasked) + shared pool + `max_graphs` | +4–7%, but forces masked SDPA (numeric shift) | 2–3 h | yes (eager backend) | **MUST**, with a dev gate |
| 3 | `lm_head` M=1→2 pad | +0.3% | 15 min | yes | freebie |
| 4 | Kill the gather step (densify live slots) | +1–3% | 3–4 h | yes | only if #1 lands early |
| 5 | Move `decode(full)` off the step loop | +1.7% | 1 h | yes | only if M0 says it is >1 ms/step |
| 6 | Packed prefill/decode | +2–4%, −graph gain | 4–6 h | yes | defer; conflicts with #2 |
| 7 | Fused RoPE/KV/RMSNorm/SwiGLU in Triton | ≤5% and untestable locally | 3–4 h + 1 cycle | no | drop |
| 8 | Indirect/paged Triton attention | ⊆ #4's benefit, plus capture risk | 5–7 h | no | drop |
| 9 | INT8 `lm_head` | +1–2% after #1 | 3 h | no | after deadline |
| 10 | TP2, TurboQuant, speculation, paged KV, C++ loop | ≤0 or −38% (speculation is measured negative) | days | — | reject |

The package's order (1 tokenizer, 2 graphs, 3 fusions, 4 Marlin) is exactly inverted relative to measured value per hour: rows 1 and 3 of that ranking are worth ≤2% and ≤5% of GPU time respectively, while row 4 carries the entire path above 800.

## 6. Minimal roadmap (single agent, hard gates)

Wall-clock budget: 34 h from 13:24 EAT. Kaggle cycle assumed 1.5–2.5 h. Three cycles maximum before T−6 h.

### M0 — Attribute the 13 ms (MUST, 1.5–2 h, no behaviour change)

- `src/miniinfer/engine.py` — in `step()`/`_decode_tokens()` record `torch.cuda.Event` pairs **outside** the graph call (`_decode_tokens` before/after `self.graphs.decode` / `self._forward`; `step` around decode and around prefill) and `time.perf_counter()` around the whole method. Resolve events in `metrics()`; expose `decode_gpu_ms`, `prefill_gpu_ms`, `step_wall_ms`, `host_ms` as p50/p95. Do not record events inside a captured region.
- `src/miniinfer/replicas.py` — `detok_ms` around `_Decoding.event`, `send_ms` around `outgoing.send` in `_work`.
- `scripts/final_run.py` — add `clocks.sm,power.draw,temperature.gpu` to the `nvidia-smi` query that produces `fresh-gpu.csv`.
- Acceptance (CPU): `pytest -q` and `ruff check .` clean; a fixture asserting the new metric keys are present and finite.
- GPU validation: one fresh 300-request `control` run + a 10-s `torch.profiler` CPU table around `step()`.
- Benefit: none directly; it is the only way to know whether #2 or #1 is the right next move. Uncertainty: none.
- Fallback: n/a. **Must-have: yes.**

### G0 — Decision gate (same day)

- If `decode_gpu_ms / step_wall_ms ≥ 0.85`: the step is GPU-bound → **skip the graph work**, go straight to M2, and re-read the Marlin projection as 930–960.
- If `< 0.70` and the residual is inside `step()`/`_forward` host time → do M1 first; Marlin's ceiling drops toward 900.
- If the residual is in `send_ms`/parent fan-out → the fix is event batching in `replicas.py`, not kernels; still do M1, then M2.
- If median `clocks.sm < 1,200 MHz`, the residual is partly thermal/power: discount every "shave the host" projection, prioritise Marlin (fewer bytes/less power).

### M1 — Cheap graph fix (MUST, 2–3 h, +4–7%)

- `src/miniinfer/graphs.py` — `decode()`: always key the layout on the **bucket** width (`layout.width = bucket`, `unmasked=False`), so a uniform batch stops minting a new shape every step. Keep `upload()`/`replay()` untouched. `capture()`: pass a single `torch.cuda.graph_pool_handle()` via `torch.cuda.graph(graph, pool=self._pool, stream=side)`. `__init__`: accept `max_graphs` and default it to 16.
- Before writing it, spend 20 minutes measuring the downside: extend the existing attention probe to time `fp16_gqa_view` **with a bool mask** at `w` = 1440/1792 and rows 8/16. If masked SDPA is materially slower than unmasked at the bucket width, the trade is negative and M1 degenerates to the pool fix + `M=1` pad only.
- `src/miniinfer/model.py` — `lm_head` call site: pad M=1 to 2 and slice row 0 on CUDA (third change, ~3 lines).
- Tests: assert that 3 successive uniform-position decodes *inside one width bucket* reuse one `_Layout` (i.e. `len(graphs._graphs) == 1` after warm-up) — this is the regression the current suite does not catch; then the existing `test_o2_graph_parity.py` and `graph_diagnostics.py`.
- Numeric risk: bucket-keyed layouts force masked SDPA where the fast path was unmasked, which is exactly the change that produced the step-12 token flip in `docs/reports/graph-attention.md`. Re-run `graph_diagnostics.py` and `dev.csv`; a token change is a *dev* decision, not a graph decision.
- GPU validation: 64-request screen → `graph_hit_rate ≥ 0.85`; fresh 300-request run → ≥ 690 tok/s, p99 TTFT ≤ 1.2 s, dev ≥ 46%, peak VRAM ≤ 15,800 MiB summed.
- Expected: 664 → 690–710 (±3 points). Fallback: `--cuda-graphs` off. **Must-have: yes** (cheapest measured win, and it brings the shape set under control before Marlin changes the step-time budget).

### M2 — Marlin SM75 W4A16 (the only path above 800; 10–12 h)

- New `src/miniinfer/marlin_sm75/`: `marlin.cuh`, `marlin_dtypes.cuh`, `marlin_mma.h`, `marlin_template.h`, `marlin.cu`, `awq_marlin_repack.cu`, plus vLLM `csrc/core/scalar_type.hpp` (and whatever it pulls in) and `torch_utils.h`. Convert `awq_marlin_repack.cu` from the stable ABI to `torch/extension.h`. Compile with `-gencode arch=compute_75,code=sm_75`.
- `src/miniinfer/awq.py` — repack once in `QwenModel.from_pretrained`; keep `dequantize()` as the CPU/reference path (do **not** delete it, the parity test needs it); one static workspace, no per-call allocation, so `AWQLinear.forward` stays capture-safe.
- `src/miniinfer/model.py` — dispatch `AWQLinear.forward` to Marlin on CUDA with `M <= 32` (decode) and fall back to the existing path for wide prefill until proven.
- `scripts/bench_awq.py` already encodes the right gate. Acceptance, in this order: (1) dequantized-weight equality after repack (`torch.equal` against `dequantize()`, not just logits); (2) M=1..16 speedup ≥ 1.8× **at every M**, M=256 ≥ 6×; (3) graph replay parity; (4) fresh/warm 300-request with dev ≥ 46%, p99 TTFT ≤ 1.35 s, 0/300 failures.
- Expected: −7 to −9.5 ms/step. Uncertainty is wide: 50/50 on landing inside the window; 4.5–7 ms for the decoder is the realistic band.
- Fallback: ship M1. **Must-have for >800: yes.** Abandon at T−20 h if it has not compiled, or at T−10 h if `bench_awq` has not passed 1.8×.

### M3 — Only if M2 lands early: densify live slots (3–4 h, +1–3%)

Move the last live request's KV into a freed slot so decode slots stay `0..k-1`; update `req.slot`; copy `cache.keys[:, dst, :, :end]`/`values` (one kernel, ~40 MB at ctx 1440, ~0.34 ms). This removes `fragmented` entirely and makes every step take the `view` path. It is *not* free: prefill requests must stay above the decode block, so the invariant needs care. Do not attempt it before Marlin.

### M4 — Freeze (T−6 h)

Full CPU suite, one fresh + one warm 300-request run, `dev.csv`, submission check. Ship the best validated arm; keep `stable-t4-654.5` as the rollback.

## 7. Corrected handoff prompt for Astra Medium

```markdown
# MiniInfer V4 — minimal, gated sequence (do not follow the 35-hour Plan A)

Repo: /home/dagm/Projects/MiniInfer. Target: 2 independent replicas on dual Tesla T4
(SM75, CUDA 13.0, torch 2.11.0+cu130, triton 3.6.0 available on Kaggle only).
Fallback tag `stable-t4-654.5` stays untouched. Work on a new branch from
`final-architecture` @ 59d07a3. No git push without authorization.

Context you can trust (already verified — do not re-derive, do not argue with it):
- Serving: 664.0 tok/s, 34.2 s, 22,685 tokens, TPOT p50 34.7 ms, mean batch 11.2.
- Offline same code at B=8: 20.91 ms/step, of which 16.60 ms is kernels and 4.31 ms
  is host/launch. ~13 ms/step is added only by the serving loop and is unattributed.
- Graph arm: 46%/29% coverage, +0.9% fresh, 0.80 s capture cost → replay is worth
  ~2.3 ms/step → full coverage ≈ +5–7% net. It is NOT a 12–18% change.
- Tokenizer ceiling ≈ 1.7%. Prefix restore ≈ 0.13%. lm_head M=1 pad ≈ 0.3%.
- FP16 GEMM is 13.5 ms/step at 228 GB/s = already at practical peak. Only 4-bit
  decoder weights can take the step below ~20 ms.
- Marlin SM75 exists in vLLM `main` (no PR needed); vendoring is 9–10 files.
- Padded/mixed batches change logits (top-1 flips at step 12 in the component check).
  Every batching change needs a dev run. `dev` floor is 44%, control is 46%.

Rules
- `pytest -q` and `ruff check .` after every change. No GPU locally; no triton locally.
- Never quote `docs/research/perf_model.py` numbers as targets (its baseline is
  calibrated to the measured wall and its host constants are invented).
- Do not write Triton kernels. Do not implement paged attention, packed prefill,
  INT8 lm_head, TP2, or speculative decoding in this window.

Sequence (stop at the first gate that fails)
1. M0 (2 h): add per-step cuda-Event timings (decode/prefill/host), replica detok/send
   timings, and clocks.sm/power to the GPU sampler CSV. CPU tests. One Kaggle run of
   `control` (fresh + profiler). Report p50/p95 gpu vs wall and median SM clock.
2. G0: if gpu/wall >= 0.85 skip step 3; if < 0.70 do step 3; if clocks < 1200 MHz
   prioritise step 4 and shrink every host-side expectation.
3. M1 (3 h): graphs.py — key layouts on the width *bucket* (not exact width, always
   masked), one shared pool_handle, max_graphs=16; model.py — pad lm_head M=1→2.
   Measure masked-vs-unmasked SDPA at bucket width first; abort the masking half if it
   is slower. Require graph_hit_rate >= 0.85 and >= 690 tok/s on a fresh 300-req run,
   dev >= 46%, peak VRAM <= 15,800 MiB summed. Otherwise keep `--cuda-graphs` off
   and go on.
4. M2 (10–12 h): vendor vLLM Marlin SM75 + awq_marlin_repack into
   src/miniinfer/marlin_sm75/, repack once at load in awq.py, static workspace,
   FP16 lm_head. Gates in order: bit-exact vs dequantize() after repack; bench_awq
   >= 1.8x at every M in 1..16 and >= 6x at M=256; graph replay parity; fresh+warm
   300-req with dev >= 46%, p99 TTFT <= 1.35 s, 0/300 failures.
   Abandon at T-20h if it has not compiled; at T-10h if bench_awq has not passed.
5. T-6h: freeze. Submit the best validated arm; roll back to `stable-t4-654.5`
   if nothing beats it with dev >= 46% and zero failures.

Report after each gate: measured tok/s, wall, TPOT p50, dev, peak MiB, graph hit,
and the exact Kaggle run/artifact path. Never report an estimate as a measurement.
```

## 8. What I could not verify

- The competitor numbers (vLLM 581/607/668, leader 739.8) live outside this repository.
- No GPU here, so every per-kernel and per-step timing above is quoted from artifacts; I re-derived the arithmetic but did not re-run it.
- The masked-SDPA cost at bucket width is unmeasured; M1 is conditional on it for exactly that reason.
- Whether the ~13 ms residual is host or throttle cannot be settled without clock sampling; that is why M0 exists.
- `tp2/tp2.json` is a one-step partial artifact; the TP2 rejection is plausible but not evidenced.

## Appendix — reproduction

```bash
# per-arm serving numbers, batch histogram, per-step series
python3 - <<'PY'
import json
for arm in ("control","graphs"):
    d=json.load(open(f"artifacts/sprint-v3-results/miniinfer-results/{arm}/full/fresh.json"))
    print(arm, d["output_tok_s"], d["wall_s"])
    for r in d["replicas"]:
        print(r["graph_hit_rate"], r["graph_captures"], r["graph_capture_s"],
              r["graph_fallback_reasons"], r["single_token_view_steps"],
              r["single_token_gather_steps"], r["single_token_graph_steps"],
              sum(r["decode_rows_histogram"].values()))
PY

# offline kernel vs step time
python3 -c "import json;d=json.load(open('artifacts/sprint-v3-results/miniinfer-results/control/profile/profile.json'));print(d['runs'][0]['decode_step_median_s']*1e3)"
cat artifacts/sprint-v3-results/miniinfer-results/control/profile/trace-summary.json

# attention view vs gather
python3 - <<'PY'
import json
d=json.load(open("artifacts/sprint-v3-results/miniinfer-results/graph-attention.json"))
for r in d["checks"]["attention"]["rows"]:
    print(r["op"], r["rows"], r["width"], round(r["median_ms"],4))
PY
```
