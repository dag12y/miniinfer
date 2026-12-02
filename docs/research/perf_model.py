#!/usr/bin/env python3
"""Quantitative hardware performance model and workload telemetry analyzer for MiniInfer V4."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "artifacts/sprint-v3-results/miniinfer-results"

# Qwen2.5-1.5B-Instruct architecture
LAYERS = 28
HIDDEN = 1536
INTERMEDIATE = 8960
Q_HEADS = 12
KV_HEADS = 2
HEAD_DIM = 128
VOCAB = 151936
GROUP_SIZE = 128

# Tesla T4 (SM75) specs
T4_SMS = 40
T4_PEAK_BW_GBS = 300.0
T4_PRACTICAL_BW_GBS = 240.0  # measured sustained GEMM bandwidth on T4 (~230-244 GB/s in awq-bench)
T4_FP16_TFLOPS = 65.0
T4_RIDGE_FLOP_PER_BYTE = (T4_FP16_TFLOPS * 1e12) / (T4_PEAK_BW_GBS * 1e9)


def weight_bytes_analysis():
    qkv_params = HIDDEN * (Q_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM)  # 1536 * 2048
    o_params = (Q_HEADS * HEAD_DIM) * HIDDEN  # 1536 * 1536
    gate_up_params = HIDDEN * (2 * INTERMEDIATE)  # 1536 * 17920
    down_params = INTERMEDIATE * HIDDEN  # 8960 * 1536
    layer_params = qkv_params + o_params + gate_up_params + down_params
    total_decoder_params = LAYERS * layer_params
    lm_head_params = HIDDEN * VOCAB

    qkv_bias_bytes = LAYERS * (2048 * 2)
    norm_bytes = (2 * LAYERS + 1) * HIDDEN * 2

    fp16_decoder_bytes = total_decoder_params * 2
    fp16_lm_head_bytes = lm_head_params * 2
    fp16_total_bytes = fp16_decoder_bytes + fp16_lm_head_bytes + qkv_bias_bytes + norm_bytes

    # INT4 AWQ (group_size=128): 0.5 B/param weight + 2/128 B scale + 0.5/128 B zero
    awq_bytes_per_param = 0.5 + 2.0 / GROUP_SIZE + 0.5 / GROUP_SIZE  # 0.51953125
    int4_decoder_bytes = total_decoder_params * awq_bytes_per_param
    int4_with_fp16_head_bytes = int4_decoder_bytes + fp16_lm_head_bytes + qkv_bias_bytes + norm_bytes
    int4_with_int8_head_bytes = int4_decoder_bytes + lm_head_params * (1.0 + 2.0 / HIDDEN) + qkv_bias_bytes + norm_bytes

    return {
        "layer_params": layer_params,
        "total_decoder_params": total_decoder_params,
        "lm_head_params": lm_head_params,
        "fp16_decoder_mb": fp16_decoder_bytes / 1e6,
        "fp16_lm_head_mb": fp16_lm_head_bytes / 1e6,
        "fp16_total_mb": fp16_total_bytes / 1e6,
        "int4_decoder_mb": int4_decoder_bytes / 1e6,
        "int4_fp16_head_mb": int4_with_fp16_head_bytes / 1e6,
        "int4_int8_head_mb": int4_with_int8_head_bytes / 1e6,
    }


def kv_cache_bytes_per_token(bits=16):
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * (bits / 8.0)


def arithmetic_intensity_table():
    print("\n=== Arithmetic Intensity & Roofline (T4 Ridge = {:.1f} FLOP/B) ===".format(T4_RIDGE_FLOP_PER_BYTE))
    shapes = [
        ("qkv", 1536, 2048),
        ("o_proj", 1536, 1536),
        ("gate_up", 1536, 17920),
        ("down_proj", 8960, 1536),
        ("lm_head", 1536, 151936),
    ]
    for name, k, n in shapes:
        row = []
        for m in (1, 8, 16, 32, 64, 256):
            flops = 2 * m * n * k
            b16 = 2 * (m * k + k * n + m * n)
            b4 = k * n * 0.51953125 + 2 * (m * k + m * n)
            row.append(f"M={m}: {flops/b16:.1f}/{flops/b4:.1f}")
        print(f"  {name:10s} (FP16/W4A16 AI): " + " | ".join(row))


def analyze_v3_workload():
    summary = json.loads((V3 / "miniinfer-summary.json").read_text())
    out = {}
    for arm in ("control", "graphs", "routing"):
        arm_dir = V3 / arm
        fresh = json.loads((arm_dir / "full/fresh.json").read_text())
        warm = json.loads((arm_dir / "full/warm.json").read_text())
        sub = summary["arms"][arm]["submission"]
        combined_hist = Counter()
        total_decode_steps = 0
        total_prefill_batches = 0
        total_prefill_padded = 0
        total_prefill_computed = 0
        total_tokens_reused = 0
        tail_steps_le4 = 0
        tail_steps_1 = 0
        for r in fresh["replicas"]:
            for k, v in r["decode_rows_histogram"].items():
                combined_hist[int(k)] += v
                total_decode_steps += v
                if int(k) <= 4:
                    tail_steps_le4 += v
                if int(k) == 1:
                    tail_steps_1 += v
            total_prefill_batches += r["prefill_batches"]
            total_prefill_padded += r["prefill_padded_tokens"]
            total_prefill_computed += r["prefill_tokens_computed"]
            total_tokens_reused += r["prefix_tokens_reused"]

        weighted_avg_batch = sum(b * cnt for b, cnt in combined_hist.items()) / total_decode_steps
        r0, r1 = fresh["replicas"]
        out[arm] = {
            "fresh_tok_s": fresh["output_tok_s"],
            "fresh_wall_s": fresh["wall_s"],
            "fresh_tokens": fresh["output_tokens"],
            "warm_tok_s": warm["output_tok_s"],
            "sub_tok_s": sub["output_tok_s"],
            "sub_wall_s": sub["wall_s"],
            "r0_decode_steps": sum(r0["decode_rows_histogram"].values()),
            "r1_decode_steps": sum(r1["decode_rows_histogram"].values()),
            "avg_decode_batch_per_replica": round(weighted_avg_batch, 2),
            "pct_decode_steps_le4": round(100 * tail_steps_le4 / total_decode_steps, 1),
            "pct_decode_steps_eq1": round(100 * tail_steps_1 / total_decode_steps, 1),
            "total_prefill_batches": total_prefill_batches,
            "total_prefill_computed": total_prefill_computed,
            "total_prefill_padded": total_prefill_padded,
            "total_tokens_reused": total_tokens_reused,
        }
    return out


def tp2_vs_replicas_model():
    """Compare TP2 vs 2 Replicas using exact weight bytes, KV bytes, and PCIe PHB cost."""
    w = weight_bytes_analysis()
    kv_per_tok = kv_cache_bytes_per_token(16)
    seq_len = 1500
    print("\n=== 2 Replicas vs TP2 Analytical Decode Step Comparison (seq_len=1500) ===")
    print("Assumptions: 240 GB/s practical GDDR6 BW; TP2 = 56 AllReduces/step @ 30 us (low) or 50 us (high) + 0.15 ms VocabAllGather")
    for total_conc in (2, 8, 16, 32):
        # 2 replicas: each GPU gets B_rep = total_conc / 2
        b_rep = total_conc // 2
        kv_rep = b_rep * seq_len * kv_per_tok
        # FP16 replicas:
        t_rep_fp16 = ((w["fp16_total_mb"] * 1e6 + kv_rep) / 240e9) * 1e3 + 2.5  # +2.5ms attn/norm/overhead
        tps_rep_fp16 = 2 * (1000.0 * b_rep / t_rep_fp16)
        # W4A16 (FP16 head) replicas:
        t_rep_w4 = ((w["int4_fp16_head_mb"] * 1e6 + kv_rep) / 240e9) * 1e3 + 2.5
        tps_rep_w4 = 2 * (1000.0 * b_rep / t_rep_w4)

        # TP2: each GPU processes all total_conc tokens on half the weights and half the KV heads
        kv_tp2 = total_conc * seq_len * (kv_per_tok / 2.0)
        # Note: AllReduce payload = total_conc * 1536 * 2 bytes; PCIe PHB BW ~10 GB/s -> 56 * payload / 10 GB/s
        ar_bytes = total_conc * HIDDEN * 2
        ar_bw_ms = 56 * (ar_bytes / 10e9) * 1e3
        ar_lat_low_ms = 56 * 0.030 + 0.15 + ar_bw_ms  # 1.83 ms + bw
        ar_lat_high_ms = 56 * 0.050 + 0.20 + ar_bw_ms  # 3.00 ms + bw
        t_tp2_fp16_low = ((w["fp16_total_mb"] * 0.5e6 + kv_tp2) / 240e9) * 1e3 + 2.5 + ar_lat_low_ms
        t_tp2_fp16_high = ((w["fp16_total_mb"] * 0.5e6 + kv_tp2) / 240e9) * 1e3 + 2.5 + ar_lat_high_ms
        t_tp2_w4_low = ((w["int4_fp16_head_mb"] * 0.5e6 + kv_tp2) / 240e9) * 1e3 + 2.5 + ar_lat_low_ms
        t_tp2_w4_high = ((w["int4_fp16_head_mb"] * 0.5e6 + kv_tp2) / 240e9) * 1e3 + 2.5 + ar_lat_high_ms
        print(
            f"Conc={total_conc:2d} | Rep-FP16: {tps_rep_fp16:5.0f}t/s ({t_rep_fp16:4.1f}ms) | "
            f"TP2-FP16: {1000*total_conc/t_tp2_fp16_high:4.0f}-{1000*total_conc/t_tp2_fp16_low:4.0f}t/s | "
            f"Rep-W4: {tps_rep_w4:5.0f}t/s ({t_rep_w4:4.1f}ms) | "
            f"TP2-W4: {1000*total_conc/t_tp2_w4_high:4.0f}-{1000*total_conc/t_tp2_w4_low:4.0f}t/s"
        )


def simulate_workload_histogram_speed():
    """Simulate exact control fresh decode histogram under improved step times."""
    fresh = json.loads((V3 / "control/full/fresh.json").read_text())
    r0_hist = {int(k): v for k, v in fresh["replicas"][0]["decode_rows_histogram"].items()}
    r1_hist = {int(k): v for k, v in fresh["replicas"][1]["decode_rows_histogram"].items()}
    total_tokens = fresh["output_tokens"]  # 22685

    def sim_replica(hist, step_fn, prefill_s, overhead_s):
        return sum(cnt * step_fn(b) for b, cnt in hist.items()) / 1000.0 + prefill_s + overhead_s

    # Scenarios for per-step ms(B) on 1 T4:
    # 1. Current FP16 control (no graphs, gather penalties, un-fused RoPE/KV/Norm, CPU sync/tokenizer)
    #    Approx step time at B=16: ~14.3ms GEMM + 4.1ms attn (+7ms on 20% gather) + 1.6ms elem + 3.2ms CPU + ~6ms tokenizer/sync
    def cur_step(b):
        gemm = 15.1 if b == 1 else (14.0 if b <= 16 else 17.6)
        attn = 2.5 if b <= 4 else (3.5 if b <= 12 else 4.2)
        gather_pen = 0.20 * (0.35 * b * 0.6)  # ~1.4 ms avg
        return gemm + attn + gather_pen + 1.6 + 3.2 + 4.5  # ~30-31 ms avg step

    # 2. Realistic FP16 + Graphs (>=90% hit) + Fused RoPE/KV/Norm/SwiGLU + Async Tokenizer + Packed Prefill/Decode
    #    GEMM: ~14.1ms (15.1 at B=1), Attn: ~2.6-4.0ms, fused ops: ~0.6ms, graph launch+sync: ~0.8ms
    def opt_fp16_step(b):
        gemm = 14.3 if b >= 2 else 15.1
        attn = 2.4 + 0.11 * b
        return gemm + attn + 0.6 + 0.8

    # 3. Realistic Marlin-SM75 W4A16 (FP16 lm_head) + A1
    #    Decoder INT4 weights (681 MB) @ ~160-185 GB/s sustained SM75 = ~3.7-4.3 ms + lm_head (1.95-3.12 ms)
    def marlin_fp16h_conservative(b):
        dec_gemm = 4.5 + 0.14 * b  # ~150 GB/s + M-tile growth
        head = 3.12 if b == 1 else (1.97 if b <= 16 else 2.50)
        attn = 2.4 + 0.12 * b
        return dec_gemm + head + attn + 0.8 + 1.0

    def marlin_fp16h_expected(b):
        dec_gemm = 3.8 + 0.10 * b  # ~180 GB/s
        head = 2.00 if b <= 16 else 2.45  # with M=1 split-K fix
        attn = 2.4 + 0.11 * b
        return dec_gemm + head + attn + 0.6 + 0.7

    # 4. Same as #3 + INT8 lm_head (233 MB -> ~1.1 ms)
    def marlin_int8h_expected(b):
        dec_gemm = 3.8 + 0.10 * b
        head = 1.10 + 0.02 * b
        attn = 2.4 + 0.11 * b
        return dec_gemm + head + attn + 0.6 + 0.7

    print("\n=== Simulated Wall Time & Aggregate Throughput on Exact Control Fresh Histogram (22,685 tokens) ===")
    for label, fn, pref_s, ov_s in [
        ("Baseline FP16 (calibrated to 34.2s)", cur_step, 2.3, 2.2),
        ("Sprint A1: FP16 + Graphs>=90% + Fusions + Async + Packed", opt_fp16_step, 1.0, 2.8),
        ("Sprint A2 (Conservative): Marlin-SM75 W4A16 + A1", marlin_fp16h_conservative, 0.9, 3.2),
        ("Sprint A2 (Expected):     Marlin-SM75 W4A16 + A1", marlin_fp16h_expected, 0.7, 2.5),
        ("Sprint A3 (Expected):     Marlin-SM75 + INT8 lm_head + A1", marlin_int8h_expected, 0.7, 2.5),
    ]:
        t0 = sim_replica(r0_hist, fn, pref_s, ov_s)
        t1 = sim_replica(r1_hist, fn, pref_s, ov_s)
        wall = max(t0, t1)
        print(f"  {label:56s}: r0={t0:5.2f}s r1={t1:5.2f}s wall={wall:5.2f}s => {total_tokens/wall:6.1f} tok/s")


if __name__ == "__main__":
    arithmetic_intensity_table()
    tp2_vs_replicas_model()
    simulate_workload_histogram_speed()
