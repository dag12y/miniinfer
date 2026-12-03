# SPDX-License-Identifier: Apache-2.0
"""Experimental FP16 Qwen2 decode kernel for 128-wide rotary heads on T4."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_append(Q, K, V, COS, SIN, SLOTS, POS, OUT, KEYS, VALUES,
                   Q_ROW: tl.constexpr, K_ROW: tl.constexpr, V_ROW: tl.constexpr,
                   SLOT_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
                   Q_HEADS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, 128)
    other = col ^ 64
    if head < Q_HEADS:
        source = Q + row * Q_ROW + head * 128
    else:
        source = K + row * K_ROW + (head - Q_HEADS) * 128
    value = tl.load(source + col).to(tl.float32)
    partner = tl.load(source + other).to(tl.float32)
    partner = tl.where(col < 64, -partner, partner)
    cosine = tl.load(COS + row * 128 + col).to(tl.float32)
    sine = tl.load(SIN + row * 128 + col).to(tl.float32)
    # Eager PyTorch rounds each multiply before adding the two FP16 tensors.
    left = (value * cosine).to(tl.float16)
    right = (partner * sine).to(tl.float16)
    rotated = (left.to(tl.float32) + right.to(tl.float32)).to(tl.float16)
    if head < Q_HEADS:
        tl.store(OUT + (row * Q_HEADS + head) * 128 + col, rotated)
    else:
        kv_head = head - Q_HEADS
        offset = tl.load(SLOTS + row) * SLOT_STRIDE + kv_head * HEAD_STRIDE
        offset += tl.load(POS + row) * 128 + col
        tl.store(KEYS + offset, rotated)
        tl.store(VALUES + offset, tl.load(V + row * V_ROW + kv_head * 128 + col))


def rotate_append(q, k, v, cos, sin, keys, values, slots, positions):
    # Called only by decode_static's FP16, 128-wide path. Its token and RoPE
    # buffers are contiguous; cache slot stride can vary with the graph layout.
    batch = q.shape[0]
    heads = q.shape[-1] // 128
    out = torch.empty((batch, 1, heads, 128), dtype=q.dtype, device=q.device)
    _rotate_append[(batch, heads + k.shape[-1] // 128)](
        q, k, v, cos, sin, slots, positions, out, keys, values,
        q.stride(0), k.stride(0), v.stride(0), keys.stride(0), keys.stride(1), heads,
        num_warps=4, enable_fp_fusion=False,
    )
    return out
