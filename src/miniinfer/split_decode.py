# SPDX-License-Identifier: Apache-2.0
"""Split the sequence dimension of FP16 single-token grouped attention on SM75."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Q, K, V, POS, PART, LSE, SLOT_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
              WIDTH: tl.constexpr, BLOCK: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    qh = tl.arange(0, 16)
    d = tl.arange(0, 128)
    t = split * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + ((row * 2 + head) * 6 + qh[:, None]) * 128 + d[None, :],
                mask=qh[:, None] < 6, other=0)
    offset = row * SLOT_STRIDE + head * HEAD_STRIDE + t[:, None] * 128 + d[None, :]
    end = tl.load(POS + row)
    valid = (t < WIDTH) & (t <= end)
    k = tl.load(K + offset, mask=valid[:, None], other=0)
    v = tl.load(V + offset, mask=valid[:, None], other=0)
    scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868  # log2(e) / sqrt(128)
    scores = tl.where(valid[None, :], scores, -float("inf"))
    maximum = tl.max(scores, axis=1)
    origin = tl.where(maximum == -float("inf"), 0., maximum)
    prob = tl.exp2(scores - origin[:, None])
    mass = tl.sum(prob, axis=1)
    accum = tl.dot(prob.to(tl.float16), v)
    inv_mass = 1. / tl.maximum(mass, 1.)
    part_row = ((row * 2 + head) * 6 + qh) * SPLITS + split
    tl.store(PART + part_row[:, None] * 128 + d[None, :],
             accum * inv_mass[:, None], mask=qh[:, None] < 6)
    tl.store(LSE + part_row, maximum + tl.log2(tl.maximum(mass, 1.)), mask=qh < 6)


@triton.jit
def _merge(PART, LSE, OUT, SPLITS: tl.constexpr, PAD: tl.constexpr):
    head = tl.program_id(0)
    s = tl.arange(0, PAD)
    d = tl.arange(0, 128)
    lse = tl.load(LSE + head * SPLITS + s, mask=s < SPLITS, other=-float("inf"))
    weight = tl.exp2(lse - tl.max(lse, axis=0))
    values = tl.load(PART + (head * SPLITS + s[:, None]) * 128 + d[None, :],
                     mask=s[:, None] < SPLITS, other=0.)
    result = tl.sum(values * weight[:, None], axis=0) / tl.sum(weight, axis=0)
    tl.store(OUT + head * 128 + d, result)


def split_decode(q, keys, values, positions, width):
    rows = q.shape[0]
    block = 64
    splits = triton.cdiv(width, block)
    partial = torch.empty((rows, 12, splits, 128), device=q.device, dtype=torch.float32)
    lse = torch.empty((rows, 12, splits), device=q.device, dtype=torch.float32)
    out = torch.empty((rows, 2, 6, 128), device=q.device, dtype=q.dtype)
    _partials[(rows, 2, splits)](q, keys, values, positions, partial, lse,
                                  keys.stride(0), keys.stride(1), width, block, splits, num_warps=4)
    _merge[(rows * 12,)](partial, lse, out, splits, triton.next_power_of_2(splits), num_warps=4)
    return out
