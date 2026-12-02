# SPDX-License-Identifier: Apache-2.0
"""Standalone SM75 Marlin weight conversion and per-stream reduction buffers."""

from functools import lru_cache
from pathlib import Path

import torch

from miniinfer.awq import unpack


def pack_nibbles(values):
    digits = values.reshape(*values.shape[:-1], -1, 8).to(torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=values.device)
    return (digits << shifts).sum(dim=-1, dtype=torch.int32)


def repack(weight, zeros, scales):
    """Map 16x64 AWQ tiles into lane, warp and register order at load time."""
    k, packed_n = weight.shape
    n = packed_n * 8
    if k % 128 or n % 64 or scales.shape != (k // 128, n) or zeros.shape != (k // 128, packed_n):
        raise ValueError("Expected complete Marlin tiles and 128-channel groups")
    # Bound temporary unpacked tensors even for a fused gate/up projection.
    blocks = []
    for chunk in weight.split(256):
        tiles = unpack(chunk).reshape(-1, 2, 4, 2, n // 64, 4, 2, 8)
        ordered = tiles.permute(0, 4, 7, 2, 5, 3, 6, 1).reshape(-1, 16 * n)
        blocks.append(pack_nibbles(ordered))

    def permute_groups(values):
        return values.reshape(-1, 8, 8).transpose(1, 2).reshape(-1, n).contiguous()

    z = permute_groups(unpack(zeros)).reshape(-1, 8)
    interleaved = z.reshape(-1, 4, 2).transpose(1, 2).reshape(-1, n)
    return torch.cat(blocks), pack_nibbles(interleaved), permute_groups(scales)


@lru_cache(maxsize=1)
def backend():
    from torch.utils.cpp_extension import load

    path = Path(__file__).with_name("marlin_sm75")
    cuda_flags = [
        "-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_75,code=sm_75",
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    return load(name="miniinfer_marlin_sm75",
                sources=[str(path / f) for f in ("bindings.cpp", "gemm.cu")],
                extra_cflags=["-O2"], extra_cuda_cflags=cuda_flags)


def allocate_workspace(device):
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return (torch.zeros(sms, dtype=torch.int32, device=device),
            torch.empty(sms * 64 * 256, dtype=torch.float32, device=device))


@lru_cache(maxsize=16)
def eager_workspace(device, stream):
    return allocate_workspace(device)


def project(rows, packed, bias):
    weights, zeros, scales = packed
    stream = torch.cuda.current_stream(rows.device)
    with torch.cuda.device(rows.device):
        # A graph can outlive the eager stream cache. Its scratch and barriers
        # must be owned by its private graph pool for the lifetime of the graph.
        buffers = (allocate_workspace(rows.device) if torch.cuda.is_current_stream_capturing()
                   else eager_workspace(rows.device, stream.cuda_stream))
        result = backend().project(rows, weights, scales, zeros, *buffers)
    if bias is not None:
        result.add_(bias)
    return result
