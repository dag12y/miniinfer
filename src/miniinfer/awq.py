# SPDX-License-Identifier: Apache-2.0
"""AutoAWQ GEMM W4A16 checkpoint layout and the native CUDA projection."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor, nn

AWQ_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
AWQ_REVISION = "3ecffa0ceb27851800f45519bab9c457a04405e1"
AWQ_WEIGHTS_SHA256 = "5b29ed6f80e422c3ae7d40dc76fd8983501bbd7489cf84a72a5c5fe20bcf2813"
GROUP_SIZE = 128


def verify_pinned_snapshot(path: Path) -> None:
    """Check immutable publisher digests before recording a full-weight milestone."""
    with (path / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != AWQ_WEIGHTS_SHA256:
        raise ValueError(f"AWQ weights do not match {AWQ_MODEL_ID}@{AWQ_REVISION}")
    for filename, expected in (
        ("config.json", "fcae4c7e039ed6d84871b0cea7c21234fc489913"),
        ("generation_config.json", "a292a8d0fc7af5ca21dcad00162cb4eb0a1b331d"),
        ("tokenizer_config.json", "07bfe0640cb5a0037f9322287fbfc682806cf672"),
        ("tokenizer.json", "443909a61d429dff23010e5bddd28ff530edda00"),
    ):
        content = (path / filename).read_bytes()
        git_blob = f"blob {len(content)}".encode() + bytes(1) + content
        if hashlib.sha1(git_blob).hexdigest() != expected:
            raise ValueError(f"{filename} does not match {AWQ_MODEL_ID}@{AWQ_REVISION}")


def validate_awq_config(config: dict | None) -> None:
    fields = {"quant_method": "awq", "bits": 4, "group_size": GROUP_SIZE, "zero_point": True}
    if (not isinstance(config, dict) or any(config.get(k) != v for k, v in fields.items())
            or str(config.get("version")).lower() != "gemm" or config.get("modules_to_not_convert")):
        raise ValueError("AWQ requires a GEMM W4A16 checkpoint with group size 128 and zero points")


def unpack(packed: Tensor) -> Tensor:
    """Unpack eight logical output columns from each signed int32 storage word."""
    # The upstream AutoAWQ GEMM packer writes logical columns 0,2,4,6,1,3,5,7.
    # Thus output column n reads nibble (n // 2 + (n % 2) * 4) within its word.
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=packed.device)
    return ((packed.unsqueeze(-1) >> shifts.to(torch.int32)) & 15).flatten(-2)


def dequantize(qweight: Tensor, qzeros: Tensor, scales: Tensor) -> Tensor:
    """Materialize an independent [K,N] FP16 reference for small fixtures and audits."""
    weights = unpack(qweight).reshape(qzeros.shape[0], -1, scales.shape[1])
    return ((weights - unpack(qzeros)[:, None]).to(scales.dtype) * scales[:, None]).flatten(0, 1)


@lru_cache(maxsize=1)
def cuda_backend():
    from torch.utils.cpp_extension import load

    return load(
        name="miniinfer_awq_wmma",
        sources=[str(Path(__file__).with_name("awq_sm75.cu"))],
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


class AWQLinear(nn.Module):
    """Groupwise INT4 weight storage and FP16 activation projection."""

    def __init__(self, in_features: int, out_features: int, bias: bool, group_size: int = GROUP_SIZE):
        super().__init__()
        if (group_size != GROUP_SIZE or in_features < group_size or in_features % group_size
                or out_features < 8 or out_features % 8):
            raise ValueError("AWQ input channels must cover whole groups and output channels whole words")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        groups = in_features // group_size
        self.register_buffer("qweight", torch.empty(in_features, out_features // 8, dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty(groups, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(groups, out_features, dtype=torch.float16))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.float16) if bias else None)

        self.use_marlin = os.environ.get("MINIINFER_MARLIN") == "1"
        # Hybrid dispatch (V4 awq-bench.json): Marlin wins only for the MLP projections at decode
        # sizes (gate/up 2.9x, down 1.9x at M=16) and loses for QKV/O at every size and for all
        # prefill sizes >= 128 rows. Hybrid mode serves those from a dense FP16 copy of the same
        # dequantized AWQ weights, so every path computes the one quantized model.
        self.hybrid = os.environ.get("MINIINFER_AWQ_HYBRID") == "1"
        self.marlin_max_rows = int(os.environ.get("MINIINFER_MARLIN_MAX_ROWS", "32"))
        self.decode_marlin = False  # set by the MLP for its gate/up and down projections
        for name in ("marlin_weight", "marlin_zeros", "marlin_scales", "dense_weight"):
            self.register_buffer(name, None, persistent=False)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.marlin_weight = self.marlin_zeros = self.marlin_scales = self.dense_weight = None

    def prepare_marlin(self):
        from miniinfer.marlin import repack

        if self.hybrid:
            if self.dense_weight is None:
                # [N, K] like nn.Linear, so large-M projections reach the same cuBLAS kernels.
                self.dense_weight = dequantize(self.qweight, self.qzeros, self.scales).T.contiguous()
            if (self.decode_marlin and self.marlin_weight is None and self.qweight.is_cuda
                    and self.out_features % 64 == 0):
                self.marlin_weight, self.marlin_zeros, self.marlin_scales = repack(
                    self.qweight, self.qzeros, self.scales)
            return
        if self.use_marlin and self.qweight.is_cuda and self.out_features % 64 == 0:
            self.marlin_weight, self.marlin_zeros, self.marlin_scales = repack(self.qweight, self.qzeros, self.scales)

    def _hybrid(self, rows: Tensor) -> Tensor:
        if self.dense_weight is None:
            self.prepare_marlin()
        if self.marlin_weight is not None and rows.shape[0] <= self.marlin_max_rows:
            from miniinfer.marlin import project

            return project(rows, (self.marlin_weight, self.marlin_zeros, self.marlin_scales), self.bias)
        return torch.nn.functional.linear(rows, self.dense_weight, self.bias)

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.dtype != torch.float16 or hidden.shape[-1] != self.in_features:
            raise ValueError("AWQ requires FP16 activations with matching input channels")
        if self.hybrid:
            rows = hidden.reshape(-1, self.in_features).contiguous()
            return self._hybrid(rows).view(*hidden.shape[:-1], self.out_features)
        if hidden.device.type == "cpu":
            # Only for deterministic tiny checkpoint fixtures.
            weight = dequantize(self.qweight, self.qzeros, self.scales)
            return torch.nn.functional.linear(hidden, weight.T, self.bias)
        rows = hidden.reshape(-1, self.in_features).contiguous()
        if self.use_marlin and self.out_features % 64 == 0:
            from miniinfer.marlin import project

            if self.marlin_weight is None:
                self.prepare_marlin()
            result = project(rows, (self.marlin_weight, self.marlin_zeros, self.marlin_scales), self.bias)
            return result.view(*hidden.shape[:-1], self.out_features)
        result = cuda_backend().project(rows, self.qweight, self.qzeros, self.scales, self.bias)
        return result.view(*hidden.shape[:-1], self.out_features)
