# SPDX-License-Identifier: Apache-2.0
"""FP16 projection layouts selected offline for small serving batches."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def project(x, linear, packed, layout):
    rows = x.reshape(-1, linear.in_features)
    count = rows.shape[0]
    if layout.endswith("_pad8"):
        rows = F.pad(rows, (0, 0, 0, -count % 8))
    if layout.startswith("kn"):
        out = (torch.mm(rows, packed) if linear.bias is None
               else torch.addmm(linear.bias, rows, packed))
    else:
        out = linear(rows)
    return out[:count].reshape(*x.shape[:-1], linear.out_features)


class DecodeLinear(nn.Module):
    def __init__(self, linear, choices):
        super().__init__()
        self.linear = linear
        self.choices = choices
        packed = linear.weight.T.contiguous() if any(v.startswith("kn") for v in choices.values()) else None
        self.register_buffer("packed", packed, persistent=False)

    def forward(self, x):
        if x.ndim == 2 or (x.ndim == 3 and x.shape[1] == 1):
            layout = self.choices.get(x.shape[0])
            if layout:
                return project(x, self.linear, self.packed, layout)
        return self.linear(x)


def shape_key(linear):
    return f"{linear.in_features}x{linear.out_features}-bias{int(linear.bias is not None)}"


def install(model, path):
    plan = json.loads(Path(path).read_text())
    if (model.dtype != torch.float16 or model.device.type != "cuda"
            or plan["torch"] != str(torch.__version__)
            or plan["gpu"] != torch.cuda.get_device_name(model.device)):
        raise ValueError("Decode projection plan does not match this CUDA runtime")
    for parent in list(model.modules()):
        for name, linear in list(parent.named_children()):
            if isinstance(linear, nn.Linear):
                choices = {int(k): v for k, v in plan["choices"].get(shape_key(linear), {}).items()}
                if any(v not in ("kn", "kn_pad8", "nk_pad8") for v in choices.values()):
                    raise ValueError("Unknown decode projection layout")
                if choices:
                    setattr(parent, name, DecodeLinear(linear, choices))
