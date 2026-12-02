"""Measure the stable dense projection layouts with two PyTorch BLAS preferences."""
import argparse
import statistics
from pathlib import Path

import torch

from miniinfer.model import ModelOptions, QwenModel
from scripts.o2_run import write


@torch.inference_mode()
def benchmark(path, output):
    model = QwenModel.from_pretrained(path, "cuda", torch.float16, ModelOptions(fused_qkv=True, fused_mlp=True))
    layer = model.model.layers[0]
    projections = {"qkv": layer.self_attn.qkv_proj, "o": layer.self_attn.o_proj,
                   "gate_up": layer.mlp.gate_up_proj, "down": layer.mlp.down_proj, "vocab": model.lm_head}
    rows = []
    totals = {"default": 0., "cublaslt": 0.}
    torch.manual_seed(17)
    for name, op in projections.items():
        for m in (1, 2, 4, 8, 16, 24, 32, 64, 256):
            x = torch.randn(m, op.in_features, device="cuda", dtype=torch.float16)
            row = {"projection": name, "m": m, "k": op.in_features, "n": op.out_features,
                   "phase": "decode" if m <= 32 else "prefill"}
            for backend in totals:
                torch.backends.cuda.preferred_blas_library(backend)
                y = op(x)
                if backend == "default":
                    reference = y
                else:
                    torch.testing.assert_close(y, reference, atol=0.05, rtol=0.025)
                samples = []
                for _ in range(5):
                    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    for _ in range(8):
                        op(x)
                    b.record()
                    b.synchronize()
                    samples.append(a.elapsed_time(b) / 8)
                row[backend] = statistics.median(samples)
                if m in (8, 16):
                    totals[backend] += row[backend] * (1 if name == "vocab" else model.config.num_hidden_layers)
            rows.append(row)
            write(output, {"units": "ms", "results": rows})
    write(output, {"units": "ms", "results": rows, "decode_speedup": totals["default"] / totals["cublaslt"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    benchmark(args.model, args.out)
