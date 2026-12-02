# SPDX-License-Identifier: Apache-2.0
"""Select FP16 decode layouts before starting either timed server."""

import argparse
import statistics
from pathlib import Path

import torch

from miniinfer.decode_linear import project, shape_key
from miniinfer.model import ModelOptions, QwenModel
from scripts.o2_run import write


@torch.inference_mode()
def tune(path, output):
    model = QwenModel.from_pretrained(path, "cuda", torch.float16, ModelOptions(fused_qkv=True, fused_mlp=True))
    layer = model.model.layers[0]
    projections = [layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_up_proj,
                   layer.mlp.down_proj, model.lm_head]
    torch.manual_seed(17)
    plan = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "choices": {}, "timings_ms": {}}
    for op in projections:
        key = shape_key(op)
        choices = plan["choices"][key] = {}
        timings = plan["timings_ms"][key] = {}
        packed = op.weight.T.contiguous()
        for m in range(1, 17):
            x = torch.randn(m, 1, op.in_features, device="cuda", dtype=torch.float16)
            ref = op(x)
            names = ["default", "kn"] + (["nk_pad8", "kn_pad8"] if m % 8 else [])
            def run(name):
                return op(x) if name == "default" else project(x, op, packed, name)
            valid = [name for name in names if torch.allclose(run(name), ref, atol=0.025, rtol=0.01)]
            samples = {name: [] for name in valid}
            for i in range(5):
                for name in valid[i % len(valid):] + valid[:i % len(valid)]:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(6):
                        run(name)
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) / 6)
            times = timings[m] = {k: statistics.median(v) for k, v in samples.items()}
            best = min(times, key=times.get)
            if times[best] < 0.90 * times["default"]:
                choices[m] = best
    write(output, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tune(args.model, args.out)
