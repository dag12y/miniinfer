"""Two-rank parity, communication and isolated decode timings (torchrun)."""
import argparse
import copy
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from miniinfer.engine import Engine, EngineConfig
from miniinfer.model import ModelConfig, QwenModel
from miniinfer.tensor_parallel import partition


def write(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def boundary_outputs(model):
    values = []
    handles = [layer.register_forward_hook(lambda mod, args, out: values.append(out.detach().clone()))
               for layer in model.model.layers]
    return values, handles


@torch.inference_mode()
def probe(model_path, options, report, *, tiny=False):
    rank = int(os.environ["RANK"])
    if tiny:
        device = torch.device("cpu")
        torch.set_num_threads(1)
    else:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        if torch.cuda.get_device_capability(device) != (7, 5):
            raise RuntimeError("TP gate requires SM75")
    dist.init_process_group("gloo" if tiny else "nccl", init_method=os.environ["MINIINFER_DIST_INIT"],
                            rank=rank, world_size=2)
    handles = []
    try:
        cfg = EngineConfig(**options, max_batch_size=4, max_context=128, block_size=4,
                           prefix_capacity=64, graph_keep_logits=False)
        if tiny:
            torch.manual_seed(2026)
            c = ModelConfig(128, 32, 64, 2, 4, 2, 128)
            ref = QwenModel(c, cfg.model_options).eval()
            sharded = partition(copy.deepcopy(ref), rank)
        else:
            ref = QwenModel.from_pretrained(model_path, device, torch.float16, cfg.model_options)
            sharded = partition(QwenModel.from_pretrained(model_path, device, torch.float16,
                                                         cfg.model_options), rank)
        oracle = ref.allocate_cache(4, 96, decode_kv="view")
        local = sharded.allocate_cache(4, 96, decode_kv="view")
        teacher, teacher_handles = boundary_outputs(ref)
        observed, shard_handles = boundary_outputs(sharded)
        handles = teacher_handles + shard_handles
        positions = torch.zeros(2, dtype=torch.long)
        lengths = torch.tensor([11, 8])
        slots = torch.tensor([2, 0])
        ids = torch.arange(22, device=device).reshape(2, 11)
        records = []
        atol, rtol = (1e-5, 1e-5) if tiny else (0.15, 0.025)
        summary = {"status": "running", "backend": dist.get_backend(), "steps": records}
        for step in range(9):
            teacher.clear()
            observed.clear()
            expected = ref(ids, oracle, slots, positions, lengths)
            logits = sharded(ids, local, slots, positions, lengths)
            token = expected.argmax(-1)
            layer_errors = [float((a - b).abs().max()) for a, b in zip(teacher, observed, strict=True)]
            record = {"step": step, "layer_errors": layer_errors,
                      "max_logit_error": float((logits - expected).abs().max()),
                      "top1": logits.argmax(-1).tolist(), "expected": token.tolist()}
            records.append(record)
            if rank == 0:
                write(report, summary)
            torch.testing.assert_close(logits, expected, atol=atol, rtol=rtol)
            for a, b in zip(teacher, observed, strict=True):
                torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            for field in ("keys", "values"):
                target = getattr(oracle, field).chunk(2, dim=2)[rank]
                value = getattr(local, field)
                record[field] = float((target - value).abs().max())
                torch.testing.assert_close(value, target, atol=atol, rtol=rtol)
            # Distributed greedy must exactly reproduce full sharded logits, including tie ordering.
            fast = sharded(ids, local, slots, positions, lengths, greedy=True)
            torch.testing.assert_close(fast, logits.argmax(-1), rtol=0, atol=0)
            margin = expected.float().topk(2).values.diff().abs().flatten()
            assert torch.all((token == fast) | (margin <= 0.08))
            positions += lengths
            lengths = torch.ones_like(lengths)
            ids = token[:, None]
        for handle in handles:
            handle.remove()
        handles.clear()
        from dataclasses import replace

        reference = Engine(ref, replace(cfg, tp2=False, cuda_graphs=False))
        engine = Engine(sharded, cfg)
        for prompt in (list(range(13)), [*range(10), 41, 42]):
            for runtime in (engine, reference):
                runtime.submit("shared", prompt, 6)
            actual, expected = [], []
            while engine.has_work:
                actual.extend(e.token_id for e in engine.step())
                expected.extend(e.token_id for e in reference.step())
            assert actual == expected and len(actual) == 6, (actual, expected)
        assert engine.metrics()["prefix_hits"] >= 1
        if cfg.cuda_graphs:
            assert engine.graphs.replays > 0 and engine.graphs.failed is None
        summary["scheduler"] = engine.metrics()
        if not tiny:
            summary["nccl_version"] = torch.cuda.nccl.version()
            summary["all_reduce"] = []
            for batch in (1, 8, 16, 32, 256, 1024):
                data = torch.zeros(batch, ref.config.hidden_size, dtype=torch.float16, device=device)
                for _ in range(4):
                    dist.all_reduce(data)
                timings = []
                for _ in range(5):
                    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    a.record()
                    for _ in range(20):
                        dist.all_reduce(data)
                    b.record()
                    b.synchronize()
                    timings.append(a.elapsed_time(b) * 50)
                summary["all_reduce"].append({"bytes": data.numel() * 2, "median_us": statistics.median(timings)})
            times = []
            for i in range(4):
                engine.submit(str(i), list(range(16)), 12)
            while engine.has_work:
                start = time.perf_counter()
                engine.step()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            summary["offline_step_ms"] = [t * 1000 for t in times]
        summary["status"] = "passed"
        if rank == 0:
            write(report, summary)
    finally:
        for handle in handles:
            handle.remove()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="")
    parser.add_argument("--options", required=True, type=json.loads)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    probe(args.model, args.options, args.out, tiny=args.tiny)
