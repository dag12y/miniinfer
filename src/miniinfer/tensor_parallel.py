"""Two-rank inference. Each process owns its local heads, MLP channels and KV."""
from __future__ import annotations

import multiprocessing as mp
import tempfile
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn


def _half(tensor, axis, rank):
    if tensor.shape[axis] % 2:
        raise ValueError("A TP2 shard must divide evenly")
    return tensor.chunk(2, dim=axis)[rank]


def _columns(tensor, sections, axis, rank):
    return torch.cat([_half(piece, axis, rank) for piece in tensor.split(sections, dim=axis)], dim=axis)


def shard_linear(module, rank, output_sections=None):
    """Split each fused component independently. Packed words hold eight output channels."""
    k, n = module.in_features, module.out_features
    column = output_sections is not None
    if column and (sum(output_sections) != n or any(s % 2 for s in output_sections)):
        raise ValueError("Invalid column partition")
    if not column and module.bias is not None:
        raise ValueError("Row-parallel bias would be counted twice")
    if isinstance(module, nn.Linear):
        weight = (_columns(module.weight, output_sections, 0, rank) if column
                  else _half(module.weight, 1, rank).contiguous())
        module.weight = nn.Parameter(weight, requires_grad=False)
    else:
        if column and any(s % 16 for s in output_sections):
            raise ValueError("AWQ TP2 columns must align with packed words")
        if not column and k % (2 * module.group_size):
            raise ValueError("AWQ TP2 rows must align with quantization groups")
        for name in ("qweight", "qzeros", "scales"):
            value = getattr(module, name)
            divisor = 1 if name == "scales" else 8
            result = (_columns(value, [s // divisor for s in output_sections], 1, rank) if column
                      else _half(value, 0, rank).clone(memory_format=torch.contiguous_format))
            setattr(module, name, result)
    if module.bias is not None:
        bias = _columns(module.bias, output_sections, 0, rank)
        module.bias = nn.Parameter(bias, requires_grad=False)
    module.in_features = k if column else k // 2
    module.out_features = n // 2 if column else n
    return module if column else RowParallel(module)


class RowParallel(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local

    def forward(self, hidden):
        result = self.local(hidden).contiguous()
        dist.all_reduce(result)
        return result


class VocabParallel(nn.Module):
    """Greedy selection communicates only two FP32 values per row and rank."""
    def __init__(self, local, rank):
        super().__init__()
        self.local = local
        self.start = rank * local.out_features
        if 2 * local.out_features >= 2**24:
            raise ValueError("Vocabulary indices must fit exactly in FP32")

    def gather(self, local):
        parts = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(parts, local.contiguous())
        return parts

    def forward(self, hidden):
        return torch.cat(self.gather(self.local(hidden)), dim=-1)

    def greedy(self, hidden):
        scores, ids = self.local(hidden).max(dim=-1)
        pairs = torch.stack((scores.float(), (ids + self.start).float()), dim=-1)
        left, right = self.gather(pairs)
        return torch.where(left[..., 0] >= right[..., 0], left[..., 1], right[..., 1]).long()


@torch.no_grad()
def partition(model, rank):
    c = model.config
    if rank not in (0, 1) or c.num_attention_heads % 2 or c.num_key_value_heads % 2:
        raise ValueError("TP2 requires two equally sized groups of query and KV heads")
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        q, kv = a.query_width, a.kv_width
        if a.fused_qkv:
            a.qkv_proj = shard_linear(a.qkv_proj, rank, [q, kv, kv])
        else:
            for name in ("q_proj", "k_proj", "v_proj"):
                op = getattr(a, name)
                setattr(a, name, shard_linear(op, rank, [op.out_features]))
        a.query_width, a.kv_width = q // 2, kv // 2
        a.o_proj = shard_linear(a.o_proj, rank)
        if m.fused:
            m.gate_up_proj = shard_linear(m.gate_up_proj, rank, [c.intermediate_size] * 2)
        else:
            for name in ("gate_proj", "up_proj"):
                setattr(m, name, shard_linear(getattr(m, name), rank, [c.intermediate_size]))
        m.down_proj = shard_linear(m.down_proj, rank)
    model.local_kv_heads = c.num_key_value_heads // 2
    model.lm_head = VocabParallel(shard_linear(model.lm_head, rank, [c.vocab_size]), rank)
    return model


def initialize(rank, device, init_method):
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45), device_id=torch.device(device))


def _follower(model_dir, device, config, init_method, pipe):
    from .engine import Engine

    try:
        initialize(1, device, init_method)
        engine = Engine.from_pretrained(model_dir, device, config)
        pipe.send("ready")
        while True:
            command, args = pipe.recv()
            if command == "stop":
                break
            if command not in ("submit", "step", "cancel"):
                raise ValueError(f"Unknown scheduler command {command}")
            getattr(engine, command)(*args)
    finally:
        pipe.close()
        if dist.is_initialized():
            dist.destroy_process_group()


class CoordinatedEngine:
    def __init__(self, engine, pipe):
        self.engine = engine
        self.pipe = pipe

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def submit(self, *args):
        self.engine.submit(*args)
        self.pipe.send(("submit", args))

    def cancel(self, *args):
        result = self.engine.cancel(*args)
        self.pipe.send(("cancel", args))
        return result

    def step(self):
        self.pipe.send(("step", ()))
        return self.engine.step()


@contextmanager
def coordinated(model_dir, devices, config):
    from .engine import Engine

    if len(devices) != 2 or any(torch.device(d).type != "cuda" for d in devices):
        raise ValueError("TP2 serving requires two CUDA devices")
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="miniinfer-tp-") as directory:
        uri = (Path(directory) / "rendezvous").as_uri()
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_follower, args=(model_dir, devices[1], config, uri, child))
        proc.start()
        child.close()
        try:
            initialize(0, devices[0], uri)
            engine = Engine.from_pretrained(model_dir, devices[0], config)
            if not parent.poll(90) or parent.recv() != "ready":
                raise RuntimeError("TP2 follower failed to initialize")
            yield CoordinatedEngine(engine, parent)
        finally:
            try:
                if proc.is_alive():
                    parent.send(("stop", ()))
            except (BrokenPipeError, OSError):
                pass
            parent.close()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join()
            if dist.is_initialized():
                dist.destroy_process_group()
