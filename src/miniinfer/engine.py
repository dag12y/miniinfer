"""Single-replica greedy generation, bounded admission and continuous batching."""

import math
import os
import time
from collections import Counter, deque
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from .model import ModelOptions, QwenModel
from .prefix import PrefixCache
from .timing import Timings
from .timing import enabled as timing_enabled

_PERCENTILES = (50, 95, 99)


def _summarize(samples) -> dict:
    """Median and tail of a bounded latency sample in milliseconds."""
    if not samples:
        return {"count": 0}
    ordered = sorted(samples)
    out = {"count": len(ordered)}
    for percentile in _PERCENTILES:
        index = (len(ordered) - 1) * percentile / 100
        lower, upper = math.floor(index), math.ceil(index)
        value = ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)
        out[f"p{percentile}"] = round(value, 3)
    return out


@dataclass(frozen=True)
class EngineConfig:
    max_batch_size: int = 32
    max_context: int = 4096
    prefill_budget: int = 2048
    prefix_capacity: int = 8192  # prompt tokens per replica
    block_size: int = 32
    max_queue: int = 256  # includes running requests

    kv_backend: str = "contiguous"
    decode_kv: str = "gather"

    fused_norm: bool = False
    fused_qkv: bool = False
    fused_mlp: bool = False

    cuda_graphs: bool = False
    graph_width_buckets: tuple = (
        128, 256, 384, 512, 768, 1024, 1280, 1536,
        1792, 2048, 2304, 2560, 2816, 3072, 3584, 4096,
    )
    graph_max_shapes: int = 6
    graph_keep_logits: bool = False

    prefill_chunk_size: int | None = None
    instrument: bool = True
    sample_window: int = 1024

    compact_decode: bool = False
    awq: bool = False
    work_aware: bool = False
    cublaslt: bool = False
    tp2: bool = False

    def __post_init__(self):
        if self.kv_backend not in ("contiguous", "paged"):
            raise ValueError("kv_backend must be contiguous or paged")
        if self.decode_kv not in ("gather", "view") or (
            self.decode_kv == "view" and self.kv_backend == "paged"
        ):
            raise ValueError("Decode views require contiguous KV storage")
        if self.cuda_graphs and self.kv_backend == "paged":
            raise ValueError("CUDA graphs require contiguous KV storage")
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(field.default, bool):
                if not isinstance(value, bool):
                    raise ValueError(f"{field.name} must be a bool")
                continue
            if not isinstance(field.default, int):
                continue
            minimum = 0 if field.name == "prefix_capacity" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field.name} must be an integer >= {minimum}")
        if self.block_size > self.max_context and self.prefix_capacity >= self.block_size:
            raise ValueError("A prefix block must fit within the context")
        if self.prefill_chunk_size is not None and (
            type(self.prefill_chunk_size) is not int or self.prefill_chunk_size < 1
        ):
            raise ValueError("prefill_chunk_size must be a positive integer")
        values = self.graph_width_buckets
        if not values or any(type(value) is not int or value < 1 for value in values):
            raise ValueError("graph_width_buckets must contain positive integers")
        if tuple(sorted(set(values))) != tuple(values):
            raise ValueError("graph_width_buckets must be sorted and unique")
        object.__setattr__(self, "graph_width_buckets", tuple(values))

    @property
    def model_options(self) -> ModelOptions:
        return ModelOptions(
            fused_norm=self.fused_norm, fused_qkv=self.fused_qkv, fused_mlp=self.fused_mlp,
            compact_decode=self.compact_decode, awq=self.awq,
            pad_head=os.getenv("MINIINFER_PAD_HEAD") == "1",
        )


@dataclass(frozen=True)
class Event:
    request_id: str
    token_id: int
    finish_reason: str | None


@dataclass
class _Request:
    request_id: str
    prompt: tuple[int, ...]
    limit: int
    eos: frozenset
    slot: int = -1
    position: int = 0  # number of valid KV positions
    output_count: int = 0
    last_token: int = -1
    submitted: float = 0.0
    admitted: float | None = None
    first_token: float | None = None
    prefill_calls: int = 0
    decode_steps: int = 0
    inflight: int = 0  # overlap mode: launched decode tokens not yet seen by the host


class Engine:
    """Single-owner executor. Call step until has_work becomes false."""

    def __init__(self, model: QwenModel, config: EngineConfig):
        if config.max_context > model.config.max_position_embeddings:
            raise ValueError("Configured context exceeds the model context")
        if model.options != config.model_options:
            raise ValueError("Model projections do not match the engine configuration")
        self.model = model.eval()
        self.config = config
        # Graph padding rows need one slot that no request can be assigned.
        slots = config.max_batch_size + (1 if config.cuda_graphs else 0)
        self.pad_slot = config.max_batch_size if config.cuda_graphs else -1
        if config.kv_backend == "paged":
            from .paged import PagedKV

            self.cache = PagedKV(
                model, config.max_batch_size, config.max_context, config.block_size, config.prefix_capacity
            )
            self.prefix = self.cache
        else:
            self.cache = model.allocate_cache(slots, config.max_context, decode_kv=config.decode_kv)
            self.prefix = PrefixCache(model, config.prefix_capacity, config.block_size)
        self.graphs = None
        if config.cuda_graphs:
            from .graphs import DecodeGraphs

            self.graphs = DecodeGraphs(
                model,
                self.cache,
                self.pad_slot,
                config.graph_width_buckets,
                config.graph_max_shapes,
                config.graph_keep_logits,
            )
        self._slots = list(reversed(range(config.max_batch_size)))
        self._jobs = {}
        self._waiting = deque()
        self._prefill = deque()
        self._decode = {}
        self._counts = Counter()
        self._events = []
        self._samples = {
            name: deque(maxlen=config.sample_window)
            for name in (
                "queue_wait_ms",
                "admit_to_first_ms",
                "ttft_ms",
                "e2e_ms",
                "prefill_calls",
                "decode_steps",
                "waiting_at_admit",
                "free_slots_at_admit",
            )
        }
        self._decode_rows = Counter()
        self._steps = deque(maxlen=4096 if config.instrument else 0)
        self._step_index = 0
        self._timing = Timings(config.sample_window) if timing_enabled() else None
        self._prefill_rows = Counter()
        # Keep live requests in the lowest slots. Fragmented slot sets make decode fall back to
        # masked gathers that copy every live prefix per layer (V4 timing: 12-14 rows took
        # 38-39 ms per step against 26.5 ms for a contiguous 16).
        self._compact = (os.getenv("MINIINFER_COMPACT_SLOTS") == "1"
                         and config.kv_backend == "contiguous")
        # Prefill rows are padded to the widest chunk; v6 computed 13,338 real tokens as 19,357.
        # A ratio > 1 stops adding rows once padded/real would exceed it (FIFO order is kept).
        self._pad_ratio = float(os.getenv("MINIINFER_PREFILL_PAD_RATIO", "0"))
        # One-step lookahead (SGLang's overlap scheduler): launch decode step N+1 on device-fed
        # tokens before the host processes step N, so detokenization, IPC, bookkeeping and
        # admission run while the GPU computes. EOS is seen one step late; that row is discarded.
        self._overlap = (self.graphs is not None and self.graphs.feed and not config.tp2)
        self._inflight = None  # (handle, [(request, slot)]) of the launched, uncollected step
        if self.graphs is not None:
            self.graphs.timings = self._timing
            if self.graphs.prewarm_mode:
                # Workload widths: prompts of 1,453-2,010 tokens plus up to 512 outputs.
                widths = os.getenv("MINIINFER_GRAPH_PREWARM_WIDTHS", "1536,1792,2048,2304,2560,2816")
                rows = int(os.getenv("MINIINFER_GRAPH_PREWARM_ROWS", "20"))
                with torch.inference_mode():
                    self.graphs.prewarm(range(1, rows + 1), [int(w) for w in widths.split(",")])

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device="cuda:0", config=None):
        config = config or EngineConfig()
        device = torch.device(device)
        if device.type == "cuda":
            if config.cublaslt:
                torch.backends.cuda.preferred_blas_library("cublaslt")
            torch.cuda.set_device(device.index if device.index is not None else 0)
            if torch.cuda.get_device_capability(device) < (7, 5):
                raise ValueError("MiniInfer CUDA execution targets SM 7.5 or newer")
        elif device.type != "cpu":
            raise ValueError("Supported devices are CUDA and CPU")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = QwenModel.from_pretrained(model_dir, device, dtype, config.model_options)
        if config.tp2:
            import torch.distributed as dist

            from .tensor_parallel import partition

            if not dist.is_initialized() or dist.get_world_size() != 2:
                raise ValueError("TP2 requires an initialized two-rank process group")
            partition(model, dist.get_rank())
        return cls(model, config)

    @property
    def has_work(self):
        return bool(self._jobs or self._events)

    def _record(self, name, value):
        if self.config.instrument:
            self._samples[name].append(value)

    def submit(self, request_id, prompt_token_ids, max_new_tokens, eos_token_ids=()):
        prompt = tuple(prompt_token_ids)
        eos = frozenset(eos_token_ids)
        if (
            not request_id
            or request_id in self._jobs
            or any(e.request_id == request_id for e in self._events)
        ):
            raise ValueError("Request IDs must be nonempty and unique among live requests")
        if not prompt or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("A nonempty prompt and positive integer output limit are required")
        if len(prompt) + max_new_tokens > self.config.max_context:
            raise ValueError("Prompt plus requested output exceeds configured context")
        if any(type(t) is not int or not 0 <= t < self.model.config.vocab_size for t in (*prompt, *eos)):
            raise ValueError("Token ID outside model vocabulary")
        if len(self._jobs) >= self.config.max_queue:
            raise ValueError("Replica queue is full")
        req = _Request(request_id, prompt, max_new_tokens, eos)
        if self.config.instrument:
            req.submitted = time.perf_counter()
        self._jobs[request_id] = req
        self._waiting.append(req)
        self._counts["submitted"] += 1
        self._counts["prompt_tokens"] += len(prompt)

    def _release(self, req):
        self._jobs.pop(req.request_id)
        self._decode.pop(req.request_id, None)
        if req.slot >= 0:
            if self.config.kv_backend == "paged":
                self.cache.release(req.slot)
            self._slots.append(req.slot)

    def _compact_slots(self):
        """Move the highest live request into the lowest free slot until live slots are contiguous.

        Runs between steps, when every request's `position` counts exactly the KV entries it has
        written. The prefix arena holds its own copies, so no other structure references a slot.
        One move copies `position` entries per layer (~43 MB for a 1.5k-token request).
        """
        free = sorted(self._slots)
        live = {req.slot: req for req in self._jobs.values() if req.slot >= 0}
        while free and live:
            low, high = free[0], max(live)
            if high < low:
                break
            req = live.pop(high)
            if req.position:
                # Stream order puts these copies after any in-flight step, and `position`
                # already counts that step's append, so the moved KV is complete.
                for tensor in (self.cache.keys, self.cache.values):
                    tensor[:, low, :, : req.position].copy_(tensor[:, high, :, : req.position])
                self._counts["slot_move_positions"] += req.position
            if self._overlap:
                self.graphs.move_token(low, high)
            req.slot = low
            live[low] = req
            free = sorted(free[1:] + [high])
            self._counts["slot_moves"] += 1
        # pop() hands out the lowest free slot, so admissions extend the contiguous range.
        self._slots = sorted(free, reverse=True)

    def cancel(self, request_id):
        undelivered = len(self._events)
        if undelivered:
            self._events = [e for e in self._events if e.request_id != request_id]
        req = self._jobs.get(request_id)
        if req is None:
            return len(self._events) != undelivered
        if req.slot < 0:
            self._waiting.remove(req)
        elif req.output_count == 0:
            self._prefill.remove(req)
        self._release(req)
        self._counts["cancelled"] += 1
        return True

    def _admit(self):
        cold = set()
        while self._slots and self._waiting:
            req = self._waiting[0]
            size = self.config.block_size
            key = req.prompt[:size]
            # Let the first real request publish before admitting a follower.
            # Once the common head is available, followers batch normally.
            if self.prefix.pages is not None and len(req.prompt) > size and key in cold:
                break
            self._waiting.popleft()
            req.slot = self._slots.pop()
            req.position = self.prefix.restore(req.prompt, req.slot, self.cache)
            self._counts["prefix_tokens_reused"] += req.position
            self._counts["prefix_hits" if req.position else "prefix_misses"] += 1
            if req.position == 0:
                cold.add(key)
            self._prefill.append(req)
            if self.config.instrument:
                req.admitted = time.perf_counter()
                self._record("queue_wait_ms", (req.admitted - req.submitted) * 1000.0)
                self._record("waiting_at_admit", len(self._waiting))
                self._record("free_slots_at_admit", len(self._slots))

    def _forward(self, batch, rows, output_rows=None):
        phase = "prefill" if output_rows is not None else "decode"
        started = time.perf_counter() if self._timing is not None else 0.0
        batch_size = len(batch)
        metadata_started = started
        width = max(map(len, rows))
        inputs = torch.tensor([list(row) + [0] * (width - len(row)) for row in rows])
        slots = torch.tensor([r.slot for r in batch])
        positions = torch.tensor([r.position for r in batch])
        lengths = torch.tensor(list(map(len, rows)))
        if self._timing is not None:
            self._timing.record(f"{phase}_metadata_host_ms", (time.perf_counter() - metadata_started) * 1000)
            model_started = time.perf_counter()
        cuda_span = (self._timing.cuda_start(f"{phase}_cuda_batch_{batch_size}_ms", self.model.device)
                     if self._timing else None)
        logits = self.model(
            inputs,
            self.cache,
            slots,
            positions,
            lengths,
            output_rows=output_rows, **({"greedy": True} if self.config.tp2 else {}),
        )
        if self._timing is not None:
            self._timing.cuda_end(cuda_span)
            self._timing.record(f"{phase}_host_ms", (time.perf_counter() - model_started) * 1000)
        self._counts["model_calls"] += 1
        self._counts["batch_rows"] += len(batch)
        self._counts["padded_input_positions"] += len(batch) * width
        return logits

    def _decode_tokens(self, decoding):
        """Next greedy token per decoding request, preferring a captured graph."""
        if self.graphs is not None:
            metadata_started = time.perf_counter() if self._timing is not None else 0.0
            rows = self.graphs.rows
            tokens = [0] * rows
            positions = [0] * rows
            slots = [self.pad_slot] * rows
            for req in decoding:
                tokens[req.slot] = req.last_token
                positions[req.slot] = req.position
                slots[req.slot] = req.slot
            if self._timing is not None:
                self._timing.record("decode_metadata_host_ms",
                                    (time.perf_counter() - metadata_started) * 1000)
            started = time.perf_counter() if self._timing is not None else 0.0
            out = self.graphs.decode(slots, positions, tokens)
            if self._timing is not None:
                self._timing.record("graph_dispatch_host_ms", (time.perf_counter() - started) * 1000)
            if self.config.tp2 and self.graphs.failed is not None:
                raise RuntimeError(f"TP2 collective capture failed: {self.graphs.failed}")
            if out is not None:
                copied = time.perf_counter() if self._timing is not None else 0.0
                picked = out.tolist()
                if self._timing is not None:
                    self._timing.record("cpu_token_copy_wait_ms", (time.perf_counter() - copied) * 1000)
                self.cache.graph_steps += 1
                self._counts["model_calls"] += 1
                self._counts["batch_rows"] += len(decoding)
                self._counts["graph_rows"] += len(decoding)
                return [picked[req.slot] for req in decoding]
        logits = self._forward(decoding, [[r.last_token] for r in decoding])
        copied = time.perf_counter() if self._timing is not None else 0.0
        result = (logits if self.config.tp2 else logits.argmax(-1)).tolist()
        if self._timing is not None:
            self._timing.record("cpu_token_copy_wait_ms", (time.perf_counter() - copied) * 1000)
        return result

    def _emit(self, req, token):
        if req.first_token is None and self.config.instrument:
            req.first_token = time.perf_counter()
            self._record("ttft_ms", (req.first_token - req.submitted) * 1000.0)
            if req.admitted is not None:
                self._record("admit_to_first_ms", (req.first_token - req.admitted) * 1000.0)
            self._record("prefill_calls", req.prefill_calls)
        req.output_count += 1
        req.last_token = token
        self._counts["output_tokens"] += 1
        reason = None
        if token in req.eos:
            reason = "stop"
        elif req.output_count == req.limit:
            reason = "length"
        if reason:
            self._release(req)
            self._counts["completed"] += 1
            if self.config.instrument:
                self._record("e2e_ms", (time.perf_counter() - req.submitted) * 1000.0)
                self._record("decode_steps", req.decode_steps)
        else:
            self._decode[req.request_id] = req
        return Event(req.request_id, token, reason)

    @torch.inference_mode()
    def step(self):
        # Separate the one-token decode from wide prefill to avoid padding
        # each decode row to the longest prompt. Every decoder runs each step.
        # A prefill failure can follow successful decode in this same step.
        # Deliver the committed output before running the next model call.
        if self._events:
            return self._take_events()
        if self._compact:
            self._compact_slots()
        decoding = list(self._decode.values())
        launched = False
        if self._overlap:
            # Launch first, then read the previous step: the host work below overlaps the GPU.
            inflight = self._launch(decoding) if decoding else None
            self._collect_inflight()
            if inflight is not None:
                self._inflight = inflight
                launched = True
                if self.config.instrument:
                    self._decode_rows[len(decoding)] += 1
            else:
                decoding = list(self._decode.values())  # pipeline flushed: synchronous step
        if decoding and not launched:
            for token, req in zip(self._decode_tokens(decoding), decoding, strict=True):
                req.position += 1
                req.decode_steps += 1
                self._events.append(self._emit(req, token))
            if self._overlap:
                live = [req for req in decoding if req.request_id in self._decode]
                self.graphs.set_tokens([req.slot for req in live], [req.last_token for req in live])
            if self.config.instrument:
                self._decode_rows[len(decoding)] += 1

        scheduler_started = time.perf_counter() if self._timing is not None else 0.0
        self._admit()
        batch, chunks = [], []
        width = 0
        for req in self._prefill:
            # Bound the padded matrix, including work for short rows.
            available = self.config.prefill_budget // (1 + len(batch))
            if width > available:
                break
            if self.config.prefill_chunk_size is not None:
                available = min(available, self.config.prefill_chunk_size)
            chunk = req.prompt[req.position : req.position + available]
            if not chunk:
                break
            if self._pad_ratio > 1 and batch:
                real = sum(map(len, chunks)) + len(chunk)
                if (len(batch) + 1) * max(width, len(chunk)) > self._pad_ratio * real:
                    self._counts["prefill_pad_deferrals"] += 1
                    break
            batch.append(req)
            chunks.append(chunk)
            width = max(width, len(chunk))
        if self._timing is not None:
            self._timing.record("prefill_scheduler_host_ms",
                                (time.perf_counter() - scheduler_started) * 1000)
        if batch:
            if self._timing is not None:
                self._prefill_rows[len(batch)] += 1
            self._counts["prefill_padded_tokens"] += len(batch) * width
            self._counts["prefill_batches"] += 1
            ready = [
                i
                for i, (req, chunk) in enumerate(zip(batch, chunks, strict=True))
                if req.position + len(chunk) == len(req.prompt)
            ]
            logits = self._forward(batch, chunks, output_rows=ready)
            for req, chunk in zip(batch, chunks, strict=True):
                self._prefill.popleft()
                req.position += len(chunk)
                req.prefill_calls += 1
                self._counts["prefill_tokens_computed"] += len(chunk)
                self.prefix.publish(req.prompt, req.slot, self.cache, req.position)
                if req.position < len(req.prompt):
                    self._prefill.append(req)
            if ready:
                copied = time.perf_counter() if self._timing is not None else 0.0
                picked = (logits if self.config.tp2 else logits.argmax(-1)).tolist()
                if self._timing is not None:
                    self._timing.record("cpu_token_copy_wait_ms", (time.perf_counter() - copied) * 1000)
                for i, token in zip(ready, picked, strict=True):
                    self._events.append(self._emit(batch[i], token))
                if self._overlap:
                    live = [batch[i] for i in ready if batch[i].request_id in self._decode]
                    self.graphs.set_tokens([req.slot for req in live], [req.last_token for req in live])
        if self.config.instrument:
            self._steps.append(
                (len(decoding), len(self._waiting), len(self._slots), len(batch), len(self._events))
            )
            self._step_index += 1
        return self._take_events()

    def _launch(self, decoding):
        """Enqueue one graph decode step on device-fed tokens; None means use the synchronous path.

        Requests at their length limit or EOS are still launched: their extra row is discarded
        on collection, which keeps the live slots contiguous for the captured shapes.
        """
        capacity = self.cache.keys.shape[3]
        if any(req.position >= capacity for req in decoding):
            return None
        rows = self.graphs.rows
        slots = [self.pad_slot] * rows
        positions = [0] * rows
        for req in decoding:
            slots[req.slot] = req.slot
            positions[req.slot] = req.position
        handle = self.graphs.launch(slots, positions)
        if handle is None:
            return None
        for req in decoding:
            req.position += 1
            req.decode_steps += 1
            req.inflight += 1
        self.cache.graph_steps += 1
        self._counts["model_calls"] += 1
        self._counts["batch_rows"] += len(decoding)
        self._counts["graph_rows"] += len(decoding)
        self._counts["overlap_launches"] += 1
        return handle, [(req, req.slot) for req in decoding]

    def _collect_inflight(self):
        """Emit the launched step's tokens; rows of requests that already finished are dropped."""
        if self._inflight is None:
            return
        (handle, launched), self._inflight = self._inflight, None
        tokens = self.graphs.collect(handle)
        for req, slot in launched:
            req.inflight -= 1
            if self._jobs.get(req.request_id) is not req:
                self._counts["overlap_discarded_rows"] += 1
                continue
            self._events.append(self._emit(req, tokens[slot]))

    def _take_events(self):
        events, self._events = self._events, []
        return events

    def metrics(self):
        counts = dict(self._counts)
        counts.update(
            active=len(self._jobs),
            waiting=len(self._waiting),
            free_slots=len(self._slots),
            prefix_blocks=len(self.prefix.edges),
            prefix_evictions=self.prefix.evictions,
        )
        if self.config.kv_backend == "contiguous":
            counts.update(
                single_token_view_steps=self.cache.view_steps,
                single_token_gather_steps=self.cache.gather_steps,
                single_token_graph_steps=self.cache.graph_steps,
            )
        calls = self._counts["model_calls"]
        counts["batch_utilization"] = self._counts["batch_rows"] / max(
            1, calls * self.config.max_batch_size
        )
        lookups = self._counts["prefix_hits"] + self._counts["prefix_misses"]
        counts["prefix_hit_rate"] = self._counts["prefix_hits"] / max(1, lookups)
        if self.graphs is not None:
            counts.update(self.graphs.metrics())
        if self.config.instrument:
            counts["latency_ms"] = {name: _summarize(values) for name, values in self._samples.items()}
            counts["decode_rows_histogram"] = {str(k): v for k, v in sorted(self._decode_rows.items())}
            # [decoding rows, waiting, free slots, prefill rows, emitted events]
            counts["step_series"] = [list(row) for row in self._steps]
            counts["steps_observed"] = self._step_index
        if self._timing is not None:
            counts["timing"] = self._timing.summary()
            counts["prefill_rows_histogram"] = {
                str(k): v for k, v in sorted(self._prefill_rows.items())
            }
        return counts

    def generate(self, prompts, max_new_tokens, eos_token_ids=()):
        """Generate token IDs for a batch on an idle engine, preserving input order."""
        if self.has_work:
            raise ValueError("generate requires an idle engine")
        results = []
        indices = {}
        try:
            for i, prompt in enumerate(prompts):
                rid = str(i)
                self.submit(rid, prompt, max_new_tokens, eos_token_ids)
                indices[rid] = i
                results.append([])
            while self.has_work:
                for event in self.step():
                    results[indices[event.request_id]].append(event.token_id)
        finally:
            for rid in indices:
                self.cancel(rid)
        return results
