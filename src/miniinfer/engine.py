"""Single-replica greedy generation, bounded admission and continuous batching."""

from collections import Counter, deque
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from .model import QwenModel
from .prefix import PrefixCache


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

    def __post_init__(self):
        if self.kv_backend not in ("contiguous", "paged"):
            raise ValueError("kv_backend must be contiguous or paged")
        if self.decode_kv not in ("gather", "view") or (
            self.decode_kv == "view" and self.kv_backend == "paged"
        ):
            raise ValueError("Decode views require contiguous KV storage")
        for field in fields(self):
            if field.name in ("kv_backend", "decode_kv"):
                continue
            value = getattr(self, field.name)
            minimum = 0 if field.name == "prefix_capacity" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field.name} must be an integer >= {minimum}")
        if self.block_size > self.max_context and self.prefix_capacity >= self.block_size:
            raise ValueError("A prefix block must fit within the context")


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


class Engine:
    """Single-owner executor. Call step until has_work becomes false."""

    def __init__(self, model: QwenModel, config: EngineConfig):
        if config.max_context > model.config.max_position_embeddings:
            raise ValueError("Configured context exceeds the model context")
        self.model = model.eval()
        self.config = config
        if config.kv_backend == "paged":
            from .paged import PagedKV

            self.cache = PagedKV(
                model, config.max_batch_size, config.max_context, config.block_size, config.prefix_capacity
            )
            self.prefix = self.cache
        else:
            self.cache = model.allocate_cache(
                config.max_batch_size, config.max_context, decode_kv=config.decode_kv
            )
            self.prefix = PrefixCache(model, config.prefix_capacity, config.block_size)
        self._slots = list(reversed(range(config.max_batch_size)))
        self._jobs = {}
        self._waiting = deque()
        self._prefill = deque()
        self._decode = {}
        self._counts = Counter()
        self._events = []

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, device="cuda:0", config=None):
        config = config or EngineConfig()
        device = torch.device(device)
        if device.type == "cuda":
            torch.cuda.set_device(device.index if device.index is not None else 0)
            if torch.cuda.get_device_capability(device) < (7, 5):
                raise ValueError("MiniInfer CUDA execution targets SM 7.5 or newer")
        elif device.type != "cpu":
            raise ValueError("Supported devices are CUDA and CPU")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        return cls(QwenModel.from_pretrained(model_dir, device, dtype), config)

    @property
    def has_work(self):
        return bool(self._jobs or self._events)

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

    def _forward(self, batch, rows, output_rows=None):
        width = max(map(len, rows))
        inputs = torch.tensor([list(row) + [0] * (width - len(row)) for row in rows])
        logits = self.model(
            inputs,
            self.cache,
            torch.tensor([r.slot for r in batch]),
            torch.tensor([r.position for r in batch]),
            torch.tensor(list(map(len, rows))),
            output_rows=output_rows,
        )
        self._counts["model_calls"] += 1
        self._counts["batch_rows"] += len(batch)
        self._counts["padded_input_positions"] += len(batch) * width
        return logits

    def _emit(self, req, token):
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
        decoding = list(self._decode.values())
        if decoding:
            logits = self._forward(decoding, [[r.last_token] for r in decoding])
            for req, token in zip(decoding, logits.argmax(-1).tolist(), strict=True):
                req.position += 1
                self._events.append(self._emit(req, token))

        self._admit()
        batch, chunks = [], []
        width = 0
        for req in self._prefill:
            # Bound the padded matrix, including work for short rows.
            available = self.config.prefill_budget // (1 + len(batch))
            if width > available:
                break
            chunk = req.prompt[req.position : req.position + available]
            if not chunk:
                break
            batch.append(req)
            chunks.append(chunk)
            width = max(width, len(chunk))
        if batch:
            ready = [
                i
                for i, (req, chunk) in enumerate(zip(batch, chunks, strict=True))
                if req.position + len(chunk) == len(req.prompt)
            ]
            logits = self._forward(batch, chunks, output_rows=ready)
            for req, chunk in zip(batch, chunks, strict=True):
                self._prefill.popleft()
                req.position += len(chunk)
                self._counts["prefill_tokens_computed"] += len(chunk)
                self.prefix.publish(req.prompt, req.slot, self.cache, req.position)
                if req.position < len(req.prompt):
                    self._prefill.append(req)
            if ready:
                picked = logits.argmax(-1).tolist()
                for i, token in zip(ready, picked, strict=True):
                    self._events.append(self._emit(batch[i], token))
        return self._take_events()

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
            )
        calls = self._counts["model_calls"]
        counts["batch_utilization"] = self._counts["batch_rows"] / max(
            1, calls * self.config.max_batch_size
        )
        lookups = self._counts["prefix_hits"] + self._counts["prefix_misses"]
        counts["prefix_hit_rate"] = self._counts["prefix_hits"] / max(1, lookups)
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
