# SPDX-License-Identifier: Apache-2.0
"""CUDA graph replay over a basic KV slice containing exactly the live rows."""

import os
import time
from collections import Counter
from dataclasses import dataclass

import torch

from .model import KVCache

DEFAULT_WIDTH_BUCKETS = (
    128, 256, 384, 512, 768, 1024, 1280, 1536, 1792, 2048,
    2304, 2560, 2816, 3072, 3584, 4096,
)


def width_bucket(width: int, buckets, limit: int) -> int | None:
    """Smallest configured prefix width covering ``width``, capped by ``limit``."""
    if width > limit:
        return None
    for bucket in buckets:
        if width <= bucket:
            return min(bucket, limit)
    return limit


@dataclass(frozen=True)
class _Layout:
    start: int
    step: int
    count: int
    width: int
    unmasked: bool

    @property
    def physical(self) -> slice:
        return slice(self.start, self.start + self.step * self.count, self.step)


class _Shape:
    def __init__(self, model, cache, layout, out, logits, timings=None):
        self.model = model
        self.layout = layout
        physical = layout.physical
        self.cache = KVCache(cache.keys[:, physical], cache.values[:, physical])
        self.slots = torch.arange(layout.count, device=model.device)
        self.metadata = torch.empty((2, layout.count), dtype=torch.long, device=model.device)
        self.host = torch.empty_like(self.metadata, device="cpu", pin_memory=model.device.type == "cuda")
        self.copied = torch.cuda.Event() if model.device.type == "cuda" else None
        self.out = out[physical]
        self.logits = logits[physical] if logits is not None else None
        self.graph = None
        self.timings = timings

    def upload(self, tokens, positions):
        # A second call may arrive while DMA is reading this same pinned storage.
        if self.copied is not None:
            started = time.perf_counter() if self.timings is not None else 0.0
            self.copied.synchronize()
            if self.timings is not None:
                self.timings.record("pinned_upload_wait_ms", (time.perf_counter() - started) * 1000)
        physical = self.layout.physical
        self.host.copy_(torch.tensor([tokens[physical], positions[physical]], dtype=torch.long))
        self.metadata.copy_(self.host, non_blocking=True)
        if self.copied is not None:
            self.copied.record(torch.cuda.current_stream(self.model.device))

    def body(self):
        self.model.decode_static(
            self.metadata[0], self.cache, self.slots, self.metadata[1], self.layout.width,
            self.out, logits=self.logits, check=False, unmasked=self.layout.unmasked,
        )

    def capture(self):
        # Replica-local execution is serialized on the caller stream. Warm up
        # with real inputs: each pass overwrites exactly the current append
        # cell, which eager fallback also overwrites before reading it.
        device = self.model.device
        with torch.cuda.device(device):
            caller = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(caller)
            try:
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self.body()
                side.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    self.body()
                self.graph = graph
            finally:
                caller.wait_stream(side)

    def replay(self):
        if self.graph is None:
            self.body()
        else:
            self.graph.replay()


class DecodeGraphs:
    """Capture at the eager projection batch size, with bounded eager fallback.

    Inputs and outputs use physical slot order. Only live output rows are valid.
    One arithmetic progression of slots maps to a strided basic KV slice and
    supports replay without gathering KV. Each captured slice owns its shape
    and physical address. The engine runs one caller stream per replica.
    """

    def __init__(
        self, model, cache, pad_slot: int, width_buckets=DEFAULT_WIDTH_BUCKETS,
        max_graphs: int = 16, keep_logits: bool = False, backend: str | None = None,
        bucket_unmasked: bool | None = None,
    ):
        self.model = model
        # Bucket exact uniform prefixes too when explicitly requested. This
        # reduces graph shape churn at the cost of masking extra KV columns.
        self.bucket_unmasked = (os.getenv("MINIINFER_GRAPH_BUCKETS") == "1"
                                if bucket_unmasked is None else bucket_unmasked)
        self.cache = cache
        self.pad_slot = pad_slot
        self.rows = cache.keys.shape[1]
        if not 0 <= pad_slot < self.rows:
            raise ValueError("Decode graph scratch slot must exist in the cache")
        self.width_buckets = tuple(sorted({int(w) for w in width_buckets}))
        if not self.width_buckets or self.width_buckets[0] < 1:
            raise ValueError("Decode graph width buckets must be positive")
        self.max_graphs = max(1, max_graphs)
        if backend is None:
            backend = "cuda" if model.device.type == "cuda" else "eager"
        if backend not in ("cuda", "eager"):
            raise ValueError("Decode graph backend must be cuda or eager")
        if backend == "cuda" and model.device.type != "cuda":
            raise ValueError("CUDA graph capture needs a CUDA model")
        self.backend = backend
        self.captures = 0
        self.capture_s = 0.0
        self.evictions = 0
        self.replays = 0
        self.fallbacks = 0
        self.reasons = Counter()
        self.failed = None
        self.last_logits = None
        self._out = torch.zeros(self.rows, dtype=torch.long, device=model.device)
        self._logits = (torch.zeros(self.rows, model.config.vocab_size, dtype=model.dtype, device=model.device)
                        if keep_logits else None)
        self._graphs: dict[_Layout, _Shape] = {}
        self.timings = None

    @property
    def enabled(self) -> bool:
        return self.failed is None

    @property
    def limit(self) -> int:
        return min(self.width_buckets[-1], self.cache.keys.shape[3], self.model.config.max_position_embeddings)

    def plan(self, width: int) -> int | None:
        return width_bucket(width, self.width_buckets, self.limit)

    def _fallback(self, reason):
        self.fallbacks += 1
        self.reasons[reason] += 1
        self.last_logits = None
        return None

    def decode(self, slots, positions, tokens):
        if not self.enabled:
            return self._fallback("disabled")
        if any(len(seq) != self.rows for seq in (slots, positions, tokens)):
            return self._fallback("row_count")
        live = [i for i, slot in enumerate(slots) if slot != self.pad_slot]
        if not live or any(i != slots[i] or positions[i] < 0 for i in live):
            return self._fallback("invalid_rows")
        step = live[1] - live[0] if len(live) > 1 else 1
        if live != list(range(live[0], live[-1] + 1, step)):
            return self._fallback("fragmented")
        offsets = [positions[i] for i in live]
        exact = max(offsets) + 1
        bucket = self.plan(exact)
        if bucket is None:
            return self._fallback("width")
        # Eager SDPA omits its mask for uniform offsets. Match its width and
        # dispatch, including singleton batches. Mixed offsets use a bool mask.
        unmasked = min(offsets) == exact - 1
        layout = _Layout(live[0], step, len(live),
                         bucket if (not unmasked or self.bucket_unmasked) else exact,
                         unmasked and not self.bucket_unmasked)
        entry = self._graphs.get(layout)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                # Singleton warmups can fill every entry with a different
                # exact width before the steady mixed-length batch arrives.
                victim = next((key for key in self._graphs if key.unmasked), None)
                if layout.unmasked or victim is None:
                    return self._fallback("shape_limit")
                if self.backend == "cuda":
                    torch.cuda.synchronize(self.model.device)
                del self._graphs[victim]
                self.evictions += 1
            try:
                entry = _Shape(self.model, self.cache, layout, self._out, self._logits, self.timings)
                entry.upload(tokens, positions)
                if self.backend == "cuda":
                    start = time.perf_counter()
                    entry.capture()
                    self.capture_s += time.perf_counter() - start
                    if self.timings is not None:
                        self.timings.record("graph_capture_host_ms", (time.perf_counter() - start) * 1000)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if self.backend != "cuda":
                    raise
                self.failed = f"{type(exc).__name__}: {exc}"
                # A peer might already have captured collectives. Local eager
                # recovery would issue a different sequence on this rank.
                if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                    raise RuntimeError("Distributed decode graph capture failed") from exc
                return self._fallback("capture_failed")
            self._graphs[layout] = entry
            self.captures += 1
        else:
            entry.upload(tokens, positions)
        span = (self.timings.cuda_start(f"graph_replay_cuda_batch_{len(live)}_ms", self.model.device)
                if self.timings is not None else None)
        entry.replay()
        if self.timings is not None:
            self.timings.cuda_end(span)
        self.replays += 1
        self.last_logits = self._logits
        return self._out

    def metrics(self) -> dict:
        widths = sorted({layout.width for layout in self._graphs})
        return {
            "graph_backend": self.backend,
            "graph_enabled": self.enabled,
            "graph_failure": self.failed,
            "graph_rows": self.rows,
            "graph_captures": self.captures,
            "graph_capture_s": round(self.capture_s, 4),
            "graph_replay_steps": self.replays,
            "graph_fallback_steps": self.fallbacks,
            "graph_fallback_reasons": dict(self.reasons),
            "graph_cached_widths": len(widths),
            "graph_cached_shapes": len(self._graphs),
            "graph_evictions": self.evictions,
            "graph_hit_rate": self.replays / max(1, self.replays + self.fallbacks),
            "graph_widths": widths,
            "graph_bucketed_uniform": self.bucket_unmasked,
        }
