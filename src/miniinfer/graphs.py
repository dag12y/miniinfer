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
    def __init__(self, model, cache, layout, out, logits, timings=None, pool=None, tokens=None):
        self.model = model
        self.pool = pool
        self.layout = layout
        physical = layout.physical
        # Feed mode: the graph reads its input tokens from a persistent per-slot device buffer
        # that the previous step's argmax was copied into, so the host never has to supply them.
        self.tokens = tokens[physical] if tokens is not None else None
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
        given = tokens[physical] if tokens is not None else [0] * self.layout.count
        self.host.copy_(torch.tensor([given, positions[physical]], dtype=torch.long))
        self.metadata.copy_(self.host, non_blocking=True)
        if self.tokens is not None and tokens is not None:
            self.tokens.copy_(self.metadata[0])
        if self.copied is not None:
            self.copied.record(torch.cuda.current_stream(self.model.device))

    def body(self):
        tokens = self.metadata[0] if self.tokens is None else self.tokens
        self.model.decode_static(
            tokens, self.cache, self.slots, self.metadata[1], self.layout.width,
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
                with torch.cuda.graph(graph, stream=side, pool=self.pool):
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
        # Prewarm mode captures every expected shape before serving. One memory pool shared by
        # all graphs keeps 100+ captures affordable: replays are serialized on one stream and
        # every persistent input/output buffer lives outside the pool.
        self.prewarm_mode = os.getenv("MINIINFER_GRAPH_PREWARM") == "1"
        self._pool = (torch.cuda.graph_pool_handle()
                      if self.prewarm_mode and backend == "cuda" else None)
        self.prewarm_captures = 0
        self.prewarm_s = 0.0
        # Overlap (SGLang-style one-step lookahead): tokens stay on the device between steps and
        # results reach the host through double-buffered pinned copies guarded by events.
        self.feed = os.getenv("MINIINFER_OVERLAP") == "1"
        self._tokens = (torch.zeros(self.rows, dtype=torch.long, device=model.device)
                        if self.feed else None)
        cuda = model.device.type == "cuda"
        self._host_out = [torch.zeros(self.rows, dtype=torch.long, pin_memory=cuda) for _ in range(2)]
        self._host_turn = 0
        self.launches = 0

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
        entry = self._prepare(slots, positions, tokens, capture=True)
        if entry is None:
            return None
        return self._run(entry)

    def _run(self, entry):
        span = (self.timings.cuda_start(f"graph_replay_cuda_batch_{entry.layout.count}_ms", self.model.device)
                if self.timings is not None else None)
        entry.replay()
        if self.timings is not None:
            self.timings.cuda_end(span)
        if self._tokens is not None:
            # Outside the graph, so capture warm-ups never advance the fed tokens.
            self._tokens[entry.layout.physical].copy_(self._out[entry.layout.physical])
        self.replays += 1
        self.last_logits = self._logits
        return self._out

    def launch(self, slots, positions):
        """Replay a prewarmed shape on device-fed tokens without waiting for the GPU.

        Returns a handle for collect(), or None when this step needs the synchronous path
        (no feed buffer, or the shape is not captured yet: capturing mid-pipeline would run
        warm-ups on tokens the host has not seen).
        """
        if self._tokens is None:
            return None
        entry = self._prepare(slots, positions, None, capture=False)
        if entry is None:
            return None
        self._run(entry)
        physical = entry.layout.physical
        host = self._host_out[self._host_turn]
        self._host_turn ^= 1
        host[physical].copy_(self._out[physical], non_blocking=True)
        event = None
        if self.model.device.type == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.model.device))
        self.launches += 1
        return host, event

    @staticmethod
    def collect(handle):
        """Sampled token per physical slot from a launch(); blocks until that step finished."""
        host, event = handle
        if event is not None:
            event.synchronize()
        return host.tolist()

    def set_tokens(self, slots, tokens):
        """Host-known next inputs (first token after prefill, eager decode results)."""
        if self._tokens is not None and slots:
            index = torch.tensor(slots, dtype=torch.long, device=self._tokens.device)
            self._tokens.index_copy_(0, index, torch.tensor(tokens, dtype=torch.long).to(self._tokens.device))

    def move_token(self, low, high):
        if self._tokens is not None:
            self._tokens[low].copy_(self._tokens[high])

    def _prepare(self, slots, positions, tokens, capture):
        if not self.enabled:
            return self._fallback("disabled")
        if any(len(seq) != self.rows for seq in (slots, positions, *([tokens] if tokens is not None else []))):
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
        if entry is None and not capture:
            return self._fallback("uncaptured")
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
                entry = _Shape(self.model, self.cache, layout, self._out, self._logits, self.timings,
                               pool=self._pool, tokens=self._tokens)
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
        return entry

    def prewarm(self, counts, widths) -> int:
        """Capture each (live rows, width bucket) decode shape before serving.

        With slot compaction the live rows are always 0..n-1, so this set covers steady-state
        decode. Captures write synthetic KV only into currently free slots at positions no
        request reads before overwriting them (decode appends before attending, masks hide the
        rest). Largest shapes go first so the shared pool is sized once.
        """
        started = time.perf_counter()
        buckets = sorted({b for w in widths if (b := self.plan(int(w))) is not None}, reverse=True)
        for bucket in buckets:
            for count in sorted({int(c) for c in counts if 1 <= int(c) < self.rows}, reverse=True):
                slots = list(range(count)) + [self.pad_slot] * (self.rows - count)
                # Two distinct offsets make the batch ragged, i.e. the masked layout real decode uses.
                positions = [bucket - 1 - (i % 2) for i in range(count)] + [0] * (self.rows - count)
                if self.decode(slots, positions, [0] * self.rows) is None:
                    break
                self.prewarm_captures += 1
        if self.backend == "cuda":
            torch.cuda.synchronize(self.model.device)
        # Report serving behaviour only.
        self.replays = self.fallbacks = 0
        self.reasons.clear()
        self.prewarm_s = time.perf_counter() - started
        return self.prewarm_captures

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
            "graph_prewarm_captures": self.prewarm_captures,
            "graph_prewarm_s": round(self.prewarm_s, 3),
            "graph_shared_pool": self._pool is not None,
        }
