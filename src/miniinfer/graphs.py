"""CUDA graph capture and replay for single-token decode.

Why the batch axis is fixed
---------------------------
``scaled_dot_product_attention`` aligns the query batch axis with the key
batch axis, so a captured decode graph can only read ``keys[start:stop]`` as a
basic slice. Selecting the live rows of a fragmented cache with
``index_select`` would reintroduce the per-layer key/value gather that the O1
milestone removed, and it would cost more bandwidth than it saves: at a 1536
position window one gather is about three times the traffic of the direct
slice.

A graph therefore keeps the whole slot axis as its batch: row ``i`` always
reads and writes cache slot ``i``. Inactive rows write to distinct positions in one reserved scratch slot.
Their outputs are discarded and they cannot corrupt a live request. That is how a single graph
serves any number of active requests, from one to the configured batch size,
without one capture per batch size.

Bucketing the attended prefix length is still needed because the attention
width appears in tensor shapes. Widths are captured lazily and capped.
"""

import torch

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


class _Shape:
    """Stable buffers and the captured (or eager) body for one padded width."""

    def __init__(self, rows: int, width: int, device: torch.device, dtype, vocab: int, keep_logits: bool):
        self.rows = rows
        self.width = width
        self.device = device
        self.tokens = torch.zeros(rows, dtype=torch.long, device=device)
        self.slots = torch.zeros(rows, dtype=torch.long, device=device)
        self.positions = torch.zeros(rows, dtype=torch.long, device=device)
        self.out = torch.zeros(rows, dtype=torch.long, device=device)
        self.logits = torch.zeros(rows, vocab, dtype=dtype, device=device) if keep_logits else None
        self.body = None
        self.graph = None
        pinned = device.type == "cuda"
        self._host = {
            name: torch.empty(rows, dtype=torch.long, pin_memory=pinned)
            for name in ("tokens", "slots", "positions")
        }

    def upload(self, name: str, values) -> None:
        host = self._host[name]
        host.copy_(torch.as_tensor(list(values), dtype=torch.long))
        getattr(self, name).copy_(host, non_blocking=True)

    def replay(self) -> None:
        if self.graph is None:
            self.body()
        else:
            self.graph.replay()


class DecodeGraphs:
    """Lazily captured decode graphs with an eager fallback and bounded cache."""

    def __init__(
        self,
        model,
        cache,
        pad_slot: int,
        width_buckets=DEFAULT_WIDTH_BUCKETS,
        max_graphs: int = 16,
        keep_logits: bool = False,
        backend: str | None = None,
    ):
        self.model = model
        self.cache = cache
        self.pad_slot = pad_slot
        self.rows = cache.keys.shape[1]
        if not 0 <= pad_slot < self.rows:
            raise ValueError("Decode graph scratch slot must exist in the cache")
        self.width_buckets = tuple(sorted({int(w) for w in width_buckets}))
        if not self.width_buckets or self.width_buckets[0] < 1:
            raise ValueError("Decode graph width buckets must be positive")
        self.max_graphs = max(1, max_graphs)
        self.keep_logits = keep_logits
        if backend is None:
            backend = "cuda" if model.device.type == "cuda" else "eager"
        if backend not in ("cuda", "eager"):
            raise ValueError("Decode graph backend must be cuda or eager")
        if backend == "cuda" and model.device.type != "cuda":
            raise ValueError("CUDA graph capture needs a CUDA model")
        self.backend = backend
        self.captures = 0
        self.capture_s = 0.0
        self.replays = 0
        self.fallbacks = 0
        self.failed = None
        self.last_logits = None
        self._graphs: dict[int, _Shape] = {}

    @property
    def enabled(self) -> bool:
        return self.failed is None

    @property
    def limit(self) -> int:
        return min(
            self.width_buckets[-1],
            self.cache.keys.shape[3],
            self.model.config.max_position_embeddings,
        )

    def plan(self, width: int) -> int | None:
        return width_bucket(max(width, self.rows), self.width_buckets, self.limit)

    def decode(self, slots, positions, tokens):
        """Replay one decode step, returning one next token per cache slot.

        ``slots[i]`` is where row ``i`` writes; use ``pad_slot`` for rows that
        must not touch a live request. Inactive rows need a position and a
        token as well, but only their write target and mask matter.
        """
        rows = len(tokens)
        if rows != self.rows or len(slots) != rows or len(positions) != rows:
            self.fallbacks += 1
            return None
        if not self.enabled:
            self.fallbacks += 1
            return None
        positions = [i if slot == self.pad_slot else pos
                     for i, (slot, pos) in enumerate(zip(slots, positions, strict=True))]
        width = self.plan(max(positions) + 1)
        if width is None:
            self.fallbacks += 1
            return None
        entry = self._graphs.get(width)
        if entry is None:
            if len(self._graphs) >= self.max_graphs:
                self.fallbacks += 1
                return None
            try:
                entry = self._capture(width)
            except torch.cuda.OutOfMemoryError as exc:
                self.failed = f"{type(exc).__name__}: {exc}"
                entry = None
            if entry is None:
                self.fallbacks += 1
                return None
        entry.upload("tokens", tokens)
        entry.upload("slots", slots)
        entry.upload("positions", positions)
        entry.replay()
        self.replays += 1
        self.last_logits = entry.logits
        return entry.out

    def _capture(self, width: int):
        entry = _Shape(
            self.rows, width, self.model.device, self.model.dtype, self.model.config.vocab_size,
            self.keep_logits,
        )
        # Warmup and capture must not write to a live request's cache.
        entry.slots.fill_(self.pad_slot)
        entry.positions.copy_(torch.arange(self.rows, device=self.model.device))
        entry.tokens.zero_()

        cache = self.cache
        model = self.model

        def body():
            # The caller already pointed inactive rows at the scratch slot.
            # Validation is skipped because reading positions back to the host
            # would synchronize, and a stream cannot be captured while it syncs.
            model.decode_static(
                entry.tokens,
                cache,
                entry.slots,
                entry.positions,
                width,
                entry.out,
                logits=entry.logits,
                check=False,
            )

        if self.backend == "eager":
            entry.body = body
        else:
            try:
                torch.cuda.synchronize()
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        body()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                started = torch.cuda.Event(enable_timing=True)
                finished = torch.cuda.Event(enable_timing=True)
                graph = torch.cuda.CUDAGraph()
                started.record()
                with torch.cuda.graph(graph):
                    body()
                finished.record()
                finished.synchronize()
                entry.graph = graph
                self.capture_s += started.elapsed_time(finished) / 1000.0
            except Exception as exc:  # pragma: no cover - depends on the CUDA runtime
                self.failed = f"{type(exc).__name__}: {exc}"
                return None
        self._graphs[width] = entry
        self.captures += 1
        return entry

    def metrics(self) -> dict:
        return {
            "graph_backend": self.backend,
            "graph_enabled": self.enabled,
            "graph_failure": self.failed,
            "graph_rows": self.rows,
            "graph_captures": self.captures,
            "graph_capture_s": round(self.capture_s, 4),
            "graph_replay_steps": self.replays,
            "graph_fallback_steps": self.fallbacks,
            "graph_cached_widths": len(self._graphs),
            "graph_evictions": 0,
            "graph_hit_rate": self.replays / max(1, self.replays + self.fallbacks),
            "graph_widths": list(self._graphs),
        }
