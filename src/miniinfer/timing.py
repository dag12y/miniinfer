"""Bounded, opt-in serving timing collection."""

from __future__ import annotations

import math
import os
from collections import defaultdict, deque


def enabled() -> bool:
    return os.environ.get("MINIINFER_TIMING") == "1"


class Timings:
    """Collect bounded host samples and nonblocking CUDA event durations."""

    def __init__(self, capacity: int = 1024):
        self.samples = defaultdict(lambda: deque(maxlen=capacity))
        self.capacity = capacity
        self.pending = deque()
        self.dropped_samples = defaultdict(int)
        self.dropped_cuda_events = 0

    def record(self, name: str, milliseconds: float) -> None:
        if len(self.samples[name]) == self.capacity:
            self.dropped_samples[name] += 1
        self.samples[name].append(milliseconds)

    def cuda_start(self, name: str, device):
        import torch

        if torch.device(device).type != "cuda":
            return None
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(device))
        return name, start, end, torch.cuda.current_stream(device)

    def cuda_end(self, span) -> None:
        if span is None:
            return
        name, start, end, stream = span
        end.record(stream)
        if len(self.pending) == self.capacity:
            self._collect_one()
            if len(self.pending) == self.capacity:
                self.pending.popleft()
                self.dropped_cuda_events += 1
        self.pending.append((name, start, end))

    def _collect_one(self) -> None:
        name, start, end = self.pending[0]
        if end.query():
            self.pending.popleft()
            self.record(name, start.elapsed_time(end))

    def summary(self) -> dict:
        # Query only completed events. Never synchronize the serving stream.
        for _ in range(len(self.pending)):
            before = len(self.pending)
            self._collect_one()
            if len(self.pending) == before:
                self.pending.rotate(-1)
        result = {}
        for name, values in self.samples.items():
            ordered = sorted(values)
            row = {"count": len(ordered)}
            for percentile in (50, 95, 99):
                if not ordered:
                    continue
                position = (len(ordered) - 1) * percentile / 100
                lower, upper = math.floor(position), math.ceil(position)
                value = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
                row[f"p{percentile}"] = round(value, 3)
            result[name] = row
        result["cuda_events_pending"] = len(self.pending)
        result["cuda_events_dropped"] = self.dropped_cuda_events
        result["samples_dropped"] = sum(self.dropped_samples.values())
        return result
