"""Process-isolated model replicas and the asynchronous request router."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import multiprocessing as mp
import os
import signal
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import lru_cache
from queue import Empty
from time import perf_counter
from typing import TYPE_CHECKING, Any

from .timing import Timings
from .timing import enabled as timing_enabled

if TYPE_CHECKING:
    from miniinfer.engine import EngineConfig

logger = logging.getLogger(__name__)


class WorkerUnavailable(RuntimeError):
    pass


class ReplicaBusy(RuntimeError):
    pass


class InvalidGeneration(ValueError):
    pass


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    messages: list[dict[str, str]]
    max_new_tokens: int


@dataclass(frozen=True)
class GenerationEvent:
    text: str
    completion_tokens: int
    finish_reason: str | None = None


def _bytelevel_token_decoder(tokenizer):
    from tokenizers.decoders import ByteLevel

    if not isinstance(getattr(tokenizer, "decoder", None), ByteLevel):
        return None

    @lru_cache(maxsize=4096)
    def decode_one(token_id):
        return tokenizer.decode([token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False)

    return decode_one


@dataclass
class _Decoding:
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    completion_tokens: int = 0
    decode_one: Callable[[int], str] | None = None
    start: int = 0

    def event(self, tokenizer, token_id: int | None, finish_reason: str | None, eos_ids):
        if token_id is not None:
            self.completion_tokens += 1
            if token_id not in eos_ids:
                self.token_ids.append(token_id)
        ids = self.token_ids[self.start:] if self.decode_one is not None else self.token_ids
        if self.decode_one is not None and len(ids) == 1:
            decoded = self.decode_one(ids[0])
        else:
            decoded = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        # A ByteLevel decoder concatenates bytes. After a complete UTF-8 boundary,
        # later tokens cannot change the text emitted for this segment.
        complete = self.decode_one is not None and not decoded.endswith("\ufffd")
        # A token can end in the middle of a UTF-8 code point. Wait for the
        # following bytes before streaming its replacement character.
        if finish_reason is None:
            decoded = decoded.rstrip("\ufffd")
        if not decoded.startswith(self.text):
            raise RuntimeError("Tokenizer rewrote text already sent to the client")
        delta = decoded[len(self.text) :]
        if complete:
            self.start = len(self.token_ids)
            self.text = ""
        else:
            self.text = decoded
        return GenerationEvent(delta, self.completion_tokens, finish_reason)



def _token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def _work(model_dir, device, config, incoming, outgoing):
    # The parent coordinates shutdown. A terminal Ctrl-C also reaches all of
    # its children when the server shares the terminal's process group.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    resources = ExitStack()
    try:
        import torch

        from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
        from miniinfer.engine import Engine
        worker_timing = Timings(config.sample_window) if timing_enabled() else None

        def send(message):
            if worker_timing is None:
                outgoing.send(message)
                return
            started = perf_counter()
            outgoing.send(message)
            worker_timing.record("worker_ipc_send_ms", (perf_counter() - started) * 1000)

        torch_device = torch.device(device[0] if config.tp2 else device)
        tokenizer = load_tokenizer(model_dir)
        decode_one = (_bytelevel_token_decoder(tokenizer)
                      if os.environ.get("MINIINFER_INCREMENTAL_DETOKENIZE") == "1" else None)
        eos_ids = stop_ids(model_dir, tokenizer)
        if config.tp2:
            from .tensor_parallel import coordinated

            engine = resources.enter_context(coordinated(model_dir, device, config))
        else:
            engine = Engine.from_pretrained(model_dir, device, config)
        active: dict[str, _Decoding] = {}
        audit = deque(maxlen=1024) if os.environ.get("MINIINFER_TOKEN_AUDIT") == "1" else None
        raw_audit = deque(maxlen=1024) if audit is not None else None
        audit_inputs = {}
        idle_seconds = 0.0
        send(("ready", None, None))
        while True:
            for index in range(64):
                try:
                    idle = index == 0 and not engine.has_work
                    if idle:
                        start = time.monotonic()
                        idle_timing_start = perf_counter() if worker_timing is not None else 0.0
                    receive_started = perf_counter() if worker_timing is not None else 0.0
                    command, request_id, payload = incoming.get(block=idle)
                    if worker_timing is not None:
                        worker_timing.record("worker_queue_receive_ms",
                                             (perf_counter() - receive_started) * 1000)
                    if idle:
                        idle_seconds += time.monotonic() - start
                        if worker_timing is not None:
                            worker_timing.record("worker_idle_wait_ms",
                                                 (perf_counter() - idle_timing_start) * 1000)
                except Empty:
                    if idle:
                        idle_seconds += time.monotonic() - start
                        if worker_timing is not None:
                            worker_timing.record("worker_idle_wait_ms",
                                                 (perf_counter() - idle_timing_start) * 1000)
                    break
                if command == "stop":
                    send(("stopped", None, None))
                    return
                if command == "cancel":
                    if active.pop(request_id, None) is not None:
                        engine.cancel(request_id)
                    audit_inputs.pop(request_id, None)
                    send(("cancelled", request_id, None))
                elif command == "metrics":
                    metrics = dict(engine.metrics(), idle_wait_s=idle_seconds)
                    if worker_timing is not None:
                        metrics["worker_timing"] = worker_timing.summary()
                    if torch_device.type == "cuda":
                        metrics.update(
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(torch_device),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(torch_device),
                        )
                    if audit is not None:
                        metrics["token_audit"] = list(audit)
                        metrics["raw_token_audit"] = list(raw_audit)
                    send(("metrics", request_id, metrics))
                elif command == "generate":
                    if len(active) >= config.max_queue:
                        send(("busy", request_id, "Replica queue is full"))
                        continue
                    try:
                        tokenize_started = perf_counter() if worker_timing is not None else 0.0
                        tokens = prompt_ids(tokenizer, payload.messages)
                        if worker_timing is not None:
                            worker_timing.record("prompt_tokenization_ms",
                                                 (perf_counter() - tokenize_started) * 1000)
                    except Exception as exc:
                        send(("rejected", request_id, f"Could not render chat: {exc}"))
                        continue
                    try:
                        engine.submit(request_id, tokens, payload.max_new_tokens, eos_ids)
                    except ValueError as exc:
                        send(("rejected", request_id, str(exc)))
                        continue
                    active[request_id] = _Decoding(decode_one=decode_one)
                    if audit is not None:
                        audit_inputs[request_id] = (_token_digest(tokens), payload.max_new_tokens)
                    send(("accepted", request_id, len(tokens)))

            if not engine.has_work:
                continue
            events = []
            step_started = perf_counter() if worker_timing is not None else 0.0
            step_events = engine.step()
            if worker_timing is not None:
                worker_timing.record("engine_step_wall_ms", (perf_counter() - step_started) * 1000)
            for event in step_events:
                decoding = active[event.request_id]
                decode_started = perf_counter() if worker_timing is not None else 0.0
                chunk = decoding.event(tokenizer, event.token_id, event.finish_reason, eos_ids)
                if worker_timing is not None:
                    worker_timing.record("full_history_detokenization_ms",
                                         (perf_counter() - decode_started) * 1000)
                if chunk.text or chunk.finish_reason is not None:
                    events.append((event.request_id, chunk))
                if chunk.finish_reason is not None:
                    if audit is not None:
                        ids = decoding.token_ids
                        if event.token_id in eos_ids:
                            ids = [*ids, event.token_id]
                        prompt_hash, limit = audit_inputs.pop(event.request_id)
                        audit.append([prompt_hash, limit, _token_digest(ids)])
                        raw_audit.append([prompt_hash, limit, ids])
                    del active[event.request_id]
            if events:
                send(("events", None, events))
    except Exception as exc:
        logger.exception("Replica on %s failed", device)
        outgoing.send(("failed", None, f"{device}: {exc}"))
    finally:
        resources.close()


@dataclass
class Job:
    replica_index: int
    admission: asyncio.Future[int]
    events: asyncio.Queue[GenerationEvent | WorkerUnavailable] = field(default_factory=asyncio.Queue)
    cancelled: bool = False
    remaining: int = 0
    limit: int = 0
    sent_at: float = 0.0
    first_event_timed: bool = False


@dataclass
class _Replica:
    device: str
    process: Any
    incoming: Any
    outgoing: Any
    ready: asyncio.Future[None]
    reader: asyncio.Task | None = None
    pending: int = 0
    remaining: int = 0
    failure: str | None = None
    stopped: bool = False
    timings: Timings | None = None

    @property
    def available(self) -> bool:
        return self.ready.done() and self.failure is None and self.process.is_alive()


class ReplicaPool:
    def __init__(self, model_dir: str, devices, config: EngineConfig):
        self.model_dir = model_dir
        import torch

        normalized = []
        cuda_indices = set()
        for value in devices:
            try:
                device = torch.device(value)
            except (TypeError, RuntimeError) as exc:
                raise ValueError(f"Invalid replica device {value!r}") from exc
            if device.type == "cuda":
                index = device.index or 0
                if index in cuda_indices:
                    raise ValueError(f"Duplicate replica device cuda:{index}")
                cuda_indices.add(index)
                normalized.append(f"cuda:{index}")
            elif device.type == "cpu":
                normalized.append("cpu")
            else:
                raise ValueError(f"Unsupported replica device {value!r}")
        self.devices = tuple(normalized)
        if not self.devices:
            raise ValueError("At least one replica device is required")
        self.config = config
        self._replicas: list[_Replica] = []
        self._jobs: dict[str, Job] = {}
        self._metrics: dict[int, asyncio.Future] = {}
        self._next_replica = 0
        self._closing = False

    async def start(self) -> None:
        context = mp.get_context("spawn")
        loop = asyncio.get_running_loop()
        try:
            groups = [self.devices] if self.config.tp2 else self.devices
            for index, device in enumerate(groups):
                incoming = context.Queue()
                # Closing the parent's writer makes worker exit visible even
                # if the worker is killed in the middle of sending an event.
                outgoing, sender = context.Pipe(duplex=False)
                process = context.Process(
                    target=_work,
                    name=f"miniinfer-{index}-{device}",
                    args=(self.model_dir, device, self.config, incoming, sender),
                )
                replica = _Replica(device, process, incoming, outgoing, loop.create_future(),
                                   timings=Timings() if timing_enabled() else None)
                self._replicas.append(replica)
                try:
                    process.start()
                finally:
                    sender.close()
                replica.reader = asyncio.create_task(self._read(index, replica))
            await asyncio.gather(*(replica.ready for replica in self._replicas))
        except BaseException:
            await self.close()
            raise

    async def _read(self, index: int, replica: _Replica) -> None:
        while True:
            try:
                message = await asyncio.to_thread(self._receive, replica.outgoing)
                if message is None:
                    continue
            except (OSError, EOFError):
                code = replica.process.exitcode
                reason = f"{replica.device} exited"
                message = ("failed", None, reason if code is None else f"{reason} ({code})")
            kind, request_id, payload = message
            if kind == "failed":
                self._fail(index, replica, payload)
                return
            if kind == "ready":
                if not replica.ready.done():
                    replica.ready.set_result(None)
            elif kind == "stopped":
                replica.stopped = True
            elif kind == "events":
                process_started = perf_counter() if replica.timings is not None else 0.0
                for event_id, event in payload:
                    job = self._jobs.get(event_id)
                    if job is not None:
                        if replica.timings is not None and not job.first_event_timed:
                            replica.timings.record("ipc_submit_to_event_ms",
                                                   (perf_counter() - job.sent_at) * 1000)
                            job.first_event_timed = True
                        if self.config.work_aware:
                            remaining = max(0, job.limit - event.completion_tokens)
                            replica.remaining += remaining - job.remaining
                            job.remaining = remaining
                        if not job.cancelled:
                            job.events.put_nowait(event)
                        if event.finish_reason is not None:
                            self._release(event_id)
                if replica.timings is not None:
                    replica.timings.record("parent_event_processing_ms",
                                           (perf_counter() - process_started) * 1000)
            elif kind == "metrics":
                future = self._metrics.pop(index, None)
                if future is not None and not future.done():
                    if replica.timings is not None:
                        payload["timing"] = {**payload.get("timing", {}),
                                             "router": replica.timings.summary()}
                    future.set_result(payload)
            elif (job := self._jobs.get(request_id)) is not None:
                if kind == "accepted":
                    if replica.timings is not None:
                        replica.timings.record("ipc_submit_to_accept_ms",
                                               (perf_counter() - job.sent_at) * 1000)
                    if not job.admission.done():
                        job.admission.set_result(payload)
                elif kind in {"rejected", "busy"}:
                    if not job.admission.done():
                        exc_type = InvalidGeneration if kind == "rejected" else ReplicaBusy
                        job.admission.set_exception(exc_type(payload))
                    self._release(request_id)
                elif kind == "cancelled":
                    self._release(request_id)

    @staticmethod
    def _receive(connection):
        if connection.poll(0.2):
            return connection.recv()

    def _fail(self, index: int, replica: _Replica, message: str) -> None:
        replica.failure = message
        error = WorkerUnavailable(message)
        if not replica.ready.done():
            replica.ready.set_exception(error)
        future = self._metrics.pop(index, None)
        if future is not None and not future.done():
            future.set_result({})
        for request_id, job in list(self._jobs.items()):
            if job.replica_index != index:
                continue
            if not job.admission.done():
                job.admission.set_exception(error)
            elif not job.cancelled and not job.admission.cancelled():
                job.events.put_nowait(error)
            self._release(request_id)

    def _route_key(self, index: int, count: int):
        """Least pending requests first; remaining output budget then round robin break ties.

        MINIINFER_ROUTE_BUDGET=1 (with --work-aware tracking) puts the remaining output budget
        first, so both replicas reach the end-of-run drain with similar work left (v6: the
        replicas emitted 10,480 and 11,216 tokens).
        """
        replica = self._replicas[index]
        rotation = (index - self._next_replica) % count
        if self.config.work_aware and os.getenv("MINIINFER_ROUTE_BUDGET") == "1":
            return (replica.remaining, replica.pending, rotation)
        return (replica.pending, replica.remaining, rotation)

    def submit(self, request: GenerationRequest) -> Job:
        if self._closing:
            raise WorkerUnavailable("Replica pool is shutting down")
        if request.request_id in self._jobs:
            raise ValueError(f"Request {request.request_id!r} is already pending")
        count = len(self._replicas)
        available = [index for index in range(count) if self._replicas[index].available]
        if not available:
            raise WorkerUnavailable("No model replica is ready")
        index = min(available, key=lambda i: self._route_key(i, count))
        replica = self._replicas[index]
        if replica.pending >= self.config.max_queue:
            raise ReplicaBusy("All ready replica queues are full")
        self._next_replica = (index + 1) % count
        job = Job(index, asyncio.get_running_loop().create_future(), sent_at=perf_counter())
        if self.config.work_aware:
            job.limit = job.remaining = request.max_new_tokens
            replica.remaining += job.remaining
        self._jobs[request.request_id] = job
        replica.pending += 1
        replica.incoming.put(("generate", request.request_id, request))
        return job

    def _release(self, request_id: str) -> Job | None:
        job = self._jobs.pop(request_id, None)
        if job is not None:
            replica = self._replicas[job.replica_index]
            replica.pending -= 1
            replica.remaining -= job.remaining
        return job

    def cancel(self, request_id: str) -> None:
        job = self._jobs.get(request_id)
        if job is not None and not job.cancelled:
            job.cancelled = True
            job.admission.cancel()
            replica = self._replicas[job.replica_index]
            if not self._closing and replica.available:
                replica.incoming.put(("cancel", request_id, None))

    def status(self) -> list[dict]:
        return [
            {
                "device": replica.device,
                "pid": replica.process.pid,
                "ready": replica.available,
                "pending": replica.pending,
                "remaining_output_budget": replica.remaining,
                "failure": replica.failure,
            }
            for replica in self._replicas
        ]

    async def metrics(self) -> list[dict]:
        futures = []
        for index, replica in enumerate(self._replicas):
            future = self._metrics.get(index)
            if not self._closing and replica.available and future is None:
                future = asyncio.get_running_loop().create_future()
                self._metrics[index] = future
                replica.incoming.put(("metrics", None, None))
            futures.append(future)
        details = [await asyncio.shield(future) if future is not None else {} for future in futures]
        return [{**status, **detail} for status, detail in zip(self.status(), details)]

    def record_timing(self, job: Job, name: str, milliseconds: float) -> None:
        timing = self._replicas[job.replica_index].timings
        if timing is not None:
            timing.record(name, milliseconds)

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        for replica in self._replicas:
            if replica.process.pid is not None and replica.process.is_alive():
                replica.incoming.put(("stop", None, None))
        for index, replica in enumerate(self._replicas):
            if replica.process.pid is not None:
                await asyncio.to_thread(self._join, replica.process)
            if replica.reader is not None:
                await replica.reader
            replica.ready.cancel()
            self._fail(index, replica, "Replica pool has shut down")
            incoming, replica.incoming = replica.incoming, None
            # A failed process may leave unsent commands in the parent's feeder.
            if not replica.stopped:
                incoming.cancel_join_thread()
            incoming.close()
            if replica.stopped:
                await asyncio.to_thread(incoming.join_thread)
            replica.outgoing.close()

    @staticmethod
    def _join(process) -> None:
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
