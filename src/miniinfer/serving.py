"""OpenAI-compatible HTTP endpoints for greedy chat generation."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask

from miniinfer.engine import EngineConfig
from miniinfer.replicas import (
    GenerationRequest,
    InvalidGeneration,
    Job,
    ReplicaBusy,
    ReplicaPool,
    WorkerUnavailable,
)


class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "developer", "user", "assistant"]
    content: str


class _StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_usage: bool = False


class _ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[_Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0, strict=True)
    max_completion_tokens: int | None = Field(default=None, gt=0, strict=True)
    temperature: Literal[0] | None = 0
    top_p: Literal[1] | None = None
    n: Literal[1] | None = 1
    stream: bool = False
    stream_options: _StreamOptions | None = None
    stop: None = None


class _Disconnected(Exception):
    pass


def _error(message: str, status: int, code: str | None = None) -> JSONResponse:
    error_type = "server_error" if status >= 500 else "invalid_request_error"
    if status == 429:
        error_type = "rate_limit_error"
    return JSONResponse(
        {
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
                "param": None,
            }
        },
        status_code=status,
    )


def _usage(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


async def _while_connected(request: Request, operation):
    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work = asyncio.ensure_future(operation)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((watcher, work), return_when=asyncio.FIRST_COMPLETED)
        if work in done:
            return work.result()
        watcher.result()
        raise _Disconnected
    finally:
        work.cancel()
        watcher.cancel()
        await asyncio.gather(work, watcher, return_exceptions=True)


async def _events(job: Job, pool=None, started: float | None = None):
    first = True
    while True:
        event = await job.events.get()
        if isinstance(event, WorkerUnavailable):
            raise event
        if pool is not None and started is not None:
            elapsed = (time.perf_counter() - started) * 1000
            if first:
                pool.record_timing(job, "http_first_event_ms", elapsed)
                first = False
            if event.finish_reason is not None:
                pool.record_timing(job, "http_complete_ms", elapsed)
        yield event
        if event.finish_reason is not None:
            return


def create_app(
    model_dir: str | Path,
    devices: Sequence[str],
    config: EngineConfig,
    model_name: str | None = None,
) -> FastAPI:
    model_dir = str(Path(model_dir).expanduser().resolve())
    model_name = model_name or Path(model_dir).name
    devices = tuple(devices)
    model_created = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = ReplicaPool(model_dir, devices, config)
        await pool.start()
        app.state.pool = pool
        try:
            yield
        finally:
            await pool.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        fields = [
            f"{'.'.join(map(str, error['loc'][1:])) or 'body'}: {error['msg']}"
            for error in exc.errors()
        ]
        return _error(". ".join(fields), 400)

    @app.get("/health")
    async def health():
        replicas = app.state.pool.status()
        healthy = sum(replica["ready"] for replica in replicas)
        status = "ok" if healthy == len(replicas) else "degraded" if healthy else "unavailable"
        return JSONResponse(
            {"status": status, "replicas": replicas}, status_code=200 if healthy else 503
        )

    @app.get("/ready")
    async def ready():
        available = any(replica["ready"] for replica in app.state.pool.status())
        return JSONResponse({"ready": available}, status_code=200 if available else 503)

    @app.get("/metrics")
    async def metrics():
        return {"replicas": await app.state.pool.metrics()}

    @app.get("/v1/models")
    async def models():
        if not any(replica["ready"] for replica in app.state.pool.status()):
            return _error("No model replica is ready", 503)
        return {
            "object": "list",
            "data": [{
                "id": model_name,
                "object": "model",
                "created": model_created,
                "owned_by": "miniinfer",
            }],
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(body: _ChatRequest, request: Request):
        if body.model != model_name:
            return _error(f"Unknown model {body.model!r}", 404, code="model_not_found")
        if body.stream_options is not None and not body.stream:
            return _error("stream_options requires stream=true", 400)
        if body.max_tokens is not None and body.max_completion_tokens is not None:
            return _error("Specify one of max_tokens or max_completion_tokens", 400)
        request_id = f"chatcmpl-{uuid4().hex}"
        metadata = {"id": request_id, "created": int(time.time()), "model": model_name}
        generation = GenerationRequest(
            request_id,
            [message.model_dump() for message in body.messages],
            body.max_completion_tokens or body.max_tokens or 256,
        )
        pool = app.state.pool
        request_started = time.perf_counter()
        try:
            job = pool.submit(generation)
            prompt_tokens = await _while_connected(request, job.admission)
        except InvalidGeneration as exc:
            return _error(str(exc), 400)
        except ReplicaBusy as exc:
            return _error(str(exc), 429)
        except WorkerUnavailable as exc:
            return _error(str(exc), 503)
        except _Disconnected:
            pool.cancel(request_id)
            return Response(status_code=499)
        except BaseException:
            pool.cancel(request_id)
            raise

        if not body.stream:
            async def complete():
                pieces = []
                async for event in _events(job, pool, request_started):
                    pieces.append(event.text)
                return {
                    **metadata,
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(pieces)},
                        "finish_reason": event.finish_reason,
                    }],
                    "usage": _usage(prompt_tokens, event.completion_tokens),
                }

            try:
                return await _while_connected(request, complete())
            except WorkerUnavailable as exc:
                return _error(str(exc), 503)
            except _Disconnected:
                return Response(status_code=499)
            finally:
                pool.cancel(request_id)

        include_usage = bool(body.stream_options and body.stream_options.include_usage)

        async def stream():
            def chunk(delta, finish=None):
                value = {
                    **metadata,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if include_usage:
                    value["usage"] = None
                return _sse(value)

            try:
                yield chunk({"role": "assistant"})
                async for event in _events(job, pool, request_started):
                    if event.text:
                        yield chunk({"content": event.text})
                yield chunk({}, event.finish_reason)
                if include_usage:
                    yield _sse({
                        **metadata,
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": _usage(prompt_tokens, event.completion_tokens),
                    })
            except WorkerUnavailable as exc:
                yield _sse({"error": {"type": "server_error", "message": str(exc)}})
            finally:
                pool.cancel(request_id)
            yield "data: [DONE]\n\n"

        async def cancel_stream():
            pool.cancel(request_id)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(cancel_stream),
        )

    return app
