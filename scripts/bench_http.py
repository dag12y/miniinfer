"""Measure streamed chat responses independently of the official benchmark."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx


@dataclass
class RequestResult:
    id: str
    ok: bool = False
    status_code: int | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None
    e2e_s: float | None = None
    error: str | None = None


def load_workload(path: Path) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    items = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON on workload line {line_no}") from exc
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("messages"), list)
            or not item["messages"]
            or type(item.get("max_tokens")) is not int
            or item["max_tokens"] < 1
        ):
            raise ValueError(
                f"Expected nonempty messages and positive max_tokens on workload line {line_no}"
            )
        items.append({
            "id": str(item.get("id", line_no)),
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
        })
    if not items:
        raise ValueError("Workload is empty")
    return items, hashlib.sha256(raw).hexdigest()


def endpoints(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment:
        raise ValueError("Use an absolute HTTP(S) base URL or chat completions endpoint")
    root = parts.path.rstrip("/").removesuffix("/v1/chat/completions").removesuffix("/v1")
    base = urlunsplit((parts.scheme, parts.netloc, root, "", ""))
    return base + "/v1/chat/completions", base + "/metrics"


async def _sse_data(response):
    lines = []
    async for line in response.aiter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
        elif line.startswith("data:"):
            data = line[5:]
            lines.append(data[1:] if data.startswith(" ") else data)
    if lines:
        raise ValueError("Stream closed with an incomplete SSE event")


def _usage(value) -> tuple[int, int]:
    if not isinstance(value, dict):
        raise ValueError("Invalid usage object")
    prompt, completion = value.get("prompt_tokens"), value.get("completion_tokens")
    if type(prompt) is not int or prompt < 1 or type(completion) is not int or completion < 0:
        raise ValueError("Invalid prompt_tokens or completion_tokens in usage")
    total = value.get("total_tokens", prompt + completion)
    if type(total) is not int or total != prompt + completion:
        raise ValueError("Invalid total_tokens in usage")
    return prompt, completion


def _error_message(payload, fallback: str) -> str:
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"][:500]
    return fallback


async def _request(client, url: str, model: str, item: dict, timeout: float) -> RequestResult:
    payload = {
        "model": model,
        "messages": item["messages"],
        "max_tokens": item["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    result = RequestResult(item["id"])
    first_content = last_content = None
    start = time.perf_counter()
    try:
        async with asyncio.timeout(timeout), client.stream("POST", url, json=payload) as response:
            result.status_code = response.status_code
            if not response.is_success:
                await response.aread()
                fallback = f"HTTP {response.status_code} {response.reason_phrase}"
                try:
                    fallback = _error_message(response.json(), fallback)
                except ValueError:
                    pass
                raise ValueError(fallback)
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type != "text/event-stream":
                raise ValueError("Expected a text/event-stream response")

            done = False
            async for data in _sse_data(response):
                timestamp = time.perf_counter()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict):
                    raise ValueError("Invalid SSE JSON object")
                if chunk.get("error") is not None:
                    raise ValueError(_error_message(chunk, "Server returned an SSE error"))
                choices = chunk.get("choices")
                if not isinstance(choices, list) or len(choices) > 1:
                    raise ValueError("Expected zero or one streaming choices")
                for choice in choices:
                    if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                        raise ValueError("Invalid streaming choice")
                    delta = choice.get("delta")
                    if delta is not None and not isinstance(delta, dict):
                        raise ValueError("Invalid streaming delta")
                    content = (delta or {}).get("content")
                    if content is not None and not isinstance(content, str):
                        raise ValueError("Invalid streaming content")
                    if content:
                        if result.finish_reason is not None:
                            raise ValueError("Received content after finish_reason")
                        if first_content is None:
                            first_content = timestamp
                        last_content = timestamp
                    finish = choice.get("finish_reason")
                    if finish is not None:
                        if finish not in ("stop", "length") or result.finish_reason is not None:
                            raise ValueError("Invalid or duplicate finish_reason")
                        result.finish_reason = finish
                if chunk.get("usage") is not None:
                    if result.prompt_tokens is not None or result.finish_reason is None:
                        raise ValueError("Unexpected usage chunk")
                    result.prompt_tokens, result.completion_tokens = _usage(chunk["usage"])
            if not done or result.finish_reason is None or result.completion_tokens is None:
                raise ValueError("Stream is missing [DONE], a finish reason, or token usage")
            if result.completion_tokens > item["max_tokens"]:
                raise ValueError("Completion usage exceeds max_tokens")
            if first_content is not None and result.completion_tokens == 0:
                raise ValueError("Received content with zero completion tokens")
        result.ok = True
    except (httpx.HTTPError, ValueError, TimeoutError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"[:500] if str(exc) else type(exc).__name__
    result.e2e_s = time.perf_counter() - start
    if first_content is not None:
        result.ttft_s = first_content - start
        if result.completion_tokens is not None and result.completion_tokens > 1:
            result.tpot_s = (last_content - first_content) / (result.completion_tokens - 1)
    return result


async def _snapshot(client, url: str) -> dict:
    try:
        response = await client.get(url)
        response.raise_for_status()
        return {"available": True, "data": response.json()}
    except (httpx.HTTPError, ValueError) as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"[:500]}


def _percentiles(values: list[float]) -> dict:
    values.sort()
    result = {}
    for percentile in (50, 95, 99):
        if values:
            index = (len(values) - 1) * percentile / 100
            lower, upper = math.floor(index), math.ceil(index)
            value = values[lower] + (values[upper] - values[lower]) * (index - lower)
        else:
            value = None
        result[f"p{percentile}"] = value
    return result


def _summary(results: list[RequestResult], wall: float) -> dict:
    successful = [result for result in results if result.ok]
    prompt_tokens = sum(result.prompt_tokens for result in successful)
    output_tokens = sum(result.completion_tokens for result in successful)
    return {
        "requests": len(results),
        "succeeded": len(successful),
        "failed": len(results) - len(successful),
        "successful_requests_per_second": len(successful) / wall,
        "wall_s": wall,
        "logical_prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "logical_prompt_tokens_per_second": prompt_tokens / wall,
        "output_tokens_per_second": output_tokens / wall,
        "latencies": {
            field: _percentiles([
                value for result in successful if (value := getattr(result, field)) is not None
            ])
            for field in ("ttft_s", "tpot_s", "e2e_s")
        },
    }


async def benchmark(
    items: list[dict],
    url: str,
    model: str,
    concurrency: int,
    timeout: float,
    transport=None,
) -> dict:
    if not items or concurrency < 1 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Nonempty workload, positive concurrency, and positive finite timeout required")
    chat_url, metrics_url = endpoints(url)
    active = min(concurrency, len(items))
    limits = httpx.Limits(max_connections=active, max_keepalive_connections=active)
    async with httpx.AsyncClient(transport=transport, timeout=min(10.0, timeout)) as metrics_client:
        before = await _snapshot(metrics_client, metrics_url)
        async with httpx.AsyncClient(transport=transport, limits=limits, timeout=timeout) as client:
            rows = iter(enumerate(items))
            results = [None] * len(items)

            async def worker():
                for index, item in rows:
                    results[index] = await _request(client, chat_url, model, item, timeout)

            start = time.perf_counter()
            await asyncio.gather(*(worker() for _ in range(active)))
            wall = time.perf_counter() - start
        after = await _snapshot(metrics_client, metrics_url)
    return {
        "summary": _summary(results, wall),
        "metrics_before": before,
        "metrics_after": after,
        "requests": [asdict(result) for result in results],
    }


def _client_environment() -> dict:
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "httpx": httpx.__version__,
    }
    try:
        from miniinfer.hardware import hardware_info

        environment.update(hardware_info())
    except (ImportError, OSError, RuntimeError) as exc:
        environment["hardware_error"] = str(exc)
    return environment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--cache-state", required=True, help="Label the server cache state at run start")
    parser.add_argument("--timeout", type=float, default=3600.0, help="HTTP timeout in seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        items, digest = load_workload(args.workload)
        report = asyncio.run(benchmark(items, args.url, args.model, args.concurrency, args.timeout))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report.update(
        dataset={"path": str(args.workload), "sha256": digest, "rows": len(items)},
        arguments={
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        client_environment=_client_environment(),
        warmup_requests=0,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {report['summary']['failed']} failed requests")
    return int(report["summary"]["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
