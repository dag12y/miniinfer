import asyncio
import hashlib
import json
import math

import httpx

from scripts import bench_http


def _item(identifier):
    return {"id": identifier, "messages": [{"role": "user", "content": identifier}], "max_tokens": 3}


def _event(content):
    payload = json.dumps(content) if isinstance(content, dict) else content
    return f"data: {payload}\n\n".encode()


def _choice(content=None, finish=None):
    return {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}]}


def _usage(prompt=4, completion=2, total=6):
    return {
        "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total},
    }


class _Stream(httpx.AsyncByteStream):
    def __init__(self, events, on_close):
        self.events = events
        self.on_close = on_close

    async def __aiter__(self):
        for event in self.events:
            await asyncio.sleep(0.001)
            yield _event(event)

    async def aclose(self):
        self.on_close()


def test_benchmark_retains_results_and_bounds_concurrency():
    active = peak = 0
    request_count = 0

    def end_stream():
        nonlocal active
        active -= 1

    async def server(request):
        nonlocal active, peak, request_count
        if request.url.path == "/prefix/metrics":
            return httpx.Response(200, json={"replicas": [{"submitted": request_count}]})
        assert request.url.path == "/prefix/v1/chat/completions"
        assert request.method == "POST"
        payload = json.loads(request.content)
        assert payload["temperature"] == 0 and payload["stream"]
        assert payload["stream_options"]["include_usage"]
        request_count += 1
        identifier = payload["messages"][0]["content"]
        if identifier == "unavailable":
            return httpx.Response(503, json={"error": {"message": "worker unavailable"}})
        active += 1
        peak = max(peak, active)
        events = [_choice(finish="stop"), _usage(completion=1, total=5), "[DONE]"]
        if identifier == "answer":
            events = [_choice(""), _choice("a"), _choice("b"), _choice(finish="length"), _usage(), "[DONE]"]
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=_Stream(events, end_stream)
        )

    results = asyncio.run(bench_http.benchmark(
        [_item("answer"), _item("unavailable"), _item("empty")],
        "http://test/prefix/v1/chat/completions",
        "m",
        concurrency=2,
        timeout=2,
        transport=httpx.MockTransport(server),
    ))
    assert peak == 2
    assert results["metrics_before"]["data"]["replicas"][0]["submitted"] == 0
    assert results["metrics_after"]["data"]["replicas"][0]["submitted"] == 3
    normal, failure, empty = results["requests"]
    assert normal["id"] == "answer"
    assert normal["ok"] and normal["finish_reason"] == "length"
    assert 0 < normal["ttft_s"] < normal["e2e_s"]
    assert normal["tpot_s"] > 0
    assert not failure["ok"] and failure["status_code"] == 503 and "worker unavailable" in failure["error"]
    assert empty["ok"] and empty["ttft_s"] is None and empty["tpot_s"] is None
    summary = results["summary"]
    assert summary["succeeded"] == 2 and summary["failed"] == 1
    assert summary["output_tokens"] == 3 and summary["logical_prompt_tokens"] == 8
    assert math.isclose(summary["output_tokens_per_second"] * summary["wall_s"], 3)
    assert summary["latencies"]["ttft_s"] == dict.fromkeys(("p50", "p95", "p99"), normal["ttft_s"])


def test_benchmark_validates_terminal_events_and_usage():
    responses = {
        "missing_done": [_choice(finish="stop"), _usage()],
        "missing_finish": [_choice("a"), "[DONE]"],
        "missing_usage": [_choice(finish="stop"), "[DONE]"],
        "bad_usage": [_choice(finish="stop"), _usage(total=9), "[DONE]"],
        "too_many_tokens": [_choice(finish="length"), _usage(completion=4, total=8), "[DONE]"],
        "server_error": [{"error": {"message": "replica died"}}, "[DONE]"],
    }

    def server(request):
        if request.url.path == "/metrics":
            return httpx.Response(404)
        identifier = json.loads(request.content)["messages"][0]["content"]
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"},
            content=b"".join(_event(event) for event in responses[identifier]),
        )

    result = asyncio.run(bench_http.benchmark(
        [_item(key) for key in responses], "http://test", "m", 2, 2, httpx.MockTransport(server)
    ))
    assert result["summary"]["failed"] == len(responses)
    assert result["summary"]["latencies"]["ttft_s"] == dict.fromkeys(("p50", "p95", "p99"))
    assert not result["metrics_before"]["available"] and not result["metrics_after"]["available"]
    failures = {row["id"]: row["error"] for row in result["requests"]}
    assert "finish reason" in failures["missing_done"]
    assert "finish reason" in failures["missing_finish"]
    assert "token usage" in failures["missing_usage"]
    assert "total_tokens" in failures["bad_usage"]
    assert "max_tokens" in failures["too_many_tokens"]
    assert "replica died" in failures["server_error"]


def test_cli_records_dataset_and_failure_exit_status(tmp_path, monkeypatch):
    dataset = tmp_path / "workload.jsonl"
    raw = (json.dumps(_item("a")) + "\n\n").encode()
    dataset.write_bytes(raw)
    output = tmp_path / "nested" / "benchmark.json"

    async def benchmark(items, url, model, concurrency, timeout):
        assert items == [_item("a")]
        assert (url, model, concurrency, timeout) == ("http://test", "model", 3, 25)
        return {"summary": {"failed": 1}}

    monkeypatch.setattr(bench_http, "benchmark", benchmark)
    monkeypatch.setattr(bench_http, "_client_environment", lambda: {"python": "test"})
    exit_code = bench_http.main([
        "--workload", str(dataset), "--url", "http://test", "--model", "model",
        "--concurrency", "3", "--cache-state", "fresh", "--timeout", "25", "--output", str(output),
    ])
    assert exit_code == 1
    result = json.loads(output.read_text())
    assert result["dataset"] == {"path": str(dataset), "sha256": hashlib.sha256(raw).hexdigest(), "rows": 1}
    assert result["arguments"]["cache_state"] == "fresh"
    assert result["warmup_requests"] == 0
    assert result["client_environment"] == {"python": "test"}
