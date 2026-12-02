import asyncio
import json
import os
from dataclasses import asdict, replace

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import PreTrainedTokenizerFast

from miniinfer import replicas
from miniinfer.engine import EngineConfig
from miniinfer.model import ModelConfig, ModelOptions, QwenModel
from miniinfer.replicas import GenerationRequest, ReplicaBusy, ReplicaPool, WorkerUnavailable
from miniinfer.serving import create_app


@pytest.fixture
def engine_config():
    return EngineConfig(
        max_batch_size=2, max_context=24, prefill_budget=8, prefix_capacity=8, block_size=4
    )


@pytest.fixture
def tiny_chat_model(tmp_path):
    words = ["<unk>", "<eos>", "u", "a", "r", "<stop>", "h"]
    token_ids = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(BPE(vocab=token_ids, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template=(
            "{% for message in messages %}{{ message.role[0] }}{{ message.content[0] }}"
            "{% endfor %}{% if add_generation_prompt %}r{% endif %}"
        ),
    )
    tokenizer.save_pretrained(tmp_path)
    backend.model.save(str(tmp_path))
    config = ModelConfig(
        vocab_size=len(words),
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "eos_token_id": 1, **asdict(config)}), encoding="utf-8"
    )
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [1, 5]}), encoding="utf-8"
    )
    model = QwenModel(config)

    def save_model(output_token):
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.fill_(1 if name.endswith("norm.weight") else 0)
            model.model.embed_tokens.weight[:, 0] = 1
            model.lm_head.weight[output_token, 0] = 1
        save_file(model.state_dict(), tmp_path / "model.safetensors")

    save_model(token_ids["a"])
    return tmp_path, save_model


def _chat():
    return {
        "model": "tiny-chat",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.0,
        "max_tokens": 3,
    }


def test_chat_and_streaming_against_real_worker(tiny_chat_model, engine_config):
    model_dir, _ = tiny_chat_model
    app = create_app(model_dir, ["cpu"], engine_config, model_name="tiny-chat")
    url = "/v1/chat/completions"
    with TestClient(app) as client:
        assert client.get("/v1/models").json()["data"][0]["id"] == "tiny-chat"
        assert client.get("/ready").json() == {"ready": True}
        status = client.get("/health").json()
        assert status["status"] == "ok"
        assert status["replicas"][0]["pid"] != os.getpid()

        response = client.post(url, json=_chat())
        assert response.status_code == 200, response.text
        assert response.json()["choices"] == [{
            "index": 0,
            "message": {"role": "assistant", "content": "aaa"},
            "finish_reason": "length",
        }]
        usage = {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}
        assert response.json()["usage"] == usage

        payload = {**_chat(), "stream": True, "stream_options": {"include_usage": True}}
        with client.stream("POST", url, json=payload) as response:
            assert response.status_code == 200
            lines = [line.removeprefix("data: ") for line in response.iter_lines() if line]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(line) for line in lines[:-1]]
        assert "".join(
            choice["delta"].get("content", "") for chunk in chunks for choice in chunk["choices"]
        ) == "aaa"
        assert chunks[-2]["choices"][0]["finish_reason"] == "length"
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == usage

        assert client.post(url, json={**_chat(), "max_tokens": 99}).status_code == 400
        assert client.post(url, json={**_chat(), "temperature": 0.5}).status_code == 400
        assert client.post(url, json={**_chat(), "top_p": 0.5}).status_code == 400
        assert client.post(url, json={**_chat(), "top_k": 4}).status_code == 400
        assert client.post(url, json={**_chat(), "messages": []}).status_code == 400
        override = {"chat_template_kwargs": {"chat_template": "alternate template"}}
        assert client.post(url, json={**_chat(), **override}).status_code == 400
        assert client.post(url, json={**_chat(), "tokenizer": "alternate"}).status_code == 400
        assert client.post(url, json={**_chat(), "model": "missing"}).status_code == 404
        assert client.get("/metrics").json()["replicas"][0]["pending"] == 0
    assert not app.state.pool.status()[0]["ready"]


@pytest.mark.parametrize("options", [
    ModelOptions(),
    ModelOptions(fused_norm=True, fused_qkv=True, fused_mlp=True),
])
def test_serving_matches_with_decode_graphs(tiny_chat_model, engine_config, options):
    """The worker loads fused weights from disk and replays decode graphs eagerly."""
    model_dir, _ = tiny_chat_model

    def answers(config):
        app = create_app(model_dir, ["cpu"], config, model_name="tiny-chat")
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json=_chat())
            assert response.status_code == 200, response.text
            body = response.json()
            return body["choices"], body["usage"]

    plain = answers(replace(engine_config, decode_kv="view"))
    graphed = answers(
        replace(
            engine_config,
            decode_kv="view",
            cuda_graphs=True,
            fused_norm=options.fused_norm,
            fused_qkv=options.fused_qkv,
            fused_mlp=options.fused_mlp,
        )
    )
    assert graphed == plain


def test_generation_config_stop_token_is_counted_without_text(tiny_chat_model, engine_config, monkeypatch):
    monkeypatch.setenv("MINIINFER_TOKEN_AUDIT", "1")
    model_dir, save_model = tiny_chat_model
    save_model(5)
    app = create_app(model_dir, ["cpu"], engine_config, model_name="tiny-chat")
    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", json=_chat())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["choices"][0]["message"]["content"] == ""
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 1
        metrics = client.get("/metrics").json()["replicas"][0]
        (entry,) = metrics["token_audit"]
        assert metrics["raw_token_audit"] == [[*entry[:2], [5]]]
        assert entry[-1] == replicas._token_digest([5])


def _controlled_worker(model_dir, device, config, incoming, outgoing):
    outstanding = set()
    outgoing.send(("ready", None, None))
    while True:
        command, request_id, payload = incoming.get()
        if command == "stop":
            outgoing.send(("stopped", None, None))
            return
        if command == "generate":
            if payload.messages[0]["content"] == "crash":
                os._exit(4)
            outstanding.add(request_id)
            outgoing.send(("accepted", request_id, 3))
        elif command == "cancel":
            outstanding.discard(request_id)
            outgoing.send(("cancelled", request_id, None))
        elif command == "metrics":
            outgoing.send(("metrics", request_id, {"outstanding": len(outstanding)}))


def test_pool_balances_cancels_and_detects_dead_worker(monkeypatch, engine_config, tmp_path):
    monkeypatch.setattr(replicas, "_work", _controlled_worker)

    async def scenario():
        config = replace(engine_config, max_queue=2)
        pool = ReplicaPool(str(tmp_path), ["cpu", "cpu"], config)
        await pool.start()
        try:
            items = [pool.submit(GenerationRequest(
                str(index), [{"role": "user", "content": "wait"}], 3
            )) for index in range(4)]
            assert [item.replica_index for item in items] == [0, 1, 0, 1]
            assert await asyncio.gather(*(item.admission for item in items)) == [3, 3, 3, 3]
            assert len({replica["pid"] for replica in pool.status()}) == 2

            with pytest.raises(ReplicaBusy, match="full"):
                pool.submit(GenerationRequest("overflow", [{"role": "user", "content": "wait"}], 3))
            pool.cancel("0")
            assert [replica["outstanding"] for replica in await pool.metrics()] == [1, 2]

            crash = pool.submit(GenerationRequest("crash", [{"role": "user", "content": "crash"}], 3))
            assert crash.replica_index == 0
            with pytest.raises(WorkerUnavailable, match="exited"):
                await crash.admission
            assert isinstance(await items[2].events.get(), WorkerUnavailable)
            assert [replica["ready"] for replica in pool.status()] == [False, True]
            pool.cancel("1")
            assert (await pool.metrics())[1]["outstanding"] == 1
            survivor = pool.submit(GenerationRequest("ok", [{"role": "user", "content": "wait"}], 3))
            assert survivor.replica_index == 1
            assert await survivor.admission == 3
        finally:
            await pool.close()

    asyncio.run(asyncio.wait_for(scenario(), timeout=30))


def test_disconnected_stream_cancels_worker_job(monkeypatch, engine_config, tmp_path):
    monkeypatch.setattr(replicas, "_work", _controlled_worker)
    app = create_app(tmp_path, ["cpu"], engine_config, model_name="tiny-chat")

    async def scenario():
        async with app.router.lifespan_context(app):
            messages = asyncio.Queue()
            messages.put_nowait({
                "type": "http.request",
                "body": json.dumps({**_chat(), "stream": True}).encode(),
            })
            statuses = []

            async def send(message):
                if message["type"] == "http.response.start":
                    statuses.append(message["status"])
                    messages.put_nowait({"type": "http.disconnect"})

            await app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0", "spec_version": "2.3"},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": "/v1/chat/completions",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                    "server": ("test", 80),
                },
                messages.get,
                send,
            )
            assert statuses == [200]
            metrics, = await app.state.pool.metrics()
            assert metrics["outstanding"] == metrics["pending"] == 0

    asyncio.run(asyncio.wait_for(scenario(), timeout=20))


def test_device_configuration_rejects_duplicate_cuda_and_unknown_devices(engine_config):
    with pytest.raises(ValueError, match="Duplicate replica"):
        ReplicaPool("/fixture", ["cuda", "cuda:0"], engine_config)
    with pytest.raises(ValueError, match="Unsupported"):
        ReplicaPool("/fixture", ["meta"], engine_config)
    assert ReplicaPool("/fixture", ["cuda", "cuda:1"], engine_config).devices == ("cuda:0", "cuda:1")


def test_public_text_generation_uses_checkpoint_stop_ids(tiny_chat_model, engine_config):
    from miniinfer import generate_text

    path, save_model = tiny_chat_model
    assert generate_text(path, "hello", 3, "cpu", engine_config) == "aaa"
    save_model(5)
    assert generate_text(path, "hello", 3, "cpu", engine_config) == ""
