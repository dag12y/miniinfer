import json
from dataclasses import asdict

import pytest
import torch
from safetensors.torch import save_file

import miniinfer.model as model_module
from miniinfer.model import ModelConfig, ModelOptions, QwenModel


def test_padded_vocab_projection_matches_single_row_multistep_decode():
    torch.manual_seed(31)
    config = ModelConfig(97, 48, 96, 2, 6, 2, 64)
    eager, padded = QwenModel(config).eval(), QwenModel(config, ModelOptions(pad_head=True)).eval()
    for name, parameter in eager.named_parameters():
        dict(padded.named_parameters())[name].data.copy_(parameter)
    prompt = torch.tensor([[7, 11, 13]])
    left, right = eager.allocate_cache(1, 32), padded.allocate_cache(1, 32)
    row = torch.tensor([0])
    eager(prompt, left, row, torch.tensor([0]), torch.tensor([3]))
    padded(prompt, right, row, torch.tensor([0]), torch.tensor([3]))
    for step, token in enumerate((19, 23, 29), start=3):
        actuals = []
        for model, cache in ((eager, left), (padded, right)):
            logits = torch.empty(1, config.vocab_size)
            output = torch.empty(1, dtype=torch.long)
            model.decode_static(torch.tensor([token]), cache, row, torch.tensor([step]),
                                step + 1, output, logits=logits)
            actuals.append(logits)
        torch.testing.assert_close(actuals[1], actuals[0], atol=1e-6, rtol=1e-5)
        assert actuals[1].argmax(-1).tolist() == actuals[0].argmax(-1).tolist()

    eager_cache, padded_cache = eager.allocate_cache(1, 32), padded.allocate_cache(1, 32)
    eager(prompt, eager_cache, row, torch.tensor([0]), torch.tensor([3]))
    padded(prompt, padded_cache, row, torch.tensor([0]), torch.tensor([3]))
    for step, token in enumerate((19, 23, 29), start=3):
        expected = eager(torch.tensor([[token]]), eager_cache, row, torch.tensor([step]), torch.tensor([1]))
        actual = padded(torch.tensor([[token]]), padded_cache, row, torch.tensor([step]), torch.tensor([1]))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.fixture
def reference_model():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen2Config(
        vocab_size=79,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=24,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        return transformers.Qwen2ForCausalLM(config).eval()


def _last_logits(model, sequences):
    with torch.inference_mode():
        return torch.stack(
            [
                model(torch.tensor([sequence], device=model.device), use_cache=False).logits[0, -1]
                for sequence in sequences
            ]
        )


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_prefill_and_mixed_cache_offsets(reference_model, tmp_path, monkeypatch, chunked, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = torch.float16 if device == "cuda" else torch.float32
    atol, rtol = (8e-4, 5e-3) if device == "cuda" else (1e-6, 1e-5)
    if chunked:
        monkeypatch.setattr(model_module, "_MAX_MASKED_ATTENTION_SCORES", 1)
        monkeypatch.setattr(model_module, "_MAX_CAUSAL_ATTENTION_SCORES", 1)
    reference_model.save_pretrained(tmp_path)
    model = QwenModel.from_pretrained(tmp_path, device=device, dtype=dtype)
    reference_model.to(device=device, dtype=dtype)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    cache = model.allocate_cache(slots=4, capacity=12)
    assert cache.keys.shape == cache.values.shape == (2, 4, 2, 12, 4)
    assert cache.keys.is_contiguous() and cache.values.is_contiguous()

    # Leave a longer former request in the reused slot to expose stale-cache reads.
    model(
        torch.tensor([[14, 15, 16, 17, 18, 19]]),
        cache, torch.tensor([3]), torch.tensor([0]), torch.tensor([6]),
    )
    stale_keys = cache.keys[:, 3, :, 2:].clone()
    stale_values = cache.values[:, 3, :, 2:].clone()
    sequences = [[2, 3, 5, 7], [11, 13]]
    logits = model(
        torch.tensor([[2, 3, 5, 7], [11, 13, -1, -1]]),
        cache, torch.tensor([1, 3]), torch.tensor([0, 0]), torch.tensor([4, 2]),
    )
    torch.testing.assert_close(logits, _last_logits(reference_model, sequences), atol=atol, rtol=rtol)
    torch.testing.assert_close(cache.keys[:, 3, :, 2:], stale_keys, atol=0, rtol=0)
    torch.testing.assert_close(cache.values[:, 3, :, 2:], stale_values, atol=0, rtol=0)

    logits = model(
        torch.tensor([[17, 19, 23], [29, -1, -1], [31, 37, -1]]),
        cache, torch.tensor([1, 3, 0]), torch.tensor([4, 2, 0]), torch.tensor([3, 1, 2]),
    )
    expected = _last_logits(reference_model, [sequences[0] + [17, 19, 23], sequences[1] + [29], [31, 37]])
    torch.testing.assert_close(logits, expected, atol=atol, rtol=rtol)
    assert torch.count_nonzero(cache.keys[:, 2]) == 0
    assert torch.count_nonzero(cache.values[:, 2]) == 0


def _assert_greedy_parity(model, reference, atol, rtol):
    prompts = [[2, 3, 5, 7], [11, 13], [17, 19, 23]]
    slots = torch.tensor([4, 2, 0], device=model.device)
    lengths = torch.tensor([len(prompt) for prompt in prompts], device=model.device)
    ids = torch.tensor([[2, 3, 5, 7], [11, 13, 0, 0], [17, 19, 23, 0]], device=model.device)
    cache = model.allocate_cache(slots=5, capacity=12)
    logits = model(ids, cache, slots, torch.zeros_like(lengths), lengths)
    sequences = [prompt.copy() for prompt in prompts]
    for step in range(5):
        expected = _last_logits(reference, sequences)
        torch.testing.assert_close(logits, expected, atol=atol, rtol=rtol)
        next_tokens = logits.argmax(dim=-1)
        assert next_tokens.tolist() == expected.argmax(dim=-1).tolist()
        for sequence, token in zip(sequences, next_tokens.tolist()):
            sequence.append(token)
        logits = model(next_tokens[:, None], cache, slots, lengths + step, torch.ones_like(lengths))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_greedy_decode_matches_transformers(reference_model, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = torch.float16 if device == "cuda" else torch.float32
    atol, rtol = (8e-4, 5e-3) if device == "cuda" else (1e-6, 1e-5)
    reference_model.save_pretrained(tmp_path)
    model = QwenModel.from_pretrained(tmp_path, device=device, dtype=dtype)
    assert model.allocate_cache(1, 4).keys.dtype == dtype
    _assert_greedy_parity(model, reference_model.to(device=device, dtype=dtype), atol, rtol)


def test_sharded_untied_checkpoint(reference_model, tmp_path):
    reference_model.config.tie_word_embeddings = False
    untied_weight = reference_model.lm_head.weight.detach().clone() * 1.25
    reference_model.lm_head.weight = torch.nn.Parameter(untied_weight)
    reference_model.save_pretrained(tmp_path, max_shard_size="1KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()
    shard = next(tmp_path.glob("model-*.safetensors"))
    blob = tmp_path.parent / "shard_blob"
    shard.rename(blob)
    shard.symlink_to(blob)
    model = QwenModel.from_pretrained(tmp_path)
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    assert model.config.rope_theta == 1_000_000.0
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, reference_model.state_dict()[name], atol=0, rtol=0)


def test_context_bounds_and_missing_checkpoint_weights(tmp_path):
    config = ModelConfig(
        vocab_size=7, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4,
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", **asdict(config)}))
    save_file({"model.embed_tokens.weight": torch.zeros(7, 8)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Missing checkpoint tensors"):
        QwenModel.from_pretrained(tmp_path)

    model = QwenModel(config)
    with pytest.raises(ValueError, match="capacity"):
        model.allocate_cache(1, 5)
    cache = model.allocate_cache(1, 4)
    ids, slots = torch.tensor([[1, 2, 3, 4]]), torch.tensor([0])
    assert model(ids, cache, slots, torch.tensor([0]), torch.tensor([4])).shape == (1, 7)
    with pytest.raises(ValueError, match="context capacity"):
        model(ids[:, :1], cache, slots, torch.tensor([4]), torch.tensor([1]))


@pytest.mark.parametrize("shard", ["../outside.safetensors", "/outside.safetensors"])
def test_checkpoint_index_rejects_paths_outside_snapshot(tmp_path, shard):
    config = ModelConfig(
        vocab_size=7, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4,
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2", **asdict(config)}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": shard}})
    )
    with pytest.raises(ValueError, match="Invalid checkpoint shard filename"):
        QwenModel.from_pretrained(tmp_path)
