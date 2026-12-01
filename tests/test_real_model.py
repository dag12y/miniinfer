"""Opt-in CUDA parity against a local Qwen2.5-1.5B-Instruct checkpoint."""

import json
import os
from pathlib import Path

import pytest
import torch

from miniinfer.model import ModelConfig, QwenModel


@pytest.mark.integration
@pytest.mark.gpu
def test_qwen_15b_instruct_greedy_parity():
    path = os.environ.get("MINIINFER_MODEL_PATH")
    if not path:
        pytest.skip("Set MINIINFER_MODEL_PATH to the local Qwen2.5-1.5B-Instruct snapshot")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = Path(path)
    assert path.is_dir(), f"Missing local checkpoint directory {path}"
    config = ModelConfig.from_pretrained(path)
    assert (config.hidden_size, config.num_hidden_layers, config.num_attention_heads) == (1536, 28, 12)
    transformers = pytest.importorskip("transformers")
    device = torch.device("cuda")
    dtype = torch.float16
    reference = (
        transformers.AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, local_files_only=True, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = QwenModel.from_pretrained(path, device=device, dtype=dtype)
    prompts = [
        [{"role": "user", "content": "Name the capital of France in one sentence."}],
        [{"role": "user", "content": "What is 4 + 8?"}],
    ]
    tokenized = [
        tokenizer.encode(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            add_special_tokens=False,
        )
        for messages in prompts
    ]
    lengths = torch.tensor([len(tokens) for tokens in tokenized])
    width = int(lengths.max())
    ids = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, tokens in enumerate(tokenized):
        ids[row, : len(tokens)] = torch.tensor(tokens)
    slots = torch.tensor([2, 0])
    new_tokens = 8
    cache = model.allocate_cache(3, width + new_tokens)
    logits = model(ids, cache, slots, torch.zeros_like(lengths), lengths)

    reference_logits = []
    reference_caches = []
    comparisons = []
    with torch.inference_mode():
        for tokens in tokenized:
            output = reference(torch.tensor([tokens], device=device), use_cache=True)
            reference_logits.append(output.logits[0, -1])
            reference_caches.append(output.past_key_values)
        for step in range(new_tokens):
            expected = torch.stack(reference_logits)
            tokens = logits.argmax(dim=-1)
            comparisons.append(
                {
                    "step": step,
                    "matched": int((tokens == expected.argmax(-1)).sum()),
                    "total": len(prompts),
                    "max_abs_logit_error": (logits.float() - expected.float()).abs().max().item(),
                }
            )
            if report_path := os.environ.get("MINIINFER_PARITY_REPORT"):
                matched = sum(row["matched"] for row in comparisons)
                total = sum(row["total"] for row in comparisons)
                Path(report_path).write_text(
                    json.dumps({"steps": comparisons, "agreement": matched / total})
                )
            torch.testing.assert_close(logits, expected, atol=0.08, rtol=0.02)
            assert tokens.tolist() == expected.argmax(dim=-1).tolist()
            if step == new_tokens - 1:
                break
            logits = model(tokens[:, None], cache, slots, lengths + step, torch.ones_like(lengths))
            for row, token in enumerate(tokens):
                output = reference(
                    token.reshape(1, 1), past_key_values=reference_caches[row], use_cache=True
                )
                reference_logits[row] = output.logits[0, -1]
                reference_caches[row] = output.past_key_values
