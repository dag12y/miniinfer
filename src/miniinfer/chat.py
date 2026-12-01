"""Checkpoint-defined tokenization, stopping and one-shot text generation."""

import json
from pathlib import Path

from .engine import Engine, EngineConfig


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)


def prompt_ids(tokenizer, messages):
    # The competition baseline renders first, then uses normal tokenizer defaults.
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text)["input_ids"]


def stop_ids(model_dir: str, tokenizer) -> tuple[int, ...]:
    for file in ("generation_config.json", "config.json"):
        path = Path(model_dir) / file
        if path.is_file():
            eos = json.loads(path.read_text(encoding="utf-8")).get("eos_token_id")
            if eos is not None:
                return (eos,) if isinstance(eos, int) else tuple(eos)
    eos = tokenizer.eos_token_id
    return () if eos is None else (eos,)


def generate_text(model_dir, prompt, max_new_tokens=64, device="cuda:0", config=None):
    tokenizer = load_tokenizer(model_dir)
    tokens = prompt_ids(tokenizer, [{"role": "user", "content": prompt}])
    engine = Engine.from_pretrained(model_dir, device, config or EngineConfig(max_batch_size=1))
    eos = stop_ids(model_dir, tokenizer)
    (ids,) = engine.generate([tokens], max_new_tokens, eos)
    if ids and ids[-1] in eos:
        ids.pop()
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
