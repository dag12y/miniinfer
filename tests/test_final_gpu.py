"""Real T4 candidate gates covering logits and online request state."""

import json
import os
from pathlib import Path

import pytest
import torch


def _token_audit(logits, hf, control, prompt):
    records = []
    for step, (candidate, teacher, baseline) in enumerate(zip(logits, hf, control, strict=True)):
        record = {"step": step, "position": len(prompt) + step - 1,
                  "input_id": prompt[-1] if step == 0 else int(hf[step - 1].argmax())}
        for name, scores in (("candidate", candidate), ("hf", teacher), ("control", baseline)):
            values, indices = scores.float().topk(2)
            record[name] = {"token_id": int(scores.argmax()), "top2_ids": indices.tolist(),
                            "top2_logits": values.tolist(), "margin": float(values[0] - values[1])}
        record["hf_max_abs_delta"] = float((candidate.float() - teacher.float()).abs().max())
        record["control_max_abs_delta"] = float((candidate.float() - baseline.float()).abs().max())
        records.append(record)
    return records


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_candidate_on_pinned_checkpoint():
    path = os.environ.get("MINIINFER_FINAL_MODEL")
    if not path or not torch.cuda.is_available():
        pytest.skip("Requires the final suite and CUDA")

    from transformers import AutoModelForCausalLM

    from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
    from miniinfer.engine import Engine, EngineConfig

    options = json.loads(os.environ["MINIINFER_FINAL_OPTIONS"])
    options.setdefault("decode_kv", "view")
    config = EngineConfig(max_batch_size=4, max_context=1280, graph_keep_logits=True, **options)
    tokenizer = load_tokenizer(path)
    messages = [
        [{"role": "user", "content": f"Compute {n} minus 17. Show your reasoning."}]
        for n in (148, 337)
    ]
    prompts = [prompt_ids(tokenizer, m) for m in messages]
    assert prompts == [tokenizer.apply_chat_template(m, tokenize=True, add_generation_prompt=True,
                                                     return_dict=False) for m in messages]
    ref = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16,
                                               attn_implementation="sdpa", local_files_only=True)
    ref = ref.to("cuda").eval()
    eos = stop_ids(path, tokenizer)
    hf_eos = ref.generation_config.eos_token_id
    assert set(eos) == ({hf_eos} if isinstance(hf_eos, int) else set(hf_eos))
    ids = torch.tensor([prompts[0]], device="cuda")
    out = ref(ids, use_cache=True)
    targets, hf_logits = [], []
    for _ in range(12):
        logits = out.logits[:, -1]
        hf_logits.append(logits.cpu())
        token = logits.argmax(-1).unsqueeze(1)
        targets.append(token.item())
        out = ref(token, past_key_values=out.past_key_values, use_cache=True)
    del ref, out
    torch.cuda.empty_cache()

    engine = Engine.from_pretrained(path, config=config)
    cache = engine.cache
    model = engine.model
    start = torch.zeros(1, dtype=torch.long, device="cuda")
    logits = model(ids, cache, start, start, torch.full_like(start, ids.numel()))
    compared = [logits.cpu()]
    for i, token in enumerate(targets[:-1]):
        position = ids.numel() + i
        if engine.graphs:
            result = engine.graphs.decode([0] + [engine.pad_slot] * 4, [position] + [0] * 4,
                                          [token] + [0] * 4)
            if result is not None:
                compared.append(engine.graphs.last_logits[:1].cpu())
                continue
            assert engine.graphs.failed is None
        logits = model(torch.tensor([[token]], device="cuda"), cache, start,
                       torch.full_like(start, position), torch.ones_like(start))
        compared.append(logits.cpu())

    # Test naturally publishing, restoring and extending a shared prefix while
    # a different request decodes, then cancel it and reuse the released slot.
    shared = (prompts[0][:-5] + tokenizer(" Count the examples." * 500)["input_ids"])[:1100]
    assert len(shared) == 1100
    first = shared + tokenizer(" Now add them.")["input_ids"] + prompts[0][-5:]
    second = shared + tokenizer(" Now subtract them.")["input_ids"] + prompts[1][-5:]
    assert first != second
    engine.submit("first", first, 20)
    while not (initial := engine.step()):
        assert engine.has_work
    assert initial[0].finish_reason is None
    chunk = min(config.prefill_budget, config.prefill_chunk_size or config.prefill_budget)
    first_prefill_calls = engine.metrics()["prefill_batches"]
    assert first_prefill_calls == (len(first) + chunk - 1) // chunk
    engine.submit("second", second, 12, eos)
    overlap = engine.step()
    assert engine.cancel("first")
    engine.submit("reuse", prompts[0], 12, eos)
    sequences = {"second": [e.token_id for e in overlap if e.request_id == "second"], "reuse": []}
    while engine.has_work:
        for event in engine.step():
            sequences[event.request_id].append(event.token_id)
    assert engine.metrics()["prefix_hits"] >= 1
    assert engine.metrics()["batch_utilization"] > 0
    assert all(sequences.values())
    token = sequences["reuse"][0]
    engine.submit("stop", prompts[0], 12, (token,))
    while not (stopped := engine.step()):
        assert engine.has_work
    assert stopped[0].finish_reason == "stop" and not engine.has_work

    logits = torch.cat(compared)
    hf = torch.cat(hf_logits)
    target = Path(os.environ["MINIINFER_FINAL_GATE"])
    control = Path(os.environ["MINIINFER_FINAL_CONTROL"])
    if target == control:
        torch.save(logits, target)
        expected = logits
    else:
        expected = torch.load(control, weights_only=True)
    audit = _token_audit(logits, hf, expected, prompts[0])
    report = {"hf_top1_matches": int((logits.argmax(-1) == hf.argmax(-1)).sum()),
              "control_top1_matches": int((logits.argmax(-1) == expected.argmax(-1)).sum()),
              "teacher_forced_tokens": len(targets), "sequences": sequences,
              "hf_max_abs_logit_delta": float((logits.float() - hf.float()).abs().max()),
              "control_max_abs_logit_delta": float((logits.float() - expected.float()).abs().max()),
              "prompt_ids": prompts[0], "steps": audit, "first_prefill_calls": first_prefill_calls,
              "first_prompt_tokens": len(first),
              "first_mismatch": {
                  name: next((s["step"] for s in audit if s["candidate"]["token_id"] != s[name]["token_id"]),
                             None)
                  for name in ("hf", "control")
              },
              "metrics": engine.metrics()}
    target.with_suffix(".json").write_text(json.dumps(report, indent=2))
    for reference in (hf, expected):
        torch.testing.assert_close(logits, reference, atol=0.15, rtol=0.025)
        mismatched = logits.argmax(-1) != reference.argmax(-1)
        top = reference.float().topk(2).values
        assert (top[mismatched, 0] - top[mismatched, 1] <= 0.08).all(), report
        assert mismatched.sum() <= 1, report
    if target != control:
        baseline = json.loads(control.with_suffix(".json").read_text())["sequences"]
        for name, tokens in sequences.items():
            # One late divergence is recorded and left to the whole-dev gate.
            assert tokens[:8] == baseline[name][:8], report
    if engine.graphs:
        assert engine.graphs.replays > 0 and engine.graphs.failed is None
