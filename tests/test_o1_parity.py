"""Full-weight mixed-length teacher-forced comparison, enabled on the connected GPU."""

import json
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.integration
@torch.inference_mode()
def test_o1_teacher_forced_logits():
    path = os.environ.get("MINIINFER_MODEL_PATH")
    if not path or not torch.cuda.is_available():
        pytest.skip("Requires the cached Qwen checkpoint and CUDA")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from miniinfer.chat import prompt_ids
    from miniinfer.model import QwenModel

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    reference = (
        AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    model = QwenModel.from_pretrained(path, "cuda", torch.float16)
    texts = [
        "Compute 143 minus 87.",
        "Explain why seasons change.",
        "Keep track of each quantity. " * 170 + "What is twelve times eleven?",
        "Translate the word ‘water’ into French.",
    ]
    prompts = [prompt_ids(tok, [{"role": "user", "content": s}]) for s in texts]
    lengths = torch.tensor(list(map(len, prompts)))
    width = int(lengths.max())
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts])
    slots = torch.tensor([3, 1, 4, 2])
    steps = 32
    caches = [model.allocate_cache(5, width + steps, decode_kv=mode) for mode in ("gather", "view")]
    logits = [model(ids, cache, slots, lengths * 0, lengths) for cache in caches]
    hf = [reference(torch.tensor([p], device="cuda"), use_cache=True) for p in prompts]
    report = {"prompt_lengths": lengths.tolist(), "steps": [], "first_hf_disagreement": None}
    for step in range(steps):
        expected = torch.stack([result.logits[0, -1] for result in hf])
        top = expected.float().topk(2)
        target = top.indices[:, 0]
        row = {
            "step": step,
            "gather_view_matches": int((logits[0].argmax(-1) == logits[1].argmax(-1)).sum()),
            "hf_matches": [int((x.argmax(-1) == target).sum()) for x in logits],
            "max_abs_vs_hf": [float((x.float() - expected.float()).abs().max()) for x in logits],
            "gather_view_max_abs": float((logits[0].float() - logits[1].float()).abs().max()),
        }
        report["steps"].append(row)
        different = (logits[1].argmax(-1) != target).nonzero().flatten().tolist()
        if different and report["first_hf_disagreement"] is None:
            i = different[0]
            report["first_hf_disagreement"] = {
                "step": step,
                "row": i,
                "hf_token": int(target[i]),
                "view_token": int(logits[1][i].argmax()),
                "hf_top2_gap": float(top.values[i, 0] - top.values[i, 1]),
            }
        if output := os.environ.get("O1_PARITY_REPORT"):
            Path(output).write_text(json.dumps(report, indent=2))
        torch.testing.assert_close(logits[0], logits[1], atol=0.08, rtol=0.02)
        assert row["gather_view_matches"] == len(texts)
        if step + 1 < steps:
            logits = [
                model(target[:, None], c, slots, lengths + step, torch.ones_like(lengths)) for c in caches
            ]
            hf = [
                reference(target[i : i + 1, None], past_key_values=result.past_key_values, use_cache=True)
                for i, result in enumerate(hf)
            ]
