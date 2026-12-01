"""Hugging Face reference generation for an isolated correctness experiment."""
import torch


@torch.inference_mode()
def reference_tokens(model_dir, prompt_ids, max_new_tokens, device="cuda:0"):
    from transformers import AutoModelForCausalLM

    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, torch_dtype=dtype)
    model.to(device).eval()
    ids = torch.tensor([prompt_ids], device=device)
    output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                            do_sample=False)
    return output[0, ids.shape[1]:].tolist()
