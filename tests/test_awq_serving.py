"""Whole-engine packed checkpoint exercise, including cancellation and natural prefix reuse."""
import json
import os

import pytest
import torch


@pytest.mark.gpu
@torch.inference_mode()
def test_packed_engine_matches_eager_and_uses_requested_backend():
    path = os.environ.get("MINIINFER_AWQ_MODEL")
    if not path or not torch.cuda.is_available():
        pytest.skip("Requires the packed checkpoint on SM75")
    from miniinfer.chat import load_tokenizer, prompt_ids, stop_ids
    from miniinfer.engine import Engine, EngineConfig

    config = json.loads(os.environ["MINIINFER_FINAL_OPTIONS"])
    tok = load_tokenizer(path)
    common = "Count the following items carefully. " * 15
    prompts = [prompt_ids(tok, [{"role": "user", "content": common + suffix}])
               for suffix in ("Two pencils.", "Three pens.")]
    outputs = []
    for graphs in (False, config.get("cuda_graphs", False)):
        runtime = Engine.from_pretrained(path, config=EngineConfig(
            **(config | {"cuda_graphs": graphs}), block_size=8, max_context=256, max_batch_size=4,
            prefix_capacity=128))
        eos = stop_ids(path, tok)
        runtime.submit("cancelled", prompts[0], 12, eos)
        runtime.step()
        assert runtime.cancel("cancelled")
        outputs.append(runtime.generate(prompts, 8, eos))
        assert runtime.metrics()["prefix_hits"] and all(outputs[-1])
        if graphs:
            assert runtime.graphs.replays > 0 and runtime.graphs.failed is None
        del runtime
    assert outputs[0] == outputs[1]
