# MiniInfer

MiniInfer is a GPU-first greedy inference engine for Qwen2.5-1.5B-Instruct. Each GPU runs an independent FP16 replica with its own request scheduler and KV cache. The first hardware target is Kaggle's pair of Tesla T4s. The development build supports contiguous KV and a paged PyTorch reference backend.

The dual-T4 FP16 fallback, `stable-t4-654.5`, measured 654.5 output tok/s and 1.170 s p99 TTFT in the original submission harness. Start with the [experiment results and handoff](docs/reports/experiment-results.md) for run history, candidate outcomes, and evidence locations.

## Local development

Use Python 3.12. The commands below install the CPU wheel for fixture testing.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e '.[serve,dev,bench]' 'transformers==4.57.6'
.venv/bin/miniinfer hardware
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

To run a tiny generation without downloading weights, use the public API in the installed environment.

```python
import torch
from miniinfer import Engine, EngineConfig
from miniinfer.model import ModelConfig, QwenModel

torch.manual_seed(42)
model = QwenModel(ModelConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                              num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, max_position_embeddings=32))
engine = Engine(model, EngineConfig(max_context=32, max_batch_size=2,
                                    block_size=2, prefix_capacity=8))
print(engine.generate([[1, 2, 3], [1, 2, 4]], max_new_tokens=3))
```

## GPU execution

Use a CUDA-enabled PyTorch build with SM 7.5 support. The Kaggle notebook uses the image's PyTorch, installs MiniInfer, and records actual package versions. With a local snapshot path on the GPU machine, the CLI accepts the following commands.

```bash
miniinfer generate --model-dir "$MODEL_DIR" --device cuda:0 --prompt 'What causes rain?' --max-tokens 32
miniinfer serve --model-dir "$MODEL_DIR" --devices cuda:0,cuda:1 --port 8000
```

The server listens on loopback. It accepts greedy text chat at `/v1/chat/completions`, including SSE and final usage. It exposes `/v1/models`, `/health`, `/ready`, and JSON `/metrics`. Select `--kv-backend paged` for reference experiments. The default is `contiguous`.

The public Python entry points are `Engine.from_pretrained`, `Engine.generate` for token IDs, `Engine.submit/step/cancel` for scheduling, and `miniinfer.generate_text` for a one-shot templated prompt. A reusable engine is single-owner. The server assigns each engine to one worker process.

See the [Kaggle reproduction guide](docs/benchmarking.md), [architecture](docs/architecture.md), [current status](docs/STATUS.md), and [development report](docs/reports/development.md). Original code is licensed under [Apache 2.0](LICENSE).

### Consolidated v0.1.0 GPU validation

Run the [single-T4 Colab suite](docs/final-colab.md) for GPU correctness gates,
workload screening, full competition-harness timings, and profiling. See
[status](docs/STATUS.md) for verification and release limits.

The suite uses `--decode-kv view` as the O1 eager control. The independent
opt-in flags are `--fused-qkv`, `--fused-mlp`, `--fused-norm`,
`--prefill-chunk-size 256`, and `--cuda-graphs`. Graphs require contiguous
KV and retain at most `--graph-max-shapes` captured widths per replica
(six by default). The prefill cap works within `--prefill-budget`.
