# Execution architecture

One spawned process owns each replica's weights, tokenizer, scheduler, and GPU KV memory. The HTTP process routes requests and forwards generated text. The model reads local safetensors and implements Qwen layers in PyTorch. A scheduler step runs batched incremental decode and admits bounded prefill chunks. The baseline cache reserves a fixed contiguous slot per running request. Immutable full prompt blocks may be copied from a replica-local token trie. The model projects the last valid hidden state per row. CUDA workers use FP16. CPU is for fixture tests.
