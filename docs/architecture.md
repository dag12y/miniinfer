# Architecture

The December dual-T4 sprint supersedes earlier validation plans. See the [measured baseline, candidate matrix and recovery instructions](reports/dual-t4-sprint.md).

## Request and model execution

FastAPI validates text chat requests and routes them to the ready replica with the fewest outstanding jobs. Round-robin resolves ties. Each spawned process loads its own safetensors checkpoint and tokenizer. Rendering uses the tokenizer's original chat template with the generation prompt enabled, followed by normal tokenization. Generation config supplies the EOS IDs. The worker counts the sampled EOS in usage, omits special tokens from text and delays incomplete UTF-8 sequences. A worker failure terminates its live streams and leaves healthy replicas available.

The executor implements Qwen embeddings, RMSNorm in FP32, RoPE, grouped-query causal attention, SwiGLU and residual blocks. It loads shard-by-shard into final dtype and device, preserving tied embeddings. Greedy selection uses device argmax and copies one vector of sampled IDs to the scheduler per model batch. Decode treats each KV head's query groups as the query-length axis to avoid repeating KV heads. Prefill bounds attention score workspace and projects only final positions of completed prompts. The checkpoint defines model dimensions and supports default RoPE and full causal attention. [Official configuration](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json) · [Transformers parity reference](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2/modeling_qwen2.py)

## Scheduling and cache ownership

Submission validates the prompt and reserves a place in a bounded FIFO queue. Admission takes a free slot and restores the longest cached full-block prefix, leaving at least one prompt token for logits. A scheduler step runs all live decoders, then prefill under a budget on padded positions. Partial prompts rotate behind other admitted prefills. Requests release slots at EOS, their output cap, or cancellation. Decode rows bypass prefill padding. A cold group sharing a first block lets its first real request publish before the next group is admitted.

| Backend | Storage and ownership |
| --- | --- |
| Contiguous | Per-slot tensor layout is layers × slots × KV heads × positions × head size. Immutable prefix pages live in a separate bounded arena. An exact token-trie lookup copies matched KV into private request storage. |
| Paged reference | A fixed physical arena backs slot block tables and the prefix trie. Completed prompt pages can have several owners. Partial pages stay private. Eviction removes the trie's reference. A physical page returns to the free list after its last reference drops. Each layer gathers logical K/V for PyTorch SDPA. |

Prefix keys combine parent identity with exact token tuples. Each cache belongs to one immutable loaded model, dtype, device, and execution instance. Reloading starts a new cache. Leaf eviction follows access order while protecting ancestors needed by live trie entries. The paged arena reserves worst-case active-slot capacity plus the prefix allowance.

Defaults per worker are 32 slots, 4,096 context positions, 2,048 padded prefill positions per iteration, 32-token blocks, 8,192 prefix tokens and 256 queued-plus-running jobs. The target config needs 28,672 bytes per FP16 KV position. These are allocation dimensions. Peak VRAM and effective SDPA dispatch require hardware measurements.

## Operational boundaries

The server is intended for a trusted loopback benchmark environment. Use trusted local model directories and chat templates. The online loader reads safetensors and validates shard filenames and tensor shapes. The runtime uses Transformers for tokenization. The separate parity backend loads a Transformers model for validation. A front-end authentication layer, HTTP body-size limit, slow-client backpressure policy and automatic failed-replica replacement remain deployment work. Per-request token counts and queue admission have hard limits. Request cancellation and shutdown reclaim worker state.

## Dual-T4 architectural experiment

The default server places a complete model, scheduler and prefix cache on each replica. With `--tp2`, the frontend sees one logical worker. Rank zero orders admissions, cancellations and steps and forwards them over a local pipe. Both engines run that command stream, use the same global greedy tokens and maintain the same slot and prefix-block allocation decisions. Each rank stores only its KV heads. NCCL reduces attention-output and MLP-down partials before their residual additions, twice per layer. The sharded vocabulary head communicates one score and one exactly representable token ID per row per rank. Ties choose the lowest global index. Diagnostic full-logit calls gather the complete vocabulary. Loading currently partitions each dense or packed model after it has been loaded on its own GPU. This incurs transient startup memory.

The alternative paths require explicit flags. A graph captures a regular stride of live KV slots, with a bound on resident shapes. Unsupported shapes run eager. TP collective-capture errors fail the candidate. AWQ fuses unpacking into an SM75 WMMA projection, leaves normalization, activations and the vocabulary weights in FP16, and accumulates GEMM in FP32. FP16 and packed models use independent pinned snapshots. The HTTP frontend preserves the original model alias and checkpoint-specific template and EOS settings.
