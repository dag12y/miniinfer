# Dual-T4 release candidate

The stable source is tagged `rc-dual-t4-624` at a17b4b0. The previous notebook included working-tree changes after 531ae0a. Its complete source manifest matches the tagged files. The original notebook output is preserved in artifacts/sprint-preservation/miniinfer-kaggle-results.zip (SHA-256 194493b5a5c1b500bca1d94bb93a884c76c01c7e6fcaabc285275d11be5c6167). The extracted source, workload, environment, reports, predictions and submission remain in artifacts/kaggle-result.

## Historical measurements

Two Tesla T4s, SM 7.5, PyTorch 2.11.0+cu130, Transformers 4.57.6, Qwen/Qwen2.5-1.5B-Instruct at 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, FP16.

| Configuration | Fresh tok/s | Warm tok/s | Fresh p99 TTFT |
|---|---:|---:|---:|
| Gather | 460.8 | 449.7 | 1.157 s |
| Direct KV | 524.9 | 525.8 | 1.323 s |
| Direct KV and fused RMSNorm | 624.5 | 622.4 | 1.114 s |

The stable fresh run generated 22,911 tokens in 36.7 s. Submission generated 22,627 in 37.6 s (601.7 tok/s, 1.117 s p99, 200 rows). Both had concurrency 32 on the same 300 requests. Batch composition and generated lengths vary. Attribution to one scheduling change would require a controlled comparison. The official vLLM submission measured 668.1 tok/s and 1.457 s. The starter requires TTFT ≤1.5 s and hidden accuracy within four percentage points below baseline. Dev is a proxy.

## Numerical investigation and decisions

Stable dev accuracy was 48% fresh and 50% warm, but only 20/50 predicted answers matched the HF reference in either window. The new runner records raw output IDs, EOS-inclusive lengths, prompt hashes and per-question first divergent tokens. A separate diagnostic compares top-two margins on shared prefixes. A disagreement can compound after the first different token. Its cause remains open.

The archived projection gate failed comparing FP16 runtime weights with the BF16 source. A separate three-prompt prefill passed with a maximum logit difference of 0.0625. New tests compare all packed slices after conversion and exercise independent QKV and gate/up packing, sharded loading, ragged prefill, decode, per-layer KV and token decisions.

Graph replay previously differed by up to 0.75 in logits, 0.125 in keys and 0.4551 in values. Graphs remain outside candidate selection. The diagnostic compares gather, view, static eager, padding, width bucketing and capture on a shared 24-step token history. Dynamic slot reuse and long-running capture behavior remain qualification work.

Of 270.8 ms in the archived batch-eight decode kernel trace, 206.8 ms belonged to mm/addmm and 39.3 ms to attention. Gate/up accounted for 100.0 ms, down for 50.4 ms, and the final-token vocabulary projection for 29.4 ms. The trace includes 12,285 kernel events and 8,490 launch API calls. Device totals do not measure end-to-end time. The existing engine already restricts vocabulary projection to completed prompt rows and final positions. This sprint retains library GEMM, measures representative projection shapes, and tests compact metadata uploads for single-token direct KV writes.

The official rules allow quantization. Qwen's pinned AWQ config (a298116d06e0f244ab0e6cbd41cd533a642c9e71) specifies four-bit GEMM packing, group size 128 and zero points. The inspected MIT-HAN-Lab GEMM uses m16n8k16 FP16 MMA. This sprint has no validated SM75 standalone kernel, packing conversion or trusted same-checkpoint parity result. INT4 stays deferred. The historical vLLM AWQ dev score was 44%. Speculation, routing changes, custom GEMM and new attention kernels are also deferred.

## Experiment

All candidates start with direct KV and fused RMSNorm. Screen the control, independent and combined projection packing, compact eager decode metadata, and prefill caps of 512 and 1024. Preserve official concurrency, prompts and starter warmups. Promote control plus up to three alternatives to fresh/warm qualification. Require three fresh-process repeats before submission generation. External leaderboard submission is manual. The runner reserves time for qualification and archives partial stages. Diagnostic failure can leave incomplete probe coverage. Hardware counters for Tensor Core utilization require a separate counter-enabled profiler.

Rebuild from a clean committed checkout with `.venv/bin/python -m scripts.kaggle_bundle --mode final --owner dagmyibabe --output artifacts/sprint-notebook`. Inspect summary.json, stage logs, JUnit and submission metrics in the exported archive before any release decision.
