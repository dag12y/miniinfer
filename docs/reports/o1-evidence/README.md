# O1 measured results and the decode-step bottleneck

Every figure here is copied from the returned `miniinfer-o1-results.zip` of the
existing Colab session. Nothing in this document is estimated. The runtime was
PyTorch 2.14.1+cu130 on CUDA 13.0, Python 3.13.16, transformers 5.22.1, one
Tesla T4 (sm_75, 15,637,086,208 bytes) with an fp16 matmul check that passed.

## Paired A/B

The control arm loaded engine 460d066 from the earlier run directory; the
candidate arm loaded the O1 sources with `--decode-kv view`. Both arms used the
pinned checkpoint, the original 300-request workload at concurrency 32 with the
original two warmup requests, and the original scorer.

| phase | arm | output tok/s | wall s | output tokens | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | peak VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fresh | gather | 328.7 | 69.1 | 22,699 | 0.191 s | 1.961 s | 78.1 ms | 3.87 s | 7,305 MiB |
| fresh | view | 360.4 | 62.7 | 22,583 | 0.193 s | 2.355 s | 67.5 ms | 3.34 s | 7,305 MiB |
| warm | gather | 301.8 | 75.0 | 22,637 | 0.210 s | 2.332 s | 85.2 ms | 4.04 s | 7,305 MiB |
| warm | view | 366.7 | 61.7 | 22,623 | 0.189 s | 2.432 s | 66.6 ms | 3.33 s | 7,305 MiB |

Zero timed failures in every arm. Dev accuracy was 0.50 for both arms and 0.48
for the independent batched HF pass.

The view path removes the per-layer K/V copy rather than moving work around.
Summed over the traced window, `aten::index_select` on four-dimensional KV
tensors fell from 112 calls and 22.075 ms to zero, total device kernel time fell
from 68.143 ms to 44.334 ms, device kernel events from 2,794 to 2,570 and
`cudaLaunchKernel` from 2,400 to 2,176.

## Correctness

Gather and view agreed on all 128 teacher-forced positions. HF agreed on 127 of
128. The single disagreement is an exact fp16 logit tie: at step 13, row 2 of the
1,055-token prompt, the HF top-two margin is 0.0. Maximum absolute logit error
against HF was 0.03 to 0.15. The archives also show 31 of 50 fresh dev predictions differing from the
batched HF reference, three warm predictions differing between gather and view,
and different generated token totals. The exact tie confirms one numerical
disagreement on the teacher-forced fixture. It does not explain the dev
differences. Batch shape, left padding, FP16 reduction, and greedy divergence
remain hypotheses. The final suite audits prompt IDs, EOS and output caps, tests
prefix reuse and KV writes, and adds a serial HF dev reference.

## Why the next milestone is launch-bound, not arithmetic-bound

The offline profile isolates one decode step from HTTP and scheduling:

| batch | gather step | gather tok/s | view step | view tok/s |
| --- | --- | --- | --- | --- |
| 1 | 32.01 ms | 29.3 | 27.71 ms | 34.0 |
| 16 | 40.33 ms | 383.4 | 28.59 ms | 530.3 |

For the view path, batch 16 costs 3.2% more than batch 1 while doing sixteen
times the arithmetic. A fixed per-step cost of roughly 27 ms therefore dominates
the step, and that cost cannot be arithmetic.

The operator trace agrees. One forward pass at batch 32 issues about 1,285
device kernels from roughly 1,270 aten dispatches, and summed kernel time is
22.2 ms per forward, while the wall time of the two traced forwards was about
77 ms each. CPU-side dispatch is the larger term, which is exactly what a
launch-bound step looks like on a T4.

The engine also spends a large share of wall time outside the model: the fresh
view arm made 1,320 model calls in 62.7 s, about 47.5 ms per call, against a
28.6 ms offline step. Of those calls, 1,117 were decode calls covering 22,663
tokens, so the mean decode call carried 20.3 rows and `batch_utilization` was
0.5366. Prefix reuse was 99.67% and 279 prefix blocks were evicted.

## Consequences for O2 and O3

Replacing ~1,285 launches per step with one graph replay is the only change that
attacks the dominant term directly. Cutting kernel count by fusing RMSNorm and
the query/key/value and gate/up projections is second-order but cumulative and
cheap to evaluate. Neither changes the arithmetic the model performs, so both
should leave accuracy untouched.

Two things are explicitly *not* concluded here. The 2.0 to 2.4 s p99 TTFT is not
attributed to O1: the gather baseline measured 1.961 s fresh and 2.332 s warm
against 2.355 s and 2.432 s for view, which is inside run-to-run variation. And
the ~10 ms weight-traffic floor implied by 3.1 GB of fp16 weights over roughly
320 GB/s means no launch-side change can of its own reach the previous 3300 tok/s
arithmetic ceiling; that would need quantization.
