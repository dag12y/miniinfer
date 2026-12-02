# Reproduce a Kaggle experiment

The December dual-T4 sprint supersedes earlier validation plans. See the [measured baseline, candidate matrix and recovery instructions](reports/dual-t4-sprint.md).

The private notebook ID is **dagmyibabe/miniinfer-t4-validation**. Build locally at any time. Launch after the existing M3 experiment finishes and the two T4s are available. These commands run from the MiniInfer checkout.

```bash
python scripts/kaggle_bundle.py --owner dagmyibabe --mode competition
```

The bundle includes an allowlisted source tree, file hashes, the Git revision, tests, diagnostic tools, and an exact copy of the supplied competition harness. Its SHA-256 is `5facd15a8e6f616bb50fc820c75600488b84c990ab868b1581df806b185f0aca`. The builder reads `../llm-Inference/results/m2/bench.py`. Supply `--harness PATH` if your checkout lives elsewhere. The generated notebook and metadata are under `artifacts/kaggle/`. The kernel is private, uses the competition data attachment, and requests GPU and internet access.

**Launch once after M3 finishes**

```bash
kaggle kernels push -p artifacts/kaggle --accelerator NvidiaTeslaT4 --timeout 3600
```

**Inspect and download that run**

```bash
kaggle kernels status dagmyibabe/miniinfer-t4-validation
kaggle kernels output dagmyibabe/miniinfer-t4-validation -p artifacts/kaggle-result
```

The default snapshot revision is `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Acquisition runs inside Kaggle. For a mounted local snapshot, set `MINIINFER_MODEL_PATH` in the notebook before running its second cell. The runner records attached directory provenance separately. A quota, runtime limit, dependency or parity failure can end a run early. Inspect the notebook log as well as exported files.

## Execution order and evidence

1. Verify both devices are Tesla T4s with compute capability 7.5. Save Python, package, CUDA and GPU details.
2. Run tiny CPU regressions, then GPU-marked FP16 tests. Run full-checkpoint logit and greedy-token parity against Transformers on two prompts over eight positions each. A skipped or failed selected GPU test prevents timing.
3. Start a fresh dual-replica server, run the unchanged 300-request workload at concurrency 32, then score all 50 dev questions using the original evaluation. Repeat with one GPU. Each fresh server receives the starter's two ordinary warmup requests. The worker completion counters must account for the warmup, timed requests and dev questions. Hidden test labels are outside this workflow.
4. Export official throughput, TTFT, TPOT, E2E, peak memory, replica metrics, GPU utilization samples, model revision and data digests. A separate synthetic full-model profile compares batch sizes 1 and 16 and writes a decode operator table and trace. Profiling starts after both evaluation servers exit.

Use `--mode validate` while building to stop after parity. `--mode matrix` runs fresh servers at concurrency 32, 1, 4, 8 and 16 on both topologies and performs a naturally warmed replay after each timed pass. The matrix can require a larger time budget. Report the actual mode, worker count, phase, model revision, GPU type, precision and software for every comparison.

The official harness exports p50/p99 TTFT. For per-request rows and p95, run the diagnostic client separately against an already running server. The cache-state label describes its state before the run. The client performs zero warmup requests.

```bash
python scripts/bench_http.py --workload examples/synthetic.jsonl --url http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-1.5B-Instruct --concurrency 2 --cache-state fresh --output artifacts/synthetic.json
```

The diagnostic client retains failures, measures time to first nonempty text, summarizes TTFT/TPOT/E2E percentiles, and counts logical prompt tokens and generated tokens using final usage. Logical prompt throughput includes reused tokens. The profiler measures actual prefill separately. For a true cold-cache diagnostic, start a new server and issue the diagnostic workload as its first traffic.

## Consolidated Colab experiment

The [final runner](final-colab.md) verifies hashes of the original notebook
harness, workload and dev set. Every arm uses the pinned FP16 checkpoint,
identical generation settings and a fresh process. Candidate GPU gates compare
teacher-forced logits with HF and O1 and exercise prefix restore, mixed
prefill/decode, cancellation, slot reuse and EOS. Graph arms must also
sustain a majority of real replays per timed phase.

The screen uses 64 ordered workload rows at concurrency 32, including the
starter's first two rows. It preserves both serial starter warmups and
uniformly samples the rest of the workload. It advances up to two optimized
arms by p99 TTFT, throughput and VRAM, with the O1 control retained whenever
its correctness gate passes.

Full runs use all 300 original rows at concurrency 32. The fresh timing
follows the two stock starter warmups. Warm timing immediately repeats the
workload on the same server without warmups. The 50-question dev passes run on
a separate server, first fresh and then warm with dev traffic only. The stock
harness measures throughput and latency and scores dev predictions. The runner
retains the harness's per-request results to add percentile columns and
records SHA-256 digests of prompt IDs, output IDs including EOS, and the
generation cap. Identical requests are compared as multisets within the same
phase. Generation length can differ across arms, so interpret throughput
alongside token totals, TTFT and dev accuracy. GPU telemetry and the offline
control/finalist profiles are saved with the phase metrics. Profiling runs
outside timed traffic.

The starter's fresh p99 TTFT limit is 1.5 s. The official score is fresh output
tokens/s divided by 30 if hidden accuracy is within four percentage points of
baseline. The runner uses 22/50 as the historical dev proxy floor and raises
it if serial HF measures a higher floor on the same run. Both dev phases must
pass the proxy. Among qualifying arms, throughput ranks first, then peak
VRAM. The report also shows warm p99 and the 300 tok/s Good grade threshold.
Hidden evaluation and the starter's dual-T4 requirement remain outside this
Colab experiment.
