# Reproduce a Kaggle experiment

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
