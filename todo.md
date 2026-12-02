# Resume MiniInfer V4 with Antigravity

**Start in `/home/dagm/Projects/MiniInfer-v4` on `perf/turing-v4`. The consolidated notebook is built locally. The next external action is one private Kaggle launch.** Codex stopped before pushing to GitHub or Kaggle at the user's request for handoff. There is no V4 notebook version, GPU result, or V4 submission CSV yet. The last authenticated Kaggle status was COMPLETE for the preceding run.

Handoff time was December 2, 2026 at 14:02 EAT. The deadline is December 3 at 23:59 EAT. Reserve the period after 17:59 EAT on December 3 for qualification and recovery.

## 1. Verify the checkout and finish local preflight

The main checkout at `/home/dagm/Projects/MiniInfer` is still on `research/v4-analysis`. Historical artifacts and both research commits are available there. The V4 worktree has its own ignored `artifacts/` and shares the original CPU virtual environment. Use an explicit source path so the editable install tests the intended worktree.

```bash
cd /home/dagm/Projects/MiniInfer-v4
git status -sb
git rev-parse stable-t4-654.5
PYTHONPATH=src OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/ruff check .
uv pip check --python .venv/bin/python
```

- Bundled source commit is `fb2f8c3980f4f68f2b8d813f4ce12bd243945b1f`. The stable tag must resolve to `79a840793750c53f7d1208d8e79fad3fcad336e3`. The branch descends from `final-architecture` and includes both research commits.
- The last complete CPU suite recorded **142 passed, 33 skipped**, including the local two-rank Gloo fixture. It ran before the final isolated Unicode gate was added. Ruff passed after that change. CUDA-required skips are outstanding. Local hardware was an Intel Core i5-1235U with PyTorch 2.8.0+cpu and tiny synthetic fixtures.
- Wheel and sdist built. All 48 installed packages passed dependency checking. Notebook cells compiled, the 63 manifest file hashes and official harness hash matched, the extracted V4 runner and tagged stable runtime imported from the intended paths, and both extracted Marlin layout fixtures passed. An isolated wheel installation/import is still worth checking before upload.
- Do not recreate the old architecture worktrees or clean them. `/tmp/miniinfer-arch-awq` and `/tmp/miniinfer-arch-graph` contain pre-existing uncommitted work. The two V4 delegate worktrees are separate and their changes have been integrated. The competition repository stays read-only.

## 2. Launch once

The local upload folder contains only the notebook and private metadata. The run budgets 120 minutes including setup. Recheck remote status immediately before pushing. If it is running or queued, identify the version before taking any action. If a push times out, inspect Kaggle for an accepted version before retrying.

```bash
cd /home/dagm/Projects/MiniInfer-v4
sha256sum artifacts/v4-notebook/* artifacts/v4-bundle.zip
kaggle kernels status dagmyibabe/miniinfer-t4-validation
# After verifying the previous version is terminal and no V4 version exists:
kaggle kernels push -p artifacts/v4-notebook --accelerator NvidiaTeslaT4 --timeout 7500
```

Record the version printed by the push. The notebook is [MiniInfer T4 Validation](https://www.kaggle.com/code/dagmyibabe/miniinfer-t4-validation). GPU selection and runtime assertions require exactly two Tesla T4 devices. The notebook is private. The kernel push runs the experiment only. Public leaderboard submission remains manual.

If runtime source changes, commit the reviewed change and rebuild the notebook before uploading. A docs-only commit does not invalidate the already verified bundle.

```bash
.venv/bin/python -m scripts.kaggle_bundle --mode v4 --owner dagmyibabe --output artifacts/v4-notebook
```

## 3. Monitor and recover

```bash
cd /home/dagm/Projects/MiniInfer-v4
kaggle kernels status dagmyibabe/miniinfer-t4-validation
kaggle kernels logs dagmyibabe/miniinfer-t4-validation
# Set this to the version printed at launch.
read -rp 'Kaggle version: ' version
dest="artifacts/v4-results-v${version}"
kaggle kernels output "dagmyibabe/miniinfer-t4-validation/${version}" -p "$dest"
sha256sum "$dest"/miniinfer-summary.json "$dest"/miniinfer-final-report.md "$dest"/miniinfer-final-results.zip
test ! -f "$dest/submission.csv" || sha256sum "$dest/submission.csv"
```

Read the summary and Markdown report first. The ZIP retains detailed stage logs, environment, source and model identities, throughput and latency, per-replica data, raw token audits, and candidate failures. Partial outputs survive stage failures. Capture the actual version, exit status and SHA-256 values. Bound monitoring to this run.

## 4. Interpret the gates

- **Marlin.** The standalone native kernel comes from vLLM commit `44693d5111dff8a720b76311e4d81f28cb56be1d`. See `src/miniinfer/marlin_sm75/NOTICE`. It uses conventional Torch bindings, FP16 inputs and vocabulary head, FP32 accumulation, group size 128, asymmetric zero points, one-time repacking and stream-aware scratch. Unsupported output widths fall back to existing WMMA. The runner does not import vLLM. CPU inverse-layout tests recovered codes, scales and zeros. CUDA 13.0.88 compiled the device translation unit for SM75 locally using an isolated toolkit with a host glibc declaration adjustment. This verified offline compilation only.
- **AWQ qualification.** First inspect `awq_correctness.log`, `awq-correctness.log`, `awq-margins.json`, then `awq-bench.json`. Projection, fused slice, layer, KV and multi-step checks compare with the dequantized AWQ checkpoint. The benchmark compares isolated FP16, WMMA and Marlin shapes, then streams every layer's projections at each observed decode batch size. The runner requires a workload-weighted speedup above 1.05 and a separate dev gate. The wide FP16 comparison is a benchmark reference. A production cached-FP16 prefill dispatch was deferred pending measurements.
- **FP16.** `MINIINFER_GRAPH_BUCKETS=1` and `MINIINFER_PAD_HEAD=1` are independent, opt-in changes. Read `graph-attention.json` and `head-probe.json`. Graphs retain private pools. The head probe measures padding allocation and compares actual logits, choices, KV and generation. The experiment can screen the combined configurations after their component gates. Telemetry includes clocks, power, temperature, memory and utilization.
- **Serving.** Compare `timing/screen/screen.json` with `control/screen/screen.json` and read `instrumentation-overhead.json`. The two fresh screens give a noisy overhead estimate. CUDA event intervals include possible idle gaps while the CPU submits work. CPU submission, token-copy waits, tokenization, detokenization, queue/IPC and HTTP measurements have separate meanings. A detokenization rewrite, shared graph pools, TP2, INT8 head and further fusions were deferred. Use measured bottlenecks before proposing more work.
- **Selection.** Verify full 300-request fresh/warm results at concurrency 32, zero failed requests, p99 TTFT ≤1.5 s, dev ≥44%, three independent fresh repeats, and a measured, ordered 200-row CSV. Report zero dev margin if accuracy equals 44%. Inspect substantial raw-token divergence and margins. Only actual submission throughput above 654.5 tok/s can replace the historical fallback. Hidden accuracy remains unverified.
- **Frozen fallback.** The archived dual-T4 submission measured **654.5 tok/s**, **1.170 s p99 TTFT**, **46% dev**, zero failures. Its CSV is `/home/dagm/Projects/MiniInfer/artifacts/sprint-v2-results/miniinfer-results/submission.csv`. The fallback command is in `docs/reports/final-t4-sprint-analysis.md` and in the runner's output. The new runner includes exact tagged source for a separate stable baseline.

Both checkpoint revisions are pinned. FP16 is `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. AWQ is `3ecffa0ceb27851800f45519bab9c457a04405e1`. Do not download full weights locally or mix these checkpoints.

## 5. Close out

Update `AGENTS.md`, `docs/STATUS.md`, `docs/RESUME.md`, `docs/architecture.md` and `docs/reports/turing-v4.md` with actual outcomes, failed gates, winning command, notebook version, hashes and fallback. STATUS and RESUME currently describe V3. The original mission authorized pushing the reviewed V4 branch to the existing private remote. Run `git push -u origin perf/turing-v4` after reviewing the branch. Keep artifacts, credentials and datasets outside Git. Leave main and the stable tag intact.

Delegate record: two native `gpt-6-luna` Medium agents, one for serving instrumentation and one for graph/vocabulary experiments. Lead review prompted worker-side timing coverage and corrected the eager vocabulary path before integration. Antigravity model discovery succeeded. Copilot and Antigravity received no coding tasks or repository contents in this session because remaining included allowances were unverified.

## Local artifact SHA-256

| File | SHA-256 |
| --- | --- |
| `artifacts/v4-notebook/miniinfer.ipynb` | `d041313c657944b1f94e22676059b3ee44e1e9e50d08f3591384388d6a88c5fe` |
| `artifacts/v4-notebook/kernel-metadata.json` | `7db8eb2cd5dcc27ec004c6c643a9d2a3a8a753d852f3bac1f34472746e61c163` |
| `artifacts/v4-bundle.zip` | `c33460a20b08dd30d870445e4d9146246c8d73200d39c657d05153edee8fb0f2` |
| `artifacts/v4-dist/miniinfer-0.1.0.dev0-py3-none-any.whl` | `86a64d4c09f3b5c316f57e44e5b2ca9b981dad06a5326e9fe3b517f9ef2b4b0c` |
| `artifacts/v4-dist/miniinfer-0.1.0.dev0.tar.gz` | `7b163dfe3bdade547a09521842c8173fdde6b632f3ed2bb05279984ae7ffdc1e` |
| Historical stable `submission.csv` | `3685d74c37165ffe8bbaba8096abb12297494df970664f867170575cdef05c7d` |
