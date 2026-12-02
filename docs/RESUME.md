# Resume dual-T4 validation

Start with the [experiment results](reports/experiment-results.md) for the completed V2, V3 and V4 runs. Preserve `stable-t4-654.5` and the archives under `artifacts/sprint-v{2,3,4}-results/`. The local archive for Kaggle architecture notebook version 3 is under `artifacts/sprint-v3-results/`.

The separate private FP16 decode layout trial was queued when last recorded locally. Check the existing run before launching a replacement. The target is two Tesla T4s with `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in FP16.

```bash
kaggle kernels status dagmyibabe/miniinfer-fp16-decode-trial
kaggle kernels output dagmyibabe/miniinfer-fp16-decode-trial/1 -p artifacts/decode-trial-v1-results
```

Read `miniinfer-summary.json` and `miniinfer-final-report.md` if present. Check `source.json` before attributing results to a commit. The incremental `miniinfer-final-results.zip` contains stage logs, timings, and partial evidence if a stage failed.

Local checks use `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`. The two-process Gloo fixture requires local sockets. For future Kaggle packaging and the read-only competition harness, see the [reproduction guide](benchmarking.md).
