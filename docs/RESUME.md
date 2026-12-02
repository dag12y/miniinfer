# Resume the architectural sprint

Use the existing private Kaggle notebook. Inspect its current status before considering a new launch. Download into a fresh directory under ignored artifacts.

```bash
kaggle kernels status dagmyibabe/miniinfer-t4-validation
kaggle kernels output dagmyibabe/miniinfer-t4-validation -p artifacts/architecture-results
```

Read `miniinfer-summary.json` and `miniinfer-final-report.md` first. The incremental `miniinfer-final-results.zip` contains the detailed runs, failure logs, token audits and per-rank evidence. A qualified winner has three passing fresh repeats, verified official timing and an ordered 200-row CSV. A setup failure also produces partial outputs. Hidden accuracy is assessed by the hosts.

Local verification uses `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`. The two-process Gloo fixture requires local sockets. Build the private notebook with `.venv/bin/python -m scripts.kaggle_bundle --mode final --owner dagmyibabe --output artifacts/architecture-notebook`. Preserve `artifacts/sprint-v2-results` and local fallback tag `stable-t4-654.5`.
