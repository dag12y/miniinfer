# Resume MiniInfer

The December dual-T4 sprint supersedes earlier validation plans. See the [measured baseline, candidate matrix and recovery instructions](reports/dual-t4-sprint.md).

Local verification uses the existing virtual environment and tiny CPU
checkpoints. The consolidated run checks FP16 on a single Colab Tesla T4 and
reuses Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

```bash
cd ~/Projects/MiniInfer
git status -sb
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python -m scripts.final_bundle
```

Upload `~/Downloads/miniinfer-final-colab.zip` with the
[three Colab cells](final-colab.md). The builder prints the SHA-256 for the first
cell. Read `summary.json`, then the correctness logs and candidate reports in
`miniinfer-final-results.zip`. A partial ZIP is produced after each recorded
stage. An optional Drive mirror survives a VM reset.

Check graph capture failures and replay rates, prompt and completion token
audits, dev score against the HF reference, and both TTFT windows. A valid
single-T4 arm still needs the dual-T4 run and hidden scoring for competition
qualification. Preserve the current defaults and keep the release untagged
until GPU verification succeeds.
