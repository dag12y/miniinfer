# Resume MiniInfer

Verified implementation c20ca75 includes the opt-in O1 decode KV views and paired Colab runner. The 460d066 baseline passed full-model validation and completed the competition workload on one Colab T4. The O1 path has local correctness coverage; target GPU results are pending. Baseline dev accuracy was 23/50, with per-item historical predictions unavailable.

```bash
cd ~/Projects/MiniInfer
git status -sb
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
python scripts/o1_bundle.py
```

Next task is the existing-runtime O1 run using the cached checkpoint, original data and `run_dir`. [Upload cells and measurement details](o1-colab.md). Compare fresh and warm metrics, HF and dev parity and summed CUDA gather time before selecting further work. Kaggle and M3 are outside this iteration.
