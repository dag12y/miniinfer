# Resume MiniInfer

The last verified implementation checkpoint is `bd6f125` on `main`. Qwen execution, continuous batching, both KV backends, prefix caching, replica serving and benchmarking are integrated. Local checks passed 40 tests with 6 CUDA/checkpoint skips. The extracted private bundle passed its 34 CPU tests. GPU validation and competition performance remain pending. There are no known failing fixture tests. Eager KV gathering, CPU scheduling and streamed detokenization still need profiling.

```bash
cd ~/Projects/MiniInfer
git status -sb
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/miniinfer hardware
python scripts/kaggle_bundle.py --owner dagmyibabe --mode competition
```

Current milestone is target-hardware validation. Wait for the separate M3 experiment to finish. Then launch MiniInfer's dedicated private notebook once.

```bash
kaggle kernels push -p artifacts/kaggle --accelerator NvidiaTeslaT4 --timeout 3600
```

Retrieve output using `kaggle kernels output dagmyibabe/miniinfer-t4-validation -p artifacts/kaggle-result`. Check notebook status and logs, then `status.json`, `agreement.json`, both fresh-run reports, both dev reports and `operators.txt`. The completion audit and model parity gate run inside the notebook. Next implementation task is the first decode optimization justified by that trace. Source and packaging details are in [benchmarking.md](benchmarking.md).
