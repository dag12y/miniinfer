# Resume MiniInfer

Implementation 73a31ef/9a75afa adds opt-in CUDA decode graphs (O2) and opt-in projection fusion (O3) on top of the measured O1 decode-KV views. The 460d066 baseline passed full-model validation on one Colab T4; O1 is now measured there as well (360.4 fresh / 366.7 warm output tokens/s versus 328.7 / 301.8 for gather). O2 and O3 have local correctness coverage only; GPU validation is the next task.

```bash
cd ~/Projects/MiniInfer
git status -sb
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
python scripts/o2_bundle.py
```

The local suite should report 90 passed and 19 skipped with `ruff` clean; the skips are the real-checkpoint GPU gates.

Next task is the existing-runtime O2/O3 run: upload `/home/dagm/Downloads/miniinfer-o2-o3-colab.zip` and run the four cells in [the O2/O3 guide](o2-colab.md) against the `run_dir` from the O1 measurement. Do not restart the Colab runtime, reinstall packages, or re-download the checkpoint. Read `arm-deltas.json` first, then `arms.json`, `graph-parity.json` and `o1-parity.json`.

Judge the arms in this order: a graph arm counts as unmeasured if `graph_failure` is set or `graph_fallback_steps` is large without a decode-step drop; a real capture win must show up at batch 1 in `<arm>/screen-summary.json`; and `combined` must beat `control` in both phases with accuracy within one dev question. `fused` alone is expected to be roughly flat and should be judged on top of graphs.

Open work after this: dual-GPU qualification, quantization (the ~3.1 GB fp16 weight stream over ~320 GB/s is the arithmetic floor that makes ~3,300 output tokens/s the ceiling without it), scheduler/TTFT instrumentation follow-up, and paged-KV graph support. Kaggle and M3 remain outside this iteration.
