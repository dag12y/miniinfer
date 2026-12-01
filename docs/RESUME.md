# Build status

Foundation checkpoint on an initially empty main branch. Python 3.12 venv created. The original harness streams chat completions and reads final usage. No previous verified commit. Model, scheduler, serving and GPU validation are pending. Next task is integrating the batch scheduler with tiny-model parity tests. Run `git log -1 --oneline` and `.venv/bin/python -m pytest -q` to inspect a checkout.

Model checkpoint follows foundation b9322b0. Tiny Qwen checkpoint logits and cached greedy steps matched Transformers 5.24.1 on CPU. Focused model suite passed 7 with 4 skips. GPU validation pending. The next task is scheduler and prefix integration.

Last verified commit f096f49 (independent Qwen). Eight scheduler tests passed on CPU. Dense slots, immutable block-trie snapshots, cold-wave sharing, decode/prefill interleaving, greedy EOS, bounded queue and cancellation are integrated. Next task is a real spawned-replica API test and Kaggle packaging. No GPU results yet.
