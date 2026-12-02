# MiniInfer v0.1.0 status · December 2, 2026

The December dual-T4 sprint supersedes earlier validation plans. See the [measured baseline, candidate matrix and recovery instructions](reports/dual-t4-sprint.md).

The release candidate is ready for the consolidated single-T4 Colab run. The
package version remains `0.1.0.dev0` pending GPU qualification.

| Milestone | Evidence |
| --- | --- |
| Baseline | Commit `460d066`, single Colab Tesla T4, FP16, Qwen2.5-1.5B-Instruct at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. 324.7 output tokens/s, 1.981 s p99 TTFT, 7,305 MiB peak, 46% dev. |
| O1 direct KV views | Same pinned checkpoint and Colab runtime. The A/B fresh result moved from 328.7 to 360.4 output tokens/s, warm from 301.8 to 366.7. Both p99 TTFT results exceeded 1.5 s. |
| O2–O5 | Local CPU fixtures on Intel Core i5-1235U, with deterministic tiny weights and synthetic safetensors checkpoints. Graph replay on CUDA, GPU numerical gates, TTFT changes and fusion performance await the final run. |

Local verification reported 98 passed and 20 skipped. Ruff, the dependency
check, wheel and source build, and wheel import passed. An extracted-bundle
smoke test verified the stock inputs and exported a partial report when the
CUDA probe failed on the CPU-only host.

See the [baseline](reports/colab-460d066/README.md) and
[O1 evidence](reports/o1-evidence/README.md) for historical measurements and
known numerical differences. Historical vLLM runs used Kaggle and are separate
reference measurements.

O2 uses fixed slot rows, attention-width buckets and independent capture pools.
It keeps at most six captures per replica by default and falls back on other
shapes. Paged KV remains eager. O3 packs original checkpoint slices directly
with independent QKV and MLP flags. O4 tests smaller prefill chunks within the
existing token budget. O5 measures PyTorch RMSNorm fusion separately. CUDA
graphs, projection fusion, the prefill cap and RMSNorm fusion are opt-in.
The suite also screens their combined configuration.

Run the [final Colab workflow](final-colab.md) before deciding which flags to
enable. Hidden scoring and dual-T4 qualification remain open.
