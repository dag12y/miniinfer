# MiniInfer development

Target FP16 on Kaggle dual T4 (SM 7.5). Run tiny deterministic CPU fixtures locally. Full weights, profiles and performance experiments belong on Kaggle. Preserve checkpoint, chat template, EOS, request ordering and the original competition harness. Keep runtime independent of Transformers model implementations. Use Apache-2.0 for original source.

Run `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`. Record tested hardware and checkpoint each verified milestone. Keep competition sources read-only. Store experiment artifacts outside version control. Never commit credentials or push Git without authorization.
