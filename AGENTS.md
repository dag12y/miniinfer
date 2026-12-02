# MiniInfer development

Target FP16 on Kaggle dual T4 (SM 7.5). Run tiny deterministic CPU fixtures locally. Full weights, profiles and performance experiments belong on Kaggle. Preserve checkpoint, chat template, EOS, request ordering and the original competition harness. Keep runtime independent of Transformers model implementations. Use Apache-2.0 for original source.

Run `.venv/bin/python -m pytest -q` and `.venv/bin/ruff check .`. Record tested hardware and checkpoint each verified milestone. Keep competition sources read-only. Store experiment artifacts outside version control. Never commit credentials or push Git without authorization.

For TP2 validation run the two-rank Gloo fixture using local sockets. Only dual-T4 evidence qualifies an architectural candidate. Keep the fallback at `stable-t4-654.5`; evaluate the packed AWQ checkpoint against its dequantized weights before a timed screen.
