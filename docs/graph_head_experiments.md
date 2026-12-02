# Graph bucket and padded head probes

Both experiments are opt-in; unset environment variables preserve the existing execution paths.

```bash
MINIINFER_GRAPH_BUCKETS=1 PYTHONPATH=src python scripts/graph_diagnostics.py \
  --model /kaggle/input/checkpoint --out /tmp/miniinfer-bucket-graphs.json
MINIINFER_PAD_HEAD=1 PYTHONPATH=src python scripts/graph_diagnostics.py \
  --model /kaggle/input/checkpoint --out /tmp/miniinfer-padded-head-graphs.json
PYTHONPATH=src python scripts/head_probe.py \
  --model /kaggle/input/checkpoint --out /tmp/miniinfer-head-probe.json
```

The graph diagnostic JSON records whether uniform graph shapes use prefix buckets. Its parity checks cover forced-token multistep replay and KV safety. `bucket_sweep` pairs exact unmasked and bucketed masked captures over increasing uniform prefix widths, recording extra masked columns, capture time, actual logits/token parity, and replay plus metadata-upload timing. The attention timings include masked and unmasked kernels. Compare baseline and bucketed reports from separate runs.

`MINIINFER_PAD_HEAD=1` pads an M=1 vocabulary projection to M=2 with a zero sentinel row and returns row zero. It applies to both eager `forward` projection and captured `decode_static`. The head probe compares checkpoint-backed FP16 logits and eight decode steps including token/KV deltas, verifies the captured one-live-row graph output against eager output, and times the full M=1/M=2 projection helpers including padding. Its JSON gates separately report numerical parity, graph capture, and a positive median latency result; overall `status: pass` requires all three. The reported hardware and checkpoint config hash identify the qualification target. Local CPU fixtures validate numerical semantics only; only dual-T4 results qualify a performance candidate.
