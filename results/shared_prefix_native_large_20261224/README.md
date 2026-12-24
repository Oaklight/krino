# Larger matched native shared-prefix pilot (2026-12-24)

Status: exploratory larger matched pilot. Registered R5 train/model-selection/eval
roles were used; production training-corpus admission remains unaccepted. No
clean-data, licence, calibration, P2, or JevBench acceptance claim is made.

Protocol: Qwen3-0.6B, bf16, Choice only, 256 train rows per type, 64
model-selection rows per type, 64 eval rows per type (K32/K256 cells), 64
steps, batch 4, `n_perm=2`, evaluation every 8 steps. Checkpoints are selected
on model-selection macro NLL only; the eval plan is never used for selection.
Twelve runs cover frozen/LoRA/full x seed 42/43 x dense/shared-prefix.

Files:

- `evidence.json` — sanitized run index, per-step throughput fields, VRAM,
  metrics, recomputation deltas, order diagnostics, and the sanitized PID
  ledger.
- `summary.json` — compact per-run table.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

```bash
python -I results/shared_prefix_native_large_20261224/verify_evidence.py
python -I -O results/shared_prefix_native_large_20261224/verify_evidence.py
```

All 12 evals reproduced recorded accuracy, reverse accuracy, NLL, and Brier
from raw predictions within `1e-12`. Shared-prefix canonical/reverse/random
scores are exactly equal with no prediction flips. Raw predictions,
checkpoints, logs, and the full ledger remain in the private workspace; the
sanitized ledger carries actual PIDs and return codes.

Limits: two seeds, one task type (Choice), 64 eval rows per K32/K256 cell;
52/12 or 50/14 native/subset split for the K4 pool; not a powered quality
comparison. LSA is a separate inference-only path and was not used here.
