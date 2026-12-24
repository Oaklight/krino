# Shared-prefix native training pilot (2026-12-23)

Status: exploratory bounded and budget-increased pilot. Registered R5
train/model-selection/eval roles were used; production training-corpus
admission remains unaccepted. No clean-data, licence, calibration, P2, or
JevBench acceptance claim is made.

The shared-prefix representation encodes the head once with a KV cache and
runs every candidate as an isolated suffix row over that cache. Candidate
positions start at the head length, candidate rows see the head and themselves
only, and the cache keeps its autograd graph so gradients flow through the
shared prefix. Training and evaluation call the same forward function. The
dense matched control encodes each candidate independently as `head + suffix`.

No bitwise dense-equivalence gate is used. `control` is diagnostic only.

## Files

- `evidence.json` — sanitized run index, metrics, recomputation deltas, order
  diagnostics, controls, and the sanitized PID ledger. Raw predictions,
  checkpoints, logs, and the full ledger remain in the private workspace.
- `summary.json` — compact per-run table.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks (runs under `python -O` as well).

## Verification

```bash
python -I results/shared_prefix_native_20261223/verify_evidence.py
python -I -O results/shared_prefix_native_20261223/verify_evidence.py
```

Expected output: `VERIFIED 20 runs; ... recorded recompute deltas <= 1e-12 ...`.

## Coverage

- 12 Choice runs: frozen/LoRA/full x dense/shared-prefix x (seed 42, 12 steps)
  and (seed 43, 24 steps).
- 8 typed runs: Noul and Score x frozen/full x dense/shared-prefix at seed 42,
  12 steps.
- Representation controls at bf16 and fp32 over Noul, Choice, Score and
  Choice K=4/32/256.

All 20 evals reproduced recorded accuracy, reverse accuracy, Choice NLL/Brier,
and Score RPS/level MAE from raw predictions within `1e-12`. The verifier
cross-checks those recorded recompute values against `metrics_by_cell`, matches
`summary.json` to `evidence.json`, and ties the trainer file hash to the
implementation hash. All PIDs and return codes are in `evidence.json`.

## Limits

- Small budgets: 128 train rows per type, 32 model-selection rows per type,
  and two seeds for Choice, one seed for typed runs. Choice K32/K256 cells have
  32 eval rows; the native K4 pool is split into `choice_K4_native` and
  `choice_K4_native_subset` (24/8 rows at seed 42, 26/6 at seed 43).
- Shared-prefix order equality is structural; candidate rows are isolated.
  Dense order differences come from batching/padding in bf16.
- LSA/V100 inference kernels were not used for training.
- `results` are exploratory and do not establish a powered quality difference.
