# Next-budget matched native shared-prefix pilot and small-K profile (2026-12-24)

Status: exploratory next-budget matched pilot. Registered R5 train/model-selection/eval
roles were used; production training-corpus admission remains unaccepted. No
clean-data, licence, calibration, P2, or JevBench acceptance claim is made.

Protocol: Qwen3-0.6B, bf16, Choice, 512 train rows per type, 128
model-selection rows per type, 128 eval rows per type, 128 steps, batch 4,
`n_perm=2`, evaluation every 16 steps. Checkpoints are selected on
model-selection macro NLL only; the eval plan is never used for selection.
Twelve runs cover frozen/LoRA/full x seed 42/43 x dense/shared-prefix.

All 12 train and eval processes returned rc 0. Every run completed 128 steps
and 512 examples. Every selected checkpoint was present in the private run
tree and its recorded SHA-256 matched the saved tensor file; the public package
carries the digest, not the file. W&B was unset and the trainer has no W&B
integration; local JSONL artifacts are authoritative. No run failed, so none
was restarted.

Files:

- `evidence.json` — sanitized run index, throughput, VRAM, metrics,
  recomputation deltas, order diagnostics, small-K profile, and sanitized PID
  ledger.
- `summary.json` — compact per-run and profile summary.
- `smallk_profile.json` — 18-row small-K profile (K=2..32, batch=1/2/4).
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

```bash
python -I results/shared_prefix_native_next_20261224/verify_evidence.py
python -I -O results/shared_prefix_native_next_20261224/verify_evidence.py
```

The evidence records raw recomputation matching accuracy, reverse accuracy,
NLL, and Brier for all 12 evals within `1e-12`; the verifier cross-checks those
recorded values against `metrics_by_cell`. Shared-prefix
canonical/reverse/random scores are exactly equal with no prediction flips.
Raw predictions, checkpoints, logs, and the full ledger remain in the private
workspace.

Limits: two seeds, Choice only, 128 eval rows per K32/K256 cell; the K4 pool is
split 104/24 (seed 42) and 101/26/1 (seed 43, one `choice_K4_random` row);
not a powered quality comparison. LSA is a separate inference-only path and
was not used here.
