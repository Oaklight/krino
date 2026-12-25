# 1024-step matched batched native shared-prefix budget (2026-12-24)

Status: exploratory matched budget extension. Registered R5
train/model-selection/eval roles were used; production training-corpus
admission remains unaccepted. No clean-data, licence, calibration, P2, or
JevBench acceptance claim is made.

Protocol: Qwen3-0.6B, bf16, Choice, batched execution, item micro-batch 4,
row batch 32, 1024 steps, batch 4 examples per step (4096 examples), 512 train
rows in the pool, 128 model-selection rows and 128 eval rows per type,
`n_perm=2`, selection every 64 steps. Seeds 42/43 match the parent 512-step
budget. Checkpoints are selected on model-selection macro NLL only. Evaluation
uses the per-item path and K=4/32/256 cells.

Completion: all 12 training and 12 evaluation processes returned rc 0. Each
training run completed 1024 steps and 4096 examples; the private ledger has 24
START/END pairs with matching PIDs and W&B unset. No run failed.

Files:

- `evidence.json` — sanitized run index, throughput, VRAM, metrics,
  recomputation deltas, explicit reverse/random order diagnostics and
  sanitized PID ledger.
- `summary.json` — compact per-run summary.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

Headline observations:

- Shared-prefix order scores are exactly equal (0 diff, 0 flips) in all 6
  shared runs; dense controls show max order diff 0.214-0.424 and 1-14 flips.
- Shared eval peak memory is 1.44-1.46 GiB vs dense 1.76-1.80 GiB.
- Training wall time is mixed: shared 8.1-12.1% slower for frozen, 5.3-8.1%
  slower for LoRA, and 10.7-12.7% faster for full.
- Accuracy and selection NLL remain mixed after doubling the budget; no
  accuracy advantage is claimed.
