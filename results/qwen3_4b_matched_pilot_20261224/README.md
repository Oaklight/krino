# Bounded Qwen3-4B matched native shared-prefix pilot (2026-12-24)

Status: exploratory bounded scaling pilot. Registered R5
train/model-selection/eval roles were used; production training-corpus
admission remains unaccepted. No clean-data, licence, calibration, P2, or
JevBench acceptance claim is made.

Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`. Trainer implementation is unchanged
from the 0.6B batched path. Code record: `e40eb3c5+qwen3-4b-pilot`.

Admission: one-step full shared/dense and LoRA shared/dense jobs all returned
rc 0 before launch. Full peaks were 75.815/75.838 GiB with fp32-master
preflight `ok=true`; LoRA peaks were 8.723/8.245 GiB. Records are embedded in
`evidence.json` under `preflight`.

Protocol: bf16, Choice, batched execution, item micro-batch 2, row batch 8,
candidate batch 2, 32 steps, batch 2 (64 examples), 128 train rows in the pool,
32 model-selection rows and 32 eval rows per type, `n_perm=2`, selection every
8 steps. Arms: frozen/LoRA/full x seeds 42/43 x dense/shared. Evaluation uses
the per-item path and K=4/32 cells.

Completion: all 12 training and 12 evaluation processes returned rc 0. Every
eval has 64 prediction rows and an existing log. The private ledger has 24
START/END pairs with matching PIDs and W&B unset.

Files:

- `evidence.json` — sanitized run index, model identity, preflight/smoke
  records and their START/END ledger, throughput, VRAM, metrics,
  recomputation deltas, explicit reverse/random order diagnostics and
  sanitized PID ledger.
- `summary.json` — compact per-run summary.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

Headline observations:

- Shared-prefix order scores are exactly equal (0 diff, 0 flips) in all 6
  shared runs; dense controls show max order diff 0.0606-0.1124 and 0-1 flips.
- Eval wall reduction is 17.9%-29.0%; eval peak memory is 7.76-7.80 GiB shared
  vs 7.99-8.07 GiB dense.
- Full training peaks are 75.82-75.91 GiB; this bounded setup has limited
  headroom and is not a general 4B full-FT recommendation.
- Accuracy and selection NLL are mixed; no accuracy or general scaling claim.
