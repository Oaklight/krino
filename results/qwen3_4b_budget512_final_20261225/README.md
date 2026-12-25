# Completed Qwen3-4B 512-step matched budget with retries (2026-12-25)

Status: completed exploratory matched budget with six preserved wall-cap
failures and six fresh retries. Registered R5 train/model-selection/eval roles
were used; production training-corpus admission remains unaccepted. No
clean-data, licence, calibration, P2, or JevBench acceptance claim is made.

Completion: 12/12 training runs completed 512 steps and 1024 examples; 12/12
independent evals returned rc 0 with 64 prediction rows and existing logs.
Six original completions were not rerun. Six wall-cap failures were retried
from step 0 with a 5400-second cap; these are fresh retries, not optimizer-state
resumes. Original failed results and both ledgers are preserved.

Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`; trainer SHA-256 is unchanged.
Protocol: bf16, Choice, batched execution, item micro-batch 2, row batch 8,
candidate batch 2, 512 steps, batch 2, 128 train rows in the pool, 32
model-selection and 32 eval rows per type, selection every 64 steps. Eval uses
the registered eval role and K=4/32 cells in a separate process.

Files:

- `evidence.json` — sanitized run index, attempt and code-commit provenance,
  model identity, carried admission records, original failure inventory with
  ledger/result/checkpoint hashes and fresh start steps, both ledger sources,
  metrics, recomputation deltas, and explicit reverse/random order diagnostics
  with cell-row and `source_id`-deduplicated flip counts.
- `summary.json` — compact per-run summary including attempt and code commit.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

Headline observations:

- Shared-prefix order scores are exactly equal (0 diff, 0 flips) in all 6
  shared runs; dense controls show max order diff 0.1420-0.7380 and 0-1 flips
  per cell-row. Each run has 64 cell-rows from 32 distinct source questions.
- Eval wall reduction is 16.1%-28.0%; eval peak memory is 7.76-7.80 GiB shared
  vs 7.99-8.07 GiB dense.
- Full training peaks are 75.83-75.92 GiB; headroom remains limited.
- Accuracy and selection NLL are mixed. Timing comparisons retain attempt
  provenance because shared LoRA and both full arms use fresh retries.
