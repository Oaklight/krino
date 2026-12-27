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

## Verification scope and producer-attested provenance

Raw predictions, checkpoints, logs, result files, and raw PID ledger JSONL
files stay private and are not in this repository. The verifier separates
publicly enforceable bindings from producer attestations:

- Publicly recomputed or cross-checked: `SHA256SUMS`, carried parent evidence
  hash, trainer implementation hash, model identity/config hash, per-run
  metrics/summary reconciliation, PID/rc/retry/start-step ledger pairing,
  original failure ledger PID, rc, wall time, and result hash against embedded
  original `pid_ledger` END events, per-run train/eval result hashes against
  embedded ledger END events, and ledger event coverage.
- Producer-attested (targets absent and not independently recomputable here):
  raw ledger file hashes in `ledger_sources`, original failure latest-checkpoint
  file hashes and canonical result payload hash, and per-run selected
  checkpoint, prediction, result-file/payload, and schedule hashes. These are
  pinned in `verify_evidence.py` as the committed producer attestation so any
  mutation of the evidence hash/binding fields fails verification; the verifier
  does not claim to reopen or recompute the absent private files.

### Source-flip scope

Order diagnostics are recorded per cell for `reverse` and `random` order
variants and reconciled with run aggregates. Raw prediction vectors and
`source_id` labels are private, so exact per-source identity deduplication is
producer-attested. The public scope is:

- `orders.<order>.flips` counts cell-rows whose canonical predicted label
  differs under that order; `orders.items_with_any_flip` counts cell-rows
  flipped under at least one of `reverse` or `random`, bounded by those counts
  and the cell row count.
- Each cell's distinct source questions equal its row count `n`. The 32
  native K4 source questions are split between `choice_K4_native` and
  `choice_K4_native_subset`, and `choice_K32_random` evaluates the same 32
  source questions, so each run has 64 cell-rows from 32 distinct source
  questions (K=4 rows plus K=32 rows).
- Per-cell `sources_with_any_flip` counts distinct source questions present in
  that cell that had any order-prediction flip anywhere in the run. A cell can
  therefore have `sources_with_any_flip > 0` while its own
  `items_with_any_flip == 0` when a shared source flipped in another cell.
- Run-level `sources_with_order_prediction_flip` counts distinct source
  questions with any flip across all cells. The verifier enforces the K32
  equation (`K32 cell sources == run sources`) and the K4 partition equation
  (`K4 native + K4 subset sources == run sources`), plus bounds against
  cell-row flips; zero-flip runs must have zero source flips, and the dense
  runs' run-level source-flip counts are forced by the public cell data.

Mutation regressions for ledger-source-hash, failure-ledger-pid,
failure-file-hashes, and run-source-flips live in
`tests/test_qwen3_4b_budget512_evidence.py`.

Headline observations:

- Shared-prefix order scores are exactly equal (0 diff, 0 flips) in all 6
  shared runs; dense controls show max order diff 0.1420-0.7380 and 0-1 flips
  per cell-row. Each run has 64 cell-rows from 32 distinct source questions;
  distinct-source flip counts are 0 for shared and zero-flip dense runs and 1
  for each dense run with an order flip.
- Eval wall reduction is 16.1%-28.0%; eval peak memory is 7.76-7.80 GiB shared
  vs 7.99-8.07 GiB dense.
- Full training peaks are 75.83-75.92 GiB; headroom remains limited.
- Accuracy and selection NLL are mixed. Timing comparisons retain attempt
  provenance because shared LoRA and both full arms use fresh retries.
