# 128-step Qwen3-4B matched native budget (2026-12-24)

Status: exploratory matched budget extension. Registered R5
train/model-selection/eval roles were used; production training-corpus
admission remains unaccepted. No clean-data, licence, calibration, P2, or
JevBench acceptance claim is made.

Model and trainer identity are unchanged from the 32-step pilot. Code record:
`0e6f2a88+qwen3-4b-budget128`.

Admission: no new admission job was run. The four measured preflight/smoke
records and their eight START/END events are carried from the 32-step parent
evidence, whose SHA-256 is bound in `admission_source`. Parent full peaks were
75.815/75.838 GiB with fp32-master preflight `ok=true`; LoRA peaks were
8.723/8.245 GiB.

Protocol: bf16, Choice, batched execution, item micro-batch 2, row batch 8,
candidate batch 2, 128 steps, batch 2 (256 examples), 128 train rows in the
pool, 32 model-selection rows and 32 eval rows per type, `n_perm=2`, selection
every 32 steps. Arms: frozen/LoRA/full x seeds 42/43 x dense/shared. Evaluation
uses the per-item path and K=4/32 cells.

Completion: all 12 training and 12 evaluation processes returned rc 0. Every
eval has 64 prediction rows and an existing log. The private ledger has 24
START/END pairs with matching PIDs and W&B unset.

Files:

- `evidence.json` — sanitized run index, model identity, carried admission
  records and ledger with parent hash, throughput, VRAM, metrics,
  recomputation deltas, explicit reverse/random order diagnostics and
  sanitized PID ledger.
- `summary.json` — compact per-run summary.
- `SHA256SUMS` — public file hashes.
- `verify_evidence.py` — explicit checks; runs under `python -O` too.

Headline observations:

- Shared-prefix order scores are exactly equal (0 diff, 0 flips) in all 6
  shared runs; dense controls show max order diff 0.0508-0.2356 and 0-2 flips.
- Eval wall reduction is 19.7%-28.5%; eval peak memory is 7.76-7.80 GiB shared
  vs 7.99-8.07 GiB dense.
- Full training peaks are 75.83-75.92 GiB; headroom remains limited.
- Accuracy and selection NLL are mixed; shared full s42 has a 1.1003 selection
  NLL outlier. No accuracy or general scaling claim is made.
