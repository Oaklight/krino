# Qwen3-4B 512-step wall-cap recovery record (2026-12-25)

Status: six retries launched and running; final recovery metrics are not yet
available. This record distinguishes completed original runs from retried runs.

## Original ledger verification

The original workspace is
`scratch/native-efficient-training-qwen3-4b-budget512-20261224`.

Six original runs completed all 512 steps and have independent 64-row evals:

- shared frozen s42 and s43
- dense frozen s42 and s43
- dense lora s42 and s43

The dense frozen s43 ledger's `step: 192` is the selected checkpoint step, not
the eval progress. Its training log reaches step 512 and its eval log reaches
`eval_item: 64` with `status: completed`.

Six original runs stopped at the 1800-second wall cap with rc 2 and
`incomplete_wall_cap` results:

| Run | Completed steps at cap | Latest saved selection checkpoint |
| --- | ---: | ---: |
| shared lora s42 | 394 | 384 |
| shared lora s43 | 376 | 320 |
| shared full s42 | 428 | 384 |
| shared full s43 | 423 | 384 |
| dense full s42 | 493 | 448 |
| dense full s43 | 463 | 448 |

Every listed latest checkpoint exists and its recorded SHA-256 matches the file.
The checkpoints contain model/head/adaptation tensors and selection metrics,
but no AdamW moments or fp32-master optimizer state. A bitwise optimizer-state
resume is therefore not possible from these artifacts.

## Recovery action

Only the six failed groups are retried. The six complete original groups and
their evals are not rerun or overwritten.

Retry workspace:
`scratch/native-efficient-training-qwen3-4b-budget512-retry-20261225`.
The original workspace and its failed results remain preserved for audit.

The retries use the same admitted Qwen3-4B snapshot, R5 plans, schedule seed,
512-step schedule, batch, representation, and independent eval protocol. The
wall cap is increased from 1800 to 5400 seconds. Retry ledger events carry
`"retry": true` and `"wandb": "unset"`.

These are fresh full-budget retries, not checkpoint resumes. No result is
represented as a bitwise continuation or as recovery of optimizer moments.
The earlier idea of a fresh-optimizer warm start was not used because it would
repeat uncheckpointed tail steps and complicate matched comparison.

## Actual retry PIDs

| Run | Retry train PID | Log |
| --- | ---: | --- |
| shared lora s42 | 4029948 | `q4b512_shared_lora_s42.log` |
| shared lora s43 | 4030048 | `q4b512_shared_lora_s43.log` |
| shared full s42 | 4030172 | `q4b512_shared_full_s42.log` |
| shared full s43 | 4030277 | `q4b512_shared_full_s43.log` |
| dense full s42 | 4030392 | `q4b512_dense_full_s42.log` |
| dense full s43 | 4030532 | `q4b512_dense_full_s43.log` |

Early logs confirm live step records. Device indices and per-device queue
assignments remain operator-private. Retry completion, independent eval row
counts, and final metrics remain unverified until the processes finish.
