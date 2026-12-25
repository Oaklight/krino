# Qwen3-4B 512-step matched budget launch record (2026-12-25)

Status: training launched and running; final metrics and independent eval results
are not yet available. This is a launch record, not an outcome claim.

## Admitted inputs and code

- Model snapshot: `Qwen/Qwen3-4B`, revision
  `1cfa9a7208912126459214e8b04321603b3df60c`, resolved offline from the admitted
  cache. Config SHA-256:
  `8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a`.
- Trainer implementation SHA-256:
  `daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2`.
- Code record: `d97cf31b+qwen3-4b-budget512`.
- Data: the registered R5 train, model-selection, and eval plans with their
  pinned SHA-256 values. No new corpus or unregistered split is used.
- Admission: carried through the measured 128-step parent evidence. No new
  admission job or LSA backward path is substituted.

## Matched protocol

Qwen3-4B, bf16, Choice, batched execution, item micro-batch 2, row batch 8,
candidate batch 2, 512 steps, batch 2 examples per step (1024 examples), 128
train rows in the pool, 32 model-selection rows and 32 eval rows per type,
`n_perm=2`, selection every 64 steps. Arms: frozen/LoRA/full x seeds 42/43 x
dense/shared, 12 runs. Checkpoints are selected on model-selection macro NLL
only. Each training run is followed by a separate eval process on the registered
eval role and K=4/32 cells; eval is not used for checkpoint selection.

The full arm retains the previously measured bounded configuration. Earlier
full training peaks were 75.83-75.92 GiB, so memory headroom remains limited.
No larger batch or unmeasured full-arm configuration is introduced.

## Actual launch

Ledger: `scratch/native-efficient-training-qwen3-4b-budget512-20261224/pid_ledger.jsonl`.
Logs: `scratch/native-efficient-training-qwen3-4b-budget512-20261224/logs/`.
W&B is unset and recorded as `wandb: unset` in every ledger event; the trainer
has no W&B integration.

| Run | Train PID | Log |
| --- | ---: | --- |
| shared frozen s42 | 3420746 | `q4b512_shared_frozen_s42.log` |
| shared lora s42 | 3420850 | `q4b512_shared_lora_s42.log` |
| shared full s42 | 3421045 | `q4b512_shared_full_s42.log` |
| dense frozen s42 | 3421151 | `q4b512_dense_frozen_s42.log` |
| shared frozen s43 | 3421245 | `q4b512_shared_frozen_s43.log` |
| shared lora s43 | 3421348 | `q4b512_shared_lora_s43.log` |
| dense lora s42 | 3421473 | `q4b512_dense_lora_s42.log` |
| dense full s42 | 3421591 | `q4b512_dense_full_s42.log` |

Queued after the first run on their assigned workers: dense full s43,
dense lora s43, dense frozen s43, and shared full s43. Device indices and
per-device queue assignments remain operator-private.
Each queue runs the independent eval immediately after its training process
finishes and records separate START/END events with the eval PID and rc.

Early log inspection confirmed live step records and finite losses. Final
completion, eval row counts, metrics, and resource outcomes remain unverified
until the processes finish.
