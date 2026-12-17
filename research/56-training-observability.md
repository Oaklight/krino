# 56 — Training observability audit and MVP

Date: 2026-12-17. Scope: `model/training/`, `model/scripts/train*.py`,
`model/configs/`, existing `history.json`/`shard_*.json` artifacts, launcher
scripts in `research/harness/`. No new training run was launched, no GPU-host
job was started, and no existing experiment file was changed.

Status: audit `已完成`; observability MVP and trainer wiring `已完成`; local
torch-free tests `已验证`; torch integration tests `未验证` locally (no torch in
the laptop interpreter) and rely on the CI CPU torch lane.

## What existed before this change

| Trainer | Artifact | Content | Gaps |
| --- | --- | --- | --- |
| `train_multitask.py` → `supervised.train_multitask` | `history.json` at end | epoch, `train.mean_loss/n_items/n_skipped/n_steps`, `eval.{aggregate,by_type,by_source}`, `elapsed_s`, `lr`, `gpu_mem_gb`, `log_vars`, `best` | no per-step, no per-type train loss, no grad norm, no tokens, no metadata header (seed/config/git/data), history lost on crash |
| `train.py` → `supervised.train` | `history.json` at end | epoch, simple train/eval loss+accuracy, elapsed, lr | same as above, no type breakdown |
| `train_calibrated.py` → `calibration.train` | `history.json` at end | epoch total train/eval, lr, loss_config (task/calibration split not stored) | same gaps |
| `train_panel2_lora.py` | `shard_{rank}.json`, `phase_profile_rank*.json`, `checkpoint_{step}_shard_{rank}.json`, `steps.jsonl` only in `train_judgement.py` | per-rank `step_losses`, `composition_per_step` counts/tokens, plan/weights sha256, stop reference | `step_losses` has no LR/grad norm/per-type loss; validation loss absent; seed 42 and clip 1.0 hardcoded; Adam state cold on resume |
| `train_residual.py`, `train_listwise.py`, `train_pairwise.py` | `history.json` at end (+ `provenance.json` in listwise) | epoch flat metrics: `train_loss`, kl/ce means, accuracy/corrected/by_type, alpha | no per-step, no val loss, no grad norm, no tokens, AdamW default weight decay not recorded |
| `train_judgement.py` | `history.json` at end, `provenance.json`, optional `steps.jsonl` | epoch train loss, rows, rows/s, eval; step lines only when `--log-steps` | step lines have step/loss/rows only; no LR/grad norm/tokens |
| `train_set_head.py`, `train_judgement_head.py` | `.json` beside checkpoint | epoch train/eval NLL/accuracy; seeds and hashes in config | no per-step, no grad norm, no tokens, no git commit |

Launcher scripts (`research/harness/233-lora-kl/*.sh`) start per-arm processes
with stdout logs and check liveness by polling for checkpoint files or
`Traceback`; there is no shared metric stream, no resource check in the scripts,
and no resume logic.

## Metric reconciliation

1. **Validation loss is not always the training objective.** Training score
   items use `score_loss` (`ce` or `rps`) in `compute_loss`/`_compute_score_batch`
   (`model/training/supervised.py:93`, `:364`), but `_eval_item` always computes
   CE or soft CE for score items (`supervised.py:920-927`) and takes no
   `score_loss` argument. Training noul/choice/score losses use teacher KL when
   `teacher_probs` is present (`supervised.py:158-196`), while `_eval_item`
   ignores `teacher_probs` except for augmented noul (`supervised.py:866-876`).
   A `history.json` eval loss is therefore not the optimized loss for RPS or
   teacher-distilled runs.
2. **Best-checkpoint selection differs across trainers.** Multitask selects on
   aggregate eval `mean_loss` (`supervised.py:1309`), residual/listwise/pairwise
   on `corrected` accuracy (`train_residual.py:807`, `train_listwise.py:740`,
   `train_pairwise.py:371`), judgement-head on eval loss (`train_judgement_head.py:374`),
   set-head on eval NLL (`train_set_head.py:376`), panel-2 on a composition-
   reweighted loss against a frozen sample (`train_panel2_lora.py` stop rule).
   Aggregate eval loss also mixes CE (choice/noul) and CE/RPS (score) scales, so
   it is sensitive to the eval type mix, not only to model quality.
3. **Masked/skipped rows change the `train_loss` denominator.** Residual divides
   `total` by `len(order)` including `answerable=false` rows whose loss is zero
   (`train_residual.py:781`; task-only mean is `train_loss_task` at `:782`).
   Listwise excludes those rows and divides by `task_rows`
   (`train_listwise.py:718`). Pairwise divides by `len(order)` while skipping
   rows with invalid gold or no distractor (`train_pairwise.py:351`). The three
   `train_loss` values are not comparable across trainers.
4. **Schedules and weight decay differ without being logged.** Multitask runs
   AdamW with `weight_decay=1e-4` (default parameter, not passed from the script
   or config) and a warmup+cosine scheduler stepped once per epoch
   (`supervised.py` `train_multitask`). Residual/listwise/pairwise omit
   `weight_decay` in `torch.optim.AdamW(...)`, so torch's default 0.01 applies,
   with constant LR and one optimizer step per item. Panel-2 passes
   `weight_decay=0.01` with optional warmup fraction (`train_panel2_lora.py:1485`).
   Set-head uses 0.01; judgement uses the config's 1e-4 and no scheduler.
5. **Panel-2 per-rank records are not global.** `step_losses` in
   `shard_{rank}.json` is rank-local; only epoch means are all-reduced.
   `composition_per_step` is per rank. The new trace records per rank and
   includes `world_size`, `rank` and `samples_global`.
6. **History schemas diverged.** Multitask writes a list of
   `{epoch,train,eval,...}`, v4 trainers write a flat list
   `{epoch,accuracy,corrected,train_loss,kl_mean,ce_mean,...}`, and panel-2
   writes a dict payload. Backfill normalises all of them; see
   `model/docs/training-observability.md`.

## Potential training bugs (evidence; fixed in research/59)

These were arithmetic/code-reading findings recorded by the observability
audit.  The owner subsequently authorized immediate correctness fixes; see
`research/59-training-correctness-fixes.md` for the changes, regression tests
and behaviour differences.  The text below preserves the original audit.

1. **`batch_backbone` vs `accumulation_steps` scaling and step count.**
   `train_multitask.py:351` defaults `batch_backbone = 16`; every multitask
   config sets `accumulation_steps: 8`. In `train_epoch` the batched path sums
   the 16 item losses in a window, divides by `accumulation_steps` (8)
   (`supervised.py:597`), backpropagates, then adds the whole window size to
   `positions` (`:604`) and takes one optimizer step when `positions >= 8`
   (`:606-608`), resetting `positions` to 0. Result: one optimizer step per 16
   rows instead of two per 8, with each row's loss weighted 1/8 rather than
   1/16 (gradient magnitude is 2× the per-item-path mean of 8). The tail
   scaling and clip-norm paths do not compensate. Only
   `r2_reranker4b_bb4.yaml` sets `batch_backbone: 4`, where 8 positions need two
   windows and the divisor matches. The new metadata records
   `effective_batch_rows` under the observed rule and every step record carries
   the actual `rows`, so new runs can detect the mismatch; the arithmetic is
   unchanged.
2. **Uncertainty weighting adds `log_var/2` per item.**
   `_apply_uncertainty_weight` returns `loss/(2*exp(log_var)) + log_var/2`
   (`supervised.py:123`), and is applied once per item in both the per-item and
   batched loops (`:201`, `:549-581`). Kendall et al. add one `log_var/2` per
   task per step (task-level loss), not one per item, so the effective
   regularizer scales with the number of items of each type and the logged
   `train_loss` includes `n_items * log_var/2` terms. With type-balanced
   sampling this is a systematic pressure on `log_var`; it should be applied to
   a per-type mean once per step.
3. **Optimizer steps with no valid loss still run AdamW.** In both `train_epoch`
   paths `positions` advances even when `loss is None` (skipped label), and
   `_finish_step` (`supervised.py:473-479`) calls `optimizer.step()` after
   `optimizer.zero_grad()`. With zero gradient tensors, AdamW's decoupled weight
   decay still updates parameters, so an accumulation window with only skipped
   rows is not a no-op and still counts in `n_steps`/scheduler cadence.
4. **Seed and hardcoded constants are not arguments in panel-2.**
   `torch.manual_seed(42)` is hardcoded (`train_panel2_lora.py:1407`), as are
   `weight_decay=0.01` (`:1485`) and the clip threshold `1.0` (`:2131`); no
   `--seed` flag exists. The new trace records the literal values and a note so
   a seed sweep cannot be mistaken for a replicated seed.
5. **Resume is weights-only.** Panel-2's `--start-step`/`--load-weights` path
   restores weights and starts AdamW cold (`optimizer_state` note in the
   payload and the new `resume` event); multitask has `--load-heads` only for
   eval or cold-start training and never reads `training_state.pt`. No trainer
   saves a resumable scheduler/optimizer epoch cursor.
6. **History is lost on crash.** `history.json` is written after the loop in
   multitask/v4/judgement/set-head trainers; only per-checkpoint JSON files
   survive an interrupted run. The new JSONL trace flushes every line and
   repairs a torn tail.

## MVP delivered

`model/training/observability.py` (torch-free stdlib; optional matplotlib,
TensorBoard and offline W&B sinks) provides:

- canonical JSONL writer with `run`/`resume`/`step`/`epoch`/`checkpoint`/`end`
  events, NaN-safe JSON, torn-line repair, sequence continuity across resume;
- metadata builder recording git commit/branch/dirty, config digest and file
  fingerprint, dataset fingerprint (file sha256 or item-identity digest), seed
  and torch seed, precision, optimizer/weight decay/schedule/grad clip, batch
  sizes and effective rows, and sanitized machine metadata (no hostname, user,
  home path or exact GPU model by default);
- robust reader that reports malformed lines instead of failing;
- backfill for all existing history formats, panel-2 shard payloads with or
  without `step_losses`, `steps.jsonl`, `provenance.json` and validation
  `checkpoint_*_shard_*.json`;
- plotting (`PNG` via matplotlib when installed, stdlib `SVG` always) of total
  and per-task train/val loss plus LR/grad-norm/throughput diagnostics;
- matched-baseline comparison that checks metadata, aligns epochs and steps and
  reports deltas, treating missing metadata as unconfirmed rather than matched;
- CLI: `python -m model.training.observability {plot,compare,backfill,summary}`.

Wiring:

- `supervised.train_epoch` accepts `step_callback`, `token_counts`, `epoch`,
  `global_step_start`; emits per-step loss, per-type loss, LR, pre-clip grad
  norm, rows/samples, tokens (when supplied), elapsed and throughput. It also
  returns per-type train loss in `train_stats["by_type"]`.
- `supervised.train` and `train_multitask` accept `logger`; write run meta,
  step/epoch/checkpoint records and close stays with the caller.
- `train_multitask.py`: `--metrics-jsonl` (default `<checkpoint-dir>/metrics.jsonl`
  when checkpoint dir is set), `--tensorboard-dir`, dataset item/file
  fingerprints, full metadata, resume detection with `--load-heads`.
- `train_panel2_lora.py`: always writes `metrics_rank{rank}.jsonl` with run
  metadata, per-step loss/per-type loss/LR/grad norm/rows/tokens/throughput,
  per-epoch global loss and stop reference, checkpoint events with weights
  sha256 and validation summary, resume event for `--start-step`/`--load-weights`.
- `train.py`, `calibration.train`, `train_residual.py`, `train_listwise.py`,
  `train_pairwise.py`, `train_judgement.py`, `train_set_head.py`,
  `train_judgement_head.py`: epoch traces (and per-step in judgement/calibration)
  plus run metadata and checkpoint digests; existing `history.json` unchanged.
- `model/docs/training-observability.md`: schema, trainer coverage, plotting,
  comparison, backfill commands and the precise list of unrecoverable fields.

## Backfill of historical artifacts

Procedure and limits are in `model/docs/training-observability.md`
("Backfilling existing logs"). Key points: backfill never edits the source;
output events are marked `backfilled: true`; the run header lists
`unrecoverable` fields per source format. Existing committed
`history.json` files are epoch-only (no per-step curve, no grad norms, no
per-type train loss, no token counts). Historical panel-2 `shard_0.json`
payloads that predate `step_losses` keep only `epoch_mean_loss` and final
validation; `checkpoint_{step}_shard_{rank}.json` provides validation points
only. The research lead's read-only inventory of the training-host artifacts
(26 `shard_0.json` without `step_losses`; leg-1 validation checkpoints at steps
125/250/375/500, no per-step train/val curves retained) matches this limit.

## Phased plan

- Phase 0 (done): audit existing trainers, configs, artifacts and launchers.
- Phase 1 (done): torch-free framework, trainer wiring, torch-free tests,
  backfill and comparison, documentation.
- Phase 2 (not started; needs operator approval and a resource check before
  any machine job):
  1. Decide and test fixes for the `batch_backbone`/accumulation arithmetic and
     per-item uncertainty term behind an explicit flag; keep old behavior
     selectable so past arms stay reproducible.
  2. (W&B CLI/env backend `已完成` in `research/58-wandb-backend.md`; actual
     online W&B run and TensorBoard write check on the training host remain
     pending operator approval and a resource check.)
  3. Merge per-rank panel-2 traces into one logical run for plotting/compare
     (rank 0 + world_size metadata; per-step global reduction or clearly
     labelled per-rank series).
  4. Backfill existing run directories on the hosts that own them, after a
     resource check, into gitignored traces; never commit raw traces.
  5. If per-step loss is needed for v4 item-SGD trainers, add opt-in periodic
     step records (e.g. every N items) without changing their optimization.
