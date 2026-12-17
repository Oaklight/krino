# 59 — Training correctness fixes (P0/P1)

Status: implementation and tests `已完成`; torch-free suite `已验证` locally;
tiny CPU torch tests `已验证` on the designated training interpreter with CUDA
hidden; GPU smoke test `跳过` (no GPU work was needed); no full or production
experiment was launched and no dataset was uploaded.

Scope: targeted arithmetic/correctness fixes found by the observability audit
(`research/56-training-observability.md`) after explicit owner authorization.
Historical logs and committed arms are not rewritten; new runs use the fixed
math and record the configuration.

## P0 fixes

### 1. `batch_backbone` / `accumulation_steps` scaling and step count

Before: the per-item path stepped every `accumulation_steps` positions and
divided each loss by `accumulation_steps`, but the batched path took one step
per whole `batch_backbone` window. With the common `batch_backbone=16`,
`accumulation_steps=8` configuration, one step covered 16 rows and each loss
was divided by 8 (2x the intended per-row scale; half the intended step count).

After (`model/training/supervised.py`): each optimizer step is exactly the next
`accumulation_steps` positions. `batch_backbone` windows are confined inside the
step (`min(batch_backbone, remaining positions in the step)`); the gradient
divisor is the step's position count, matching the per-item path for full and
tail steps. `model/scripts/train_multitask.py` now records
`per_rank_rows = accumulation_steps` and notes the corrected rule.

Regression: `tests/test_training_correctness.py` compares per-item and batched
paths across `(batch_backbone, accumulation_steps)` combinations including the
old failing `(16, 8)` case, asserting equal step counts, mean loss and final
parameters.

### 2. Skipped-only accumulation windows

Before: an accumulation window containing only skipped rows still called
`clip_grad_norm_` and `optimizer.step()`, and counted a step. With zero gradient
tensors AdamW could apply decoupled weight decay, and the callback/scheduler
cadence counted the empty step.

After (`model/training/supervised.py`): a step records whether any valid loss
reached backward. If none did, no optimizer step occurs and `n_steps`/step
callbacks do not advance. In distributed mode ranks still call the same
collectives; `model/training/distributed.py::any_rank_true` reaches a global
decision and every rank steps together or skips together. `zero_grad` uses
`set_to_none=True` so stale zero tensors cannot drive weight decay.

Regression: skipped-only per-item and batched windows assert zero optimizer
calls, zero step records and unchanged parameters; an AdamW case with a valid
step followed by a skipped-only window asserts only the valid step counts.

### 3. Uncertainty task weighting

Before: `loss / (2 * exp(log_var)) + log_var / 2` was applied once per item,
then divided by `accumulation_steps` (or a tail factor), so the regularizer
scaled with item counts and the data term was not a per-type mean.

After (`model/training/supervised.py`): the data term is the per-type mean
`loss / (count * 2 * exp(log_var))`, where `count` is the number of scored
items of that type in the optimizer step. `log_var / 2` is added and
backpropagated once per active type per optimizer step. `compute_loss` applies
the data term only; `train_epoch` owns the step-level regularizer. `by_type`
buckets include the type's regularizer once per step so buckets sum to the
step loss.

Regression: a one-noul/one-choice step asserts `d/d(log_var) = 0.5 -
mean_loss/2` for each active type, the score `log_var` stays untouched, and
the data-term helper divides by the item count.

### 4. Masked / skipped row denominators

- `model/scripts/train_residual.py`: `train_loss` now divides by
  `objective_rows` (rows whose loss entered backward/optimizer), not by
  `len(order)` that included masked zero rows; `kl_mean`/`ce_mean` and
  `train_loss_task` keep task-row denominators. Both `objective_rows`,
  `task_rows` and `masked_rows` are recorded.
- `model/scripts/train_pairwise.py`: rows skipped for invalid gold or missing
  distractor are counted in `skipped_rows`; `train_loss`, `kl_mean` and
  `ce_mean` divide by processed `task_rows`, and throughput uses `task_rows`.
- `model/scripts/train_listwise.py` already divided by `task_rows`; unchanged.
- Shared arithmetic lives in `model/training/epoch_metrics.py`.

Regression: `tests/test_epoch_metrics.py` pins masked/skipped denominator
cases and zero-safe empty epochs.

## P1 fixes

### 5. Objective vs validation reporting and checkpoint selection

`model/training/supervised.py::_eval_item` now computes both:
- `loss`: the historical hard-label CE/soft-CE loss (so legacy numbers remain
  comparable);
- `objective_loss`: teacher KL when teacher probabilities are present, RPS when
  `score_loss="rps"`, otherwise CE -- the same per-item loss the trainer uses.

`eval_epoch_detailed` passes the objective column to
`model/evaluation/breakdown.py`, which reports `mean_objective_loss` alongside
`mean_loss` in aggregate/by-type/by-source buckets. Multitask history and trace
events include `eval.objective_loss` (logged as `eval/objective_loss`);
`format_detailed_eval` prints it when present. Best-checkpoint selection in
`train` and `train_multitask` uses `mean_objective_loss` with fallback to
`mean_loss` for older streams. Distributed evaluation merges
`mean_objective_loss` weighted by item count.

### 6. Panel-2 hardcoded hyperparameters

`model/scripts/train_panel2_lora.py` now exposes:
- `--seed` (default 42) for `torch.manual_seed`;
- `--weight-decay` (default 0.01) for AdamW;
- `--max-grad-norm` (default 1.0) for clipping.

Defaults preserve existing panel-2 behavior; run metadata and optimizer notes
record the actual values. Resume remains weights-only (optimizer state cold),
which is still recorded as `optimizer_state: fresh` rather than changed here.

## Test commands and results

Local (torch-free interpreter):

```bash
python -m pytest tests/test_epoch_metrics.py tests/test_eval_breakdown.py
python -m pytest tests/
```

- targeted torch-free suites passed (`26 passed` for epoch metrics + breakdown);
- full torch-free suite passed: `1892 passed, 59 skipped`;
- `py_compile` on all changed Python files passed; `ruff check` on the changed
  core modules and new tests passed; pre-existing lint findings in legacy
  scripts and tests were left untouched.

Tiny CPU torch tests on the approved training interpreter (resource-checked
host, CUDA hidden, no dataset download, no GPU work):

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest \
  tests/test_training_correctness.py tests/test_observability_trainer.py \
  tests/test_train_mlp_lr.py tests/test_multitask_optim.py tests/test_rps_loss.py -q
# 67 passed

CUDA_VISIBLE_DEVICES="" python -m pytest \
  tests/test_training_correctness.py tests/test_observability_trainer.py \
  tests/test_eval_breakdown.py tests/test_distributed.py \
  tests/test_unanswerable_pairs.py tests/test_listwise_scripts.py -q
# 91 passed
```

GPU smoke test: `跳过` (no GPU experiment was needed; CPU tiny training tests
exercise the changed math). No full/background jobs were started.

## Behaviour changes to expect

- New multitask runs with `batch_backbone > 0` may take more optimizer steps and
  use different gradient scaling than old runs when `batch_backbone` and
  `accumulation_steps` differed; old `history.json`/`metrics.jsonl` remain
  unchanged and comparable only with the recorded metadata.
- Skipped-only accumulation windows no longer count as steps or apply weight
  decay.
- Uncertainty-weighted runs use per-type mean data terms and one regularizer
  per active type per step; previous log_var trajectories are not directly
  comparable.
- Residual/pairwise `train_loss` is now a valid-row mean; compare against old
  runs only after accounting for mask counts.
- Multitask checkpoint selection for teacher-distilled or RPS runs now follows
  the training objective; `eval.loss` remains reported for continuity.
- Panel-2 defaults are unchanged; new flags allow explicit overrides.
