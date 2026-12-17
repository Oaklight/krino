# 62 — Numerical correctness and distributed normalization for multi-GPU training

Status: engineering fixes `已完成`; CPU multi-process and precision tests
`已验证`; tiny CUDA precision smoke `已验证`; full-FT 4B fp32-master training
on the recorded training device `阻塞` (memory preflight refuses it); no full
experiment, no scaling benchmark, no dataset change and no online upload ran.
Baseline: `main` at `e06a1a8` (after `research/59` and `research/60`).

Scope: address the two P0 items in the multi-GPU audit
(`research/60-multigpu-training-plan.md`, branch `research/60-multigpu-training-plan`)
before multi-GPU scaling. Data-governance files and worktrees were not edited.

## 1. Full-FT low-precision optimizer precision

### Problem

`train_panel2_lora.py --full-ft` loads the 4B backbone in bfloat16 and passed
the trainable bfloat16 parameters directly to `torch.optim.AdamW`. AdamW then
created bfloat16 `exp_avg`/`exp_avg_sq` states, where `eps=1e-8` is smaller
than the bfloat16 spacing and small updates round away. The checked
`jev` interpreter has native PyTorch only (`torch 2.11.0+cu128`,
`transformers 5.21.0`); `accelerate`, `bitsandbytes`, `torchao` and
`deepspeed` are absent, so no third-party mixed-precision optimizer was
available.

### Numerical strategy (`model/training/precision.py`)

`FP32MasterAdamW` keeps low-precision model parameters in the model for
forward/backward compute and creates fp32 master parameters for them. The
native `torch.optim.AdamW` runs on the master parameters (fp32 master weight,
fp32 gradient, fp32 first/second moments, `eps=1e-8`); already-fp32 model
parameters (heads/LoRA) pass through unchanged. Around each optimizer step:

1. autograd produces gradients on the model parameters in their compute dtype;
2. `load_grads_from_model()` copies low-precision gradients into fp32 master
   gradients (and clears the model gradients);
3. cross-rank reduction and `clip_grad_norm_` act on `gradient_params` (the
   fp32 master parameters and any pass-through fp32 parameters);
4. `optimizer.step()` updates the fp32 masters and `sync_to_model()` copies
   them back to the low-precision model parameters;
5. `zero_grad(set_to_none=True)` clears both master and model gradients.

`param_groups`/`state` delegate to the native AdamW, so the panel-2 linear
warmup LR schedule reaches the same groups. `state_dict()`/`load_state_dict()`
delegate to native AdamW for callers that save moments; the wrapper test
round-trips them. The panel-2 trainer still saves weights only and records
`optimizer_state: fresh`; on resume `build_optimizer` rebuilds fp32 masters
from the strictly loaded weights (a weights-only checkpoint cannot retain the
extra fp32 low bits of the masters).

Memory cost is 16 bytes per low-precision parameter: fp32 master weight (4),
fp32 master gradient (4) and two fp32 Adam moments (8). For 4.02B trainable
parameters that is 64.32 GB (59.9 GiB) of additional state over the loaded
bf16 weights. The recorded full-FT peak was 83.84 GiB at a 4096-token cap
(about 30 GiB static plus about 54 GiB activation), so
adding fp32 masters does not fit on that device; a blanket fp32 model would
be worse.

`build_optimizer()` (`requested` = `auto`, `fp32-master` or `bf16-legacy`)
therefore selects and reports the mode. On full-FT with low-precision trainable
parameters, `auto` runs `preflight_master_memory()` before allocating masters:
the plan needs 16 bytes per parameter plus a reserve of
`max(4 GiB, 0.33 * total device memory)` by default (override with
`--optimizer-memory-reserve-gib`). If the plan does not fit, it raises
`OptimizerMemoryError`; `train_panel2_lora.py` turns that into a CLI
`SystemExit` with the required/free/reserve numbers and alternatives. On CPU or
outside the CUDA path the memory check is a note-only pass. `bf16-legacy` keeps
the old native AdamW on bf16 parameters only as an explicit numeric-risk
fallback. `--eval-only` and non-full-FT/LoRA runs keep native AdamW.

Panel-2 wiring (`model/scripts/train_panel2_lora.py`):

- new flags `--optimizer-precision {auto,fp32-master,bf16-legacy}` (default
  `auto`) and `--optimizer-memory-reserve-gib`;
- `optimizer_precision` (including memory plan where CUDA checked it) is
  recorded in the `run` metadata, shard payload and step extra; the payload
  also records `optimizer_state_dtypes`;
- `_reduce_bucket` now accumulates bfloat16/float16 gradient buckets in fp32
  before all-reduce and casts the averaged result back; fp32 buckets keep the
  direct path. This applies even on the explicit legacy path;
- `trainable` is still passed to the optimizer builder, but reduction and
  clipping use `optimizer.gradient_params` when the wrapper is active.

Result: 4B full-FT fp32-master is **not** claimed fixed for the recorded
training device. It is blocked by default with an actionable error; alternatives are
LoRA/head training, parameter/optimizer sharding (FSDP2/ZeRO), a larger-memory
device, or explicit `--optimizer-precision bf16-legacy` with accepted numeric
risk. Tiny full-FT checkboxes, LoRA/head runs, and any model whose master state
fits the preflight work through the fp32-master path.

## 2. Distributed loss and gradient normalization

### Existing reduction semantics

`model/training/distributed.py::average_gradients` sums each parameter's local
gradient across ranks and divides by `world_size`. A local loss term therefore
needs to carry `world_size` times its contribution to the global objective if
the post-average gradient is to equal the single-rank reference.

### Supervised multitask training (`model/training/supervised.py`)

- **Non-uncertainty path**: unchanged in arithmetic. Every rank consumes the
  same number of positions per optimizer step, and local valid losses are
  divided by the local step position count. Averaging the per-rank gradients
  gives the global valid-position mean even when ranks have unequal
  valid/skipped counts. `_loss_type_for_item` already returns `None` for
  skipped choice labels, matching the loss branches.
- **Uncertainty weighting**: before backward, each rank counts objective-
  eligible items per type inside the step and `gather_type_counts()` sums the
  counts and active-rank flags with one int64 all-reduce. The per-type
  denominator is now the global count, not the local count. The local
  weighted loss for backward is `logged * world_size`; after
  `average_gradients`, the gradient is the global per-type mean. The logged
  value stays `logged`. The `log_var / 2` regularizer is added once per
  globally active type: an active rank adds `(log_var / 2) *
  (world_size / active_count)` so the averaged gradient is exactly `1/2`, and
  logs `(log_var / 2) / active_count`; `gather_train_stats` item-weighting
  sums the shares to one regularizer per active type. `allreduce_world` is 1
  when no process group is initialized (local single-rank behavior).
- **Empty / fully skipped ranks**: `gather_type_counts`, `any_rank_true` and
  `average_gradients` are called on every rank at every step boundary; a step
  with no valid loss on any rank performs no optimizer step on any rank. The
  global step decision is the existing `any_rank_true` OR-reduction.
- **Merged stats**: `gather_train_stats` now takes `max` of per-rank
  `n_steps` (the synchronized step count) instead of summing rank copies, and
  records `n_steps_disagreement` if ranks ever differ. Item counts, skipped
  counts, mean loss and per-type losses remain item-weighted.

Single-rank behavior is preserved: with `world_size=1` the new counts and
weight factors reduce to the previous local arithmetic.

### Judgement training (`model/scripts/train_judgement.py`)

- The step denominator is now the group-wide valid row-weight sum:
  `all_reduce_sum(local_valid, world_size)` uses a float64 tensor.
- Each rank's unmasked row term is multiplied by `world_size / global_valid`;
  `average_gradients` divides by `world_size`, yielding the global valid-row
  mean. The logged contribution divides that factor back out, and
  `reduce_step()` now sums the per-rank global contributions and row counts
  instead of averaging rank losses.
- A rank with no local valid rows still calls `average_gradients` and reduces
  its row counts; `global_valid > 0` controls whether all ranks clip and step.
  When the group has no valid rows, every rank skips `optimizer.step()` and
  zeros gradients. Step records add `global_valid_rows` and `stepped`.
- Single-rank behavior in the normal case is unchanged (scale `1/valid`, same
  loss).

## 3. Tests and results

All commands used temporary copies outside the working tree and no dataset
downloads. Public commands below omit the operator-local hostname and absolute
interpreter path.

### New deterministic tests

- `tests/test_distributed_training.py`: real two-process CPU gloo training via
  `torch.multiprocessing.spawn` and a file init method.
  - `mixed_skips` compares one rank on the combined global items with two ranks
    on unequal shards, including an all-skipped rank in step 2 and mixed
    noul/choice/score types. It runs both plain and uncertainty modes and
    compares parameter deltas, `log_var` deltas, `n_steps`, item/skipped
    counts, mean loss and per-type losses; tolerance `atol=1e-5`.
  - `all_empty` gives both ranks only skipped choice rows and checks zero
    steps, zero items, 8 skipped rows and unchanged parameters without
    deadlock.
  - `test_two_rank_judgement_helpers_sum_global_contributions` checks
    `reduce_step` sums per-rank loss/row contributions and `all_reduce_sum`
    sums a float64 scalar across two ranks.
- `tests/test_training_precision.py`: memory plan blocks 4.02B on a
  constrained free/total pair and allows a 100M model; mode selection and
  memory refusal; two AdamW steps match a direct fp32 reference including
  clipping, weight decay, LR changes, bf16->fp32 parameter sync and state
  dtype; state-dict round trip; fp32 all-reduce of a bf16 gradient bucket;
  a CUDA-only tiny smoke test (two steps on `cuda:0` against the fp32
  reference).
- `tests/test_distributed.py`: updated the `gather_train_stats` expectation
  from summed `n_steps` to synchronized step count.
- `tests/test_panel2_lora_rows.py`: added a full-FT bf16 fake-model run that
  checks the `fp32-master` mode and `torch.float32` optimizer state in the
  payload.

### Commands and outputs

Local torch-free interpreter:

```bash
python -m pytest tests/
# 1892 passed, 61 skipped in 29.66s
python -m py_compile model/training/precision.py \
  model/training/distributed.py model/training/supervised.py \
  model/scripts/train_panel2_lora.py model/scripts/train_judgement.py \
  tests/test_distributed_training.py tests/test_training_precision.py \
  tests/test_distributed.py tests/test_panel2_lora_rows.py
# passed
```

Training-interpreter CPU tests (CUDA hidden, Python 3.12.16,
torch 2.11.0+cu128, transformers 5.21.0):

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest \
  tests/test_distributed.py tests/test_distributed_training.py \
  tests/test_training_precision.py tests/test_training_correctness.py \
  tests/test_observability_trainer.py tests/test_judgement_trainer.py \
  tests/test_judgement_objective.py tests/test_multitask_optim.py \
  tests/test_rps_loss.py tests/test_lora_v4_trainers.py \
  tests/test_panel2_lora_rows.py -q
# 231 passed, 1 skipped, 1 warning in 25.59s
```

The skipped test is the CUDA-only precision smoke; the warning is the
pre-existing panel-2 `float(loss_of(row))` warning, not introduced here.

Tiny CUDA smoke (after an idle-GPU check reported all devices at baseline):

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest \
  tests/test_training_precision.py::test_fp32_master_cuda_tiny_smoke -q
# 1 passed in 3.81s
```

No full model, dataset or scaling run was launched. The GPU smoke touched only
two tiny parameters and freed its process memory on exit.

## 4. Performance and memory tradeoffs

- fp32 master state costs 16 extra bytes per low-precision trainable parameter
  and adds one device-to-device gradient copy plus one master-to-model copy
  per optimizer step.
- Clipping and optimizer work happen in fp32 on masters; forward/backward
  compute stays bf16.
- Panel-2 gradient buckets that are bf16/fp16 are converted to fp32 for the
  all-reduce, which doubles bucket communication bytes relative to the old
  bf16 all-reduce while avoiding bf16 summation rounding.
- Distributed uncertainty weighting adds one small int64 all-reduce per
  optimizer step when `log_vars` are enabled; plain distributed training keeps
  its existing collective sequence.

## 5. Remaining risks and follow-ups

- 4B full-FT with fp32 masters does not fit on the recorded training device;
  the default now refuses it instead of OOMing. A real 4B full-FT launch still
  needs sharding or a larger device, or an explicit operator decision to use
  `bf16-legacy`.
- Model gradients are produced and accumulated by autograd in the model's
  compute dtype (bfloat16 for full-FT) within a step and promoted to fp32 only
  before reduction/clipping/AdamW. The optimizer moments, master values and
  communication are fp32; bf16 gradient accumulation inside a step remains a
  numeric approximation not changed here.
- Panel-2 resume is still weights-only with a fresh AdamW; exact continuation
  would also need the fp32 master values and Adam moments saved. The wrapper
  exposes `state_dict()`/`load_state_dict()` for a future trainer change.
- The two-process gloo tests exercise the supervised trainer end to end and
  the judgement helper arithmetic; they do not run the full judgement model
  loop with real readout/backbone modules. No real-model CUDA distributed run
  or scaling benchmark was run.
- The 4B full-FT memory preflight relies on `torch.cuda.mem_get_info` at
  optimizer-build time and a default reserve; an operator override
  (`--optimizer-memory-reserve-gib`) can deliberately weaken that guard.

## 6. Files changed

- `model/training/precision.py` (new)
- `model/training/distributed.py`
- `model/training/supervised.py`
- `model/scripts/train_panel2_lora.py`
- `model/scripts/train_judgement.py`
- `tests/test_distributed.py`
- `tests/test_distributed_training.py` (new)
- `tests/test_training_precision.py` (new)
- `tests/test_panel2_lora_rows.py`
- `model/docs/training-runbook.md`, `model/docs/training-observability.md`
