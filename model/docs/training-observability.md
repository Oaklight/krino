# Training observability

The canonical record of a training run is an append-only JSONL trace written
beside its checkpoints: `metrics.jsonl` for single-process runs and
`metrics_rank{rank}.jsonl` for the distributed panel-2 trainer. One JSON object
is one event. The writer flushes every line, repairs a torn trailing line on
reopen, reuses the existing `run_id` on resume, and assigns a continuing `seq`.

## Schema (`krino.train.v1`)

Every event carries `schema`, `run_id`, `kind`, `seq` and `timestamp`.

| kind | when | key fields |
| --- | --- | --- |
| `run` | start | `meta`: `git {commit,branch,dirty}`, `config`, `config_file`, `config_sha256`, `dataset`, `seed`, `torch_seed`, `precision`, `optimizer {name,lr,weight_decay,...}`, `scheduler`, `max_grad_norm`, `batch {per_rank_rows,accumulation_steps,world_size,effective_batch_rows,...}`, sanitized `machine` |
| `resume` | reopened trace | `previous_progress`, `loaded_checkpoint {name,sha256,bytes}`, `start_epoch`, `start_step`, `optimizer_state` (`fresh`/`restored`/`unknown`), `repaired_tail`, `meta` |
| `step` | optimizer step | `step`, `global_step`, `epoch`, `loss`, `losses {task: loss}`, `lr`, `grad_norm`, `samples`, `rows`, `tokens {real,padded,by_type}`, `elapsed_s`, `samples_per_s`, `tokens_per_s`, `memory` |
| `epoch` | epoch end | `epoch`, `train {loss,losses,by_type,...}`, `eval {loss,objective_loss,accuracy,n_items,by_type,by_source}`, `lr`, `elapsed_s`, `samples`, `tokens`, `samples_per_s`, `tokens_per_s`, `checkpoint` |
| `checkpoint` | checkpoint written | `epoch`, `step`, `path` (redacted), `sha256`, `bytes`, `extra` (validation summary, role) |
| `end` | exit | `status`, `extra` |

`grad_norm` is the total gradient norm **before** clipping (the value returned
by `torch.nn.utils.clip_grad_norm_`). `tokens.real` is the sum of token counts
carried by the step's forwards; `tokens.padded` adds padding cost where the
trainer knows it. `samples` counts scored items; `rows` counts positions
consumed, which differs from `samples` when rows are skipped or masked. One
optimizer step consumes exactly `accumulation_steps` positions; `batch_backbone`
only groups forward passes inside a step and does not change the step count or
gradient divisor. A step with no valid loss is not counted and performs no
optimizer update.

For multitask evaluation, `eval.loss` is the historical hard-label CE/soft-CE
loss and `eval.objective_loss` is the trainer objective on the same rows
(teacher KL when teacher probabilities are present, RPS when
`score_loss="rps"`, otherwise CE). Best-checkpoint selection uses
`objective_loss`, falling back to `loss` for older streams.

Paths in `meta` are repository-relative or basenames (`redact_path`). Hostnames,
usernames, home paths and exact GPU model names are excluded from
`machine` by default; `device_type`, `device_count`, rounded
`device_memory_gb`, `torch_version`, `transformers_version`, `python_version`,
`system` and `machine` architecture remain.

## Trainer coverage

| trainer | trace | per-step | per-epoch | resume |
| --- | --- | --- | --- | --- |
| `train_panel2_lora.py` | `metrics_rank{rank}.jsonl` | loss, per-type loss, LR, grad norm, rows, tokens (real/padded), throughput | epoch mean + global per-type loss + reweighted/frozen stop reference | `--start-step` + `--load-weights` appends a `resume` event; optimizer state is cold |
| `train_multitask.py` | `<checkpoint-dir>/metrics.jsonl` or `--metrics-jsonl` | loss, per-type loss, LR, grad norm, rows, throughput | train + aggregate/per-type/per-source eval | `--load-heads` appends a `resume` event; optimizer starts cold |
| `train.py` | `<checkpoint-dir>/metrics.jsonl` | loss, LR, grad norm, rows | train + eval | none |
| `train_calibrated.py` / `model.training.calibration.train` | `<checkpoint-dir>/metrics.jsonl` | total loss, LR, grad norm, rows (task/calibration split not separated) | train + eval | none |
| `train_residual.py`, `train_listwise.py`, `train_pairwise.py` | `<output>/metrics.jsonl` | no step records (per-item SGD) | train loss/kl/ce + eval accuracy/corrected/by-type | none |
| `train_judgement.py` | `<output>/metrics.jsonl` (rank 0) | loss, LR, grad norm, rows, throughput | train + eval | none |
| `train_set_head.py`, `train_judgement_head.py` | `<output-dir>/metrics.jsonl` | no step records | epoch train/eval metrics | none |

Existing `history.json` files are still written unchanged. `train_multitask.py`
also accepts `--tensorboard-dir DIR`. TensorBoard is optional; a missing
package is recorded in the trace's `sinks` list and does not fail the run.

## Optional W&B mirror

Local JSONL is the source of truth. W&B is an off-by-default mirror of the
same events; losing W&B never loses training metrics. The mirror never reads
credentials, never calls `wandb.login()`, and never uploads files, datasets or
artifacts. A missing package, failed `wandb.init` or failed `log` call is
recorded (exception type only, never the message) and does not fail training.

Modes are strict:

- `disabled` (default): no `wandb` import, no init, no network.
- `offline`: writes W&B files only under `--wandb-dir` / `KRINO_WANDB_DIR`.
- `online`: explicit opt-in only; requires prior interactive `wandb login` and
  `anonymous="never"` (no anonymous fallback). Do not enable it until the
  operator has configured the account and approved connectivity.

Configuration precedence is CLI flag > `KRINO_WANDB_*` environment >
`WANDB_PROJECT`/`WANDB_ENTITY`/`WANDB_BASE_URL` (standard W&B variables) >
default:

| setting | CLI (`train_multitask.py`, `train_panel2_lora.py`) | environment | default |
| --- | --- | --- | --- |
| mode | `--wandb-mode disabled|offline|online` | `KRINO_WANDB_MODE` | `disabled` |
| project | `--wandb-project` | `KRINO_WANDB_PROJECT`, then `WANDB_PROJECT` | `krino` |
| entity | `--wandb-entity` | `KRINO_WANDB_ENTITY`, then `WANDB_ENTITY` | wandb account default |
| base URL | `--wandb-base-url URL` | `KRINO_WANDB_BASE_URL`, then `WANDB_BASE_URL` | W&B SDK default |
| directory | `--wandb-dir DIR` | `KRINO_WANDB_DIR` | wandb default |
| tags | `--wandb-tags a,b` | `KRINO_WANDB_TAGS` | none |
| group | none | `KRINO_WANDB_GROUP` | run id |

All other trainers that construct `RunLogger` honor the environment variables.
In `train_panel2_lora.py` only rank 0 starts W&B; other ranks force disabled.

`WANDB_BASE_URL` covers self-hosted or dedicated W&B-compatible deployments
such as Forge endpoints. When a base URL is resolved, the sink passes it to
`wandb.init` through `wandb.Settings(base_url=...)`; it never writes
`WANDB_BASE_URL`, never changes login credentials and never calls `wandb.login`.
If the SDK cannot construct `Settings(base_url=...)`, the sink proceeds only when
the existing `WANDB_BASE_URL` environment value already matches the resolved
URL; otherwise it records a sink note and leaves W&B unavailable. Do not assume
the dashboard URL is `https://wandb.ai/<entity>/<project>`: confirm the
destination in the operator's deployment configuration, and use the dry-run
`base_url` and `base_url_source` fields to see the effective endpoint.

Payload recorded: sanitized run metadata (`git`, `config`, `config_sha256`,
`dataset`, `seed`, `precision`, `optimizer`, scheduler, batch, sanitized
`machine`); per-step and per-epoch total/per-task losses, LR, grad norm,
tokens, memory and throughput; heldout metrics attached to checkpoint events
(`extra.eval`, `extra.jevbench`); and checkpoint references in the summary
(redacted basename, role, step/epoch, sha256, bytes). Panel-2's `run` metadata,
step extras and shard payload also record `optimizer_precision` (mode
`fp32-native`, `fp32-master`, `bf16-legacy` or `not_used_eval_only`, plus the
memory plan when checked) and the shard payload records
`optimizer_state_dtypes`; a full-FT bf16 run with `--optimizer-precision auto`
refuses an unsafe fp32-master memory plan before training starts. With
`--fsdp2`, the same reports carry `fsdp2: true`, `sharding: "fsdp2"`, a
`sharding_report` (blocks, mesh, local/global parameter elements), and the
payload records `fsdp2_enabled`, `fsdp2`, `weights_format:
"fsdp2_full_state_dict"` and `weights_dtype: "float32"` when rank 0 saves the
gathered checkpoint. Credential-like keys
(`api_key`, `auth_token`, `password`, `secret`, `credential`, and hyphenated
variants) are removed recursively; token-count keys such as
`max_batch_tokens` and `token_counts` are kept. Absolute paths are reduced to
basenames. No artifact-upload API is called.

Dry-run smoke test (never imports `wandb`, never uses network):

```bash
python -m model.training.observability wandb-dry-run
KRINO_WANDB_MODE=offline KRINO_WANDB_PROJECT=krino \
    python -m model.training.observability wandb-dry-run --trace RUN/metrics.jsonl
```

The output reports mode/project/entity, effective `base_url` and
`base_url_source` (`cli`, `krino_env`, `wandb_env` or `sdk_default`), redacted
directory, step/epoch/checkpoint counts, synthetic or trace metric keys, missing
metadata keys, redacted checkpoint references, and `wandb_imported: false`,
`network_used: false`, `artifact_uploads: false`. URL userinfo, query and
fragment are removed from displayed URLs.

Secure account setup is an operator action on the training host:

1. In the approved training environment install the client if needed:
   `python -m pip install wandb`.
2. Run `wandb login` interactively and enter the key only at the prompt. Do not
   put the key on a command line, in shell history, in the repo, in `.env`, or
   in a message. Do not copy `~/.netrc` into the repository.
3. Confirm the dry-run output above while W&B mode is still `disabled`,
   including `base_url` and `base_url_source`. If the deployment already has
   `WANDB_BASE_URL` configured, do not overwrite it or re-login; verify that the
   resolved URL is your deployment endpoint and confirm its dashboard
   destination separately.
4. Enable `offline` first for one approved run; enable `online` only after the
   operator approves connectivity and has checked the redacted payload.

## Plotting

```bash
python -m model.training.observability plot RUN/metrics.jsonl \
    --out-dir RUN/plots --prefix loss_curves --formats png,svg
```

The plot contains training loss (total + per-task/component when logged) and
validation loss (or accuracy when loss is absent). With matplotlib, a second
diagnostics figure for LR, gradient norm and throughput is also written when
those series exist, and PNG/SVG are produced in both formats. Without
matplotlib, an SVG loss plot is written by the stdlib renderer and PNG is
reported under `skipped`.

## Comparing a run to a matched baseline

```bash
python -m model.training.observability compare BASELINE/metrics.jsonl \
    CANDIDATE/metrics.jsonl --out compare.json
```

The comparison first checks metadata that decides whether the runs are matched:
`seed`, `torch_seed`, `precision`, `optimizer.name`, `optimizer.lr`,
`optimizer.weight_decay`, `dataset.digest`, `config_sha256`, `world_size`,
`batch.effective_batch_rows`, `batch.accumulation_steps`,
`batch.batch_backbone`, `max_grad_norm`. A field that differs or exists on only
one side sets `matched: false`. A field absent from both is listed under
`unrecorded` and does not confirm a match. It then reports per-epoch deltas for
common epochs and step-loss deltas for common steps. A backfilled trace without
live metadata is reported as unconfirmed (`missing` mismatches), not matched.

## Backfilling existing logs

Backfill never edits the source file. Write the output outside the source (in
the gitignored run directory or a scratch directory), and do not commit traces
that have not been redacted.

Single file:

```bash
python -m model.training.observability backfill RUN/history.json \
    --output RUN/metrics.backfilled.jsonl
```

Whole run directory (combines `provenance.json`, `history.json`, `steps.jsonl`,
`shard_*.json` and `checkpoint_*_shard_*.json` when present):

```bash
python -m model.training.observability backfill RUN \
    --output RUN/metrics.backfilled.jsonl
```

The backfilled trace starts with a `run` event whose `meta.backfill` records
the source format, redacted source fingerprints and `unrecoverable` list.
Events carry `backfilled: true` and `source_format`. Recognised formats:
`multitask` and `supervised` history lists (`train`/`eval` dicts),
`residual_listwise_paiwise` (flat `train_loss`/`accuracy`/`corrected`),
`judgement`, `set_head`, `judgement_head`, `panel2_payload` (`shard_*.json`,
with or without `step_losses`), and `steps_jsonl`. A payload without
`step_losses` yields only an epoch record from `epoch_mean_loss` and
`val_counts`.

What cannot be reconstructed from historical logs:

- **Per-step curves** for trainers that only wrote `history.json`: the file is
  written once at the end (or per epoch) and never contained micro-step losses.
  Historical panel-2 `shard_0.json` files that lack `step_losses` keep only
  `epoch_mean_loss` and final validation; their per-step loss is gone.
- **Per-type training loss** for the multitask family: `history.json` stores
  only the sampled mixture mean, not per-type training losses.
- **Gradient norms** everywhere: no trainer logged them before this module.
- **Per-step LR and scheduler values**: multitask stores one epoch-end LR per
  epoch; panel-2 stores `args.lr` and applies warmup without logging it; v4
  scripts run constant LR with no scheduler.
- **Tokens and throughput**: multitask and v4 histories have no token counts;
  epoch throughput is derivable as train items / `elapsed_s`, per-step
  throughput is not. Panel-2 `phase_profile_rank*.json` contains timings only
  for the profiled steps.
- **Precision, optimizer name, weight decay, scheduler config**: absent from
  most histories. Where v4 scripts omitted `weight_decay` from `AdamW(...)`,
  the effective value is the torch default 0.01; that is recorded as a note,
  not observed in the original log. Historical panel-2 payloads do not record
  seed 42, AdamW weight decay 0.01 and clip threshold 1.0. New panel-2 runs
  expose `--seed`, `--weight-decay` and `--max-grad-norm`, with defaults 42,
  0.01 and 1.0 preserving the legacy behavior.
- **Git commit and dataset fingerprint**: available only when
  `provenance.json` or a pinned `plan_sha256`/`weights_sha256` exists. The
  multitask history has neither.
- **Checkpoint contents and optimizer state**: `best_heads.pt` stores trainable
  heads only; panel-2 `--start-step` starts AdamW cold; Adam moments are never
  written to history. Validation checkpoints (`checkpoint_*_shard_*.json`
  without `step_losses`) contribute a `checkpoint` event with validation
  accuracy only.
- **Per-type validation loss** in the v4 and panel-2 histories: those logs
  store accuracy (and corrected accuracy) by type, not loss by type.

## Tests

```bash
python -m pytest tests/test_observability.py tests/test_observability_wandb.py
```

These run without torch, matplotlib, wandb, an account or network access; the
W&B tests use an in-process fake module. `tests/test_observability_trainer.py`
runs in the CPU torch CI lane and pins the `train_epoch`/`train` integration.
