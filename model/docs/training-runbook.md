# Training runbook (minimal)

This is the short guide to what training exists in Krino, what its logs mean,
and what to check before reading or starting a run. The full event schema and
backfill details are in `training-observability.md`.

## 1. The five training families

| family | entrypoints | trains | objective | optimizer / selection | logs |
| --- | --- | --- | --- | --- | --- |
| frozen-backbone head training | `model/scripts/train_multitask.py`, `train.py`, `train_calibrated.py` | backbone frozen; decision heads (+ optional projector) | per-item CE / BCE / teacher KL; score loss `ce` or `rps` | AdamW, warmup+cosine per epoch; best epoch by aggregate eval mean loss | `history.json` per epoch; new `metrics.jsonl` with per-step and per-epoch records |
| residual / listwise / pairwise (v3/v4 legacy) | `train_residual.py`, `train_listwise.py`, `train_pairwise.py` | frozen backbone + small head (optional LoRA), fused with cached base distribution `log p_base + alpha * head` | weighted KL + CE (residual/listwise); pair KL + CE (pairwise) | per-item AdamW (batch 1), default weight decay 0.01, constant LR; early stop by chance-corrected accuracy | flat `history.json` per epoch; `jevbench.json` beside some arms |
| panel-2 code readout | `train_panel2_lora.py` | LoRA adapters or every backbone parameter | listwise CE over K option-token codes (`ce`, `mix` with RPS, `rps`) | AdamW lr 1e-3, wd 0.01, bf16, optional warmup, optional multi-rank; stop rule on reweighted epoch loss vs frozen sample | `shard_{rank}.json`, `checkpoint_*`, `phase_profile_*`, new `metrics_rank{rank}.jsonl`; most historical artifacts are host-only |
| judgement readout | `train_judgement.py` | frozen backbone + LoRA/scaling (margin `log P(yes) - log P(no)`) | row-normalised BCE on option margins; `answerable=false` rows masked | AdamW separate backbone/head LR, config weight decay, constant LR | `history.json`, `provenance.json`, optional `steps.jsonl`; new `metrics.jsonl` |
| cached-state heads | `train_set_head.py`, `train_judgement_head.py` | one small head on precomputed hidden states | set-head: softmax CE over options; judgement-head: BCE, weighted BCE or calibrated | AdamW; set-head selects min eval NLL; judgement-head selects eval loss | `head.pt` + adjacent JSON with `history`; new `metrics.jsonl` |

Everything else under `model/scripts/eval_*`, `logit`/`reranker` scripts is
evaluation or zero-shot readout, not training.

## 2. Read the numbers before trusting a comparison

- `train_loss` is the optimized quantity for that run, not a universal loss.
  Multitask mixes types by sampling; residual/listwise log weighted KL+CE;
  panel-2 logs listwise CE/RPS. Do not compare raw train loss across families.
- Validation loss is not always the training objective. New multitask streams
  report legacy `eval.loss` and objective-aligned `eval.objective_loss`
  separately, and select on `objective_loss`; calibration and legacy histories
  still expose only their historical loss (or no validation loss).
- Checkpoint selection differs: aggregate eval loss (multitask), corrected
  accuracy (residual/listwise/pairwise), eval NLL (set-head), eval loss
  (judgement-head), reweighted-loss stop rule (panel-2).
- Masked/skipped row denominators are now valid-row counts: residual
  `train_loss` averages rows that entered the objective and keeps
  `train_loss_task` for task rows; listwise and pairwise divide by task rows.
  See `research/59-training-correctness-fixes.md`.
- Old logs are epoch-level and lack seed/config/weight-decay/git/data pins
  unless `provenance.json` or a manifest row records them. Backfilled traces
  mark what is missing and compare as unconfirmed against live runs.

## 3. Inspect an existing run

```bash
# 1. Convert an old history.json or a whole run directory to a trace (never edits source)
python -m model.training.observability backfill RUN_DIR \
    --output observability/trace.jsonl

# 2. Check metadata and counts
python -m model.training.observability summary observability/trace.jsonl

# 3. Plot loss curves (SVG works without matplotlib; PNG when installed)
python -m model.training.observability plot observability/trace.jsonl \
    --out-dir observability/plots --formats svg

# 4. Compare a candidate against a baseline trace
python -m model.training.observability compare BASELINE.jsonl CANDIDATE.jsonl \
    --out observability/compare.json
```

Where to look:

- Residual arms: `model/experiments/residual/<arm>/` (a few arms keep
  `history.json` under `residual.pt/history.json`; pass that directory or the
  file to `backfill`). The append-only ledger is
  `model/experiments/residual/manifest.jsonl`; the closeout is
  `research/24-v3-closeout.md`.
- v4 listwise arms: `results/gate/v4_listwise_s42`, `_s43_split42`,
  `_s44_split42`.
- Early single-benchmark and multitask summaries: `model/experiments/train_*.json`,
  `model/experiments/sweep_lr/*.json`, `model/experiments/ordinal_*.json`,
  `model/experiments/arch_06b_loraAll_last_10ep_s123_epochs.json`.
- Set-head and selected judgement-head: `model/experiments/set_head/head.json`,
  `model/experiments/judgement_head/arm_b_selected/config.json`.
- Panel-2, full-FT, leg-1 and latest judgement run logs are not in this
  repository; notes `research/49`–`research/53` state what was retained on the
  training host. Ask the operator before touching that host.
- Full local inventory: `research/57-training-inventory.json`.

## 4. Distributed normalization and full-FT optimizer precision

- A distributed optimizer step uses synchronized step boundaries: every rank
  calls the same collectives even when its local rows are empty or skipped.
  The global step decision is the OR of per-rank valid-loss decisions, so an
  all-empty step performs no AdamW update on any rank. Uncertainty weighting
  uses global per-type counts and one `log_var / 2` regularizer per globally
  active type; the judgement trainer uses the global valid row-weight sum as
  its denominator. See `research/62-multigpu-correctness-fixes.md` for the
  derivation and two-process gloo tests.
- Panel-2 `--full-ft` on bf16 weights uses fp32 master weights and fp32 AdamW
  moments (`FP32MasterAdamW`) after gradients are promoted, reduced and
  clipped in fp32. The default `--optimizer-precision auto` runs a memory
  preflight and refuses an unsafe launch instead of risking OOM; for 4B
  full-FT on the recorded training device the fp32 master state does not fit
  beside the recorded activation peak, so use LoRA/head training, parameter/optimizer
  sharding, or explicitly accept the numeric risk with
  `--optimizer-precision bf16-legacy`. The chosen mode and memory plan are
  recorded in `optimizer_precision`. Panel-2 resume remains weights-only with a
  fresh optimizer state.
- Add a CPU multi-process or tiny CUDA test when changing normalization or
  optimizer precision; do not use a full scaling run to debug these formulas.
- Panel-2 `--fsdp2` is a guarded full-FT prototype for the plain causal LM: it
  requires `--full-ft` and `--world > 1`, shards decoder blocks and the root
  with FSDP2, keeps fp32 sharded master parameters with bf16 compute and fp32
  gradient reduction, skips the manual DP gradient all-reduce, synchronizes
  validation forwards, and gathers a rank-0 full state dict for checkpoints.
  The DP path remains the default. Tiny 2-GPU smoke and CPU gloo tests live in
  `tests/test_fsdp2_training.py`; see `research/69-fsdp2-full-ft-prototype.md`
  for measured scope, limitations and the gate decision.

## 5. Candidate-local training recipes

`model/scripts/train_candidate_local_matched.py` keeps its certified defaults
when no recipe flag is supplied.  A recipe can be selected by name
(`--recipe`) or from a JSON file (`--recipe-file`); a small set of explicit
training flags overrides either source.  Recipe resolution fails closed on
unknown names, unknown fields, invalid stage plans, and recipe/arm
incompatibilities.  Model identity, data plans, roles, and checkpoint
validation are never recipe fields.

Supported named recipes are listed by `model.training.recipe.known_recipe_names()`:

- `certified-baseline`: the existing trainer defaults, used whenever no
  recipe/flag is supplied.
- `direct-joint-lr3e-6-b32-ce`: direct joint LoRA+head, backbone LR `3e-6`,
  effective batch 32 (`--batch-rows 32 --item-batch 4`), one order, CE only
  (`--n-perm 1 --lam 0`), batched candidate execution.  Source: epic #480
  workstream C supports the direct joint / LR 3e-6 / effective-batch-32 part
  (C used `n_perm=2`, `lam=0.5`); workstream D supports one-order CE as the
  cheaper loss setting.  The exact combined recipe was not run as one
  diagnostic arm, and it is an engineering candidate, not a measured
  universal default.

Recipe JSON files live under `model/configs/`.  They can also express a
`head_then_backbone` warm start or progressive last-N-block unfreeze via
`stage_mode`/`stage_warmup_steps`/`stage_progressive_*`.  Every run records
the resolved recipe, stage plan, stage events, and gradient-accumulation
contract in `run_config.json` and `train_result.json`.

Gradient accumulation uses microbatch sums scaled by `1 / batch_rows`, so the
accumulated gradient is exactly the full-step mean-loss gradient (verified by
the recipe unit tests and by #480 workstream C's grad-check, head-grad max abs
`8.94e-8`, cosine `1.000000119`).  Selection remains validation-only; recipes
do not read the eval role.

## 5. CUDA correctness smoke before a GPU run

After changing training arithmetic, run the bounded smoke script on one GPU
from a clean checkout (synthetic tiny data, a few steps, no download, no
online W&B):

```bash
CUDA_VISIBLE_DEVICES=0 python -m model.scripts.smoke_training_correctness \
    --output /tmp/krino-cuda-smoke-run --wandb-offline
```

It checks accumulation equivalence, skipped-only windows, objective logging,
checkpoint creation and local offline W&B, then prints/writes `summary.json`.
Use a temporary output directory and remove it after recording the hashes; see
`research/60-gpu-correctness-smoke.md`.

## 6. Minimal go-forward training path

Use one path for the question being asked; do not start a new architecture
sweep or add a trainer.

- Frozen-backbone head question: `model/scripts/train_multitask.py` with a
  config and `--checkpoint-dir RUN_DIR`. The new trace lands at
  `RUN_DIR/metrics.jsonl` (or `--metrics-jsonl PATH`).
- Panel-2 code-readout question (only if explicitly chosen):
  `model/scripts/train_panel2_lora.py`; trace lands beside outputs as
  `metrics_rank{rank}.jsonl`.
- Residual/listwise/pairwise/judgement/set-head trainers are completed
  exploratory lines; treat them as read-only history unless the user selects
  one specific follow-up.

Before any launch, confirm with the user:

1. The question and endpoint (what number answers it, and what baseline it is
   compared against).
2. The frozen data plan and eval split sha256; no leakage changes.
3. The exact recipe: trainer, loss, lr, weight decay, schedule, batch/effective
   rows, seed. One optimizer step consumes exactly `accumulation_steps`
   positions; `batch_backbone` batches forwards inside a step and no longer
   changes step count or gradient scaling. See
   `research/59-training-correctness-fixes.md`.
4. A resource check on the target GPU host and the exact clean commit/tree.
5. The stop rule and what result would kill, confirm or promote the arm.
6. Observability sinks: JSONL is mandatory and local. W&B is `disabled` by
   default; use `--wandb-mode offline` (or `KRINO_WANDB_MODE=offline`) first.
   `online` needs operator approval, a prior interactive `wandb login` on the
   training host, and a passing `python -m model.training.observability
   wandb-dry-run` check. The dry-run also reports the effective `base_url` and
   `base_url_source`; keep an existing deployment `WANDB_BASE_URL` unchanged
   and confirm its dashboard destination rather than assuming `wandb.ai`.
   Never put credentials in CLI flags, configs, `.env` or committed files. See
   `training-observability.md` (§Optional W&B mirror).

After the run, check the `run` metadata header first, then the loss/LR/grad
norm/throughput curve, then the periodic validation events; compare only with
a matched baseline; record the outcome (manifest row or note). Do not add seeds
after seeing a result.
