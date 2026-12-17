# 57 — Historical training inventory, decision checkpoints and minimal runbook

Date: 2026-12-17. Scope: repository-local artifacts only; no host was
contacted, no run launched, no existing log edited. Machine-readable copy:
`research/57-training-inventory.json`.

Context: the owner clarification records that Krino began as an investigation
of Jev mechanisms, moved to replication, was paused, and that much of the
recent training exploration was agent-initiated without direct owner
oversight. This note gives the minimum needed to understand that history and
to return decision control to the user. The detailed audit of trainers and log
schemas is `research/56-training-observability.md`; the readable framework
guide is `model/docs/training-runbook.md`.

## 1. Local training-log inventory

Counted on 2026-12-17 in this checkout:

| artifact | count | what it contains | what it lacks |
| --- | ---: | --- | --- |
| `history.json` epoch logs | 37 | 34 residual-line arms (22 top-level dirs + 12 nested under an accidental `residual.pt/` directory) and 3 v4 listwise arms (`results/gate/v4_listwise_s42`, `_s43_split42`, `_s44_split42`) | no per-step loss, no validation loss, no grad norm, no tokens/throughput, no LR schedule/weight decay unless inferred, no per-type training loss |
| training summary JSONs with `history`/`epochs` | 21 | 9 `train_*.json` single/multitask runs, 6 `sweep_lr/*.json`, 4 `ordinal_*.json`, `arch_06b_loraAll_last_10ep_s123_epochs.json`, `set_head/head.json` | same epoch-only limits; some (ordinal) record eval only on the last epoch; `arch_*` is a derived epoch export |
| residual ledger | 1 file, 129 rows, 84 distinct arms | append-only statuses, gates, approvals, evidence paths (`model/experiments/residual/manifest.jsonl`) | many evidence paths are host-only, brace-expanded in text, or absent from the checkout (2 literal paths missing) |
| actual weight files | 2 | `model/experiments/set_head/head.pt` (4.9 MB), `model/experiments/judgement_head/arm_b_selected/head.pt` (24 KB) | the 12 `residual.pt` paths are directories containing `history.json`, not weights; no residual/listwise weight checkpoint is committed |
| evaluation siblings | 14 `jevbench.json`, 3 `abstention_eval.json`, 2 `predictions.jsonl`, 1 `jevbench_recheck.json` | per-arm JevBench/abstention results for some residual arms | no per-item logits for most arms; no per-step training records |
| recent panel-2 / full-FT / judgement artifacts | 0 local | notes 49–53 and the research lead's host inventory: 26 `shard_0.json` with `epoch_mean_loss` + final val/JevBench but no `step_losses`; leg-1 `checkpoint_{125,250,375,500}` validation only | no per-step train/val curves; plan files/PROVENANCE and eval shards are on the run host, not reproducible from main |

Log coverage by family:

| family | committed log | per-step loss | per-epoch train loss | validation | metadata |
| --- | --- | --- | --- | --- | --- |
| early single/multitask (`train_*.json`, `sweep_lr`, `ordinal_*`) | yes, exported summary JSON | no | yes (mixed over types) | accuracy; loss on eval epochs; by-type in detailed sweeps | partial (lr/elapsed; no seed/git/data sha/weight decay) |
| residual v3 + v4 listwise | yes, flat `history.json` | no | yes (weighted KL+CE; masked-row denominator differs) | accuracy, corrected accuracy, by-type accuracy; no loss | alpha/lr knobs in config/checkpoint not committed for most; manifest gates |
| judgement readout | no (host-only; note 49) | optional `steps.jsonl` only when `--log-steps` ran on host | yes on host | yes on host | `provenance.json` on host |
| set-head | yes (`head.json` + `head.pt`) | no | yes (5 epochs NLL) | eval NLL/accuracy | config, cache/data digests, seed |
| judgement-head | partial (`head.pt` + `config.json`) | no | history inside checkpoint, not separate | final gate in config | seed/lr/epochs/shard sha in config |
| panel-2 LoRA / full-FT / leg-1 | no (host-only; notes 50–53) | no `step_losses` retained in the 26 shards; leg-1 checkpoints are validation-only | `epoch_mean_loss` only | per-checkpoint validation/JevBench on host | `plan_sha256`, weights sha, config in payload on host |

What backfill can recover: epoch series, validation accuracy/by-type where
present, alpha/KL/CE means, elapsed-derived throughput, and validation
checkpoints from `checkpoint_*_shard_*.json`. What it cannot: per-step loss,
grad norms, per-type training loss, per-step LR, token counts, validation loss
where absent, missing seeds/config/weight decay, and Adam state. Commands and
the full unrecoverable list are in `model/docs/training-observability.md`.

## 2. Historical user decision checkpoints

Evidence recorded in the repository (not reconstructed from memory):

- **2026-09-18 — original question.** The owner-control frame in
  `research/55-dataset-lineage-reconstruction.md` records the original Jev
  mechanism/probing question as `USER-DIRECTED`.
- **2026-09-19 onward — replication pivot.** The same frame records the pivot
  to the 19-benchmark replication and later dataset/work choices as
  `AGENT-PROPOSED` (not owner-ratified in the repository).
- **2026-10-28 to 10-30 — five-clause replication goal.** The owner set the
  goal; specific dataset/arm choices remained `AGENT-PROPOSED`.
- **2026-11-03 to 11-05 — v3/v4 arm ledger.** `manifest.jsonl` rows 55, 79–83
  show agent registrations (`registered_by: krino-v3-main`, `decided_by:
  krino-v3-56`), an explicit escalation that "Head choice goes to the user",
  and a recorded approval: "user approved these 3 arms only (2026-11-05);
  other training stays paused" for `v4_listwise_s42`,
  `v4_two_stage_pairwise_s42`, `v4_combined_top4`.
- **2026-11-07 — no fishing.** `manifest.jsonl` row 122 records that more
  seeds must not be run to look for a pass; continuing the line requires an
  amended rule on a fresh run "decided by the user", with the amendment going
  to the coordinator first.
- **2026-11-02 to 11-23 — later exploration.** v3 residual, canonical v1/v2,
  abstention, v4 plans, full-FT, panel-2, judgement and score-loss arms are
  recorded as `AGENT-PROPOSED`; no owner instruction after 2026-10-30 is
  recorded in the repository.
- **2026-12-17 — control recovery.** Owner correction and audit are
  `USER-DIRECTED`.

## 3. Decision checkpoints to enforce going forward

1. **Question and endpoint.** User picks the single question and the metric
   (accuracy, corrected accuracy, RPS, ECE, latency, JevBench veto) before any
   run; one run answers one question.
2. **Baseline and comparison.** Fix the matched baseline and comparison
   population before the run; no post-hoc thresholds or branch selection.
3. **Data freeze.** Freeze plan/eval-set sha256, split seed and held-out ids;
   any data, split or leakage change returns to the user.
4. **Recipe change.** User must approve a new objective, loss, mask, schedule,
   batch/scaling fix, backbone or trainer. No new architecture sweeps.
5. **Launch and resources.** Approve the GPU-host budget after a resource
   check; state the exact clean commit and output directory; no parallel jobs
   on one GPU host without approval.
6. **Result disposition.** Compare against the matched baseline, report what
   the log can and cannot support, and have the user decide promote / confirm /
   kill / stop. Never add seeds after seeing a result.
7. **Artifacts and claims.** User decides whether to backfill host logs, commit
   results, open a PR, or publish; no public claim from an uncommitted log or a
   run whose tree cannot be pinned.

## 4. Minimal framework and runbook

Minimal mental model: every trainer is one of five combinations of
(backbone/readout) × (loss) × (optimizer/selection), listed in
`model/docs/training-runbook.md` §1. Going forward:

- Keep `train_multitask.py` as the simple frozen-head path and
  `train_panel2_lora.py` as the heaviest readout path only when that specific
  line is chosen. Leave residual/listwise/pairwise/judgement/set-head trainers
  as read-only history unless the user selects a follow-up.
- Use the new optional `metrics.jsonl` trace for any new run; use the
  `observability` CLI to backfill, summarize, plot and compare old logs. No
  further framework expansion is needed for this phase.

Runbook (read-only inspection):

```bash
python -m model.training.observability backfill RUN_DIR --output observability/trace.jsonl
python -m model.training.observability summary observability/trace.jsonl
python -m model.training.observability plot observability/trace.jsonl --out-dir observability/plots --formats svg
python -m model.training.observability compare baseline.jsonl candidate.jsonl --out observability/compare.json
```

Check `model/docs/training-runbook.md` before launching anything: it lists the
known metric differences (validation loss vs training objective, selection
metric, masked denominators) and the pre-launch checklist.

## Status

Inventory and decision-checkpoint reconstruction: `已完成` (local checkout);
host-only artifacts: `未确认` beyond what research notes 49–53 record; no run
or host job was started.
