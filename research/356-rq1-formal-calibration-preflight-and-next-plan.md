# 356 — RQ1 formal calibration preflight, operator-key blocker, and minimal next plan

Status: preflight `已完成` / `已验证` on the canonical CPU workspace; fit/apply
and calibrated metrics `阻塞` (operator key absent; real predictions absent).
Full three-task R5 v3 gate and separate Noul/Choice task-scoped gate were not
rerun. No training, GPU, model selection, new study or data generation.

## 1. Exact artifacts re-verified (read-only)

`origin/main` is `50a577bd`; PR #423 is merged (`1478a791`). The canonical
CPU-host workspace `clean-calibration-20261221` hash-matches the committed
artifacts:

| artifact | plan SHA-256 | manifest SHA-256 |
|---|---|---|
| full calibration | `a6d82521…` | `5c407647…` |
| full eval | `25ea167c…` | `18f7419c…` |
| train | `af6cca9b…` | `72031c00…` |
| model_selection | `149fd178…` | `455a7b8d…` |
| NC calibration | `0ca64258…` | `e808b93e…` |
| NC eval | `6c1297b9…` | `522e2603…` |

- Full R5 v3 gate report: file `cd2a5b1c…`, digest `fdee29d6…`, PASS,
  `reasons: []`, `required_tasks=[noul,choice,score]`, no `gate_scope`,
  `model_selection_declaration=audited_role`; every forbidden and cross-role
  check passes. Commit `32d6f00` is an ancestor of `origin/main`.
- NC task-scoped report: file `ca726540…`, digest `3981fc09…`, PASS,
  `gate_scope=task_scoped`, `task_scope=[noul,choice]`; independent audit file
  `cc67e8ff…`; every forbidden and cross-role check passes. The full gate and
  post-calibration reject task-scoped reports; NC PASS is admission evidence,
  not a fit/apply unlock.
- Both report digests were recomputed with the current gate code. The gates
  were not rerun. The canonical NC audit copy is absent on the CPU host; the
  repo copy hash was used and is recorded as such.

## 2. R5 fit-readiness recheck (not a gate rerun)

Parsed the exact full R5 v3 plans on the CPU host:

- rows: calibration 11,434 (noul 7,956 / choice 2,279 / score 1,199), eval
  11,229 (7,828 / 2,232 / 1,169), train 27,896, model_selection 6,985; masked
  `answerable=false` 0 in every role.
- all six role pairs: 0 id, canonical-id, `state_key`, normalized-state and
  group overlap. Calibration and eval share **four domain families** by design
  (`education_assessment`, `game_strategy`, `multi_agent_coordination`,
  `navigation_planning`), so this is not whole-domain family-heldout; train
  families are disjoint from calibration/eval. This is the R5 v3 design, not a
  new finding.
- score scales: calibration `300/300/299/300`, eval `294/300/281/294`, four
  shared rubric ids, all `>=200`; all 1,169 eval score rows are covered by a
  fitted-eligible calibration scale. The old four-role scale mismatch
  (392/394 below 200, zero eval overlap) does not apply to R5 v3.
- NC plans contain no Score rows, as intended.

## 3. Operator provenance key

`KRINO_CALIBRATION_PROVENANCE_KEY` is **absent** in this session and on the CPU
host. No `.env` file carrying it was found at the checked locations (names and
lengths only; values were never read or printed). The preflight records
`present=false`, `length_bytes=0`, `meets_minimum=false`,
`value_printed=false`, and the single blocker
`KRINO_CALIBRATION_PROVENANCE_KEY is not set`.

No key was fabricated, the public `conftest.py` test key was not reused, and no
HMAC path was disabled or bypassed. `fit_calibrators`, `verify_artifact`,
`apply_calibrators` and `evaluate_calibrated` all require the operator key
(minimum 16 bytes) and fail closed on missing/short/wrong keys and unkeyed
reseals.

**Exact operator action:** provision an operator-held
`KRINO_CALIBRATION_PROVENANCE_KEY` (at least 16 bytes) in the fit/apply shell or
a temporary secret store, then rerun the preflight. Do not print it, commit it,
or reuse the public test key.

## 4. Minimal RQ1 formal calibration plan

Machine-readable plan:
`experiments/rq1_formal_calibration_plan_2026-12-22.json`.

1. **Independent model selection.** Choose one existing checkpoint using only
   the `model_selection` role (`product_categorization`, 6,985 rows / 200
   groups). Record model id, revision, code commit, readout, selection metric,
   per-task counts and checkpoint SHA-256. No R5 model has been selected yet.
   The new high-K/P0-A adapter inventory (28/28 hash-matched) is architecture
   evidence, not an R5 selection. No clean-V3-trained checkpoint exists.
2. **Calibration fit (held-out from eval).** Generate real per-option `scores`
   and reversed-order `scores_rev` for every R5 v3 calibration row. Fit only
   through `fit_calibrators`:
   - Noul: independent Bernoulli temperature on `[z_no,z_yes]` plus binary
     affine `p_yes=sigmoid(a*(z_yes-z_no)+b)`;
   - Choice: categorical temperature over the presented set only;
   - Score: per-rubric-scale ordinal temperature and proportional-odds
     cumulative-link, never pooled across rubric ids; scales below 200 are
     `not_fitted`.
3. **Held-out eval.** Generate real predictions for the R5 v3 eval plan and run
   `apply_calibrators` then `evaluate_calibrated`. The eval bundle must match
   the gate-audited source/split/content digests and have zero calibration-id
   overlap. Report raw and calibrated per-task metrics:
   - Noul: accuracy, Bernoulli NLL/Brier/ECE and reliability;
   - Choice: accuracy, categorical NLL/Brier, top-1 ECE and reliability;
   - Score: RPS, level MAE, level NLL/Brier, level ECE overall and by level
     count, reliability and expected level.
   Add item-cluster bootstrap uncertainty, risk-coverage from
   `rq2_contract_eval.py`, and grouping by task, K/candidate count, rubric
   scale and domain family. Abstention stays a separate instrument. No shared
   softmax across tasks, no cross-rubric expected-level comparison, no fitting
   on eval, duplicate-option eval rows excluded from primary.
4. **Provenance.** Verify artifact and applied HMACs, wrong-key refusal and
   unkeyed-reseal refusal; record model/data/code hashes and prediction paths.

Stop conditions: missing real predictions, absent/short key, gate re-audit
mismatch, unfitted eval scale, any id/digest overlap, or any request to lower
the R5 minimum or pool rubrics.

## 5. Clean evaluation path independent of V3 training licensing

The licensing-blocked V3 training corpus does not block inference-only
evaluation:

- the exact R5 v3 eval plan (11,229 rows, three tasks) can score an existing
  compatible checkpoint without a training admission decision;
- JevBench public easy/hard/original (231 items) and the authored
  `authored144`/`authored_holdout` sets remain independent evaluation
  references;
- `dev_800` and `heldout_6400` are V2-derived and remain invalid for V3
  model selection/evaluation; `integrated_v3wave2_r1` is leakage-PASS only with
  `accepted=false`; clean V2 salvage has `eligible=0`.

The minimal independent step is to emit per-option score/reverse-score JSONL
for the R5 v3 eval plan with a named existing checkpoint. That produces raw
RQ1 metrics without a calibrator; a calibrated comparison additionally needs
the calibration predictions and the operator key.

## 6. V2 lineage and gate-PASS boundary

Clean V3 (`a27205b9…`, 62,421 rows) is a deterministic
benchmark-family-allowed subset of frozen V2 (`c4c07861…`, 234,285 rows), so
literal V2 byte ancestry exists. The pinned denylist (`e9a9df6b…`) and the
independent allow-filter reproduce the exact clean hash. All 62,421 rows
classify as `allowed/project_synthetic`; no benchmark-family, seeded-synthetic,
execution/teacher or constructed-abstention row is present, and no V2 plan or
leaky original split label is reused. This is lineage evidence, not an
admission or licensing decision.

Gate PASS is also not an accepted training corpus: the clean training handoff
is `prepared_not_started`, `integrated_v3wave2_r1` remains `accepted=false`,
and clean V2 salvage has zero eligible rows. The R5 gates establish
leakage/provenance only.

## 7. Artifacts and verification

- `scripts/rq1_calibration_preflight.py` — deterministic, torch-free,
  read-only; verifies hashes, gate digests/scopes, role overlap, score-scale
  coverage, clean-V3 lineage and key presence; never prints or persists a key;
  writes one JSON report.
- `results/calibration/rq1_preflight/rq1_preflight_20261222.json` — CPU-host
  run. Status `BLOCKED_OPERATOR_KEY`; all hashes match; the only failure is the
  absent key.
- `experiments/rq1_formal_calibration_plan_2026-12-22.json` — the registered
  minimal plan above.
- `tests/test_rq1_calibration_preflight.py` — 7 tests covering the blocked-key
  state, both gate scopes, R5 coverage, lineage/admission separation,
  independent eval path and plan bindings, plus a regression test that the
  registered plan's per-scale counts equal the preflight artifact.

Commands/results:

- `PYTHONPATH=<temp code copy> python3 scripts/rq1_calibration_preflight.py --workspace <canonical clean-calibration workspace> --out ...`
  on the CPU host → `BLOCKED_OPERATOR_KEY`, 1 failure, exit 0; gates not
  rerun.
- `python3 -m pytest tests/test_rq1_calibration_preflight.py -q` →
  `7 passed`.

## 8. Review correction

Clementine's independent review (PR #432, review 6474402113) found one real transcription error in the registered plan: `verified_preconditions.r5_score_coverage.eval_scales.L5-39107120257f` was 297, while the preflight report, the R5 resolution report, and the independent CPU-host count all give 294. The four eval scale counts are 294/300/281/294, summing to the 1,169 eval score rows; 297 made the sum 1,172 and contradicted the adjacent `eval_rows`/`eval_rows_covered` fields. Corrected to 294 and added `test_plan_scale_counts_match_preflight_and_sum_to_eval_rows`, which asserts plan scale counts equal the preflight artifact and sum to 1,169 (eval) and 1,199 (calibration). The script docstring now also states that exit code 0 covers `READY` and `BLOCKED_OPERATOR_KEY`, so callers must read the JSON `status`/`failures` fields; missing artifacts return 2. The review's non-blocking lineage note is already handled by §6.
