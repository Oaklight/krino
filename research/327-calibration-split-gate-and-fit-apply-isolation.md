# 327 — Calibration split provenance/leakage gate and fit/apply isolation (contract v1.0)

Status: gate and fit/apply isolation `已完成` and `已验证` (CPU-only, targeted 24 tests exit 0; full local suite 2089 passed / 65 skipped exit 0). A clean leakage-free calibration split is `阻塞` (none exists in the current data): no calibrator was fitted, no calibration metric is claimed, and the existing V2/V3 outputs stay exploratory. Scope: post-SFT calibration stage required by `krino.output_semantics/1.0`; no training, no GPU job, no change to train/eval splits.

## 1. Question

Can the calibration stage for `noul` (independent Bernoulli), `choice` (categorical over the presented candidate set) and `score` (ordinal level distribution) be run on a separate leakage-free calibration split, with a fail-closed provenance/leakage gate and strict fit/apply isolation? If no such split exists, the gate must refuse explicitly rather than fit on train/model-selection/eval/test.

## 2. Data split audit (read-only)

The following plan sources were inspected on the data host. Paths are dataset-relative; no host or operator path is recorded.

| split source | recorded SHA-256 | rows | manifest / provenance | usable as calibration? |
|---|---|---|---|---|
| `plan_gold_only_teacher_rows/plan.jsonl` | `cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7` | train 2400, val 1500 | no `leakage_gate` field; parent plan `6388641e…`; V2-derived (quarantined) | No |
| `plan_indep/plan.jsonl` | `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da` | train 2400, val 3000 | no `leakage_gate` field; parent plan `6388641e…`; V2-derived (quarantined) | No |
| `v3/rows.jsonl` | `91e8dfd5…` | 493 | manifest `leakage_gate: UNVERIFIED`; `producer_gate` passed (producer-side, not independent); flat `v3gen` choice-style rows; train_origin 477 / dev_origin 16 | No |
| `ig/rows.jsonl` | `d1244b21…` | 448 | manifest `leakage_gate: UNVERIFIED`; `reported_gate_result: PASS` but gate report not embedded (`reported_gate_report_sha256: 0e7d5167…`); flat choice-style rows; no noul/score rows, no split labels | No |

Additional checks over the data directories found no file carrying `"split"/"internal_split": "calibration"|"calib"|"cal"` and no manifest with literal `"leakage_gate": "PASS"`. The V3 `ig` manifest itself states that `leakage_gate` stays `UNVERIFIED` until the gate report is embedded. V2 plans also remain quarantined by the prior leakage audit (V2 parent plan; near-duplicate and option-text findings below).

The updated gate was run read-only against the closest existing candidate: calibration `plan_gold_only_teacher_rows` val (1500 items) versus train (same file, disjoint split) and eval `plan_indep` val (3000 items). Result: `REFUSED`, exit code 2, report digest `28a57d816167369a949b94c63198097698009eb96ef4955ee9d16d1adfb5f220`, stored sanitized in `results/calibration/gate_v2_refused.json` (file sha256 `ace74c62d42aa60a676a06951c84998c35b1770a74618806057437b9c12116cd`). Refusal reasons:

- calibration source is a quarantined V2-derived plan (`cbc3dbda…`, leakage gate FAIL);
- calibration manifest has no `leakage_gate` (got `None`, required `PASS`);
- calibration items carry split `val`, while calibration split labels are `calibration` / `calib` / `cal`;
- calibration vs eval (`plan_indep` val): 1 `state_key` overlap, 1 normalised-state sha256 overlap (`commonsenseqa-train-02191` ↔ `synthetic-commonsense_decision-0060-choice-0`), 1 token-5-gram pair at Jaccard 1.0 (char-5 Jaccard 1.0), 231 non-role option-text overlaps;
- calibration vs train (same plan file, disjoint split digest): 1 `state_key` overlap, 1 normalised-state sha256 overlap (`piqa-train-13542` ↔ `piqa-train-01230`), 349 non-role option-text overlaps.

Same-source-file splits are allowed only when their split content digests differ (`split_digest`, recorded as `same_source_file_as_calibration`); identical split content is refused. Here the train/eval checks fail on overlap independently of the source-file relationship.

**Blocker.** There is no separate leakage-free calibration split containing noul, choice and score rows with a passed, embedded provenance gate. The existing V2-derived splits cannot be used (quarantine + manifest + leakage), and V3 rows are unverified and lack the required task mix/split labels. Calibration is therefore not performed and no temperature/affine/ordinal calibration numbers are claimed.

## 3. Fail-closed gate (`krino.calibration_split_gate/1`)

Implementation: `model/scripts/rq2_calibration_gate.py` (stdlib only).

- Provenance: requires a manifest with `leakage_gate == "PASS"` (not `UNVERIFIED`, absent, `FAIL`, or `exploratory: true`), bound to the split source SHA (`plan_sha256` / `rows_sha256` / `sha256`); refuses quarantined source SHAs `86dae18a…` and `cbc3dbda…`; requires the calibration split label to be one of `calibration` / `calib` / `cal`; validates every item has `id`, `state`, `texts`, `gold`, `q_type`, `source`, `split`; rejects duplicate raw and canonical ids (prefix such as `corpus:` stripped).
- Leakage vs each forbidden role (`train` and `eval`/`test` required; `model_selection` optional): exact id overlap, canonical id overlap, `state_key` overlap, normalised-state sha256 overlap, token-5-gram Jaccard ≥ 0.80 near-duplicate pairs (char-5 Jaccard reported per pair), and exact non-role option-text overlap (`no`/`yes`/`true`/`false` are reported as role-only and do not fail). Identical calibration/forbidden split content digest fails; same source file with a distinct disjoint split digest is allowed and recorded.
- Hygiene: duplicate option texts inside the calibration split are flagged, excluded from fit-eligible ids and listed explicitly; masked records (`answerable: false`) are counted before split parsing; required tasks and per-task minimum eligible counts fail closed; duplicate ids, malformed records or zero items fail closed.
- Report is deterministic JSON with `status` `PASS`/`REFUSED`, `passed`, `reasons`, policy, calibration provenance/eligible ids, per-forbidden-role check details, and a sealed `report_sha256` checked by `verify_report_digest` / `assert_gate_passed`.

CLI: `python3 model/scripts/rq2_calibration_gate.py --cal-plan … --cal-manifest … --train-plan … --eval-plan … [--model-selection-plan …] --out …`; exit code 0 on `PASS`, 2 on `REFUSED` (the gate writes the refusal report and does not fit anything).

## 4. Fit/apply isolation (`model/scripts/rq2_post_calibration.py`)

The previous ungated `calibrate_and_evaluate` entry point was removed.

- `fit_calibrators(cal_predictions, cal_bundle, gate_report=…)` calls `gate.assert_gate_passed`, re-checks the calibration bundle source SHA and split content digest against the gate report, fits only gate-eligible ids, requires exact prediction coverage for eligible ids, and refuses predictions for ids outside the calibration bundle. Duplicate-option rows never enter a fit, even if predictions include them.
- Task methods: `noul` independent Bernoulli (`temperature` on `[z_no, z_yes]` and `binary_affine` with single margin `a*(z_yes-z_no)+b`); `choice` categorical `temperature` only (per-option-index vector scaling rejected as non-identifiable/non-permutation-equivariant); `score` ordinal per level-count `L` (`temperature` on level logits and proportional-odds `ordinal_cumulative`), each scale fitted separately and never pooled; scales below `min_score_scale_items` are recorded in `not_fitted` and left unfitted.
- Fit writes a sealed `krino.calibration_artifact/1` with `fit_ids`, `fit_ids_sha256`, excluded duplicate ids, masked count, per-task/per-scale parameters with parameter digests, and `sealed_against` (gate status/passed/report SHA, calibration source SHA and split SHA, manifest gate). Artifact digest is verified on load.
- `apply_calibrators(artifact, eval_predictions, eval_bundle)` verifies the artifact digest and that it was sealed against a passed gate; refuses eval that is the identical calibration split, overlaps fit ids, has mismatched ids, or uses a score level count without fitted parameters; allows a same-source-file disjoint eval split; excludes duplicate-option eval rows explicitly and records counts. It never calls any fitting function and never uses eval labels to estimate parameters.
- `evaluate_calibrated(artifact, applied, eval_predictions, eval_bundle)` reports raw and per-method calibrated metrics through `model.evaluation.output_semantics.evaluate_predictions` on the eval split (no pooled cross-task `all`), with `calibration_stage: "performed_after_passed_gate"` and a sealed report digest. CLI runs the gate first; on refusal it writes the gate report if requested and exits 2 without writing an artifact or calibrated evaluation.

## 5. Code and tests

| file | role |
|---|---|
| `model/scripts/rq2_calibration_gate.py` | gate policy, plan/manifest loader, leakage checks, sealed report, CLI |
| `model/scripts/rq2_post_calibration.py` | gated fit, sealed artifact, isolated apply, calibrated evaluation, CLI |
| `tests/test_rq2_calibration_gate.py` | 6 tests: clean pass; manifest/split-label/quarantine fail-closed; id/canonical-id/state_key/state-hash/near-dup/option overlap; required roles/tasks/duplicates/masked counts; plan loader; CLI fail-closed + clean synthetic pass |
| `tests/test_rq2_post_calibration_isolation.py` | 8 tests: task artifact + apply/evaluate metrics; fit refuses ungated/mismatch/unknown/missing/wrong-gold predictions; duplicate-option exclusion + deterministic artifact; tamper/source/overlap safeguards; apply/evaluate never call fit functions; score scale below minimum not fitted/unseen scale refused; display-permutation invariance; CLI refuses without writing artifact |
| `tests/test_output_semantics.py` | adapted calibration tests (10 tests; part of the 24-test targeted run) asserting gated refusal and task-method table |
| `results/calibration/gate_v2_refused.json` | sanitized refusal report from the read-only audit above |

## 6. Verification

- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py -q` → 24 passed, exit code 0 (`已验证`, CPU, torch-free).
- `python3 -m pytest tests/ -q` → 2089 passed, 65 skipped, exit code 0 (`已验证`, local CPU; skips are environment/torch-gated existing tests).
- Read-only gate CLI against `plan_gold_only_teacher_rows` val vs train/eval → `REFUSED`, exit code 2, report sealed `28a57d81…` (`已验证`, CPU; output stored at `results/calibration/gate_v2_refused.json`).
- Fit/apply on a clean synthetic split → covered by the isolation tests (`已验证`); no fit was run on any real split because none passes the gate (`阻塞`).

## 7. Prerequisites to unblock calibration

1. A calibration split disjoint from train, model-selection and eval/test with noul, choice and score rows and explicit calibration split labels.
2. A manifest embedding `leakage_gate: "PASS"` for that split content and the independent gate evidence bound to its digest.
3. Re-run `rq2_calibration_gate.py` on that split; only an exit-0 `PASS` report may be passed to `fit_calibrators`, and only its artifact used by `apply_calibrators` on a disjoint eval split.
