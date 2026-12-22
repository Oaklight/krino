# 327 — Calibration split provenance/leakage gate and fit/apply isolation (contract v1.0)

Status (updated after §19): independent leakage audit and four-role gate are `已完成` / `已验证` for the exact V3 plan hashes in §17 at commit `5a2da8174c2adb5ee9a75f515ffa0a9012ee56e5`; R5 per-scale counts and contract fit/apply validation are `已完成` / `已验证` at artifact level. Calibration fit/apply remains `阻塞`: R5 score rubric scales are mismatched (only 2 of 394 calibration scales have >=200 items; 0 of 404 eval scale ids overlap calibration), so no production calibrator artifact or calibration metric exists and none is claimed. The clean-data training handoff is prepared (`未开始` training/GPU). Earlier gate/isolation sections retain their historical evidence. Scope: post-SFT calibration stage under `krino.output_semantics/1.0`; no GPU, training, push, or merge.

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

The updated gate was run read-only against the closest existing candidate: calibration `plan_gold_only_teacher_rows` val (1500 items) versus train (same file, disjoint split) and eval `plan_indep` val (3000 items). Result: `REFUSED`, exit code 2, report digest `a7aa2004e1b013cfe7b8899b78834b5326bab381a293a361fe20523c0b3f90c3`, stored sanitized in `results/calibration/gate_v2_refused.json` (file sha256 `e953da1dfe1915b3ca9097ae9301a159bb246fe10450dc991245e91c76dbc06e`). Refusal reasons:

- calibration source is a quarantined V2-derived plan (`cbc3dbda…`, leakage gate FAIL);
- calibration manifest has no `leakage_gate` (got `None`, required `PASS`);
- calibration items carry split `val`, while calibration split labels are `calibration` / `calib` / `cal`;
- calibration vs eval (`plan_indep` val): 1 `state_key` overlap, 1 normalised-state sha256 overlap (`commonsenseqa-train-02191` ↔ `synthetic-commonsense_decision-0060-choice-0`), 1 token-5-gram pair at Jaccard 1.0 (char-5 Jaccard 1.0), 111 non-role choice option-text overlaps (score rubric texts are exempt shared scale vocabulary);
- calibration vs train (same plan file, disjoint split digest): 1 `state_key` overlap, 1 normalised-state sha256 overlap (`piqa-train-13542` ↔ `piqa-train-01230`), 1 near-duplicate pair detected by the short/non-ASCII fallback (token-set Jaccard 1.0), 243 non-role choice option-text overlaps;
- cross-role `eval` vs `train`: 2 token-5-gram near-duplicate pairs (`synthetic-financial_analysis-0054-cf-choice-0` and `...-cf-noul-consistency` vs `tabfact-train-28433`, token-5 Jaccard 0.8696 / char-5 0.9564) and 101 non-role choice option-text overlaps. The gate report also records role/source/split-independent canonical content digests for calibration, each forbidden role and the cross-role checks.

Same-source-file splits are allowed only when their split content digests differ (`split_digest`, recorded as `same_source_file_as_calibration`); identical split content is refused. Here the train/eval checks fail on overlap independently of the source-file relationship.

**Blocker.** There is no separate leakage-free calibration split containing noul, choice and score rows with a passed, embedded provenance gate. The existing V2-derived splits cannot be used (quarantine + manifest + leakage), and V3 rows are unverified and lack the required task mix/split labels. Calibration is therefore not performed and no temperature/affine/ordinal calibration numbers are claimed.

## 3. Fail-closed gate (`krino.calibration_split_gate/1`)

Implementation: `model/scripts/rq2_calibration_gate.py` (stdlib only).

- Provenance: requires a manifest with `leakage_gate == "PASS"` (not `UNVERIFIED`, absent, `FAIL`, or `exploratory: true`), bound to the split source SHA (`plan_sha256` / `rows_sha256` / `sha256`); refuses quarantined source SHAs `86dae18a…` and `cbc3dbda…`; requires the calibration split label to be one of `calibration` / `calib` / `cal`; validates every item has `id`, `state`, `texts`, `gold`, `q_type`, `source`, `split`; rejects duplicate raw and canonical ids (prefix such as `corpus:` stripped).
- Leakage vs each forbidden role (`train` and `eval`/`test` required; `model_selection` optional): exact id overlap, canonical id overlap, `state_key` overlap, normalised-state sha256 overlap, token-5-gram Jaccard ≥ 0.80 near-duplicate pairs (char-5 Jaccard reported per pair), and exact non-role option-text overlap (`no`/`yes`/`true`/`false` are reported as role-only and do not fail). Identical calibration/forbidden split content digest fails; same source file with a distinct disjoint split digest is allowed and recorded.
- Hygiene: duplicate option texts inside the calibration split are flagged, excluded from fit-eligible ids and listed explicitly; masked records (`answerable: false`) are counted before split parsing; required tasks and per-task minimum eligible counts fail closed; duplicate ids, malformed records, degenerate choice/score sets or zero items fail closed. Score level validation uses the same anchored `^(?:Option:\s*)?Level\s+(\d+):` pattern as the canonical parser.
- Policy bounds: `near_dup_threshold` must be finite in `[0.8, 1.0]` (cannot be lowered or raised to disable), `require_gate_pass=False` is refused, and `leakage_gate` must be exactly `PASS`. Short (<5 token) and non-ASCII states use token-set/character-5/sequence fallbacks so near-duplicates cannot evade token-5-gram indexing.
- Report is deterministic JSON with `status` `PASS`/`REFUSED`, `passed`, `reasons`, policy, calibration provenance/eligible ids, per-forbidden-role check details, and a sealed `report_sha256` checked by `verify_report_digest` / `assert_gate_passed`. `assert_gate_passed` also checks internal consistency: empty reasons, forbidden roles present and passed with zero overlap/near-dup/option counts, calibration provenance `PASS` and non-quarantined source, eligible/excluded counts, and digest fields.

CLI: `python3 model/scripts/rq2_calibration_gate.py --cal-plan … --cal-manifest … --train-plan … --eval-plan … [--model-selection-plan …] --out …`; exit code 0 on `PASS`, 2 on `REFUSED` (the gate writes the refusal report and does not fit anything).

## 4. Fit/apply isolation (`model/scripts/rq2_post_calibration.py`)

The previous ungated `calibrate_and_evaluate` entry point was removed.

- `fit_calibrators(cal_predictions, cal_bundle, gate_report=…)` calls `gate.assert_gate_passed`, re-checks manifest `leakage_gate == "PASS"` and manifest digest, calibration source SHA, split content digest (including split label, instructions, source and canonical id), and split labels/item validity, fits only gate-eligible ids, requires exact prediction coverage for eligible ids, and refuses predictions for ids outside the calibration bundle. Duplicate-option rows never enter a fit, even if predictions include them.
- Task methods: `noul` independent Bernoulli (`temperature` on `[z_no, z_yes]` and `binary_affine` with single margin `a*(z_yes-z_no)+b`); `choice` categorical `temperature` only (per-option-index vector scaling rejected as non-identifiable/non-permutation-equivariant); `score` ordinal per rubric scale (`temperature` on level logits and proportional-odds `ordinal_cumulative`), where scale id is `L{L}-<rubric hash>` over normalised level-ordered rubric wording; distinct wordings with the same `L` are never pooled. Scales below `min_score_scale_items` are recorded in `not_fitted` and left unfitted; direct fit default is 2 (values <2 rejected), CLI default is 200 per the prereg.
- Fit writes a sealed `krino.calibration_artifact/1` with `fit_ids`, `fit_ids_sha256`, excluded duplicate ids, masked count, per-task/per-scale parameters with parameter digests, and `sealed_against` (gate status/passed/report SHA, calibration source/split/manifest digests, manifest gate, and the gate-audited eval-role binding source/split digests). `verify_artifact` checks digest, internal consistency, parameter digests/shapes, id counts and the eval binding, not just the top-level seal.
- `apply_calibrators(artifact, eval_predictions, eval_bundle)` verifies artifact integrity and requires the eval bundle source SHA and split digest to equal the gate-audited eval binding; refuses calibration split labels, overlap with calibration ids (including excluded duplicate rows and canonical ids), mismatched ids, or eval score rubric scales without fitted parameters; excludes duplicate-option eval rows explicitly and records counts. It never calls any fitting function and never uses eval labels to estimate parameters. Its output is sealed with `applied_sha256`.
- `evaluate_calibrated(artifact, applied, eval_predictions, eval_bundle)` verifies the applied seal and recomputes the applied payload from the stored artifact parameters and eval predictions (rejecting even rehashed edits), then reports raw and per-method calibrated metrics through `model.evaluation.output_semantics.evaluate_predictions` on the eval split (no pooled cross-task `all`), with `calibration_stage: "performed_after_passed_gate"` and a sealed report digest. CLI runs the gate first; on refusal it writes the gate report if requested and exits 2 without writing an artifact or calibrated evaluation.

## 5. Code and tests

| file | role |
|---|---|
| `model/scripts/rq2_calibration_gate.py` | gate policy, plan/manifest loader, leakage checks, sealed report, CLI |
| `model/scripts/rq2_post_calibration.py` | gated fit, sealed artifact, isolated apply, calibrated evaluation, CLI |
| `tests/test_rq2_calibration_gate.py` | 8 tests: clean pass; manifest/split-label/quarantine fail-closed; id/canonical-id/state_key/state-hash/near-dup/option overlap; required roles/tasks/duplicates/masked counts; plan loader; CLI fail-closed + clean synthetic pass; provenance bypass/rehashed report/threshold/short+non-ASCII fallback; anchored level parser and degenerate set rejection |
| `tests/test_rq2_post_calibration_isolation.py` | 14 tests: task artifact + apply/evaluate metrics; fit refuses ungated/mismatch/unknown/missing/wrong-gold predictions; duplicate-option exclusion + deterministic artifact; tamper/source/overlap safeguards; apply/evaluate never call fit functions; score scale below minimum not fitted/unseen scale refused; display-permutation invariance; CLI refuses without writing artifact; artifact consistency and eval binding; relabelled/rewritten calibration bundle refusal; rubric scale separation; singleton/min=1 refusal; sealed/recomputed applied tamper refusal |
| `tests/test_output_semantics.py` | adapted calibration tests (10 tests; part of the 32-test targeted run) asserting gated refusal and task-method table |
| `results/calibration/gate_v2_refused.json` | sanitized refusal report from the read-only audit above |
| `tests/test_rq2_contract_eval.py` | cross-K vacuous-subset warning/flags regression (9 tests) |
| `tests/test_review_b135471_regressions.py` | Review 330 fixture regressions: canonical content digest ignores role/source/split; R4b relabelled train refused end-to-end (gate, forged report, fit, apply, evaluate); cross-role partial overlap refused; R7 duplicate eval row excluded even with legacy flag false |

## 6. Verification

- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py -q` → 42 passed, exit code 0 (`已验证`, CPU, torch-free).
- `python3 -m pytest tests/test_rq2_contract_eval.py -q` → 9 passed, exit code 0 (`已验证`, CPU, torch-free).
- `python3 -m pytest tests/ -q` → 2108 passed, 65 skipped, exit code 0 (`已验证`, local CPU; skips are environment/torch-gated existing tests).
- Remote CPU torch-gated evaluator tests `tests/test_rq2_learning_eval_wiring.py tests/test_rq2_learning_head_capacity.py -q` → 13 passed, exit code 0 (`已验证`, CPU only; includes split-scoped masked counts).
- Read-only gate CLI against `plan_gold_only_teacher_rows` val vs train/eval → `REFUSED`, exit code 2, report sealed `a7aa2004…` (`已验证`, CPU ~34 s; output stored at `results/calibration/gate_v2_refused.json`).
- Fit/apply on clean synthetic splits → covered by the 14 isolation tests (`已验证`); no fit was run on any real split because none passes the gate (`阻塞`).

## 7. Prerequisites to unblock calibration

1. A calibration split disjoint from train, model-selection and eval/test with noul, choice and score rows and explicit calibration split labels.
2. A manifest embedding `leakage_gate: "PASS"` for that split content and the independent gate evidence bound to its digest.
3. Re-run `rq2_calibration_gate.py` on that split; only an exit-0 `PASS` report may be passed to `fit_calibrators`, and only its artifact used by `apply_calibrators` on a disjoint eval split.


## 8. Independent adversarial review follow-up

Independent CPU-only adversarial review was run on commit `9f63939` on branch `review/calibration-gate-9f63939` (commit `76e7034`; note `research/328-independent-review-9f63939.md`, report file on that branch only). Findings and fixes in this revision:

| finding | fix |
|---|---|
| F1 `require_gate_pass=False` bypass | provenance always requires exact `leakage_gate == "PASS"`; non-True flag records a refusal reason and cannot disable the check |
| F2 digest-only seals | `assert_gate_passed` checks internal consistency (empty reasons, forbidden role checks zero/passed, provenance/counts/digests); `verify_artifact` checks gate schema/status, manifest gate, quarantined source, eval binding, id counts, parameter digests/shapes and fit-id digest |
| F3 un-audited eval accepted | artifact seals the gate-audited eval/test binding (source SHA + split digest); apply requires exact source/split digest and rejects any overlap with all calibration ids (fit plus excluded duplicate/canonical ids) |
| F4 rubric pooling by L | score calibrators keyed by rubric scale id (`L{L}-<hash>` of normalised level-ordered rubric wording); distinct wordings with same L fit separately; evaluation reports params by scale id |
| F5 singleton fit default | direct `fit_calibrators` default minimum 2 and refuses <2; CLI default 200; scales below minimum listed in `not_fitted` |
| F6 split digest ignored split/instr | `split_digest` includes split, instr, source, canonical id and state key; fit rechecks labels/item validity and manifest digest/PASS against the gate report |
| F7 near-dup bypasses/threshold knob | threshold must be finite in [0.8, 1.0]; short (<5 token) and non-ASCII states use indexed token-set/char-5/bounded sequence fallbacks; score rubric texts exempt from option-text leakage (choice options still checked) |
| F8 unsealed applied payload | applied payload sealed with `applied_sha256`; `evaluate_calibrated` recomputes it from stored parameters and rejects any mismatch, including rehashed edits |
| F9 level parser/degenerate sets | gate uses the canonical anchored `Level N:` prefix pattern; choice requires >=2 options and score >=2 contiguous levels |
| F10 vacuous cross-K battery | requested subsets with `n_compared=0` flagged per subset (`vacuous`, `status`) and top-level `vacuous_subsets` + `warning` |
| F11 masked count scope | `parse_plan_report` records `masked_answerable_false_by_split`; `evaluate_items` scopes masked count to the eval slice split(s) and keeps plan total |
| F12 manifest self-assertion | documented limitation: seals are unkeyed SHA-256 integrity checks and manifest `PASS` is operator-asserted; the gate still performs its own provenance/leakage audit. A signed/independently published gate attestation remains a prerequisite before any calibrated claim. |

Note on the peer adversarial fixture: its clean-control case assigns a distinct rubric wording to every score item and different wordings between calibration and eval. Under the contract's rubric-scale separation and minimum-2 rule those n=1 per-rubric scales are correctly `not_fitted` and cannot be applied to eval, so the fixture's clean control needs shared calibration/eval rubric wordings with enough items per scale in any re-run.


## 9. Independent review 329 follow-up (commit `0deba7b`, review commit `c7bed3f`)

Review 329 re-ran the adversarial fixtures and reported residual fail-open paths. This revision fixes the requested residuals with copied-fixture regression tests in `tests/test_review_0deba7b_regressions.py` (5 tests):

| residual | status | fix |
|---|---|---|
| R4 train as eval role | `已完成` / `已验证` | forbidden roles must have pairwise distinct split content digests (identical train/eval content refused and both role entries marked failed); eval/test roles reject `train`/`model_selection` split labels; train role rejects eval/test/val/dev/model-selection labels; gate report consistency rejects forged PASS with duplicate forbidden split digests; artifact eval binding and apply inherit the role-label checks |
| R2 asymmetric long ASCII vs non-ASCII near duplicate | `已完成` / `已验证` | symmetric char-5-gram candidate indexing with exact Jaccard length/count prefilter: long ASCII calibration states query the non-ASCII/short forbidden index and short/non-ASCII calibration states query the all-state index (both directions of the 60-token fixture now refused); sequence ratio remains a bounded short-state fallback |
| R6 ordinal parameter constraints | `已完成` / `已验证` | `_verify_param_entry` requires strictly increasing `alpha` and `beta > 0` for `ordinal_cumulative` (contract 324 §5.2); verified artifacts with non-monotone or non-positive parameters are rejected after any reseal |
| R1 narrowed `required_tasks` | `已完成` / `已验证` | `required_tasks` must equal all three contract tasks (`noul`, `choice`, `score`); narrowed sets produce a refusal reason |
| R3 unkeyed attestations | `未修复` (documented limitation) | artifact/report seals remain unkeyed SHA-256 integrity checks; manifest `leakage_gate: PASS` remains operator-asserted. No cryptographic provenance is claimed; a signed or independently published gate attestation remains a prerequisite. |
| R5 prereg volume minimum | `未修复` (documented) | direct `fit_calibrators` default remains 2 (singleton refused; artifact requires >=2) and CLI default 200, but callers can lower the threshold; hardened enforcement of ~200 per fitted scale is still a launch prerequisite. |
| R7 caller-controlled configuration | `未修复` (documented) | `required_tasks` is now fixed, but `min_items_per_task`, `min_score_scale_items`, and duplicate-option exclusion remain caller-configurable; the operator must pin these in the launch record. |

Verification for this follow-up:
- `python3 -m pytest tests/test_review_0deba7b_regressions.py -q` → 5 passed, exit 0 (includes exact R4 train-as-eval, R2 both-direction 60-token near-duplicate, R6 resealed ordinal mutations, R1 narrowing, clean control).
- Peer review fixture `test_review_0deba7b.py` run read-only from `/tmp` with non-strict reporting: R4, R2, R1 strict xfails XPASS; R3 remains XFAIL; 11 F/control tests pass.
- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py -q` → 37 passed, exit 0.
- `python3 -m pytest tests/test_rq2_contract_eval.py -q` → 9 passed, exit 0.
- `python3 -m pytest tests/ -q` → 2103 passed, 65 skipped, exit 0.
- Remote CPU torch-gated evaluator tests `tests/test_rq2_learning_eval_wiring.py tests/test_rq2_learning_head_capacity.py -q` → 13 passed, exit 0.
- Read-only gate CLI on the V2 candidate still `REFUSED`, exit 2, report sealed `279474ad…` (~25 s); stored `results/calibration/gate_v2_refused.json` unchanged at that commit (superseded by §10).


## 10. Independent review 330 follow-up (review commit `5fbdf54`, reviewed `b135471`)

Review 330 verified R4 exact role, R2 symmetric near-duplicates, R6 after params rehash and R1, and reported residual R4b (relabelled train as eval), R3, R5, R7. This revision:

| residual | status | fix |
|---|---|---|
| R4b relabelled train content as eval | `已完成` / `已验证` | `canonical_content_digest` (id, canonical id, state, instr, texts, gold, q_type, state_key; excludes split, source and role metadata); load/audit/report record `content_sha256`; calibration vs forbidden equality and duplicate forbidden content digests fail; cross-role overlap checks (id, canonical id, state_key, normalised state sha, token-5/char-5 near duplicates, non-role option text) run for every forbidden role pair (`forbidden_cross_role` in report and consistency check); artifact eval binding seals eval content digest, fit rechecks calibration content digest, apply rechecks eval content digest. Relabelled train as eval is refused at gate, forged PASS rehash fails consistency, fit refuses, and apply/evaluate reject it end-to-end. |
| R7 duplicate-option exclusion flag | `已完成` / `已验证` (bounded) | duplicate-option rows are always excluded from primary metrics regardless of `exclude_duplicate_option_texts=False`; the legacy flag is retained for API compatibility and recorded as `exclude_duplicate_option_texts_requested`, with effective `exclude_duplicate_option_texts: true` and `duplicate_option_policy: "excluded_from_primary"` echoed in applied and evaluation payloads; evaluate rejects an applied payload whose effective flag is not true even after rehash. |
| R3 unkeyed attestations | `未修复` (documented blocker) | no cryptographic provenance is claimed; seals remain unkeyed SHA-256 and manifest `PASS` remains operator-asserted. Signed or independently published attestation remains required. |
| R5 prereg volume minimum | `未修复` (documented blocker) | direct fit default remains 2 (singleton refused); CLI default 200, not hard-enforced against lowering. |
| R7 other configuration knobs | `未修复` (documented residual) | `min_items_per_task` and optional `model_selection` CLI role remain configurable; pin in launch record. |

Verification:
- `python3 -m pytest tests/test_review_b135471_regressions.py -q` → 5 passed, exit 0.
- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py -q` → 42 passed, exit 0.
- `python3 -m pytest tests/test_rq2_contract_eval.py -q` → 9 passed, exit 0.
- `python3 -m pytest tests/ -q` → 2108 passed, 65 skipped, exit 0.
- Remote CPU torch-gated evaluator tests `tests/test_rq2_learning_eval_wiring.py tests/test_rq2_learning_head_capacity.py -q` → 13 passed, exit 0.
- Peer fixtures `test_review_0deba7b.py` + `test_review_b135471.py` run read-only with non-strict xfail reporting: R4, R2, R1, R4b and R7 residual strict xfails now XPASS; R3 and R5 remain XFAIL; all other 16 tests pass.
- Read-only gate CLI on V2 candidate → `REFUSED`, exit 2, report sealed `40e731f6…` at that commit; artifact later refreshed in §12 (current digest `a7aa2004…`, file sha256 `e953da1d…`).


## 11. Independent review 331 follow-up (review commit `4d7cfb4` on `4bfb131`)

Review 331 reported R8 (HIGH): a rehashed gate report with forged forbidden eval `source_sha256`/`split_sha256`/`content_sha256` bound to a train subset relabelled `split=eval` passed internal consistency, was copied into `eval_binding` by `fit_calibrators`, and was accepted by apply/evaluate. Fix:

- `assert_gate_passed(report, *, cal_bundle=None, forbidden=None)` now performs the internal digest/consistency check and then **requires** `cal_bundle` and `forbidden` bundles. It recomputes `audit_calibration_split(cal_bundle, forbidden, ...)` using the report policy (threshold/min/tasks), refuses a non-PASS re-audit, and requires canonical JSON of the recomputed report to equal the supplied report exactly (including `report_sha256`). Missing bundles raise `CalibrationGateError` (fail-closed); unkeyed report fields alone are never trusted to bind eval provenance.
- `fit_calibrators` accepts `forbidden: Mapping[str, Mapping[str, Any]] | None = None`; after existing calibration-bundle checks it calls `gate.assert_gate_passed(gate_report, cal_bundle=cal_bundle, forbidden=forbidden)` before `_eval_binding_from_gate_report` and before any fit. The CLI passes the forbidden bundles it already loaded. API callers must now supply `forbidden`; old no-bundle calls fail closed by design.
- R8 attack regression (`tests/test_review_4bfb131_regressions.py`, 3 tests): forged report with train-subset target eval is refused by `assert_gate_passed` with actual bundles and even when a forged forbidden mapping contains the target; `fit_calibrators` refuses with and without bundles; a genuine artifact's binding rejects the target eval on apply; forged calibration/forbidden hashes and mismatched bundle sets are refused. The clean control verifies bundle context is required and roundtrips when supplied.
- R3/R5 remain unresolved blockers: re-audit verifies the supplied bundles, but those forbidden bundles and manifest `PASS` remain operator-asserted and artifact seals remain unkeyed SHA-256 (no cryptographic provenance claim); direct fit still defaults to `min_score_scale_items=2` and CLI default 200 is not hard-enforced. R9 normalized duplicate-option texts remain a documented residual not addressed here.
- V2 leakage audit result is unchanged: `REFUSED`, exit 2, report sealed `40e731f6…`, `results/calibration/gate_v2_refused.json` sha256 `838f6fbb…`. No training/P2 launch, no push/merge, peer worktrees untouched.

Verification:
- `python3 -m pytest tests/test_review_4bfb131_regressions.py -q` → 3 passed, exit 0.
- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py tests/test_review_4bfb131_regressions.py -q` → 45 passed, exit 0.
- `python3 -m pytest tests/test_rq2_contract_eval.py -q` → 9 passed, exit 0.
- `python3 -m pytest tests/ -q` → 2111 passed, 65 skipped, exit 0.
- Remote CPU torch-gated evaluator tests → 13 passed, exit 0.
- Reviewer fixtures require updating to pass `forbidden` into `fit_calibrators` / `assert_gate_passed`; this API change is reported to the architecture/review session after commit.


## 12. Independent review 332 follow-up (review commit `45ce4a5` on `981ccdd`)

Review 332 confirmed R8 fixed and reported R9 normalized duplicate-option texts, R10 near-dup threshold upper bound, and unchanged R3/R5. This revision:

| residual | status | fix |
|---|---|---|
| R9 normalized duplicate-option exclusion | `已完成` / `已验证` | Shared `gate.has_duplicate_option_texts` applies `norm_text` (lowercase + whitespace collapse) consistently to calibration gate duplicate detection, `fit_calibrators` excluded-id check, `apply_calibrators` eval duplicate exclusion, `rq2_contract_eval.excluded_ids_for`, and `parse_plan_report`. Case/whitespace variants (e.g. `["Same", " same ", "other"]`) are flagged, excluded from fit ids and primary metrics, listed in `excluded_duplicate_option_ids`, and policy records the normalization. |
| R10 threshold upper bound | `已完成` / `已验证` | Contract threshold pinned to `NEAR_DUP_THRESHOLD = 0.8`. Any requested value other than 0.8 (including 0.9, 1.0, 1.01, 0.79) produces a refusal reason while the audit still runs at 0.8; report policy records required/effective 0.8 and bounds `[0.8, 0.8]`; gate consistency rejects PASS reports with a changed policy threshold. |
| R5 prereg volume minimum | `已完成` / `已验证` | `PREREG_MIN_SCORE_SCALE_ITEMS = 200`; direct `fit_calibrators` default and CLI default are 200, any lower `min_score_scale_items` raises/refuses (CLI returns exit 2 before fit), artifact consistency requires `min_score_scale_items >= 200`, and scales below 200 remain in `not_fitted`. If eval has score items but no fitted score scale, `apply_calibrators` fails closed (no evaluation report or `performed_after_passed_gate` claim); CLI catches fit/apply isolation errors, returns exit 2 and writes neither artifact nor evaluation output. Successful clean synthetic fit/apply fixtures now need >=200 score items per rubric. |
| R3 unkeyed artifact/manifest provenance | `未修复` (documented blocker) | No cryptographic provenance claim; artifact/report seals remain unkeyed SHA-256, manifest `leakage_gate: PASS` and caller-supplied forbidden bundles remain operator-asserted. |
| R7 caller configuration | `未修复` (documented residual) | `min_items_per_task` and optional `model_selection` role remain caller-configurable; `exclude_duplicate_option_texts_requested` is mutable request metadata while effective exclusion stays true. |

Tests/evidence:
- New `tests/test_review_45ce4a5_regressions.py`: 4 passed, exit 0 (clean control with 200 score items roundtrip; R5 lowering/not-fitted/fail-closed/no false claim and artifact reseal refusal; R9 cal/eval/contract-eval normalized duplicates; R10 pinned threshold and forged policy consistency).
- `python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py tests/test_review_4bfb131_regressions.py tests/test_review_45ce4a5_regressions.py -q` → 49 passed, exit 0.
- `python3 -m pytest tests/test_rq2_contract_eval.py -q` → 9 passed, exit 0.
- `python3 -m pytest tests/ -q` → 2115 passed, 65 skipped, exit 0.
- Remote CPU torch-gated evaluator tests `tests/test_rq2_learning_eval_wiring.py tests/test_rq2_learning_head_capacity.py -q` → 13 passed, exit 0.
- Read-only V2 gate CLI → `REFUSED`, exit 2, ~34 s, report sealed `a7aa2004e1b013cfe7b8899b78834b5326bab381a293a361fe20523c0b3f90c3`; `results/calibration/gate_v2_refused.json` sha256 `e953da1dfe1915b3ca9097ae9301a159bb246fe10450dc991245e91c76dbc06e`; V2 leakage remains FAIL and formal calibration remains `阻塞` (no clean calibration split).
- API/fixture note for reviewer: successful clean fit/apply fixtures need >=200 score items per rubric under R5; small clean fixtures now fail closed at apply with no fitted score calibrator. The R9 fixture likewise needs a 200-score-item clean case to reach apply/evaluation; R10 and R5 residual fixtures can be updated to expect refusal/not_fitted.


## 13. R3 keyed provenance and R7 prereg constraints (CPU-only follow-up)

This revision closes the practical artifact/applied provenance gap and the
caller-configuration residuals without claiming data-provenance closure.

| item | status | change and evidence |
|---|---|---|
| R3 artifact/applied provenance | `已完成` / `已验证` | `fit_calibrators` now requires `KRINO_CALIBRATION_PROVENANCE_KEY` (operator-held secret, minimum 16 bytes) and seals artifacts with `artifact_hmac_sha256` (HMAC-SHA256 over canonical artifact content including `artifact_sha256`). `apply_calibrators` signs the applied payload with `applied_hmac_sha256`; `verify_artifact` and `verify_applied` fail closed on missing/short key, missing HMAC, digest mismatch or wrong-key re-seal. Public `seal_artifact`/`seal_applied` without an explicit key only refreshes the unkeyed digest and strips any stale HMAC, so the review-334 rebind attack (mutating `sealed_against.gate_report_sha256` and `eval_binding` hashes then resealing) is refused. Standalone gate reports remain unkeyed integrity artifacts and are never trusted without bundle re-audit; manifest `leakage_gate: PASS` remains an operator attestation about external data provenance. |
| R7 task-coverage floor | `已完成` / `已验证` | `PREREG_MIN_ITEMS_PER_TASK = 1` pins the required coverage floor for all three contract tasks; callers may raise the floor but values below 1 or non-int/bool are refused, policy records `min_items_per_task_required`/policy, and report consistency rejects forged PASS reports that lower the floor or narrow `required_tasks`. Eval/test forbidden roles must independently carry all three tasks after duplicate-option exclusion (`per_task_eligible` recorded and verified in consistency checks). |
| R7 model-selection declaration | `已完成` / `已验证` | Both gate and post-calibration CLIs now refuse unless the operator passes `--model-selection-plan` or explicitly attests `--assert-no-model-selection-split`; missing declaration returns exit 2 before reading/writing job outputs. |
| R7 requested duplicate metadata | `已完成` / `已验证` | `exclude_duplicate_option_texts_requested` remains API-compatible (false request still records false) while effective exclusion stays true; the applied payload HMAC now binds that metadata, so tampering the flag and recomputing `applied_sha256` fails `evaluate_calibrated`. |
| External data provenance / clean split | `阻塞` / `未确认` | Independent V3 intake audit confirmed no leakage-gated calibration split exists: `out_strict5`/staged, `out_trainonly4`/train-only and `out_full3` all have split `unassigned`, no calibration/calib label, and manifests with `independent_gate` pending and no `leakage_gate` PASS bound to source bytes (see peer evidence `research/71-v3-intake-audit.md` and intake manifests). Independent V3 registry audit likewise found `SPLITS` has no calibration/model_selection label (`train`/`eval`/`protected_eval` only), no tracked JSON with bound `leakage_gate: PASS`, and the only three-task V3 train/dev manifest claiming independent leakage PASS is not a calibration split, is not registry/dev-set bound, has uncommitted report/data files and a known sibling-pair overlap issue (train 1,048 / dev 50; dev too small for a model-selection gate). V2 remains quarantined/FAIL. Formal calibration, 900-step study and P2 stay `阻塞`; no calibration metric is claimed. |

Tests and evidence:
- `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py tests/test_review_4bfb131_regressions.py tests/test_review_45ce4a5_regressions.py -q -rx --disable-warnings` → 51 passed, exit 0.
- `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/ -q -rx --disable-warnings` → 2117 passed, 65 skipped, exit 0.
- `ruff check model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py conftest.py tests/test_review_45ce4a5_regressions.py` → All checks passed, exit 0.
- Reviewer 334 fixture copy (read-only extraction on the pre-fix review branch) → 13 passed + 1 `XPASS(strict)` on the old R3 xfail (exit 1 solely because strict xfail is now fixed); reviewer should remove/fold that xfail after re-review. Test conftest sets a clearly marked test-only key; operators must set their own `KRINO_CALIBRATION_PROVENANCE_KEY`.
- Older `results/calibration/gate_v2_refused.json` was produced at `b37afaa`; the new report policy adds task-coverage fields/eval coverage, so that stored artifact is historical evidence for `b37afaa`, not a fresh current-code run. Refusal of V2 is unchanged on code/evidence grounds (quarantine, manifest, labels, overlap).


## 14. Direct API model-selection declaration and current V2 refusal evidence

| item | status | evidence |
|---|---|---|
| R7 direct API model-selection bypass | `已完成` / `已验证` | `audit_calibration_split` now accepts `model_selection_absent_attested` (default `False`): a forbidden mapping without `model_selection` fails closed unless the caller explicitly passes `True`; non-bool values refuse. Report policy records `model_selection_required_declaration: true` and `model_selection_declaration: audited_role | operator_attested_absent`, checked by report consistency. `assert_gate_passed` requires the matching explicit attestation; `fit_calibrators` re-audits with the declaration recorded by the explicit audit, and both CLIs pass the parser flag into audit. `tests/test_review_45ce4a5_regressions.py::test_r7_direct_api_requires_model_selection_declaration` covers missing/false/non-bool refusal, true pass, explicit assert pass, forged declaration refusal, and supplied audited role. |
| Current-code V2 refusal evidence | `已完成` / `已验证` | Current code was run read-only on CPU against the same V2 candidate plan files (SHA-256 `cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7` and `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da`) with `--assert-no-model-selection-split`: output `REFUSED`, exit code 2, report digest `82a255dd4b93287dacd3ff14ddb7f69338475f3471cf38526c94d3e95d63f26a`, file SHA-256 `e13115d22bd5f9d25bed17d66b30c1758eaf939ec79c80e8f53d38966292fea1`. `results/calibration/gate_v2_refused.json` is refreshed to this current-code report; refusal reasons are unchanged (quarantined V2 source, missing manifest PASS, calibration split label val, calibration/eval and calibration/train overlaps, cross-role eval/train near-duplicates and option overlaps). |
| Independent clean calibration split provenance | `阻塞` / `进行中` (coordination) | Prior independent V3 intake/registry audits found no clean calibration split. This revision asks the independent evidence reviewer to pursue/verify split provenance independently (not via RQ2/RQ3 owners); until a bound leakage-gated calibration split exists, formal calibration/900-step/P2 remain `阻塞`. |

Validation for this revision:
- Targeted 7-file suite `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py tests/test_review_4bfb131_regressions.py tests/test_review_45ce4a5_regressions.py -q -rx --disable-warnings` → 52 passed, exit 0.
- Full local CPU suite `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/ -q -rx --disable-warnings` → 2118 passed, 65 skipped, exit 0.
- `ruff check model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py conftest.py tests/test_review_45ce4a5_regressions.py` → All checks passed, exit 0.
- Reviewer 336 fixture copy against this API change fails until its `audit_calibration_split`/`assert_gate_passed` calls pass `model_selection_absent_attested=True` (the intentional direct-API fail-closed change; no peer worktree modified). Reviewer notified with the exact parameter and updated V2 evidence digest.


## 15. V2/V3 clean calibration source-byte acquisition and family-level separation audit

This step moves from gate review to source-byte acquisition and family-level
separation audit. All work was CPU-only, read-only on existing shared data, with
copies/derived artifacts in private CPU-host temp/workspace directories; no
RQ2/RQ3 job, data artifact, training, GPU, push, or merge was touched.

### 15.1 Source bytes located and verified

| label | source bytes | SHA-256 | audit result |
|---|---|---|---|
| V2 parent plan | `judgement_plan_v3_cap6_6388641e.jsonl` (2,308,441,767 B; present on the CPU host leakage-audit data dir and data-host canonical/object store) | `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334` | 130,701 rows: train 71,993 / val 41,871 / external 16,837; source+group 8,922 with **3,243 straddling** 86,243 rows; `state_key` 750 straddling 2,405 rows; normalized state 748 straddling 5,060 rows. |
| V2 derived plan gold-only teacher rows | `plan_gold_only_teacher_rows/plan.jsonl` (31,028,463 B) | `cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7` | 3,900 rows: train 2,400 / val 1,500; source+group **0 straddling**; `state_key` 1 straddling 2 rows; normalized state 2 straddling 58 rows. Manifest has no `leakage_gate` PASS; quarantined V2. |
| V2 derived plan gold-only all | `plan_gold_only_all/plan.jsonl` (30,324,250 B) | `1850bd4afece041e7306eda78634e5671e64f66432a7a16aad00e6a331ffec8a` | 3,900 rows: train 2,400 / val 1,500; source+group **0 straddling**; `state_key` 1 straddling 2 rows; normalized state 2 straddling 84 rows. |
| V2 derived plan indep | `plan_indep/plan.jsonl` (95,524,957 B) | `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da` | 5,400 rows: train 2,400 / val 3,000; source+group **0 straddling**; `state_key` 0; normalized state 1 straddling 121 rows. Manifest has no `leakage_gate` PASS; quarantined V2. |
| V3 pbtrain rows | `scratch/pbtrain/v3/rows.jsonl` and `ig/rows.jsonl` | `91e8dfd5becb2229402eca9d1c65c608d8c01861ee9f553ce8a64dcaa184ee4b` / `d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f` | 493 / 448 rows: origin_split train 477 / dev 16 and 435 / 13; only choice task; clusters 493 / 448 all singleton (0 cluster straddle, no family grouping); manifests `leakage_gate: UNVERIFIED`. |
| Clean V3 canonical bytes (rebuilt) | Rebuilt from frozen canonical v2 `krino-canonical-234285.jsonl` (SHA-256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`, 520,309,688 B) with the pinned benchmark-family denylist (`e9a9df6bdd395d290def8f72ce1aacc5b12d28e56019f8c5bb5e733b5b6af7d7`) using `scripts/build_clean_canonical_v3.py`; output persisted in private CPU-host workspace `clean-calibration-20261221/` | `a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf` (120,801,184 B; build manifest SHA-256 `5e1696c1e6254ba81d54cfe945b35c3d20e627a4df48cf907af17a63031f20ef`) | 62,421 rows, all 9 pure-generation synthetic domains; tasks choice 17,693 / noul 35,776 / score 8,952; original split train 62,348 / test 73. Rebuild independently reproduced the published clean-V3 hash byte-for-byte. The published manifest in the run-af4261 tree referenced this clean artifact but the named file was absent from both hosts; rebuilding from the verified frozen v2 bytes resolved the missing artifact. |

### 15.2 Family-level separation findings

- **Clean V3 source (62,421 rows)**: 1,792 synthetic `group` families, of which
  **61 groups straddle train/test** (2,127 rows; all 73 test rows live in
  straddling groups). All 9 synthetic domain families straddle train/test.
  Exact normalized-state cross-split duplicate keys: **71 keys / 999 rows**;
  all 73 test rows have a normalized-state match in train. Therefore the
  existing clean-V3 train/test split is **not family-separated** and must not be
  used as a calibration split.
- **V2 parent plan**: family/group leakage is widespread (3,243/8,922
  source+group keys straddle train/val/external; 750 `state_key` and 748
  normalized-state keys straddle). **V2 derived plans** remove group straddling
  (0 group straddle) but still have residual cross-split state overlaps (teacher
  `state_key` 1 / normalized 2; indep normalized 1) and remain quarantined V2
  with no `leakage_gate: PASS`.
- **V3 pbtrain rows**: clusters are singleton row hashes, so they do not supply
  a non-trivial family split; only train/dev, only choice rows, manifests
  UNVERIFIED. They cannot satisfy three-task calibration coverage.
- **Family-held-out candidate from rebuilt clean V3 (not yet gate-ready)**:
  assign whole synthetic domain families so no group/domain crosses splits:
  - calibration: `education_assessment` + `game_strategy` → 13,611 rows,
    392 groups (choice 3,870 / noul 7,784 / score 1,957)
  - eval: `multi_agent_coordination` + `navigation_planning` → 13,929 rows,
    400 groups (choice 3,929 / noul 8,000 / score 2,000)
  - train: remaining 5 domains → 34,881 rows, 1,000 groups (choice 9,894 /
    noul 19,992 / score 4,995)
  - Exact normalized-state overlap across these three proposed splits: 0
    (`calibration|eval=0`, `train|calibration=0`, `train|eval=0`).
  This is a candidate family-level assignment only: it has not been independently
  provenance-audited, has no calibration/calib split labels or manifest
  `leakage_gate: PASS`, has not been converted to contract plan files, and has
  not passed the calibration gate. The original clean-V3 per-row split must be
  discarded/replaced rather than relabelled.
- Machine-readable evidence: `results/calibration/clean_split_source_audit.json`
  (SHA-256 `ee250c42d389d83f3df2ec7e50b208af80214cc57d96d49c350e3a7fa4fbd2bf`),
  listing per-source rows, split counts, group/family/state straddle counts and
  the candidate family assignment. Sanitized labels only; no operator paths or
  hostnames in the committed artifact.

### 15.3 Next provenance actions

- Ask the independent evidence reviewer (not RQ2/RQ3 owners) to audit the
  clean-V3 source-byte reconstruction, the family-held-out candidate, and the
  required manifest/leakage `PASS` provenance chain before any calibration fit.
- Build family-separated calibration/eval/train plan files from the candidate
  only after that audit; then run the calibration gate and fit/apply isolation.
- Formal calibration, 900-step study and P2 remain `阻塞` until an independently
  accepted clean calibration split exists.

## 16. Four-role V3 plan materialization and actual gate result

This step materialized contract plan files for four disjoint roles from the
verified clean-V3 source bytes, then ran the full calibration gate audit on the
materialized files. All work was CPU-only. No RQ2/RQ3 job, artifact, or
worktree was touched; no training, GPU, push, or merge occurred.

### 16.1 Provenance and four-role materialization

- Clean-V3 source: rebuilt bytes SHA-256
  `a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf`
  (120,801,184 B, 62,421 rows; build manifest
  `5e1696c1e6254ba81d54cfe945b35c3d20e627a4df48cf907af17a63031f20ef`).
  Source-byte rebuild was independently reproduced by the evidence reviewer.
- Whole synthetic-domain assignment, ignoring the leaky original clean-V3
  train/test labels:
  - `calibration`: `education_assessment`, `game_strategy` (13,611 rows, 392
    groups)
  - `eval`: `multi_agent_coordination`, `navigation_planning` (13,929 rows,
    400 groups)
  - `model_selection`: `product_categorization` (6,985 rows, 200 groups)
  - `train`: `resource_management`, `safety_moderation`, `sequential_action`,
    `spatial_reasoning` (27,896 rows, 800 groups)
- Role-assigned corpus SHA-256
  `65e2e3abb239ecf6cef7c6dfec6e9bac3956af85e7ca2ef7d1e2f44b369d0092`;
  role assignment manifest SHA-256
  `58e6af26e45e7cd4c4964c73cb5e41a7a724ee395b9735cf4cb6e1fa3b93cec5`.
  Cross-role group overlap and normalized-state overlap are 0 for all six
  pairs. Original clean-V3 split labels were ignored and replaced by role
  labels.
- Contract plans were built with `model/scripts/build_judgement_plan.py
  --permute-options` at commit
  `4f3919b35e88b6a51cd09be458640f1019b7f63a`. Each plan file, all manifests,
  and the full gate report are in the private CPU-host workspace; the sanitized
  summary is `results/calibration/v3_four_role_plan_manifest.json` (SHA-256
  `1b6cad2b22762c0a1e756ac090d93117cc30c9f0de45d625dba14b631375d656`).

| role | plan rows | plan records | bytes | plan SHA-256 | manifest SHA-256 | manifest leakage_gate |
|---|---:|---:|---:|---|---|---|
| calibration | 13,611 | 34,480 | 93,111,411 | `2c72beef764ac38dd9b93b32393017c163eb2d22d21b7f994a435c900194b689` | `4c2f14711f9435be01498ae0ca7d06f7bacc534b8c7c877c9fd5cba7700f9ad7` | `UNVERIFIED` |
| train | 27,896 | 69,495 | 224,459,644 | `af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139` | `dc41372367344c44887057d949b9b3e6c6f6fe15a16b14be80f5cbfc0d95d4f1` | `UNVERIFIED` |
| eval | 13,929 | 34,162 | 142,614,564 | `8e4841d0f9795308d0ea66252b7643d2d7eb103637674a7948884e198b50c1f3` | `a41e6ac5a682de6561282b09f91c6ed132e7e070a13f8318aa6ae8fd2630acdd` | `UNVERIFIED` |
| model_selection | 6,985 | 17,904 | 41,505,523 | `149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b` | `cdf395722d05b55fc043ca0f7bfcbb5807cda4241a3fa5bd12e2be425c97c664` | `UNVERIFIED` |

The calibration manifest deliberately records `leakage_gate: UNVERIFIED`, no
`independent_leakage_report`, and no operator self-assertion of PASS.

### 16.2 Full gate result (actual, not PASS)

To complete the audit without asserting PASS, the gate was run with all four
plan paths and all role declarations (`--cal-split calibration --train-split
train --eval-split eval --model-selection-split model_selection`). The near-duplicate
candidate generator was first made exact and faster at commit
`1ff2ac20141e2049cc9d0b46490653506d1883bd` (rare-prefix necessary condition;
all candidate pairs still receive the exact Jaccard check). Run time was
4m52s CPU; exit code 2.

| field | value |
|---|---|
| gate status | `REFUSED` (`passed: false`) |
| exit code | `2` |
| refusal reason (sole) | `calibration manifest leakage_gate must be PASS, got 'UNVERIFIED'` |
| report digest `report_sha256` | `69380acedfa7aff4fa97f78f1147f0b1c9beac58219a7d0c84ff2600beb9fa91` |
| report file | `results/calibration/gate_v3_four_role_refused.json` |
| report file SHA-256 / bytes | `3d770ec8296e9c2da209b0d2b9c6de84d0db27284d60eb6fd6c8a6ece034c558` / 879,749 |

Leakage checks actually executed on the materialized plans and recorded in the
report:

- calibration vs train, calibration vs eval, and calibration vs
  model_selection: all passed (`id`, canonical id, `state_key`, normalized
  state SHA-256 overlaps all 0; token-5gram near-duplicate pairs `>= 0.8` all 0;
  max Jaccard 0.072 / 0.115 / 0.0; non-role option-text overlaps all 0;
  role-only option-text overlap 2 per pair; score rubric overlaps 0).
- forbidden cross-role pairs (`train|eval`, `train|model_selection`,
  `eval|model_selection`): all passed (same zero overlaps; max Jaccard 0.0874 /
  0.0495 / 0.0).
- calibration plan: 13,611 eligible items; per-task eligible choice 3,870 /
  noul 7,784 / score 1,957; duplicate option-text excluded ids 0; masked
  `answerable=false` 0; split field `split`; source SHA matches plan SHA.
- eval plan: per-task eligible choice 3,929 / noul 8,000 / score 2,000;
  train and model_selection also carry all three tasks.

Interpretation: the materialized four-role plans passed every leakage check
that the gate ran. The gate itself did **not** pass: it returned `REFUSED`
solely because the calibration manifest remains `UNVERIFIED`. The manifest
cannot be changed to PASS by the operator without an independent provenance
and leakage audit bound to these exact plan hashes. Formal calibration,
900-step study and P2 remain `阻塞`; no calibration fit/apply or metric was
run. R5 (`min_score_scale_items=200`) was not exercised because the gate did
not pass; it remains a separate check before any fit.

### 16.3 Validation and next action

- `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/ -q --disable-warnings` →
  2118 passed, 65 skipped, exit 0.
- `ruff check model/scripts/rq2_calibration_gate.py` → All checks passed,
  exit 0. (`tests/test_rq2_calibration_gate.py:267` has a pre-existing unused
  `kwargs` assignment reported by `ruff check tests/test_rq2_calibration_gate.py`.)
- Independent evidence reviewer (not RQ2/RQ3 owners) is asked to verify the
  four role plans/manifests and the clean-V3 reconstruction, including
  near-duplicates and option overlap, and to issue the bound independent
  leakage report. Only after that may the manifest record `leakage_gate: PASS`
  bound to these hashes and the gate be rerun.

## 17. Independent four-role audit PASS, manifest binding, and gate PASS

The independent evidence reviewer (separate from materializer and RQ2/RQ3
owners) completed a read-only CPU-only audit of the four materialized role
plans, source bytes, role split, near-duplicates, option overlap, and the
prior REFUSED gate report. The bound audit is on branch
`review/rq2-rq3-evidence-20261222` commit
`7fb9cc45ed13ded5b0134165ac65568dc1feaaba`; a byte-identical copy is committed
here at `results/calibration/v3_four_role_independent_audit.json`.

| item | value |
|---|---|
| independent audit file SHA-256 / bytes | `7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6` / 7,965 |
| independent audit canonical body digest | `b8ad65379bf56779ce98bc6c7f0d936ddbe1da087b34c59eea1a15e5440a377f` |
| verdict | `PASS for exact plan hashes listed in audited contract; independent leakage/provenance audit` |
| scope verified | clean-V3 byte rebuild `a27205b9…`; role corpus `65e2e3ab…`; all four plan hashes/bytes/records/rows and parse/content match; 0 mismatches, duplicate options 0, masked 0; all six pair id/group/state overlaps 0; independent near-duplicate scan 0 hits `>= 0.8` (token5 and char5 fallback; max char5 matches gate); option overlap 0 non-role / 2 role-only / 0 rubric; prior REFUSED report digest and sole reason verified; optimization differential-tested 200 states 0 mismatches |

The reviewer left the manifests `UNVERIFIED` and instructed the owner to bind
the independent report before changing them. I independently recomputed the
audit file SHA-256 and canonical body digest, checked all plan hashes/bytes/
records/rows against `results/calibration/v3_four_role_plan_manifest.json`,
and verified the prior gate-report digest before binding.

### 17.1 Manifest binding

All four manifests now record `leakage_gate: PASS` and the bound independent
report (`review/rq2-rq3-evidence-20261222` commit `7fb9cc45…`, path
`experiments/v3_four_role_independent_leakage_audit_2026-12-21.json`, file SHA
`7d7a15db…`, body digest `b8ad6537…`, verdict PASS). Plan bytes were not
changed; only manifests changed.

| role | old manifest SHA-256 | bound manifest SHA-256 | repo copy |
|---|---|---|---|
| calibration | `4c2f14711f9435be01498ae0ca7d06f7bacc534b8c7c877c9fd5cba7700f9ad7` | `e67372a6e7e5e16ff57066d013746a06b7f93e6a55525343f555f9b1142f7ba4` | `results/calibration/v3_four_role_manifests/calibration_manifest.json` |
| eval | `a41e6ac5a682de6561282b09f91c6ed132e7e070a13f8318aa6ae8fd2630acdd` | `9e8008d26bd0e8707b9f18db5dd1ababc05cfcffba640d9dd29a80e1693e0ce8` | `results/calibration/v3_four_role_manifests/eval_manifest.json` |
| model_selection | `cdf395722d05b55fc043ca0f7bfcbb5807cda4241a3fa5bd12e2be425c97c664` | `a32af946cc1c724298b46e9de1ccb2f76afa0e8de81d6adc980b173eec9526dc` | `results/calibration/v3_four_role_manifests/model_selection_manifest.json` |
| train | `dc41372367344c44887057d949b9b3e6c6f6fe15a16b14be80f5cbfc0d95d4f1` | `eb8f754c6729356140d6061f55d1ea43957d038e0a0ecf0690df358f0ec596a9` | `results/calibration/v3_four_role_manifests/train_manifest.json` |

### 17.2 Gate rerun result (actual PASS)

Full four-role gate rerun with the optimized exact candidate generator
(commit `1ff2ac20141e2049cc9d0b46490653506d1883bd`): 4m53s CPU-only, exit
code 0.

| field | value |
|---|---|
| gate status | `PASS` (`passed: true`) |
| exit code | `0` |
| reasons | `[]` |
| `report_sha256` | `8e0262a0c7e85d4ab6922475a30d89367afee38c1cd1529cf3dde7248a71a83b` |
| report file | `results/calibration/gate_v3_four_role_pass.json` |
| report file SHA-256 / bytes | `795f83a3096e1ff285d695a5729c9096dc31f76e953a88afe8c0acc7e1268b32` / 879,668 |
| calibration manifest canonical SHA-256 | `f2eae53bc4f654b51fc0ece1a8c9a69dfc105d422eedc3a33ff400fdf15b1382` |
| policy | `model_selection_declaration: audited_role`; `min_items_per_task: 1` (pinned raise-only); near-dup threshold effective/required `0.8`; manifest requires `PASS` |

All calibration-vs-forbidden and cross-role leakage checks remain passed
(0 id/canonical id/state_key/normalized-state overlaps; 0 near-duplicate pairs
`>= 0.8`; option non-role overlap 0; score rubric overlap 0). Calibration has
13,611 eligible items: choice 3,870 / noul 7,784 / score 1,957; duplicate
option-text excluded ids 0; masked 0.

### 17.3 Status boundaries and next check

- Gate plus independent provenance are now `已完成` / `已验证` for these exact
  plan bytes.
- No calibration fit/apply, calibration artifact, calibration metric, training,
  GPU run, push, or merge occurred. `results/calibration/v3_four_role_plan_manifest.json`
  (SHA-256 `0c7a3921d09beae08352cbf9ee7c8601d2ae3e8561fbfb9ccc397d50b27e2368`)
  records the PASS report, bound manifests, and independent audit copy.
- R5 `min_score_scale_items=200` has not been exercised by the gate; it must be
  checked before fit/apply. Formal calibration fit/apply and the 900-step/P2
  study remain `未开始` / `阻塞` pending that check and an operator-held key.
- No RQ2/RQ3 job, data, or worktree was touched. The peer's RQ2/RQ3 raw
  recomputation summary is separate evidence and was not incorporated here.

## 18. Independent verification of binding and stale-metadata refresh

The evidence reviewer independently verified the §17 binding on peer commit
`9d91003a554b116d378e492ec138670c219f9304` (review branch
`review/rq2-rq3-evidence-20261222` commit `d7c61b5`, report
`research/342-v3-four-role-gate-pass-binding-verification.md`): copied audit
JSON byte-identical (`7d7a15db…`, body digest `b8ad6537…`), four bound manifest
file hashes and bindings matched, canonical calibration manifest digest matched
the report, and the PASS report (`8e0262a0…`) verified. No fit/apply artifact,
calibration metric, or formal calibration/training claim was observed.

The reviewer also noted one non-integrity metadata defect: the manifests still
said `gate_status: not_run` and "gate rerun pending" because they were written
before the PASS. Because editing manifests changes their hashes and canonical
digest, the manifests were refreshed and the gate rerun:

- Manifest refresh (plan bytes and bound independent report unchanged):
  - calibration `e67372a6…` → `959adb3575ee9c4b73393194296566df638716731fe0a7788b46a4662fab1b68`
    (`gate_status: PASS`; note says independent audit PASS bound, gate PASS
    verified, no fit/apply, R5/operator key unchecked)
  - eval `9e8008d2…` → `c9bb163b8e51dad4141e1a5c4643f494d4aad876adaaf82650c176854b97516e`
  - model_selection `a32af946…` → `455a7b8d50124faf940946e1943f155e314f4bf533e9792e4134ad2c263505c8`
  - train `eb8f754c…` → `72031c0095c20fe8db027adcec547aa636160c5b3812185497f80adbd5151988`
- Gate rerun: **PASS**, exit code 0, `reasons: []`, 4m52s CPU-only.
  - `report_sha256`: `0aa6515531e0ad35b75c749837fab12cdbf52f2ec70dedad042af8768b109258`
  - `results/calibration/gate_v3_four_role_pass.json` SHA-256
    `b89fe21939eaba992466915fb74eacd4f417f652deea8476e7c609bfdc4c969f`
    (879,668 B)
  - calibration manifest canonical SHA-256
    `b17cc6463d2ac5021ee7d21df2ce35df3d118ad980e5a3bd1c426507e9bd33fd`
  - prior PASS report `8e0262a0…` at commit `9d91003` is historical; current
    repo copies are the refreshed manifests/report.
- `results/calibration/v3_four_role_plan_manifest.json` updated (SHA-256
  `ce2ee04cb3d3cc45730c7df16d91d3e045835b06baa69533decb7eac1a01fcb8`).
- Still `未开始` / `未验证`: calibration fit/apply, calibration artifact/metric,
  R5 `min_score_scale_items` check, operator-held provenance key, training,
  900-step study/P2. No RQ2/RQ3 job, data, or worktree was touched; no GPU,
  push, or merge occurred.

## 19. R5 per-scale counts, operator-key handling, CPU fit/apply validation, and clean training handoff

All work was CPU-only; no GPU was taken, no training or calibration fit/apply artifact for clean data was retained, and no RQ2/RQ3 job or worktree was touched.

### 19.1 R5 score-rubric scale counts (actual)

Artifact `results/calibration/v3_four_role_r5_scale_counts.json` (file SHA-256
`5e23a6bcde472118a2d598fc36896648f9dc598c494ae2807c197a7811d5e9da`, body
digest `ea60c5e1e6b392eca92a6d60b12ba10e03769f30159a3452f1b427f283364b0b`,
produced at code commit `5a2da81…`) counts eligible score items by
`score_rubric_id` (level count + normalized level-ordered rubric wording;
distinct wordings never pooled) against prereg minimum 200.

| role | eligible score rows | distinct scales | scales >= 200 (items) | scales < 200 (items) | level counts | top scale counts |
|---|---:|---:|---|---:|---|---|
| calibration | 1,957 | 394 | 2 scales / 1,174 items | 392 / 783 | L3 29, L4 324, L5 41 | 594, 580, then 2… (391 at n=2, 1 at n=1) |
| eval | 2,000 | 404 | 2 scales / 1,194 items | 402 / 806 | L4 293, L5 111 | 600, 594, 3, then 2… |
| model_selection | 1,000 | 201 | 1 scale / 600 items | 200 / 400 | L4 88, L5 113 | 600, then 2… |
| train | 3,995 | 803 | 4 scales / 2,397 items | 799 / 1,598 | L3 5, L4 688, L5 110 | 600, 599, 599, 599, 4, then 2… |

- Calibration fit-eligible scale ids are only
  `L5-39107120257f` (594) and `L5-876dd7c086d7` (580); the other 392 scales /
  783 rows would be `not_fitted`.
- Eval has **0** rubric scale ids in common with calibration (all 394) and
  **0** in common with the two fit-eligible calibration scales; all 2,000 eval
  score rows sit on scales the current calibration plan cannot fit.
- Therefore **R5 readiness is `阻塞`** (`BLOCKED_SCALE_MISMATCH`). The gate PASS
  is a leakage/provenance pass only; it does not make the split fit-ready.
  Pooling distinct rubric ids is forbidden; a rubric-scale/family reassignment
  must produce calibration scales `>= 200` and matching eval scales before gate
  rerun and fit/apply. Independent peer review on
  `review/rq2-rq3-evidence-20261222` commit `3cabb4a` (`research/344…`)
  independently reported the same counts and blocker.

### 19.2 Operator key handling and contract-correct fit/apply CPU validation

- Operator key status: `KRINO_CALIBRATION_PROVENANCE_KEY` is **not present** in
  the environment or repo `.env` (`present_in_environment: false`). No long-term
  secret file was created; no secret value was printed, committed, or written
  to output artifacts. Production fit/apply requires the operator to supply the
  key (>=16 bytes) through env/temporary secret store.
- Real four-role plan dry-run (`results/calibration/v3_four_role_calibration_dry_run.json`,
  file SHA-256 `292d5706a9314a84866def8e7199858963c779bc64c2516ffdd26ed2f78ad017`):
  used deterministic placeholder scores (derived from item ids; **not model
  predictions**) and an ephemeral 32-byte in-memory key (never persisted or
  logged). Gate re-audit ran on real plans; `fit_calibrators` returned `FIT_OK`
  in 272.6s with 13,611 fit ids (noul 7,784 / choice 3,870 / score 1,957),
  fitted only 2 score scales / 1,174 rows, 392 scales / 783 rows in
  `not_fitted`, keyed artifact HMAC present and verified, wrong-key verification
  rejected. `apply_calibrators` refused closed with
  `CalibrationIsolationError: eval score rubric scale L5-e7e3f188b67b was not
  fitted (not_fitted=None)`; `evaluate_calibrated` did not run; artifact was
  discarded and no metric/calibration claim was produced.
- Contract green-path CLI fixture (`results/calibration/contract_cli_fit_apply_cpu_fixture.json`,
  file SHA-256 `66a9cab0bdc8d7222264db3168cd4428355a144ae92ec8cf8b74157a753eb1d9`):
  synthetic clean 200-score-item same-rubric fixture (not clean V3 data), run
  through `rq2_post_calibration.main` with an ephemeral env key. Exit 0,
  artifact HMAC present/verified with key, wrong-key verification rejected,
  key absent from stdout and outputs, evaluation stage
  `performed_after_passed_gate` with verified report digest. This validates the
  contract code path only, not production calibration.
- Targeted tests `CUDA_VISIBLE_DEVICES= python3 -m pytest
  tests/test_output_semantics.py tests/test_rq2_calibration_gate.py
  tests/test_rq2_post_calibration_isolation.py
  tests/test_review_0deba7b_regressions.py
  tests/test_review_b135471_regressions.py
  tests/test_review_4bfb131_regressions.py
  tests/test_review_45ce4a5_regressions.py -q -rx --disable-warnings` → 52
  passed, exit 0; full local CPU suite `CUDA_VISIBLE_DEVICES= python3 -m pytest tests/ -q --disable-warnings` → 2118 passed, 65 skipped, exit 0 (29.43s).

### 19.3 Clean-data training handoff (prepared, not run)

Handoff manifest `results/calibration/v3_clean_training_handoff.json` (file
SHA-256 `656fe4062fbe5d897c6c3644bae2222beec2cd384675bb6b87a3517ab49990e7`,
body digest `00841d4f149eb5e5981a5eed4c87d3951dd26c05c6bf86fa8b3c6f02f4df618e`):

- Train role plan `v3_train_plan.jsonl` SHA-256 `af6cca9b…` (224,459,644 B,
  69,495 records, 27,896 rows; all `split=train`, all `answerable=true`;
  choice 7,909 / noul 15,992 / score 3,995; 800 groups across
  `resource_management` 6,979 / `safety_moderation` 6,980 / `sequential_action`
  6,978 / `spatial_reasoning` 6,959). Manifest SHA-256 `72031c00…`; clean V3
  source `a27205b9…`; role corpus `65e2e3ab…`; cross-role overlaps 0.
- CPU trainer dry-run (`train_judgement.py --dry-run --device cpu` with
  `judgement_reranker4b.yaml`, code commit `5a2da81…`, corpus SHA `a27205b9…`)
  exit 0 in 32.6s; provenance artifact
  `results/calibration/v3_clean_train_dry_run_provenance.json` SHA-256
  `e98a57392a5eff7967b8c92f798a0b5f81048c35f9bb2e11ba168c82118e58ce`:
  internal group-aware split 22,248 train / 5,648 val rows across 798 split
  group keys (800 assigned groups unioned by exact state/group keys), 55,365
  train prompts, masked 0, eval 0; train selection SHA `cee46050…`.
- Handoff includes a command template for an operator-assigned GPU outside
  RQ2/RQ3 reservations. No GPU was allocated, no training started. Note: if
  R5 rubric-scale reassignment changes role membership, refreeze the gate/handoff
  rather than reusing this train plan hash.
