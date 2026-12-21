# 332 — Independent re-review of 981ccdd against research/331 (R8 bundle-required gate)

Status: review `已完成` on commit `981ccdd` (`experiment/contract-eval-wiring`), CPU-only, no training, no push, no merge, peer worktree untouched. Formal 900-step study and P2 remain `阻塞`; this is not formal readiness.

Baseline: peer worktree `git status --porcelain` empty at HEAD `981ccdd`; `4bfb131` and `b135471` are ancestors; `git show 981ccdd` contains no host/operator paths.

## 1. Test commands and exit codes (independent runs in review worktree)

| scope | command | result | exit |
|---|---|---|---:|
| 331 review fixtures updated to bundle-required API | `python3 -m pytest tests/test_review_4bfb131.py -q -rx` | 7 passed, 4 xfailed (strict residual risks) | 0 |
| combined targeted incl. peer regressions | `python3 -m pytest tests/test_review_4bfb131.py tests/test_review_4bfb131_regressions.py tests/test_review_b135471_regressions.py tests/test_review_0deba7b_regressions.py tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_contract_checks.py tests/test_rq2_contract_eval.py -q -rx` | 65 passed, 4 xfailed | 0 |
| peer baseline (before adding review fixture) | `python3 -m pytest tests/test_review_4bfb131_regressions.py tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_rq2_contract_eval.py tests/test_contract_checks.py -q` | 48 passed | 0 |
| full local suite | `python3 -m pytest tests/ -q` | 2118 passed, 65 skipped, 4 xfailed | 0 |

`tests/test_review_4bfb131.py` is the updated 331 fixture set; all `fit_calibrators` clean calls now pass `forbidden=case["forbidden"]` (or the matching target bundles, where applicable). Four strict xfails document remaining residual risks.

## 2. R8 fix verification

| item | result | evidence |
|---|---|---|
| `assert_gate_passed` requires bundles | fixed | Signature is now `assert_gate_passed(report, *, cal_bundle=None, forbidden=None)` (`rq2_calibration_gate.py:1232-1271`). Missing either bundle raises `CalibrationGateError`; clean control with bundles passes (`test_assert_gate_passed_requires_bundles_and_accepts_clean`). |
| Re-audit equality / forged eval binding | fixed for forged reports | Re-audit runs `audit_calibration_split(cal_bundle, forbidden, policy...)` and requires canonical JSON equality including `report_sha256`. A rehashed report with eval hashes rewritten to a train-subset target is rejected with actual bundles (`test_r8_forged_forbidden_eval_binding_refused_by_bundle_reaudit`); passing the forged target bundles as forbidden is also rejected by cross-role overlap/content audit. `fit_calibrators` takes `forbidden=` and re-audits before sealing `eval_binding` (`rq2_post_calibration.py:439-506`); CLI passes its loaded forbidden bundles (`:1072-1076`). |
| R7 exact duplicate-option exclusion | still fixed | Effective `exclude_duplicate_option_texts=True` regardless of legacy request; tampered effective flag rejected (`test_r7_duplicate_option_exclusion_cannot_be_disabled`). |
| Forged calibration content SHA | still rejected | `fit_calibrators` checks actual canonical content digest before re-audit (`test_forged_calibration_content_sha_rejected_by_fit`). |
| R4b canonical digest/cross-role | still fixed | Full train relabel and subset relabel refused; clean artifact rejects relabelled train eval (`test_r4b_relabelled_train_and_subset_cross_role_refused`). |

## 3. Residual fail-open paths after 981ccdd

1. **R9 (normalization) — still open.** Duplicate-option detection uses exact `len(set(texts))`, while leakage checks normalize with `norm_text`; eval row `["Same","same","other"]` passes the gate and is not excluded from primary (`test_residual_normalized_duplicate_option_texts_excluded`, strict xfail).
2. **R10 (threshold upper bound) — new residual.** `near_dup_threshold` is bounded to `[0.8, 1.0]`; raising it to `1.0` passes policy bounds but disables near-duplicate failure for a 0.963 token-5-gram pair. `audit_calibration_split(..., near_dup_threshold=1.0)` returns PASS and `assert_gate_passed(..., bundles=...)` accepts (`test_residual_near_dup_threshold_upper_bound_cannot_disable`, strict xfail). The bound should be pinned to the contract default (0.8) or not allow raising above the required threshold.
3. **R3 (unkeyed seals / manifest self-assertion) — unchanged, documented.** Re-sealed artifact with arbitrary `gate_report_sha256` and rebound `eval_binding` still passes `verify_artifact`; manifest `leakage_gate: PASS` is operator-asserted (`test_residual_r3_artifact_rebind_refused`, strict xfail). Bundle re-audit closes report-level forgery but does not authenticate the artifact or manifest.
4. **R5 (prereg volume minimum) — unchanged, documented.** Direct `fit_calibrators` accepts a 2-item score rubric scale (`min_score_scale_items=2`); CLI default 200 remains lowerable; artifact verifies (`test_residual_r5_two_item_score_scale_refused`, strict xfail).
5. **R7 config residuals.** `min_items_per_task` and `model_selection` role remain caller-configurable/optional; `exclude_duplicate_option_texts_requested` remains mutable request metadata (effective policy stays excluded; no metrics fail-open found there).

## 4. Bottom line

`981ccdd` closes the R8 forged-forbidden-eval-binding path for reports and fit/apply: report verification now requires and re-audits the actual calibration and forbidden bundles, and missing bundles fail closed. The updated 331 fixtures run successfully against the new API (7 passed, 4 strict xfails). Remaining risks are R9 normalized duplicate-option texts, R10 threshold upper-bound weakening, R3 unkeyed artifact/manifest provenance, and R5 tiny-scale fitting. All test exit codes above are 0; formal 900-step/P2 stay blocked and no calibrated claim is made.
