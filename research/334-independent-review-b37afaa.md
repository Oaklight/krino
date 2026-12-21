# 334 — Independent review of `b37afaa` (R9/R10/R5 follow-up)

Scope: CPU-only independent re-review of `experiment/contract-eval-wiring` commit
`b37afaaf045eedf2015db38a5a7ec30e00b0051a` (parent `981ccdd`, peer worktree clean).
Review branch: `review/calibration-gate-b37afaa` (merge of `b37afaa` into prior
review branch `review/calibration-gate-981ccdd`). No training, push, merge to
main, cleanup, or modification of peer files.

## Result

`b37afaa` fixes R9, R10 and R5 as described; independent fixtures now pass.
R3 (unkeyed artifact/report seals) remains a documented strict-xfail residual.
V2 leakage gate stays FAIL and formal calibration/900-step study/P2 remain
blocked; no clean calibration split exists and no formal readiness is claimed.

## Findings checked

| Item | Verification | Status |
|---|---|---|
| R9 normalized duplicate options | `gate.has_duplicate_option_texts` applies `norm_text` (lowercase + whitespace collapse) in gate calibration duplicate detection, `fit_calibrators` actual-dup check, `apply_calibrators` eval exclusion, `rq2_contract_eval.excluded_ids_for` and `parse_plan_report`. Independent fixture feeds exact and normalized variants (`["Same", " same ", "other"]`) through eval and confirms both are excluded from primary metrics; calibration normalized duplicate is flagged and kept out of `fit_ids` by peer regression test and gate audit code. | `已完成` / `已验证` |
| R10 pinned threshold | `NEAR_DUP_THRESHOLD = 0.8`. Requests `0.9`, `1.0`, `0.79`, `1.01` return REFUSED with policy effective/required 0.8 and bounds `[0.8, 0.8]`; `assert_gate_passed` with bundles raises; threshold `0.8` refuses a 0.963 token-5gram pair. Forged PASS policy threshold 1.0 rejected. | `已完成` / `已验证` |
| R5 prereg minimum 200 | `PREREG_MIN_SCORE_SCALE_ITEMS = 200`; direct fit and CLI default 200; values `2` and `199` raise `CalibrationIsolationError`; CLI returns exit 2 for `--min-score-scale-items 199` before reading inputs and writes no outputs. Small clean score scale goes to `not_fitted` and CLI fit/apply path returns exit 2 with no artifact/eval outputs when eval has score items. Artifact consistency requires `min_score_scale_items >= 200`. | `已完成` / `已验证` |
| R3 unkeyed seal | Rehashed artifact still rebinds `gate_report_sha256`/`eval_binding`; strict xfail retained. | `未修复` (documented residual) |
| R7 caller config | `min_items_per_task` remains caller-lowerable; `exclude_duplicate_option_texts_requested` is request metadata only while effective exclusion stays true. | `未修复` (documented residual) |
| V2 refused report | `results/calibration/gate_v2_refused.json` file sha256 `e953da1dfe1915b3ca9097ae9301a159bb246fe10450dc991245e91c76dbc06e`; `report_sha256` `a7aa2004e1b013cfe7b8899b78834b5326bab381a293a361fe20523c0b3f90c3`; `verify_report_digest` True; status REFUSED / passed False. | `已验证` |

## Fixture updates in this review branch

- `tests/test_review_4bfb131.py`: default clean fixture now supplies 200 score
  items per rubric; R9/R10/R5 residual fixtures converted to passing
  regression tests with 200-scale fixture; R10 control updated for pinned
  policy; R5 tests cover refusal below 200, `not_fitted`, apply fail-closed and
  CLI exit 2 with no output files; R3 remains strict xfail.
- No peer worktree file was changed.

## Commands and exit codes

- `ruff check tests/test_review_4bfb131.py` → exit 0.
- `python3 -m pytest tests/test_review_4bfb131.py -q -rx` → 13 passed, 1 xfailed, exit 0.
- `python3 -m pytest tests/test_review_4bfb131.py tests/test_review_45ce4a5_regressions.py tests/test_review_0deba7b_regressions.py tests/test_review_b135471_regressions.py tests/test_review_4bfb131_regressions.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_output_semantics.py tests/test_rq2_contract_eval.py -q -rx` → 71 passed, 1 xfailed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2128 passed, 65 skipped, 1 xfailed, exit 0.
- `python3 -m pytest tests/test_rq2_learning_eval_wiring.py tests/test_rq2_learning_head_capacity.py -q -rx` → 2 skipped, exit 5 (no torch tests collected in this local env; local `未验证`; peer reported remote torch run 13 passed).

## Residual risks

- R3 unkeyed SHA provenance remains; a party able to rewrite artifacts/reports
  can reseal them. Not a cryptographic authentication fix.
- R7 caller-configurable `min_items_per_task` remains.
- No leakage-free calibration split exists; V2 gate REFUSED exit 2; formal
  900-step study and P2 stay blocked.
