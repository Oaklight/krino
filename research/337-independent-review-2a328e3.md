# 337 — Independent review of `2a328e3` (direct API model-selection declaration and refreshed V2 refusal)

Scope: CPU-only independent re-review of `experiment/contract-eval-wiring`
commit `2a328e3268b68800a496bdf6fd922cd532518a3f` (parent `ded2193`; peer
worktree clean at review start). Review branch:
`review/calibration-gate-2a328e3` (merge of `2a328e3` into
`review/calibration-gate-ded2193`). No training, GPU, push, merge to main,
cleanup, or peer-worktree edits.

## Findings verified

| Item | Independent check | Status |
|---|---|---|
| Direct Python API model-selection declaration | `audit_calibration_split(..., model_selection_absent_attested=False)` refuses a forbidden mapping without a `model_selection` role unless caller passes exactly `True`; non-bool (`"yes"`) refused; policy records `model_selection_required_declaration=True` and `model_selection_declaration=not_declared/operator_attested_absent/audited_role`. `assert_gate_passed(..., model_selection_absent_attested=False)` requires matching explicit attestation and rejects forged declaration; supplied audited `model_selection` role records `audited_role` and audits the role; `fit_calibrators` re-audits with declaration recorded in report; both CLIs pass the explicit flag. | `已完成` / `已验证` |
| Refreshed V2 refusal evidence | `results/calibration/gate_v2_refused.json` file sha256 `e13115d22bd5f9d25bed17d66b30c1758eaf939ec79c80e8f53d38966292fea1`; `report_sha256` `82a255dd4b93287dacd3ff14ddb7f69338475f3471cf38526c94d3e95d63f26a`; `verify_report_digest` True; status REFUSED/passed False; policy has `operator_attested_absent`, `min_items_per_task_required=1`, `eval_forbidden_tasks_required=[noul,choice,score]`; calibration source `cbc3dbda...` (1500 rows), train source `cbc3dbda...` (2400 rows), eval source `86dae18a...` (3000 rows; eval per-task choice 1426 excludes 1 duplicate, noul 872, score 701); 13 refusal reasons include quarantine, missing manifest PASS, split label val, cross-split overlaps. | `已验证` (historical/current-code artifact) |
| R3/R5/R7/R9/R10 from previous revisions | Preserved in merged branch; review fixture covers keyed HMAC, missing/short key, unkeyed reseal, applied metadata, min_items floor/coverage, normalized duplicate exclusion, pinned threshold, 200-item score minimum. | `已验证` |

## Fixture updates

- `tests/test_review_4bfb131.py`: all clean direct `audit_calibration_split` and
  bundled `assert_gate_passed` calls now pass explicit
  `model_selection_absent_attested=True`; added independent direct-API test
  covering default refusal, non-bool refusal, exact `True` pass, assert
  attestation requirement, forged declaration rejection, audited
  `model_selection` role and forged declaration on role-present report.
- Result: 16 passed, no xfail.

## Residual risks

- The `model_selection` declaration (`operator_attested_absent` or supplied
  role) is an operator/caller attestation; the gate cannot mechanically prove
  that an unmentioned split does not exist. CLI and direct API both now require
  an explicit decision.
- HMAC provenance trust boundary remains the operator-held
  `KRINO_CALIBRATION_PROVENANCE_KEY`; the committed conftest key is a public
  test-only placeholder. Gate reports remain unkeyed and are re-audited with
  bundles by fit.
- No clean leakage-gated calibration split has been verified; formal
  calibration/900-step/P2 remain blocked. See `research/338-calibration-split-provenance-audit.md`.

## Commands and exit codes

- `ruff check conftest.py model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py tests/test_review_4bfb131.py` → All checks passed, exit 0.
- `python3 -m py_compile model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py conftest.py tests/test_review_4bfb131.py` → exit 0.
- `python3 -m pytest tests/test_review_4bfb131.py -q -rx` → 16 passed, exit 0.
- Targeted 9-file suite → 77 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2134 passed, 65 skipped, exit 0.
