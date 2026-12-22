# 336 — Independent review of `ded2193` (keyed HMAC provenance and R7 prereg constraints)

Scope: CPU-only independent re-review of `experiment/contract-eval-wiring`
commit `ded21931f5419512803af6c35eeb7085b014e736` (parent `b37afaa`; peer
worktree clean at review start). Review branch:
`review/calibration-gate-ded2193` (merge of `ded2193` into
`review/calibration-gate-b37afaa`). No training, GPU, push, merge to main,
cleanup, or peer-worktree edits. Formal calibration/900-step study/P2 stay
blocked; no clean leakage-gated calibration split exists and no formal
readiness is claimed.

## Findings verified

| Item | Independent check | Status |
|---|---|---|
| R3 keyed artifact/applied provenance | `fit_calibrators` resolves `KRINO_CALIBRATION_PROVENANCE_KEY` (minimum 16 bytes; missing/short fails closed), signs canonical artifact with `artifact_hmac_sha256`, and verifies it. `apply_calibrators` signs `applied_hmac_sha256`; `evaluate_calibrated` verifies artifact and applied HMAC and recomputes expected applied payload. Public `seal_artifact`/`seal_applied` without key strip stale HMAC; review 334 rebind/wrong-key/unkeyed attacks refuse; missing/short env key refuses fit/verify/evaluate. | `已完成` / `已验证` |
| R7 task coverage and floor | `PREREG_MIN_ITEMS_PER_TASK = 1`; `min_items_per_task` below 1, bool, or non-int refused; callers may raise; policy records `min_items_per_task_required`/policy and consistency verifies it. Eval/test forbidden roles require all three tasks after normalized duplicate-option exclusion; `per_task_eligible` recorded and consistency-checked; a sole duplicate-option choice eval row counts 0 and fails coverage. | `已完成` / `已验证` |
| R7 CLI model-selection declaration | Both gate and post-calibration CLIs refuse without `--model-selection-plan` or `--assert-no-model-selection-split`, exit 2 before reading/writing outputs. When plan is supplied it is loaded into `forbidden["model_selection"]` and audited. | `已完成` / `已验证` |
| Signed requested metadata | `exclude_duplicate_option_texts_requested` remains request metadata while effective exclusion stays true; HMAC binds it, so tampering + unkeyed reseal/wrong-key reseal fails `evaluate_calibrated`. | `已完成` / `已验证` |
| R5/R9/R10 preserved | 200-item score-scale minimum, normalized duplicate-option exclusion, and pinned near-duplicate 0.8 remain in `ded2193`; review fixtures and peer regressions pass. | `已验证` |
| Historical V2 refusal artifact | `results/calibration/gate_v2_refused.json` was produced at `b37afaa`; its policy lacks `min_items_per_task_required`, `min_items_per_task_policy`, `eval_forbidden_tasks_required`, and eval `per_task_eligible`. It is historical evidence for `b37afaa`, not a current-code run; V2 refusal remains unchanged on quarantine/manifest/label/overlap grounds. | `已确认` (historical) |
| Clean calibration split | Peer reports independent V3 intake and registry audits found no leakage-gated calibration split (split labels unassigned/train/eval/protected_eval; no bound `leakage_gate: PASS` calibration manifest; only V3 train/dev manifest not calibration, uncommitted reports/data, sibling-pair issue). This review did not rerun those external audits. | `阻塞` / `未确认` (formal split) |

## Review fixture updates

- `tests/test_review_4bfb131.py`: removed the old strict-xfail R3 residual;
  added independent keyed HMAC rebind/wrong-key/unkeyed/missing-key/short-key
  and signed applied metadata checks, R7 coverage/floor/CLI declaration tests,
  and added `--assert-no-model-selection-split` to the clean CLI fixture.
- Result: 15 passed, no xfail.

## Residual risks (not regressions in `ded2193`)

- **HMAC trust boundary**: keyed provenance proves possession of
  `KRINO_CALIBRATION_PROVENANCE_KEY`; anyone holding the key can mint artifacts.
  The committed conftest key is a public test-only placeholder; operators must
  set their own secret. Gate reports and manifest `leakage_gate: PASS` remain
  unkeyed operator attestations and are re-audited with bundles by fit.
- **Direct Python API model-selection declaration**: CLIs now fail closed
  without a declaration, but direct `audit_calibration_split`/
  `assert_gate_passed` callers still pass a forbidden mapping with no
  `model_selection` role and no attestation parameter; `model_selection` is not
  in `required_forbidden_roles`. Direct API users must supply/attest it
  themselves. This is a documented residual, not a CLI fail-open.
- **No clean split / formal blocked**: V2 stays quarantined/FAIL; no fresh
  current-code V2 CLI run was made; no formal calibration or training claim.

## Commands and exit codes

- `ruff check conftest.py model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py tests/test_review_4bfb131.py tests/test_review_45ce4a5_regressions.py` → All checks passed, exit 0.
- `python3 -m py_compile model/scripts/rq2_calibration_gate.py model/scripts/rq2_post_calibration.py conftest.py tests/test_review_4bfb131.py` → exit 0.
- `python3 -m pytest tests/test_review_4bfb131.py -q -rx` → 15 passed, exit 0.
- Targeted 9-file suite (review fixtures, peer regressions, gate/post-cal/output semantics/contract eval) → 75 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2132 passed, 65 skipped, exit 0.
