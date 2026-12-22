# 345 — Independent verification of R5 counts, CPU fit/apply dry-run, CLI fixture, and clean training handoff

Status: verification `已完成` / `已验证`; R5 readiness remains
`BLOCKED_SCALE_MISMATCH`; formal calibration remains blocked and no training
has started. Peer worktree clean at
`58fda62cdb1f14ace5390930e073a49a69b9c928`.

## Verified artifacts and hashes

- `results/calibration/v3_four_role_r5_scale_counts.json`: file sha256
  `5e23a6bc...`; body digest `ea60c5e1...` verified; calibration 1,957 score
  rows / 394 scales, 2 scales >=200 (594, 580 = 1,174 rows), 392 scales / 783
  rows below 200; eval 2,000 rows / 404 scales, 0 common scale ids with
  calibration and 0 with fit-eligible calibration scales; matches independent
  `research/344` counts exactly.
- `results/calibration/v3_four_role_calibration_dry_run.json`: file sha
  `292d5706...`; fit 13,611 ids, 2 fitted score scales / 1,174 rows, 392
  not-fitted scales / 783 rows; keyed artifact HMAC present/verified, wrong-key
  rejected; placeholder scores only (not model predictions); apply refused
  closed at `L5-e7e3f188b67b` (not fitted), evaluate NOT_RUN, no artifact
  retained, no metric. Independent artifact listing confirms no fit/apply
  output persisted in peer worktree.
- `results/calibration/contract_cli_fit_apply_cpu_fixture.json`: file sha
  `66a9cab0...`; body digest `eda4b707...` verified; synthetic 200-score-item
  shared-rubric fixture, CLI exit 0, HMAC verified/wrong-key rejected, key not
  in stdout/outputs. Contract fixture only; not clean V3 data.
- `results/calibration/v3_clean_training_handoff.json`: file sha `656fe406...`;
  body digest `00841d4f...` verified; status `prepared_not_started`; train plan
  `af6cca9b...` (27,896 rows / 800 groups); R5 audit records
  `BLOCKED_SCALE_MISMATCH`; operator key absent from env/repo.
- `results/calibration/v3_clean_train_dry_run_provenance.json`: file sha
  `e98a5739...`; CPU dry-run splits 22,248 train / 5,648 val / 0 eval rows
  (sum 27,896), 798 groups, 55,365 train prompts, masked 0; train plan hash
  matches handoff/source plan. No GPU/training occurred.

## Verdict / residual

- Gate PASS remains leakage/provenance only; gate-to-fit is **not ready**:
  R5 per-scale coverage fails (392/394 calibration scales <200; zero eval
  scales covered by fitted calibration scales), so a real fit/apply cannot
  produce score calibration without rubric-scale/family reassignment.
- Dry-run uses deterministic placeholder scores and an ephemeral in-memory key;
  no model predictions, no calibration metric, no persisted artifact or secret.
- Clean training handoff is prepared only; no GPU allocated/run. If R5
  reassignment changes role membership, refreeze gate/manifest/handoff instead
  of reusing train plan `af6cca9b...`.
- Operator `KRINO_CALIBRATION_PROVENANCE_KEY` remains absent (verified env
  absent); must be supplied at fit/apply time.

Tests: `ruff check tests/test_r5_scale_counts_gate_to_fit.py` exit 0; extended
`tests/test_r5_scale_counts_gate_to_fit.py` validates peer artifact
hashes/digests and dry-run/handoff fields; combined evidence/matrix tests 27
passed exit 0; full local suite 2755 passed, 66 skipped, exit 0.
