# R5 Shared-Rubric Resolution Report 2026-12-22 — 已验证

## Real PASS/FAIL reconciliation
- **r5_shared_rubric_v1 FAIL** — Independent review 346: 47 non-role option overlaps, 240 near-duplicate pairs (max 0.929). Preserved in `results/calibration/r5_shared_rubric_v1/`.
- **r5_shared_rubric_v3 UNVERIFIED refusal preserved separately** — `gate_r5_v3_unverified_refused_report.json` (file SHA `6297515c...`, report `eb1dc8fa...`) is the independent reviewer's exact rerun against the UNVERIFIED candidate manifests (`9efbbbf7...`/`3a72638b...`): REFUSED only for `calibration manifest leakage_gate must be PASS, got 'UNVERIFIED'`.
- **r5_shared_rubric_v3 full gate PASS** — after binding the independent audit and setting calibration/eval manifests to PASS (`5c407647...`/`18f7419c...`), the gate rerun returned PASS: `results/calibration/r5_shared_rubric_v3/reports/gate_r5_v3_report.json` (file `cd2a5b1c...`, report `fdee29d6...`), reasons `[]`. This is not a contradiction: same plans, new manifests bound to the audit.
- **Noul/Choice-only task-scoped gate PASS** — PR #421 merged (`1c937799`) the independent NC audit (file `cc67e8ff...`, report `9ead829e...`). Owner bound NC manifests `e808b93e...`/`522e2603...` to that audit and reran `--task-scope noul,choice` with the same scope reason. `gate_noul_choice_task_scoped_report.json` is PASS (file `ca726540...`, report `3981fc09...`, reasons `[]`, policy `task_scoped`, required tasks `[noul,choice]`). The owner ran the PASS gate; the reviewer independently verified its digest, bound manifest digest and field-level diff against the independently reproduced UNVERIFIED report, not a second PASS execution. The earlier UNVERIFIED refusal is preserved at `gate_noul_choice_task_scoped_unverified.json` (file `9931efbd...`, report `a522d434...`). Task-scoped admission only; full three-task contract NOT claimed.

## Materialized V3 Plans
- Full: `results/calibration/r5_shared_rubric_v3/`
  - plan hashes: cal `a6d82521...`, eval `25ea167c...`; role assignment `9626db09...`
  - Score scales: cal 300/300/299/300, eval 294/300/281/294 — all n>=200.
  - eligible cal: choice 2,279 / noul 7,956 / score 1,199 (total 11,434).
  - full gate report `fdee29d6...`; all forbidden/cross-role checks pass.
- Noul/Choice-only: `results/calibration/r5_noul_choice_v3/`
  - cal `0ca64258...`, eval `6c1297b9...`; Score excluded.
  - eligible cal noul 7,956 / choice 2,279; eval noul 7,828 / choice 2,232; Score rows excluded.
  - PASS-bound manifests cal `e808b93e...`, eval `522e2603...`; task-scoped gate report file `ca726540...`, report `3981fc09...`, PASS/reasons `[]`.
  - independent audit `results/calibration/r5_noul_choice_v3/reports/r5_noul_choice_task_scoped_independent_audit.json` (file `cc67e8ff...`, report `9ead829e...`): exact bytes/lineage, score exclusion, role/group/option/token5/full-gate-fallback all verified; task-scoped admission only, full contract separate.

## Task-scoped Gate Implementation
- `model/scripts/rq2_calibration_gate.py`: `audit_task_scoped_split` / `assert_task_scoped_gate_passed`; CLI `--task-scope`/`--scope-reason`.
- Rules: scope reason required; manifest `leakage_gate PASS` required; model-selection declaration required; leakage/family/option/near-dup checks kept; only scoped task coverage required; report marked `task_scoped`; full `assert_gate_passed`/post-calibration rejects it.
- Tests: `tests/test_rq2_calibration_gate.py::test_task_scoped_noul_choice_gate_is_real_and_not_full_contract`, `tests/test_r5_noul_choice_task_scoped_independent_audit.py`, `tests/test_rq2_post_calibration_isolation.py::test_task_scoped_gate_report_cannot_reach_fit_apply`; current full local suite passes (see PR checks).

## Leakage and Isolation
- Full v3: near-dup pairs 0 (max Jaccard 0.7801 < 0.8), non-role option 0, id/state_key/state_sha 0.
- train/eval/model_selection forbidden checks all pass; cross-role checks all pass.
- Score rubric semantic identity (4 shared L5 rubrics) is intentional `score_rubric_text_n` (20), not non_role leakage.

## Training Handoff
- `已完成` clean training handoff coordinated without GPU; no RQ2/3 blocking.

## Operator Key / Calibration
- `未开始` fit/apply and calibrated metric; no fake key, no GPU.

## Artifacts
- Failed evidence: `results/calibration/r5_shared_rubric_v1/`.
- Full v3: `results/calibration/r5_shared_rubric_v3/` (UNVERIFIED refusal preserved separately).
- Noul/Choice v3: `results/calibration/r5_noul_choice_v3/`.
- Reports: `r5_resolution_report_20261222.json` and `.md`.

Next: only if authorized, generate actual model predictions for the respective cal/eval rows and run fit/apply with an operator-held provenance key; no calibration metric is claimed yet. The task-scoped report is not accepted by post-calibration.
