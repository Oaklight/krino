# R5 Shared-Rubric Resolution Report 2026-12-22 — 未验证 (bounded work)

## Real PASS/FAIL
- **r5_shared_rubric_v1 FAIL** — Independent review 346: 47 non-role option overlaps, 240 near-duplicate pairs (max 0.929). Preserved in `results/calibration/r5_shared_rubric_v1/`.
- **r5_shared_rubric_v3 materialized CPU-only** — Full plans and Noul/Choice-only plans generated from the frozen v2 assignment after expanding the near-duplicate connected components (game_strategy: 6 components including `0179/0195`, `0181/0197`, `0191/0192/0199`; education_assessment: `0039/0125`, `0225/0226`) and filtering 47 non-role option texts. All leakage checks now pass: near-dup 0 (max 0.7801 < 0.8), non-role option 0, id/state_key/state_sha 0, and all forbidden/cross-role checks pass. Gate status remains `REFUSED` solely because the manifest records `leakage_gate: UNVERIFIED`; independent provenance binding is required before setting PASS. No fake key or PASS claim.

## Materialized V3 Plans
- Full: `results/calibration/r5_shared_rubric_v3/` (plans on CPU workspace; manifests/reports in repo)
  - calibration plan `a6d82521...`, eval plan `25ea167c...`; role assignment `9626db09...`
  - Score scale counts: calibration L5-39107120257f=300, L5-7fa5fdbe28ff=300, L5-876dd7c086d7=299, L5-e7e3f188b67b=300; eval 294/300/281/294 — all >=200.
  - choice/noul rows: calibration 2,279/7,956, eval 2,232/7,828.
  - leakage evidence: `results/calibration/r5_shared_rubric_v3/reports/gate_r5_v3_report.json` (`eb1dc8fa...`; status REFUSED only because manifest UNVERIFIED).
- Noul/Choice-only: `results/calibration/r5_noul_choice_v3/`
  - calibration plan `0ca64258...`, eval plan `6c1297b9...`; Score rows excluded.
  - leakage checks also clean: near-dup 0 (max 0.7801), non-role option 0, id/state_key/state_sha 0, forbidden/cross-role all pass.
  - Contract gate still `REFUSED`: `required_tasks` must include all three contract tasks and the Noul/Choice-only plans have zero Score coverage. This is an explicit contract-scope blocker, not a PASS claim.

## Rubric vs Leakage
- Score rubric semantic identity (4 shared L5 rubrics, all n>=200) is intentional and counted as `score_rubric_text_n` (20), not `non_role_n` (0).
- Near-duplicate state text and non-role option text overlap are family/near-duplicate leakage and were all removed/co-located.

## Model Selection Isolation
- `已验证` preserved: train/model_selection byte-identical copies, family/state overlap 0, forbidden/cross-role checks pass.

## Training Handoff
- `已完成` clean training handoff coordinated without GPU; no blocking of RQ2/3.

## Operator Key
- `未验证` — absent, no fake key, no calibrated metric claimed.

## Artifacts
- Failed evidence: `results/calibration/r5_shared_rubric_v1/`.
- Frozen assignment: `results/calibration/r5_shared_rubric_v2/role_assignment_r5_v2.json`.
- Full v3: `results/calibration/r5_shared_rubric_v3/`.
- Noul/Choice v3: `results/calibration/r5_noul_choice_v3/`.
- Reports: `r5_resolution_report_20261222.json` and `.md`.

Next: independent reviewer binds the new plan/manifest hashes and issues leakage PASS; only then set manifest `leakage_gate: PASS`, rerun gate, and consider fit/apply. Do not use the historical old PASS for this new split.
