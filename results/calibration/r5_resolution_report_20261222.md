# R5 Shared-Rubric Resolution Report 2026-12-22 — 已验证 (bounded work)

## Real PASS/FAIL
- **r5_shared_rubric_v1 FAIL** — Independent review 346: 47 non-role option overlaps, 240 near-duplicate pairs (max 0.929). Preserved in `results/calibration/r5_shared_rubric_v1/`.
- **r5_shared_rubric_v3 PASS (bound)** — Full plans materialized CPU-only, all leakage checks pass, independent audit bound, manifests set `leakage_gate: PASS` bound to the audit, and the gate rerun returned **PASS** (no reasons).
  - Gate report `results/calibration/r5_shared_rubric_v3/reports/gate_r5_v3_report.json`:
    - `report_sha256`: `fdee29d6d2ccd49d36f92eb24f5a5a1ea79b33345e691b642ce41711f2f89890`
    - file SHA-256: `cd2a5b1ce7e7da44ebbff54caedf69af8d9c6a02c6f3623e9f40d751b2d57e72`
  - Bound manifests: calibration SHA `5c407647...`, eval SHA `18f7419c...`
  - Independent audit `r5_v3_independent_leakage_audit.json` (file `409a60c3...`, body `e61e110c...`).
- **Noul/Choice-only contract gate remains REFUSED** — Score rows are excluded; contract requires all three tasks and nonzero score coverage. Leakage checks are independently clean (near-dup 0, non-role option 0). Noul/Choice are covered by the full v3 PASS; a standalone Noul/Choice-only contract is not claimed.

## Materialized V3 Plans
- Full: `results/calibration/r5_shared_rubric_v3/`
  - plan hashes: cal `a6d82521...`, eval `25ea167c...`; role assignment `9626db09...`
  - Score scale counts: cal L5-39107120257f=300, L5-7fa5fdbe28ff=300, L5-876dd7c086d7=299, L5-e7e3f188b67b=300; eval 294/300/281/294 — all n>=200.
  - choice/noul rows: cal 2,279/7,956, eval 2,232/7,828; eligible total cal 11,434.
- Noul/Choice-only: `results/calibration/r5_noul_choice_v3/`
  - cal `0ca64258...`, eval `6c1297b9...`; Score excluded.

## Leakage and Isolation
- near-dup pairs 0 (max Jaccard 0.7801 < 0.8); non-role option 0; id/state_key/state_sha 0.
- train/eval/model_selection forbidden checks all pass; cross-role all pass.
- Score rubric semantic identity (4 shared L5 rubrics) is intentional `score_rubric_text_n`, not non_role leakage.

## Training Handoff
- `已完成` clean training handoff coordinated without GPU; no RQ2/3 blocking.

## Operator Key / Calibration
- `未开始` fit/apply and calibrated metric; no fake key, no GPU.

## Artifacts
- Failed evidence: `results/calibration/r5_shared_rubric_v1/`.
- Full v3: `results/calibration/r5_shared_rubric_v3/`.
- Noul/Choice v3: `results/calibration/r5_noul_choice_v3/`.
- Report: `r5_resolution_report_20261222.json`.

Next: only if authorized, generate actual model predictions for cal/eval, then run fit/apply with an operator-held provenance key and evaluate metrics. No calibration metric is claimed yet.
