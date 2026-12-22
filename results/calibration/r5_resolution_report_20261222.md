# R5 Shared-Rubric Resolution Report 2026-12-22 — 未验证 (bounded work)

## Real PASS/FAIL
- **r5_shared_rubric_v1 FAIL** — Independent review 346: 47 non-role option overlaps, 240 near-duplicate pairs (max 0.929). Preserved in `results/calibration/r5_shared_rubric_v1/`.
- **r5_shared_rubric_v2 preview still FAIL** — After co-locating near-duplicate groups (0182/0198 and 0192/0191 into calibration, calibration 398 / eval 394), expected near_dup 0 but 47 option overlaps remain. Filtering shared-option choice rows alone leaves 175 near-dup pairs (96 noul-noul, 20 noul-score, 16 score-noul, 3 score-score) per review, so both leakages must be fixed together.
- **r5_shared_rubric_v3 frozen** — Near-dup co-location applied; option filtering requires rebuilding plans from frozen assignment `role_assignment_r5_v2.json` (calibration 398 / eval 394). Score scales remain ~290-300 per rubric, all n>=200, but gate re-run and independent verification pending before any PASS claim. No fake key used.

## Rubric vs Leakage
- Score rubric semantic identity (4 shared L5 rubrics: ~290-300 rows each, all n>=200) is intentional and counted as `score_rubric_text_n`, not `non_role_n`.
- Near-duplicate state text and non-role option text overlap are family/near-duplicate leakage and block PASS.

## Noul/Choice Separate Admission
- Ready at plan level: calibration Noul 7892 / Choice 3891, eval Noul 7892 / Choice 3908. No per-scale n>=200 requirement. Can be calibrated independently if Score remains blocked. Filtered v3 choice counts ~2256/2255 after removing 47 overlapping option texts still meet task minimums. CPU-only gate for Noul/Choice can be run with Score excluded.

## Score
- 未开始 calibration fit due to leakage block; no pooled unrelated rubrics, no threshold lowering. Existing V3 score counts meet n>=200 at plan level (4 scales).

## Model Selection Isolation
- 已验证 preserved: train/model_selection byte-identical copies, no family overlap (0). Independent audit confirms.

## Training Handoff
- 已完成 clean training handoff coordinated without GPU; no blocking of RQ2/3 exploratory agents.

## Operator Key
- 未验证 — not present, no fake key, no calibrated metric claimed. Key length check requires >=16 bytes, HMAC verification required for any future calibrated artifact.

## Artifacts
- results/calibration/r5_shared_rubric_v1/ (failed, preserved)
- results/calibration/r5_shared_rubric_v2/role_assignment_r5_v2.json (group-disjoint fix, 398/394)
- results/calibration/r5_shared_rubric_v2/r5_build_manifest_preview.json
- scripts/build_r5_shared_rubric_v3.py (co-locate + option filter builder)
- This report: results/calibration/r5_resolution_report_20261222.json (commit 03403d4 + v3 update)

Next: rebuild v3 plans from frozen assignment (CPU-only), rerun full gate, and independently verify all roles; freeze new split only after PASS.
