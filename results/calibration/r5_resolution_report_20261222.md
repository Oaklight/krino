# R5 Shared-Rubric Resolution Report 2026-12-22 — 未验证 (bounded work)

## Real PASS/FAIL
- **r5_shared_rubric_v1 FAIL** — Independent review 346: 47 non-role option overlaps, 240 near-duplicate pairs (max 0.929). Preserved in `results/calibration/r5_shared_rubric_v1/`.
- **r5_shared_rubric_v2 preview still FAIL** — After co-locating near-duplicate groups (0182/0198 and 0192/0191 into calibration, calibration 398 / eval 394), expected near_dup 0 but 47 option overlaps remain (filtering them alone leaves 175 near-dup pairs). Gate re-run and independent verification pending before any PASS claim.

## Rubric vs Leakage
- Score rubric semantic identity (4 shared L5 rubrics: ~290-300 rows each, all n>=200) is intentional and counted as `score_rubric_text_n`, not `non_role_n`.
- Near-duplicate state text and non-role option text overlap are family/near-duplicate leakage and block PASS.

## Noul/Choice
- Ready at plan level: calibration Noul 7892 / Choice 3891, eval Noul 7892 / Choice 3908. No per-scale n>=200 requirement. Can run independently if Score remains blocked.

## Score
- 未开始 calibration fit due to leakage block; no pooled unrelated rubrics, no threshold lowering.

## Model Selection Isolation
- 已验证 preserved: train/model_selection byte-identical copies, no family overlap.

## Training Handoff
- 已完成 clean training handoff coordinated without GPU; no blocking of RQ2/3.

## Operator Key
- 未验证 — not present, no fake key, no calibrated metric claimed.

## Artifacts
- results/calibration/r5_shared_rubric_v1/
- results/calibration/r5_shared_rubric_v2/role_assignment_r5_v2.json
- results/calibration/r5_shared_rubric_v2/r5_build_manifest_preview.json
- This report: /home/pding/projects/krino-wt-contract-eval/results/calibration/r5_resolution_report_20261222.json

Next: freeze new split after both leakages resolved and independently verify all roles.
