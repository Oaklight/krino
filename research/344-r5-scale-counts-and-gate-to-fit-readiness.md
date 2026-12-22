# 344 — Independent R5 per-scale counts and gate-to-fit readiness

Status: independent verification `已完成` / `已验证`; gate-to-fit `未就绪`
(blocked by R5 per-scale coverage, missing predictions and operator key). No
fit/apply, no calibration artifact/metric, no training/GPU/push/merge.

Machine record: `experiments/r5_scale_counts_gate_to_fit_2026-12-21.json`
(file sha256 `e4807b985844c2f677cfa212278bb8fc3b1cbfc04407343610c95b3908a3978e`; body digest `2152b8c44d8d4f36ddc7db91faa8d6db6df07c7378340f7cd03bcce6e2387dfb`). Evidence sources preserved:
clean V3 `a27205b9...`, four-role corpus `65e2e3ab...`, plans
`2c72beef...` / `8e4841d0...` / `149fd178...` / `af6cca9b...`, and gate PASS
report at `5a2da817` (`0aa65155...`, file `b89fe219...`).

## 1. Gate PASS state

Four-role materialized plans remain byte-identical and the refreshed manifests
bind the independent leakage audit; gate report is PASS (`reasons: []`),
calibration eligible 13,611, duplicate-option ids 0, masked 0. Gate PASS does
not establish fit/apply readiness: R5 applies a separate per-rubric-scale
minimum of 200 items (`PREREG_MIN_SCORE_SCALE_ITEMS = 200`, keyed by
`score_rubric_id`: level count + normalized level-ordered wording).

## 2. R5 per-scale counts (independently counted from parsed score items)

| role | score items | rubric scales | scale-size distribution | scales >= 200 | fitted rows / not-fitted rows |
|---|---:|---:|---|---:|---:|
| calibration | 1,957 | 394 | 1x1, 391x2, 1x580, 1x594 | **2** | 1,174 fitted (594+580) / **783 in 392 scales <200** |
| eval | 2,000 | 404 | 400x2, 2x3, 1x594, 1x600 | 2 | **0 overlap with calibration's 394 scales; 0 rows covered by fitted scales** |
| train | 3,995 | 803 | 2x1, 796x2, 1x4, 3x599, 1x600 | 4 | 0 overlap with fitted calibration scales |
| model_selection | 1,000 | 201 | 200x2, 1x600 | 1 | 0 overlap with fitted calibration scales |

Calibration fitted scales: `L5-39107120257f` n=594 and `L5-876dd7c086d7` n=580.
All other 392 calibration score scales have n<200 (391 at 2, 1 at 1) and would
be recorded in `not_fitted`. Every eval score rubric scale is absent from the
calibration plan (404/404 distinct), so `apply_calibrators` would fail closed on
the eval score items; no score calibration can be applied under this role
assignment.

## 3. Gate-to-fit readiness verdict

Not ready:
1. R5 per-scale coverage fails: 392/394 calibration scales and 783/1,957 score
   rows are below 200; eval has zero calibrated score scales.
2. Calibration/eval prediction JSONL files do not exist (plans only), so
   `fit_calibrators`/`evaluate_calibrated` cannot run.
3. Operator-held `KRINO_CALIBRATION_PROVENANCE_KEY` is not set/confirmed; keyed
   HMAC sealing requires it.
4. No fit/apply run, artifact, or calibration metric exists.

Required next evidence: redesign the family-heldout assignment or score
rubric-family grouping so each calibration score rubric scale has >=200 items
and every eval score rubric scale matches a fitted calibration scale (never
pool distinct rubric ids); rerun materialization and four-role gate PASS;
provide calibration/eval predictions; set the operator key; then run fit/apply
isolation with `min_score_scale_items=200` and verify HMAC seals and eval
coverage. Formal calibration remains not claimed.

Tests: `ruff check tests/test_r5_scale_counts_gate_to_fit.py` exit 0; combined evidence/matrix tests 26 passed exit 0; full local suite 2754 passed, 66 skipped, exit 0.
