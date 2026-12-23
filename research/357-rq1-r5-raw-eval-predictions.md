# 357 — RQ1 R5 v3 inference-only raw eval predictions

Status: raw predictions and contract metrics `已完成` / `已验证`; independent
recomputation `已完成` / `已验证`; calibration `阻塞` (operator key absent; no
calibration-role predictions). No training, no fit/apply, no model-selection
claim, no accepted-model claim, no gate rerun.

## Claim

A zero-shot `Qwen/Qwen3-Reranker-0.6B` judgement readout, run once over the
exact R5 v3 eval plan, produces valid raw held-out predictions and contract
metrics. This is not a calibrated or accepted-model result.

## Scope and role separation

- Model: Hugging Face `Qwen/Qwen3-Reranker-0.6B`, revision
  `e61197ed45024b0ed8a2d74b80b4d909f1255473`, bf16. It is an existing public
  zero-shot checkpoint, not a clean-V3-trained model.
- Readout: per-option judgement `log P(" yes")`; Noul uses the single polarity
  prompt's `[log P(" no"), log P(" yes")]` at `Answer:`. Choice and Score use
  one judgement prompt per presented option and take the yes logit, so softmax
  normalizes within the item.
- The exact eval plan bytes are used (`plan_sha256 25ea167c…`). Noul prompts
  come from the stored `suffix`; choice/score prompts come from stored
  `prefix + suffix`. No prompt is re-rendered.
- The R5 `model_selection` role was not read or used. No calibration-role label
  was used for selection. No calibrator was fitted or applied. The NC
  task-scoped artifacts were not used.
- Role separation is a property of the evaluation only: this run scores the
  eval role. It does not claim the checkpoint was selected on the R5
  model_selection role.

## Execution and provenance

- GPU host: `CUDA_VISIBLE_DEVICES=0`, `jev-ladder` Python, torch 2.11.0+cu128,
  transformers 5.21.0, Python 3.12.16, batch 32, code commit `196cd548`.
- Coordination: `#dev-krino` message `1798009566.033889` requested one idle GPU
  and gave process evidence: the hybrid lane was on GPU 1 only (4 PIDs, cwd
  `…/marker_local_hybrid/code`); GPUs 0 and 2–7 were idle. The run used
  GPU 0 only and left it idle afterward.
- CPU feasibility first: CPU-host float32 smoke (64 items, 173 prompts) ran at
  0.886 prompts/s, implying ~7.2 h for the full eval. GPU smoke at batch 16
  and batch 32 on the same 64 items produced byte-identical predictions
  (`d3ee91f1…`) in 8.9 s and 5.6 s. The full run was the only full-eval run.
- Full run: 11,229 items, 23,043 prompts, 361.746 s, 63.699 prompts/s.
  Predictions `67bdd7e0…`; provenance `5db762d2…`; raw metrics `3bd96ff3…`;
  bootstrap `results/calibration/rq1_raw_eval/bootstrap.json`; bounded result
  `results/calibration/rq1_raw_eval/r5_v3_raw_eval_result.json`.
- The prediction file is the only large artifact (2.0 MB). It is committed as
  the raw evidence for this one run.

## Raw metrics

All 11,229 eval rows are primary: no duplicate-option rows, no
`answerable=false` masks, no missing or extra predictions.

| task | n | metric | value |
|---|---:|---|---:|
| noul | 7,828 | accuracy | 0.50728 |
| noul | 7,828 | NLL | 0.83864 |
| noul | 7,828 | Brier | 0.29896 |
| noul | 7,828 | ECE | 0.18298 |
| choice | 2,232 | accuracy | 0.31810 |
| choice | 2,232 | NLL | 1.58869 |
| choice | 2,232 | Brier | 0.80959 |
| choice | 2,232 | top-1 ECE | 0.17874 |
| score | 1,169 | RPS | 0.21518 |
| score | 1,169 | level MAE | 1.09257 |
| score | 1,169 | NLL | 2.62787 |
| score | 1,169 | Brier | 0.95702 |
| score | 1,169 | level ECE | 0.14933 |

Score expected-level mean is 2.503 vs gold 1.806. The four rubric groups have
294/300/281/294 rows and no singleton group. Per-rubric threshold-average ECE
varies substantially: `L5-39107120257f` 0.0617 (n=294), `L5-e7e3f188b67b`
0.0898 (n=294), `L5-876dd7c086d7` 0.2222 (n=281), and `L5-7fa5fdbe28ff`
0.4378 (n=300). The corresponding per-rubric expected-level max absolute
biases are 0.924, 0.811, 1.838 and 2.209. Pooling score reliability across
rubrics would hide this spread; the per-rubric values are in
`r5_v3_raw_eval_result.json`.

`flip_canon_vs_rev` and `order_tv_mean` are 0.0 because this pointwise readout
scores each option independently, so `scores_rev` is identical by construction.
They are not order-robustness evidence.

## Uncertainty

Item bootstrap (2,000 resamples, seed 20261223) over all 11,229 eval rows:

| metric | mean | 95% interval |
|---|---:|---|
| noul accuracy | 0.50732 | [0.49645, 0.51853] |
| choice accuracy | 0.31833 | [0.29913, 0.33718] |
| score RPS | 0.21522 | [0.20654, 0.22418] |
| score level MAE | 1.09289 | [1.04871, 1.13585] |

The plan has group/family structure, so this item-level interval treats items
as independent and is descriptive, not a design-based cluster CI.

Risk-coverage (canonical order): choice label-error AURC 0.65011; noul
0.49372; score label-error AURC 0.71027; score expected-level-MAE AURC
1.08684.

## Verification

- `scripts/rq1_r5_raw_metrics.py` produced the committed metrics.
- A separate `independent_verify.py` (not importing the metrics script)
  recomputed NLL/Brier/ECE/RPS/MAE/accuracy from the prediction JSONL and the
  gate-parsed plan. Max absolute difference vs the committed values:
  **8.88e-16**.
- Prediction validation via `rq2_post_calibration._check_prediction_record` on
  a 64-item smoke: 0 schema errors; the full file has exact id coverage,
  q_type/gold/score lengths, and 0 duplicates. A separate all-item check of the
  stored prompt strings, gold, q_type and prompt counts found 0 errors over
  11,229 items.
- `experiments/rq1_r5_raw_eval_independent_verify_2026-12-23.json` records the
  independent prompt, metric, bootstrap, bounded-run and process checks.
- Batch 16 vs batch 32 smoke predictions are byte-identical (`d3ee91f1…`), so
  batching does not change the scores for this readout.
- Tests: `tests/test_rq1_r5_raw_eval.py` 13 passed. Full suite 2881 passed,
  67 skipped.

## Limits

- One zero-shot model/revision and one readout. This is not an R5-selected
  model and not a clean-V3-trained model.
- No calibrated metric, no fit/apply, no operator key use.
- The raw Noul accuracy (0.507) and score level bias (expected 2.503 vs gold
  1.806) are weak baseline behavior. They must not be presented as an accepted
  model result.
- The interval is item-level, not cluster-level. The order-invariance metrics
  are 0 by construction. Per-rubric score reliability is heterogeneous
  (threshold-average ECE 0.062 to 0.438); it must not be read as a single
  pooled score-calibration number. `descriptive_only` is the contract checker's
  `n < 2` flag, not a calibration-quality claim. The metrics builder now passes
  the plan source into the checker, so per-rubric `sources` are `synthetic`;
  the earlier `?` placeholder was a metadata-plumbing defect and is fixed.
- No new training, no duplicate full runs, no V2/V3 admission change, no
  licence decision.

## Exact next step

Calibration remains blocked on the operator key and real calibration-role
predictions. When the key is provisioned, produce the same judgement-readout
predictions for the R5 v3 calibration plan and run the gated fit/apply path;
do not fit on this eval plan.
