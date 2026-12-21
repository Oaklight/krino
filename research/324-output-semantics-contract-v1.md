# 324: Output-semantics contract v1.0 (NOUL, CHOICE, SCORE)

Contract id: `krino.output_semantics/1.0`. Date: 2026-12-21.
Status: authoritative contract for RQ1/RQ2/RQ3 evaluation and post-SFT calibration; supersedes the metric definitions used by the exploratory pilot in `research/323` and its summary script. Implementation of record: `model/evaluation/output_semantics.py` at commit `c8c2253` (branch `experiment/position-bias-hard-gates`); post-calibration driver: `model/scripts/rq2_post_calibration.py` (same commit); companion checks (order invariance, choice candidate-subset invariance, risk-coverage, ordinal reliability): `model/scripts/contract_checks.py`. See note 325 for the gap audit and the adapted full-study prereg.

## 1. Precedence and scope

1. This contract governs every Krino output probability and every metric reported for `noul`, `choice` and `score` items, in probes, pilots, full studies and calibration reports.
2. A pilot number computed under an earlier definition is exploratory legacy evidence. It is never relabelled as a contract metric and is never mixed with contract metrics in a table or contrast.
3. The three tasks have different probability spaces. They are reported per task. No pooled cross-task NLL, ECE, Brier, accuracy, RPS or MAE is a proper score and none is reported as one.

## 2. Definitions

- **Natural order**: the item's canonical option order as defined by the data row (`["no", "yes"]` for noul, plan `option_index` order for choice and score).
- **Display order**: a permutation of the natural order presented to the model. Gold is always tracked as its natural-order index; score gold is also tracked as its ordinal level.
- **Candidate set S**: the options presented for one item at one display order. Softmax is taken over S only, per item. No batch, item-pair or cross-question normalisation exists anywhere in training or evaluation.
- **Rubric scale**: the ordered set of levels `0..L-1` parsed from the option texts (`Level N: ...`) plus the rubric wording. Two items are comparable in ordinal level only if they share the scale.

### 2.1 NOUL

`noul` is an independent calibrated Bernoulli for one question:
`P(true | context, question)`. Natural options are `["no", "yes"]`; with natural-order logits `[z_no, z_yes]`, `p_yes = softmax([z_no, z_yes])_1`. Gold is `y = 1` iff the statement is true. Each item has its own `p_yes`. There is no constraint that probabilities across questions sum to 1, and no cross-question normalisation or ranking may be applied. The reported output is `p_yes`.

### 2.2 CHOICE

`choice` is a categorical distribution conditional on the item's choice set:
`P(option | context, question, S)`, `softmax` over the options in S only, summing to 1 over S. The distribution is conditional on S: adding, removing or replacing options changes the conditioning event and therefore the target distribution. Duplicate option texts make the target ambiguous; such rows are flagged and excluded from primary metrics (sensitivity reported). Gold is the natural-order index of the correct option.

### 2.3 SCORE

`score` is an ordinal per-item level distribution:
`P(level | context, rubric, item)` over rubric levels. Option logits are softmaxed over the item's rubric options only and mapped to the parsed ordinal level `Level N` (`N = 0..L-1`), because plan rows permute option order. The distribution sums to 1 across levels only. The reported score is the expected ordinal level `E[L] = sum_l l * p_l`, in `[0, L-1]`. Scores are never normalised across items. Cross-item comparisons of expected level, RPS or level MAE are meaningful only within a shared rubric/scale; results are reported per level count (and rubric family when available), with the pooled number labelled only as a mixture.

## 3. Training targets, logits, masking and data schema

1. **Target construction.** For all tasks the target is the natural-order gold option in the item's own candidate list. Noul gold is `1 if label == 1` (equivalently `polarity == "true"`; the plan-indep plan has 1136 noul rows and 0 label/polarity disagreements). Choice/score gold is the option with `label == 1`; score's ordinal gold is the parsed level of that option, not its position.
2. **Normalisation axis.** The loss uses `log_softmax` over the item's candidate logits on one axis (`item_loss` in `model/scripts/rq2_learning_study.py`). Order permutations only remap display slots to natural candidates; they do not change the space. Order-consistency terms (generalised JS across display orders) compare distributions in natural order.
3. **Masking.** Rows with `answerable: false` are excluded and their count is recorded in every metrics/summary payload. Silent discarding is a contract violation. Candidate truncation must record the truncation and the resulting conditioning set; a truncated set is a different choice event.
4. **Data provenance.** Every evaluation and calibration row carries source, split, plan/rows sha256 and leakage status. Option texts are carried with the row so level parsing cannot drift from the scored text.

## 4. Required metrics (per task, per display order, then order-averaged)

All proper scores are in nats unless stated. Reliability curves are 10 equal-width probability bins `[0,0.1), ..., [0.9,1.0]` with `(bin, n, mean_prob, empirical_rate)`. ECE is the count-weighted mean absolute bin gap. Probabilities are clipped at `1e-12` only in logarithms.

### 4.1 NOUL
- NLL (Bernoulli), Brier `(p_yes - y)^2`, accuracy at threshold 0.5 (secondary).
- Probability reliability of `p_yes` and binary ECE.
- Order invariance: `mean |p_yes(canonical) - p_yes(reverse)|`, max difference, top-1 flip.

### 4.2 CHOICE
- NLL (categorical over S), multiclass Brier `sum_j (p_j - y_j)^2` (range 0..2), top-1 accuracy.
- Top-1 reliability of `max_j p_j` against top-1 correctness and top-1 ECE.
- Position-bias diagnostics: primacy gap and slot total variation.
- Order invariance: total-variation distance `0.5 * sum_j |p_j(canonical) - p_j(reverse)|` in natural order, top-1 flip.
- Candidate-set invariance (Section 6.2).

### 4.3 SCORE
- NLL (categorical over levels), RPS over ordinal levels, expected-level MAE `|E[L] - L_gold|`, expected-level MSE, multiclass Brier over levels.
- Ordinal calibration: threshold-averaged binary reliability/ECE over `F(t) = P(L <= t)` against `1[L_gold <= t]` for `t = 0..L-2`, or level-wise reliability, plus expected-level reliability (mean `E[L]` vs mean gold level per bin of `E[L]`, and max absolute bias). Top-1 level accuracy and top-1 ECE are secondary diagnostics only and never replace RPS or expected-level MAE as the score metrics.
- Order invariance: level-distribution total variation, top-1 level flip, `|ΔE[L]|`.
- Report by level count `L` (and rubric family); a single pooled value is a mixture and is labelled so.

### 4.4 Uncertainty and pairing
Paired item-level contrasts use the same items and the exact McNemar test for top-1 outcomes and item bootstrap 95% CIs for metric deltas; the bootstrap unit is the item, never the order row. Calibration comparisons use the same held-out items. Item counts and excluded-row counts accompany every number.

## 5. Post-SFT calibration (required stage)

### 5.1 Split requirement
Calibration is fit on a separate leakage-free calibration split that is disjoint from training and evaluation. "Leakage-free" requires the Section 7 audit to pass against the training split and the evaluation split. V2-derived rows are quarantined (leakage gate FAIL) and cannot serve as a leakage-free calibration split. If no such split exists, calibration is reported as `not performed`; raw metrics stay labelled raw, and no calibrated claim is made.

### 5.2 Calibrators to compare (per task, per rubric scale for score)
| Task | Primary justified calibrator | Alternatives to report | Not justified |
|---|---|---|---|
| noul | temperature scaling on `[z_no, z_yes]` | Platt/binary affine `p_yes = sigmoid(a * (z_yes - z_no) + b)` | vector scaling per item |
| choice | temperature scaling (set-equivariant) | none per-class across items; any confidence-only recalibration is labelled as such and must not change relative option ordering | per-option-index vector scaling: candidate identities differ across items and it is not permutation-equivariant |
| score | temperature scaling on level logits | per-level vector scaling (regularised, shared per rubric scale) and ordinal cumulative-link recalibration `P(L <= t) = sigmoid(alpha_t + beta * c_t)` with increasing `alpha_t`, `beta > 0` | per-option-index scaling in display order |

Rules: a calibrator maps natural-order logits to a valid distribution (non-negative, sum 1), preserves the task's scale, is invariant to option display permutation when applied in natural order, and shares its parameters across items of the scale. A binary affine fit on margin `m = z_yes - z_no` must be applied as `p_yes = sigmoid(a*m + b)` (logits `[0, a*m+b]`), not as `[-(a*m+b), +(a*m+b)]`, which doubles the margin.

### 5.3 Calibration report
For each arm and task report, before and after each calibrator fitted on the calibration split and measured on the held-out eval split: NLL, task-specific Brier, task-specific ECE with reliability curve, plus RPS and expected-level MAE (score), order invariance, calibrated reliability on held-out items, paired bootstrap CIs for deltas, and calibration-split/eval-split hashes and item counts. Report all methods; the pre-registered primary calibrator is not selected by eval performance.

## 6. Invariance mechanisms

### 6.1 Order invariance
Fixed order battery at the task's natural candidate count: canonical, reverse, rotations/balanced/random orders as in the probe battery. Report primary metrics per order and averaged over the pre-registered battery; report the invariance statistics of Section 4. For noul the candidate count is 2 and for score it is the rubric level count; K growth by adding unrelated options is not defined for these tasks.

### 6.2 Candidate-set and cross-K invariance (choice only)
For choice, candidate-set size is part of the conditioning event. Evaluate the same items at multiple K by adding distractors (or sampling real subsets). Compare the full-set and subset-set conditional distributions in two ways: (a) the subset model's distribution on the shared options, and (b) the full-set distribution restricted to the shared options and renormalised. Report TV distance, NLL/L_gold change, calibration drift by K, with the same items and checkpoints. Noul and score are fixed-set tasks; any K sweep that adds extraneous candidates to them is a distractor position-bias probe, not a task-conditional scaling result, and is labelled separately.

## 7. Data, leakage and evaluation-sample hygiene

1. Every eval and calibration split has a leakage audit against train and against each other: exact ids, state keys, normalised state hashes, option-text overlap, and character/token n-gram near-duplicate pairs (threshold 0.8, pairs listed). The V2 quarantine (leakage gate FAIL) remains in force; V2-derived rows are exploratory only.
2. Duplicate option texts within one item are flagged and excluded from primary metrics; sensitivity with and without is reported.
3. Near-duplicate rows that hit train are removed from eval/calibration splits and their removal is recorded; if a split is kept for exploratory continuity, the contaminated rows are listed.
4. Every prediction file carries meta with code sha, data/plan sha, checkpoint/adapter sha, model/revision, display-order definition and leakage status.

## 8. Output schema and reporting

- Per-item predictions: `id`, `q_type`, `source`, `k`, `gold` (natural index), `texts` or texts sha, `display_to_natural`, `scores` (natural order), `scores_rev`, score `levels`, and for calibrated reports the calibrator id and params sha.
- Summary JSON: `contract_version`, `per_task` keyed by task (no `all` metric block), each with `n`, excluded counts, metrics, reliability bins and order-invariance block. A `mixed_diagnostic` note is allowed but carries no score-valued fields.
- Status vocabulary and scope labels follow repo rules; a number without its artifact path/sha is not reportable.

## 9. Acceptance gates before the full study and before any calibration claim

1. Unit tests pass for level parsing, permutation mapping, per-task proper scores, calibrator fit/apply (including exact application of binary affine), and calibration/test disjointness.
2. Gap audit (note 325) records the pilot's legacy metric defects, contaminated rows and missing stages; pilot is archived as exploratory.
3. Leakage-free train/calibration/eval partitions exist and are audited; calibration split is disjoint and has per-task counts sufficient to fit the pre-registered calibrators.
4. Adapted prereg is committed with metrics, calibrators, invariance battery, abstention curves and decision rules before any full-study run.
5. Every reported full-study table is generated from an artifact under `results/` with sha256 recorded.

## Appendix: formulas

- NLL binary: `-mean[y ln p + (1-y) ln(1-p)]`; Brier binary `mean (p-y)^2`.
- NLL categorical: `-mean ln p_gold`; multiclass Brier: `mean sum_j (p_j - 1[j=gold])^2`.
- RPS (ordered levels): `1/(L-1) * sum_{t=0}^{L-2} (F(t) - 1[gold <= t])^2`.
- Expected level: `E[L] = sum_l l p_l`; expected-level MAE `mean |E[L] - L_gold|`.
- ECE: `sum_b (n_b/n) |mean_p_b - mean_rate_b|` with the prediction semantics of the task (probability for noul; top-1 confidence for choice; threshold/level or expected-level reliability for score).
- Order TV: `0.5 * sum_j |p_j - q_j|` in natural order.
- Risk-coverage: sort by calibrated confidence descending; at coverage `c` risk is the mean loss on the top `ceil(c*n)` items; AURC is the trapezoidal area over the coverage grid.
