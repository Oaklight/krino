# 325: Output-semantics gap audit (pilot `33eb1bb`) and adapted full-study prereg

Status: audit `已完成`. Independent contract metrics for the 6 pilot arms `已完成` (`results/contract_audit/rq2_contract_audit_s42.json`). Canonical contract module, post-calibration driver, study evaluator patch and semantics audit `已完成` and committed as `c8c2253` on branch `experiment/position-bias-hard-gates` (review findings 1-4 fixed; finding 5 stays a launch gate; remaining pre-launch gaps in Section 5/6.7). Companion checks (`model/scripts/contract_checks.py`, tests `tests/test_contract_checks.py`) `已完成` in this worktree. Full study `未开始`: do not launch until Section 6 gates close. Pilot `research/323` and `results/rq2_learning_pilot_s42.json` remain `exploratory` with legacy metrics; they are not relabelled.

Contract: `research/324-output-semantics-contract-v1.md` (`krino.output_semantics/1.0`). This audit covers the joint RQ2 × RQ3 × RQ1 learning-strategy pilot: commit `842e419` (prereg), `33eb1bb` (pilot results), `7851a60`, `9a997c3`, `943bc6c`/`42867ef` (summary script). Plan inputs: gold-plan train `cbc3dbda...` and plan-indep val `86dae18a...`.

## 1. Answers first

1. **The pilot implemented the task probability spaces correctly at the logit/loss level, and the output metrics only superficially.** `item_loss` applies `log_softmax(z, -1)` per item over its own candidates (`rq2_learning_study.py:203-218`); noul natural options are `["no","yes"]` with gold `1` for true (`build_rows`, `train_panel2_lora.py:710-734`) and there is no cross-question normalisation; choice is categorical over its option set; score is a softmax over its rubric options, which sums to 1 over levels per item. So the probability semantics of the forward pass meet the contract. What fails is the evaluation/reporting layer:
   - **Score RPS and expected-level MAE are computed on option position, not ordinal level.** All 133/133 score rows in the 600-item pilot eval slice have a permuted option order; gold option position differs from gold `Level N` in 114/133 rows. `rps()` (`rq2_learning_study.py:334-349`) and `exp_level = sum(i * p ...)` (`:453-462`) treat index as level. The legacy numbers are reproduced exactly by our independent index implementation, and the ordinal-correct numbers differ for all 6 arms (RPS by 0.031-0.038, MAE by 0.22-0.25; Section 3).
   - **`all` pools Bernoulli, categorical and ordinal metrics** (`_task_metrics` on mixed rows, `summarize` `summarize` lines 478-490): the pilot reports `all.acc`, `all.nll_order_avg`, `all.ece` across tasks with `rps=null`, `level_mae=null`. That is not a proper score under the contract.
   - **ECE is top-1 confidence vs top-1 correctness for all tasks** (`ece_cells` lines 358-376, used at `:451-452`); no task-specific ECE, no Brier anywhere, no reliability curves.
   - **No required post-SFT calibration stage**: no separate leakage-free calibration split, no temperature/vector/ordinal comparison, no calibrated NLL/Brier/ECE/RPS/MAE. `rq2_learning_summary.py` (`42867ef:29-57, 205-206, 222-228, 279-284`) propagates index-based score RPS into H-LS4/H-LS5 contrasts and uses mixed `all.ece`.
   - **No cross-K/candidate-set invariance and no abstention risk-coverage** anywhere in the pilot.
   - **Eval-sample contamination**: the 600-item pilot slice contains one train near-duplicate (`corpus:synthetic-financial_analysis-0054-cf-choice-0`, state token-5gram Jaccard 0.8696 to `tabfact-train-28433`) and one row with duplicate option texts (`corpus:apigen-next-00183`); the full 2999-row val split has two near-duplicate pairs. V2 remains quarantined.
2. **The contract adaptation is committed as `c8c2253` (branch `experiment/position-bias-hard-gates`) and fixes the per-task semantics and removes the mixed `all` block** (module `model/evaluation/output_semantics.py`; `evaluate_predictions` returns `per_task` only). Our independent implementation agrees with it on score RPS/MAE and noul NLL for all 6 arms; choice differs only because we exclude the duplicate-option row. Remaining gaps before the full study are listed in Section 5 and Section 6.7.
3. **My own earlier RQ2 V2 probe K-sweep also needs a semantics caveat**: for V2 exploratory rows the probe grew noul (natural K=2) and score (natural K=3-6) rows with random distractor texts at K=32-256. Those cells are distractor position-bias probes, not task-conditional scaling. Cross-K claims are choice-only; noul/score are valid only at natural K with order permutations. Notes 320/322 remain exploratory; no stored number is relabelled.
4. **No full-study run is launched.**

## 2. Code and data evidence (pointers at the audited commits)

| Item | Pointer | Evidence |
|---|---|---|
| Plan parse discards masked count | `rq2_learning_study.py:182-200` (`rows, _, _ = build_rows` at `:187`) | Both plans have `answerable:false` count 0 and `masked=0` (`5400` indep rows, `3900` gold-plan rows), so no row was lost here; a future plan with masked rows would lose the count silently. |
| Loss normalisation axis | `rq2_learning_study.py:203-218` | `torch.log_softmax(z, -1)` over the item's own candidate vector; CE at natural-order gold; JS across orders in natural order. Per item only; no cross-item norm. |
| Score mapping in eval | `rq2_learning_study.py:120-155`, `334-349`, `424-476` | Logits are remapped to natural order; the distribution is valid. `rps()` and `exp_level` use option index `i`, not parsed `Level N`. |
| Noul gold construction | `train_panel2_lora.py:704-734` (`build_rows`) | Natural texts `["no","yes"]`, gold `1 if label == 1 else 0`; multi-record branch uses `polarity`. Plan-indep: 1136 single-record noul rows, 0 without polarity, 0 `label==1` vs `polarity=="true"` disagreements. No cross-question sum. |
| Score rubric and permutation | plan records | Option `label` is one-hot gold. Eval sample: 133 score items, level sets `{0..4}` x122, `{0..3}` x10, `{0..2}` x1; 36 distinct synthetic rubric sets + 1 yelp set; gold position != gold level in 114/133; all 133 option orders are non-monotonic in level. Plan-wide: sst5 359 (L=5), stsb 294 (L=5), synthetic 672/61/3 (L=5/4/3), yelp 192 (L=5). |
| Natural K ranges | plans | Eval: choice {4,5,14,15,16}, noul {2}, score {3,4,5}. Train: choice max 80, noul 2, score max 6. `MAX_CODES=84` covers max K=80. |
| Mixed `all` metric | `rq2_learning_study.py:424-490` | `summarize` calls `_task_metrics` on all rows and per task; pilot `all` has `rps=null, level_mae=null` while NLL/ECE mix the three tasks. |
| Summary-script propagation | `42867ef:model/scripts/rq2_learning_summary.py:29-57, 205-206, 222-228, 279-284` | Recomputes index-based `rps` for paired score contrasts; `ece_of` reads `summary.all.ece`. |
| Eval slice | `rq2_learning_study.py:546` | `eval_rows` val split at stride 1 -> 3000 rows; pilot predictions cover val[::5] = 600 items (289 choice, 178 noul, 133 score). |
| Leakage audit | `results/contract_audit/rq2_contract_audit_s42.json` sample facts; `rq2_leakage_audit.py` | Full 2999-row val: 0 shared ids/state_key/state hash with gold-plan train, 2 state token-5gram pairs >= 0.8 (`...financial_analysis-0054-cf-noul-consistency` and `...-cf-choice-0` vs train `tabfact-train-28433`; token 0.8696, char 0.9564). Of these, `...cf-choice-0` is in the 600-item pilot slice; `apigen-next-00183` has two identical option texts and is also in the slice. |
| Probe K-sweep caveat | `position_bias_probe.py:401-420, 590-610` | `load_exploratory_rows` feeds all q_types into `grow`, which appends random/hard distractor texts up to K for any item with fewer natural candidates. `cells_v2plan.json` `by_tier` shows noul/score at K=32-256 are distractor-grown. |

## 3. Empirical evidence: legacy vs contract metrics (6 pilot arms, seed 42, 600 items)

Artifact: `results/contract_audit/rq2_contract_audit_s42.json` (sha256 listed in the commit message). Legacy reproduction: our reimplementation of `_task_metrics` reproduces the pilot's `all` NLL/ECE/acc and `per_task.score` RPS/MAE for all 6 arms to `<1e-9` (example marker_frozen: all NLL 1.3602, ECE 0.1070; score RPS 0.2192, MAE 1.2869). Contract noul order-averaged NLL matches pilot `per_task.noul.nll_order_avg` exactly. Choice NLL is 1.628 vs pilot 1.6318 because the contract table excludes the duplicate-option row (n=288 vs 289).

### 3.1 Discrepancy of the two Score metrics

| arm | legacy RPS (index) | contract RPS (ordinal) | delta | legacy MAE (index) | contract MAE (ordinal) | delta | legacy `all` NLL | legacy `all` ECE |
|---|---|---|---|---|---|---|---|---|
| marker_causal_frozen_head_s42 | 0.2192 | 0.1872 | +0.0321 | 1.2869 | 1.0682 | +0.2188 | 1.3602 | 0.1070 |
| marker_causal_joint_s42 | 0.2177 | 0.1858 | +0.0319 | 1.2822 | 1.0641 | +0.2181 | 1.3593 | 0.1125 |
| marker_causal_lora_s42 | 0.2285 | 0.1912 | +0.0373 | 1.3106 | 1.0633 | +0.2473 | 1.4586 | 0.1813 |
| panel2_frozen_head_s42 | 0.2341 | 0.1990 | +0.0350 | 1.3305 | 1.1058 | +0.2247 | 1.6337 | 0.2103 |
| panel2_joint_s42 | 0.2408 | 0.2033 | +0.0375 | 1.3543 | 1.1320 | +0.2223 | 1.6410 | 0.1834 |
| panel2_lora_s42 | 0.2200 | 0.1889 | +0.0311 | 1.2967 | 1.0660 | +0.2307 | 1.4191 | 0.1258 |

The index-based values are systematically worse and rank the same only by accident of scale; they are not contract metrics. The ordinal RPS is lower because the model's level probabilities track level numbers (rubric text) better than the random option order used as the legacy target.

### 3.2 Contract per-task metrics (canonical order; order-average available in artifact)

| arm | task | n | acc | NLL | Brier | ECE | RPS / MAE |
|---|---|---|---|---|---|---|---|
| marker_causal_frozen_head_s42 | noul | 178 | 0.590 | 0.707 | 0.266 | 0.144 (prob) | - |
|  | choice | 288 | 0.271 | 1.628 | 0.798 | 0.080 (top-1) | - |
|  | score | 133 | 0.165 | 1.644 | 0.825 | 0.080 (ordinal threshold) | 0.1872 / 1.0682 |
| marker_causal_joint_s42 | noul | 178 | 0.584 | 0.724 | 0.276 | 0.183 | - |
|  | choice | 288 | 0.271 | 1.620 | 0.795 | 0.067 | - |
|  | score | 133 | 0.165 | 1.634 | 0.821 | 0.083 | 0.1858 / 1.0641 |
| marker_causal_lora_s42 | noul | 178 | 0.556 | 0.793 | 0.271 | 0.185 | - |
|  | choice | 288 | 0.285 | 1.731 | 0.829 | 0.181 | - |
|  | score | 133 | 0.211 | 1.757 | 0.872 | 0.093 | 0.1912 / 1.0633 |
| panel2_frozen_head_s42 | noul | 178 | 0.562 | 0.856 | 0.278 | 0.197 | - |
|  | choice | 288 | 0.215 | 2.010 | 0.894 | 0.225 | - |
|  | score | 133 | 0.158 | 1.846 | 0.883 | 0.109 | 0.1990 / 1.1058 |
| panel2_joint_s42 | noul | 178 | 0.567 | 0.833 | 0.277 | 0.202 | - |
|  | choice | 288 | 0.260 | 2.021 | 0.887 | 0.182 | - |
|  | score | 133 | 0.173 | 1.888 | 0.891 | 0.103 | 0.2033 / 1.1320 |
| panel2_lora_s42 | noul | 178 | 0.573 | 0.722 | 0.252 | 0.106 | - |
|  | choice | 288 | 0.319 | 1.721 | 0.826 | 0.203 | - |
|  | score | 133 | 0.256 | 1.697 | 0.834 | 0.091 | 0.1889 / 1.0660 |

Score scale breakdown (panel2_lora): L=5 n=122 RPS 0.192 MAE 1.102; L=4 n=10 RPS 0.142 MAE 0.644; L=3 n=1 RPS 0.266 MAE 0.945. The pooled number is dominated by L=5 (92% of score rows) and mixes 37 rubric sets; pooled values are a labelled mixture.

### 3.3 Order invariance and risk-coverage (raw, uncalibrated; diagnostic only)

| arm | noul flip | noul mean |Δp_yes| | choice flip | choice TV | score flip | score |ΔE[L]| | AURC noul | AURC choice | AURC score label | AURC score MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| marker_frozen | 0.169 | 0.155 | 0.799 | 0.241 | 0.789 | 0.293 | 0.393 | 0.716 | 0.851 | 0.997 |
| marker_joint | 0.112 | 0.152 | 0.799 | 0.231 | 0.752 | 0.270 | 0.396 | 0.716 | 0.849 | 0.984 |
| marker_lora | 0.073 | 0.156 | 0.663 | 0.342 | 0.759 | 0.441 | 0.368 | 0.633 | 0.813 | 0.952 |
| panel2_frozen | 0.955 | 0.470 | 0.889 | 0.435 | 0.917 | 0.404 | 0.363 | 0.763 | 0.833 | 1.100 |
| panel2_joint | 0.944 | 0.453 | 0.830 | 0.445 | 0.842 | 0.483 | 0.363 | 0.739 | 0.845 | 1.123 |
| panel2_lora | 0.663 | 0.180 | 0.632 | 0.324 | 0.782 | 0.354 | 0.408 | 0.552 | 0.767 | 1.076 |

Risk-coverage here uses raw top-1 confidence and 0/1 or |E[L]-gold| loss; it is an audit diagnostic, not an abstention claim (no calibrated threshold or calibration split). Panel-2's order flips dominate its error profile even after LoRA (noul flip 0.663, score flip 0.782) while marker LoRA is the most order-stable (noul flip 0.073).

### 3.4 Independent verification of the adapted module

Our `model/scripts/rq2_contract_audit.py` with its independent NumPy reference `model/scripts/output_semantics_reference.py` (not the module under audit) was compared with `model/evaluation/output_semantics.py` at commit `c8c2253` on the same predictions: score RPS, expected-level MAE and noul NLL agree to `<1e-9` for all 6 arms; choice metrics agree once the duplicate-option row is excluded (our n=288 vs the module's n=289; excluding both flagged rows gives n=598, choice 287, and marker_frozen choice NLL 1.6279 vs 1.6318 including the duplicate row, per `results/rq2_learning_pilot_s42_contract_audit_excl_flagged.json` in the architecture branch). This is a code-level cross-check, not a statistical claim.

## 4. Audit of my RQ2 probe lane against the same contract

`model/scripts/position_bias_probe.py` treats every row in `--exploratory-rows` as a candidate list. For V2 rows (46 choice, 30 noul, 24 score in the fixed 100-item sample), the probe at K=32/64/128/256 appends distractor texts to noul (natural K=2) and score (natural K=3-6) rows. `cells_v2plan.json` `by_tier` confirms every K cell has noul/score at the grown K (e.g. panel2_s42 K=256: choice 0.024, noul 0.054, score 0.033; noul/score accuracy falls approximately as 1/K). Under the contract:
- Choice K cells are valid candidate-set scaling measurements (choice is conditional on the set).
- Noul/score K cells are distractor position-bias probes only; they do not measure task-conditional probabilities. Noul natural K=2 and score natural K=L must be evaluated with the order battery at natural K; no cross-K claim is made for them.
- The `knatural` cells (100 items, natural K per row) are the valid noul/score cells.
No stored result is changed; notes 320/322 and this caveat apply together. The same caveat applies to the study-pilot `rq2_head_probe` K cells (mixed rows at K=8-256).

## 5. Review of the adapted implementation (committed as `c8c2253`)

Valid fixes present in `c8c2253`:
- `model/evaluation/output_semantics.py`: parses `Level N` per option, maps logits to ordinal levels, computes RPS/expected-level MAE on levels, per-task NLL/Brier/ECE/reliability, no `all` block; calibrators temperature (all), binary affine (noul), ordinal cumulative-link (score); adds `order_tv_mean`, `order_expected_level_shift_mean`, and `ece_level_by_level_count` with `ece_level_scope` caveat; `evaluate_predictions` returns `per_task` only.
- `model/scripts/rq2_learning_study.py`: eval records carry `levels` for score; `summarize` emits `contract_version`, `per_task` and a non-scored `mixed_diagnostic` note.
- `model/scripts/rq2_semantics_audit.py`: reports plan permutation counts, noul polarity disagreements, masked `answerable:false` count, duplicate-option-text ids, `--exclude-ids` sensitivity, and legacy vs contract per-arm values.
- `model/scripts/rq2_post_calibration.py`: refuses overlapping calibration/test ids; choice calibration uses temperature only; noul affine uses `apply_noul_vector_affine`.

Findings from the audit and their status at `c8c2253`:
1. **[fixed in `c8c2253`] Noul `vector_affine` doubled the margin.** The pre-commit version fit `p = sigmoid(a*m + b)` on `m = z_yes - z_no` and applied `[-(a*m+b), +(a*m+b)]`, giving `sigmoid(2*(a*m+b))`. Now `apply_noul_vector_affine` returns logits whose softmax has `p_yes = sigmoid(a*m+b)`, with a regression test.
2. **[fixed in `c8c2253`] Choice vector scaling was not a justified contract calibrator.** Choice calibration now rejects per-option-index vector scaling (`calibrate_and_evaluate` uses temperature only; `fit_vector_choice` remains as a labelled exploratory helper). Choice temperature is the justified set-equivariant calibrator.
3. **[fixed in `c8c2253`] Score `ece_level` pooled rubric scales.** `ece_level_by_level_count` reports keys `3`, `4`, `5`, and `ece_level_scope` states the pooled value is not comparable across scales. The threshold-averaged and expected-level reliability forms are implemented in `model/scripts/contract_checks.py` (this worktree) for the full-study report.
4. **[partly fixed in `c8c2253`] Sample hygiene and missing outputs.** Masked `answerable:false` count, duplicate option-text ids and `--exclude-ids` sensitivity are now reported; excluding both flagged ids (`apigen-next-00183` and the train near-duplicate `...0054-cf-choice-0`) gives n=598 (choice 287, noul 178, score 133) and marker_frozen choice NLL 1.6279 vs 1.6318. Order-invariance TV and score expected-level shift are added. Still missing before launch: abstention risk-coverage, choice candidate-set/cross-K invariance, carrying `texts`/masked counts into every study summary payload, and per-scale ordinal threshold-averaged/expected-level reliability in the study summary (helpers now in `model/scripts/contract_checks.py`).
5. **[open launch gate] Calibration split does not exist for the pilot.** `rq2_post_calibration.py` refuses overlapping calibration/test ids and was not run on the pilot (one eval slice); the V2 quarantine also blocks using V2 rows as a leakage-free calibration split. Post-calibration is machinery only until a clean separate split exists; no pilot calibration numbers are claimable.

## 6. Adapted full-study prereg (draft; to be committed before launch)

Design of record stays the 6-arm factorial of `research/323` (readout {marker_causal, panel2} x strategy {frozen_head, joint, lora}; same rows/checkpoints/orders/steps/tokens; 900 steps, seeds 42/43, 3000 eval items planned) with the following contract changes. Launch gates are Section 9 of the contract; all are `未开始`/`未验证` until closed.

### 6.1 Data and split gates
1. **Split layout**: train, separate calibration split, eval split; all three leakage-audited against each other (id, state_key, normalised state hash, option text, token/char 5-gram >= 0.8 pairs listed). The calibration split must be disjoint from train and eval and leakage-free; V2 rows cannot fill it (V2 quarantine).
2. **Task coverage**: calibration and eval splits each need noul, choice and score rows; score calibration is fit per level-count group (`L=3,4,5,6`), with at least ~200 items per fitted group (temperature can be pooled across scales if pre-registered, vector/ordinal must be per scale; groups below the minimum are reported as not fitted, not silently pooled). If clean splits do not contain enough score rows per scale, full-study score calibration is reported `not performed` and only raw contract metrics are reported.
3. **Hygiene**: exclude rows with duplicate option texts from primary metrics (report sensitivity); remove near-duplicate train hits from eval/calibration and list removals; record masked-row count per split; keep `scope` labels (V2-derived = exploratory; independent claims only on leakage-gated V3/clean rows).
4. **If the full study runs only on V2-derived rows**: scope remains exploratory, no calibrated/independent claim, and results are reported alongside the clean-split requirement rather than replacing it.

### 6.2 Metrics (all per task; no pooled `all`)
- noul: NLL, Brier, probability ECE + reliability curve, accuracy (secondary), order invariance.
- choice: NLL, multiclass Brier, top-1 accuracy, top-1 ECE + reliability curve, primacy gap, slot TV, order invariance, candidate-set invariance.
- score: NLL, RPS, expected-level MAE/MSE, multiclass Brier, ordinal threshold-averaged ECE + expected-level reliability, order invariance; reported overall (labelled mixture) and by level count/rubric family.
- All order-averaged over a pre-registered battery (canonical, reverse, rotations/balanced/random for eval; canonical+reverse minimum), paired by item; item bootstrap 95% CIs and exact McNemar for top-1.

### 6.3 Calibration stage (required)
- Fit on the calibration split, evaluate on the held-out eval split, same items for pre/post; report parameters and sha.
- Primary pre-registered calibrator per task: temperature scaling for noul and choice; for score temperature as baseline and ordinal cumulative-link as the ordinal alternative; vector scaling per level index as a second score alternative (regularised, per scale). Platt/binary affine for noul as the alternative. No per-position vector scaling for choice.
- Report pre/post NLL, Brier, ECE (task-specific), RPS and expected-level MAE (score), reliability curves, paired bootstrap CIs; all methods reported; primary is not selected on eval.
- Calibration diagnostics must include: noul `p_yes = sigmoid(a*m + b)` application check; permutation invariance of fitted calibrator (same params applied to permuted option order give same level/option distribution); calibration/test id disjointness assertion.

### 6.4 Invariance battery
- Order invariance: for all tasks at natural K (noul 2, score L, choice natural K), canonical + reverse + pre-registered rotations/balanced/random orders; report TV, flip, `|Δp_yes|`, `|ΔE[L]|`.
- Choice cross-K/candidate-set invariance: same items at K=8/32/64/128/256 (distractors random and hard) and real subsets; compare subset-model distribution with full-model restricted-and-renormalised distribution; report TV, ΔNLL(gold), calibration drift by K. Noul/score are not K-grown for task claims (distractor probes are separate, labelled).
- Cross-check arm invariance (marker vs panel-2) uses paired items.

### 6.5 Abstention risk-coverage
- Per task, confidence = calibrated prob of chosen decision (noul: max(p_yes, 1-p_yes); choice: max calibrated option prob; score: max calibrated level prob; optionally expected-level entropy as secondary).
- Risk: label error (all tasks) and expected-level MAE (score). Thresholds are fit on the calibration split (pre-registered coverage targets 50/80/90%); risk-coverage curves and AURC are measured on eval; report coverage, risk, accepted n, threshold.

### 6.6 Hypotheses (replacing legacy H-LS4/H-LS5 metric definitions)
- H-LS4 (RQ1 calibration, contract): on held-out eval after calibration, per-task NLL/Brier/ECE improve over raw for at least one pre-registered calibrator per task; report all arms, per task, paired CIs.
- H-LS5 (score ordinality): score RPS and expected-level MAE rank strategies differently from top-1 level accuracy; ordinal metrics are primary.
- H-LS6 (calibration split): calibrated metrics on eval are reported only after fitting on the separate leakage-free split; calibration split sha and item counts are recorded.
- H-LS7 (invariance): order TV and choice candidate-set TV are reported by strategy/readout, paired by item.
- H-LS8 (abstention): risk-coverage/AURC per task on calibrated probabilities, threshold from calibration split.
Pre-registered decision rules follow `research/323` style; pilot hypotheses H-LS1-H-LS3 on accuracy/primacy are retained with contract per-task accuracy and position diagnostics.

### 6.7 Implementation changes required before launch
Completed in `c8c2253`: task-semantic module and per-task metrics; noul affine application fix; choice temperature-only calibration; per-scale `ece_level_by_level_count`; order TV/expected-level shift; masked count, duplicate ids, `--exclude-ids`; calibrated levels emitted.
Completed in this worktree: `model/scripts/contract_checks.py` with tests for order invariance, choice candidate-subset invariance, risk-coverage/AURC, and score ordinal threshold/expected-level reliability.
Still required before launch:
1. Wire `contract_checks` helpers into the full-study evaluator/report: order-invariance fields, choice cross-K/candidate-set invariance, per-task abstention risk-coverage (thresholds fit on the calibration split), and per-scale ordinal threshold-averaged/expected-level reliability; extend study summary payloads with `texts`/texts sha, masked count and excluded-id lists.
2. Add the separate leakage-free calibration split loader and fit/apply stage (disjoint from train and eval; V2 rows cannot serve); save per-item calibrated probabilities and params sha under a new directory; keep pilot (`33eb1bb`/`c8c2253` audit) untouched and labelled legacy/exploratory.
3. Add the leakage audit of cal/eval/train splits and the duplicate/near-duplicate exclusion list; record resulting counts in the prereg artifact.
4. Commit the remaining code and tests, run pytest, and commit this adapted prereg alongside the module before any full-study GPU launch; log GPU ledger entries and artifact shas per repo rules.
