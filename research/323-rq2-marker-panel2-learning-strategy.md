# 323 — RQ2 × RQ3 × RQ1: Marker vs Panel-2 learning strategies (frozen head / joint / LoRA)

Status: pre-registered (commit `842e419`), pilot `已完成` and `已验证` (gate passed; 6 arms, 60 steps, seed 42, 600-item slice). Full study (900 steps, seeds 42/43, 3000 items) `未开始`. This file records the hypotheses and the matched design **before** any pilot run; results are appended in section 6 after execution. Scope: V2-derived exploratory rows (canonical V2); the V2 leakage gate FAIL remains recorded. Not an independent benchmark and not V3 input. RQ2 primary; RQ1 Choice/Noul/Score per-task and calibration secondary; RQ4 removed (latency/memory are scaling evidence, not thresholds).

## 1. Question

Does the high-K difference between Marker and Panel-2 come from the readout family or from how the readout is learned? Under matched data, seeds, K, position orders, tokens and steps, compare for each readout three learning strategies:

- `frozen_head`: backbone frozen; a new float32 linear head is trained
  (Marker: `score_c = w · h_slot(c) + b`; Panel-2: `score_s = E_s · h_final + b_s`, a learned code bank indexed by display slot s, replacing the frozen vocabulary code rows).
- `joint`: that head and backbone LoRA (last 8 blocks, q/k/v/o, r16, a32) trained together.
- `lora`: backbone LoRA only, original LM-head readout frozen (Marker: yes/no margin; Panel-2: code-token logits) — the previously used LoRA recipe, retrained under the permutation loss so it is matched to the other two.

## 2. Fixed design (identical for all six arms)

| item | value |
|---|---|
| training data | `plan_gold_only_teacher_rows` (sha256 `cbc3dbda…`), train split, 2400 items (choice 1256 / noul 264 / score 880), natural K per item |
| evaluation data | `plan_indep` val (sha256 `86dae18a…`), 3000 items, 0 overlap with the training items (row_id, state_key, normalised state, 5-gram Jaccard ≥ 0.8); pilot uses every 5th item (`sel[::5]`, 600 items) in plan order |
| model | `Qwen/Qwen3-Reranker-0.6B`, retained head, bf16 backbone, float32 heads, 256-token bucketed padding (identical forward path for all arms) |
| position permutations | per item, `n_perm = 2` display orders: first with gold at slot `idx mod k` (`idx = step*8 + j`), second seeded random (`pb.training_orders(seed, idx, id)`); identical for every arm |
| loss | symmetric CE over the 2 orders + 0.5 × generalised JS of the order distributions (same tensor definition as `position_bias_train.item_loss`) |
| optimizer | AdamW wd 0.01, clip 1.0, constant lr; new heads lr 1e-3; LoRA lr 3e-5 |
| budget | pilot: 60 steps × 8 rows × 2 orders, seed 42. Full study (only if pilot passes): 900 steps (3 epochs), seeds 42 and 43 |
| arms | 2 readouts × 3 strategies = 6 arms, one process per arm |
| tokens/compute | same items, orders, forwards per step and tokens seen in every arm. Frozen-head has no backward through the backbone (fewer FLOPs); this asymmetry is inherent to the strategy and is reported with wall time and peak memory rather than hidden |
| artifacts | `checkpoint.pt` (state dict), `adapter.pt` for the `lora` strategy, `train_log.jsonl` per step, `eval/predictions.jsonl` per item (canonical and reversed score vectors, types, gold), `eval/summary.json` |

## 3. Metrics (RQ1 per-task; score is not accuracy)

- **choice**: canonical and reversed accuracy, top-1 flip, primacy gap (gold slot 0 vs elsewhere), predicted-vs-gold slot TV.
- **noul**: canonical and reversed accuracy.
- **score**: primary **RPS** (ranked probability score over ordinal levels) and **expected-level MAE**; top-1 accuracy is reported only as a secondary number and is never called the score metric.
- **calibration**: NLL (canonical/reversed mean) and ECE (10 bins, top-1 confidence vs correctness) overall and per task.
- Paired item-level contrasts with 95% item-bootstrap CIs and exact McNemar p on canonical correctness.

## 4. Pre-registered hypotheses and decision rules (pilot)

The pilot is a pipeline check and directional screen (n=600 items, 60 steps, one seed); it cannot settle architecture claims.

- **H-LS1 (strategy main effect).** `joint` ≥ `lora` ≥ `frozen_head` on overall accuracy for both readouts: adapting the backbone plus a head beats adapting the frozen LM-head geometry, which beats a linear probe on frozen states.
  Decision: supported in the pilot only if the point ordering holds in both readouts and at least two of the three adjacent paired CIs exclude 0; otherwise reported as not resolved at pilot size.
- **H-LS2 (readout × strategy).** The strategy effect is larger for Panel-2 than for Marker: Panel-2's frozen vocabulary code geometry is the weaker starting point, so LoRA/head adaptation helps Panel-2 more. Decision: supported if (best − frozen_head) accuracy gain for Panel-2 exceeds Marker by > 0 with a paired-bootstrap CI on the difference of differences excluding 0 (or, if the CI includes 0, reported as not resolved).
- **H-LS3 (position bias).** The permutation loss keeps canonical-vs-reversed flip moderate for Marker and lowers it relative to `frozen_head`/`lora` when the backbone and head are trained jointly? Predict: `joint` has the lowest flip in each readout; Panel-2 flip > Marker flip within each strategy. Decision: supported only if the ordering holds in both seeds of a full run; in the pilot reported as directional.
- **H-LS4 (RQ1 calibration).** Per-task ECE is lower for `joint`/`lora` than `frozen_head` in both readouts; score RPS is lower for `joint`/`lora` than `frozen_head`. Decision: supported if both point orderings hold on the pilot slice; otherwise not resolved.
- **H-LS5 (calibration vs accuracy).** On score rows the top-1 accuracy and RPS rank strategies differently (a strategy can win accuracy while losing RPS); reported regardless of direction as the reason score accuracy is not the score metric.
- **Pilot gate for the full run (fixed before running):** continue to the full 900-step, two-seed, 3000-item study only if (a) all 6 arms finish without error and write per-item predictions, (b) last-quarter mean train loss is below first-quarter mean in all 6 arms, (c) no NaN and peak memory < 30 GiB per process.
- **Other outcomes.** If none of H-LS1–H-LS4 fires, the result is "no learning-strategy effect resolved at pilot size"; no arm is named the winner and no post-hoc threshold is chosen. The full run is not launched on a failed gate; failures are recorded and fixed before any rerun.

## 5. Code and launch

- Trainer/evaluator: `model/scripts/rq2_learning_study.py` (one process per arm; `--eval-stride 5` for the pilot).
- Launch (GPU host, one GPU per arm, ledger line per process, no claim files):
  `CUDA_VISIBLE_DEVICES=<g> HF_HUB_OFFLINE=1 python -m model.scripts.rq2_learning_study --readout <marker_causal|panel2> --strategy <frozen_head|joint|lora> --steps 60 --seed 42 --eval-stride 5 --outdir <root>/<readout>_<strategy>_s42`
- Not repeated: the 72 K=8/64/128 probe cells and the 48-cell natural/K table are untouched; this study trains new checkpoints on the same 2400 rows with the permutation loss.

## 6. Pilot results (60 steps, seed 42, 600-item indep slice; V2-derived exploratory)

Run: commit `7851a60`; code `model/scripts/rq2_learning_study.py`; 6 arms, one process each, natural K (2/3/4/5/6/80 options present in train), 60 steps × batch 8 × 2 orders = 960 item-order forwards per arm; evaluation slice `plan_indep` val `sel[::5]` (600 items: 289 choice, 178 noul, 133 score); canonical + reversed order; per-item predictions written. Evidence: `results/rq2_learning_pilot_s42.json` (sanitized pilot summary: arm metrics, 60 paired item contrasts, gate, hypothesis checks, diff-of-differences); raw checkpoints/logs stay on the training host.

**Pilot gate: PASS.** All 6 arms finished and wrote 600 per-item predictions; no NaN; peak memory 1.65 GiB (limit 30); train loss (first-quarter → last-quarter mean) dropped in all six arms (below).

| readout | strategy | train loss Q1 → Q4 | acc | choice | noul | score RPS (lower better) | score level MAE | score top-1 (secondary) | flip canon-vs-rev | NLL | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marker | frozen_head | 1.306 → 1.188 | 0.342 | 0.270 | 0.590 | 0.2192 | 1.287 | 0.165 | 0.610 | 1.360 | 0.107 |
| Marker | joint | 1.304 → 1.180 | 0.340 | 0.270 | 0.584 | 0.2177 | 1.282 | 0.165 | 0.585 | 1.359 | 0.112 |
| Marker | lora | 1.506 → 1.309 | 0.350 | 0.287 | 0.567 | 0.2285 | 1.311 | 0.195 | 0.510 | 1.459 | 0.181 |
| Panel-2 | frozen_head | 1.852 → 1.397 | 0.305 | 0.215 | 0.562 | 0.2341 | 1.331 | 0.158 | 0.915 | 1.634 | 0.210 |
| Panel-2 | joint | 1.854 → 1.368 | 0.333 | 0.263 | 0.567 | 0.2408 | 1.354 | 0.173 | 0.867 | 1.641 | 0.183 |
| Panel-2 | lora | 1.461 → 1.224 | 0.383 | 0.318 | 0.579 | 0.2200 | 1.297 | 0.263 | 0.677 | 1.419 | 0.126 |

Paired contrasts (same 600 items, canonical correctness; item bootstrap 95% CI; exact McNemar p):
- Marker: joint − frozen_head +0.2 pp [−1.2, +1.5] p=1.0; lora − frozen_head +0.8 pp [−3.0, +4.8] p=0.74; lora − joint +1.0 pp [−2.8, +4.8]. No strategy contrast resolves.
- Panel-2: joint − frozen_head +2.8 pp [+1.0, +4.8] p=0.0076; lora − frozen_head +7.8 pp [+2.7, +13.0] p=0.0023; lora − joint +5.0 pp [0.0, +10.0] p=0.055.
- Score RPS (frozen − strategy > 0 means strategy improves): Marker joint +0.0015 [+0.0000, +0.0029]; Marker lora −0.0093 [−0.0317, +0.0102] (worse, not resolved); Panel-2 lora +0.0141 [−0.0017, +0.0295] (not resolved); Panel-2 joint −0.0067 [−0.0127, −0.0010] (worse).
- Diff-of-differences (Panel-2 gain minus Marker gain over frozen_head): accuracy lora +7.0 pp [+1.0, +13.0], joint +3.0 pp [+0.67, +5.33]; score RPS lora +0.027 [+0.009, +0.046], joint 0.0 [−0.003, +0.003].

Pre-registered hypothesis outcomes (pilot):
- **H-LS1 (joint ≥ lora ≥ frozen_head both readouts):** NOT supported. The ordering holds for Panel-2 (0.383 > 0.333 > 0.305) but not for Marker (frozen 0.342 > joint 0.340; lora 0.350, lora−frozen CI includes 0). Only one adjacent CI excludes 0 (Panel-2 joint − frozen_head). 1 seed, 60 steps.
- **H-LS2 (readout × strategy):** supported directionally at pilot size: Panel-2 gains +7.8 pp over its frozen head, Marker +0.8 pp; diff-of-differences CIs exclude 0 for lora (+7.0 pp) and joint (+3.0 pp).
- **H-LS3 (joint has lowest flip in each readout; Panel-2 flip > Marker flip per strategy):** partly supported. `lora` has the lowest flip in both readouts (0.510 Marker, 0.677 Panel-2), not `joint` (0.585, 0.867); Panel-2 flip exceeds Marker flip within every strategy.
- **H-LS4 (ECE and score RPS lower for joint/lora than frozen_head in both readouts):** NOT supported. ECE is lowest for frozen_head in Marker (0.107 vs 0.112/0.181) and for lora in Panel-2 (0.126 vs 0.183/0.210); score RPS point estimates are lowest for joint (Marker) and lora (Panel-2), but the Marker joint difference is marginal and Panel-2 lora CI includes 0.
- **H-LS5 (score top-1 accuracy and RPS rank strategies differently):** observed in Panel-2: by RPS lora < frozen < joint (0.220 < 0.234 < 0.241), by score top-1 accuracy lora > joint > frozen (0.263 > 0.173 > 0.158). This is the recorded reason score accuracy is reported only as a secondary number.

Reading (pilot, one seed, 60 steps, 600 items): at this budget, adaptation strategy moves Panel-2 (LoRA-only +7.8 pp over a linear frozen-backbone probe, CI excluding 0) and moves Marker much less (all Marker contrasts include 0). It does not support a universal "joint is best" ordering, nor a calibration gain from joint training. The frozen-head Panel-2 has the largest flip (0.915) and ECE (0.210), consistent with its fixed code geometry being the weak learner. This is a directional screen only; no full-study claim is made.

## 7. Next step (not started)

The pilot gate passed, so the full study (900 steps, seeds 42 and 43, all 3000 plan_indep val items, same six arms and hypotheses) is eligible. It has not been launched. Artifacts for any full run follow the same layout under a separate root; the K=8..256 probe cells and the 48-cell natural table are not rerun here.

## 8. Contract v1.0 semantics correction (audit; pilot preserved as exploratory)

Audit date 2026-12-21 against output-semantics contract v1.0 (`model/evaluation/output_semantics.py`, `CONTRACT_VERSION = "krino.output_semantics/1.0"`). The section 6 numbers are left unchanged as the historical pilot record; they are **exploratory and not contract-compliant**. What the audit found, with code pointers:

- **Score metrics used option index, not parsed Level.** `build_rows` keeps the plan's option order, which permutes score levels (`model/scripts/train_panel2_lora.py`: score row construction; `texts = [option_of(r["suffix"]) ...]`). In the 600-item pilot eval slice, 133/133 score items have option order different from ascending Level (`results/rq2_learning_pilot_s42_contract_audit.json`, `data_checks.score_items_option_order_permuted_vs_level`). The pilot `rps()` and expected-level MAE in `model/scripts/rq2_learning_study.py` at commit `7851a60` treated option index as the ordinal level, so section 6 score RPS/MAE are wrong. Corrected values parse `Option: Level N:` text and map probabilities by level (`parse_score_levels`, `level_distribution`, `rps_level`, `level_mae`):

| arm | pilot index RPS | contract RPS | pilot index MAE | contract MAE | score NLL_level | score Brier_levels | score ECE pooled (L=3/4/5) | score order TV | expected-level shift |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Marker frozen_head | 0.2192 | 0.1872 | 1.2869 | 1.0682 | 1.6436 | 0.8248 | 0.056 (0.340/0.066/0.057) | 0.2010 | 0.2927 |
| Marker joint | 0.2177 | 0.1858 | 1.2822 | 1.0641 | 1.6337 | 0.8211 | 0.062 (0.335/0.060/0.064) | 0.1881 | 0.2700 |
| Marker lora | 0.2285 | 0.1912 | 1.3106 | 1.0633 | 1.7568 | 0.8718 | 0.087 (0.322/0.209/0.083) | 0.3029 | 0.4407 |
| Panel-2 frozen_head | 0.2341 | 0.1990 | 1.3305 | 1.1058 | 1.8464 | 0.8832 | 0.104 (0.444/0.267/0.094) | 0.2871 | 0.4043 |
| Panel-2 joint | 0.2408 | 0.2033 | 1.3543 | 1.1320 | 1.8885 | 0.8913 | 0.121 (0.447/0.193/0.117) | 0.3391 | 0.4830 |
| Panel-2 lora | 0.2200 | 0.1889 | 1.2967 | 1.0660 | 1.6972 | 0.8339 | 0.080 (0.453/0.178/0.094) | 0.2377 | 0.3539 |

- **Pooled `all` metrics mixed non-comparable semantics.** Section 6 "acc / NLL / ECE" pooled Bernoulli noul, categorical choice and ordinal score rows. Contract v1.0 reports task-specific metrics only: noul NLL/Brier/ECE over binary `P(true)`; choice NLL/Brier/top-1 ECE; score NLL_level/Brier_levels/RPS/MAE/level ECE. The patched evaluator emits `per_task` only plus a non-metric `mixed_diagnostic` note.

| arm | noul n | noul NLL/Brier/ECE | choice n | choice NLL/Brier/ECE | score n |
|---|---:|---|---:|---|---:|
| Marker frozen_head | 178 | 0.7075 / 0.2658 / 0.1439 | 289 | 1.6318 / 0.7983 / 0.0798 | 133 |
| Marker joint | 178 | 0.7238 / 0.2758 / 0.1826 | 289 | 1.6244 / 0.7952 / 0.0670 | 133 |
| Marker lora | 178 | 0.7929 / 0.2712 / 0.1850 | 289 | 1.7314 / 0.8280 / 0.1777 | 133 |
| Panel-2 frozen_head | 178 | 0.8558 / 0.2779 / 0.1970 | 289 | 2.0150 / 0.8937 / 0.2249 | 133 |
| Panel-2 joint | 178 | 0.8326 / 0.2770 / 0.2021 | 289 | 2.0251 / 0.8861 / 0.1786 | 133 |
| Panel-2 lora | 178 | 0.7223 / 0.2518 / 0.1063 | 289 | 1.7203 / 0.8279 / 0.2049 | 133 |

- **Score ECE pools rubric scales.** `ece_level` mixes level probabilities across level counts 3, 4 and 5 (distinct rubric sets). It is reported for completeness only; `ece_level_by_level_count` is the comparable breakdown and the module marks `ece_level_scope` accordingly.
- **Data checks in the pilot slice.** Plan val has 3000 items: 701 score (698 permuted vs level order), 872 noul (0 polarity-label disagreements), 0 `answerable=false` (so abstention risk-coverage is not applicable here). Sample: 600 items (289 choice, 178 noul, 133 score). One choice item has duplicate option texts (`corpus:apigen-next-00183`); one choice item is a near-duplicate of train (`corpus:synthetic-financial_analysis-0054-cf-choice-0`, state token-5-gram Jaccard 0.8696 vs `tabfact-train-28433`, cross-session audit). Sensitivity excluding both: n=598 (287 choice, 178 noul, 133 score); Marker frozen_head choice NLL 1.6279 vs 1.6318, other tasks unchanged. Evidence: `results/rq2_learning_pilot_s42_contract_audit_excl_flagged.json`.
- **No post-hoc calibration was run.** The pilot has no separate leakage-free calibration split, so no temperature/vector/ordinal calibration numbers are claimed. `model/scripts/rq2_post_calibration.py` implements the required machinery (temperature; binary affine for noul; temperature and proportional-odds ordinal cumulative-link for score; choice temperature only because per-option-index vector scaling is not permutation-equivariant across permuted option identities; refuses overlapping calibration/test IDs) and is tested in `tests/test_output_semantics.py`; it is not applied to pilot results.
- **Invariance/coverage gaps.** Order invariance under canonical vs reversed display is now reported per task (choice order TV, score order TV and expected-level shift, top-1 flip). Cross-K / candidate-set invariance is not measurable on this fixed-K evaluation slice and remains unmeasured; abstention risk-coverage is N/A because the plans contain 0 unanswerable rows. Full-study prereg must add a candidate-subset invariance probe and a separate clean calibration split without changing the exploratory pilot status.

Status: `已验证` by recomputation from the six per-item `predictions.jsonl` files with `model/scripts/rq2_semantics_audit.py` (independent peer audit concurs on score RPS/MAE and noul NLL for all six arms). Pilot stays `V2-derived exploratory`; corrected tables do not make it a calibrated or contract-complete study.
