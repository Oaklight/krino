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
