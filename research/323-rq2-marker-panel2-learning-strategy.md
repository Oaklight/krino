# 323 — RQ2 × RQ3 × RQ1: Marker vs Panel-2 learning strategies (frozen head / joint / LoRA)

Status: pre-registered, pilot `未开始`. This file records the hypotheses and the matched design **before** any pilot run; results are appended in section 6 after execution. Scope: V2-derived exploratory rows (canonical V2); the V2 leakage gate FAIL remains recorded. Not an independent benchmark and not V3 input. RQ2 primary; RQ1 Choice/Noul/Score per-task and calibration secondary; RQ4 removed (latency/memory are scaling evidence, not thresholds).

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

## 6. Pilot results

(appended after execution)
