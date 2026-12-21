# 317 — Position bias as a hard STOP/GO gate: battery, metrics, pre-registered thresholds, train-time controls — 2026-12-19

**Status:** harness and tests `已完成` and `已验证` offline. The real-checkpoint battery ran on a dedicated GPU host and is reported in section 8 (partial: see the list of what did not run). The numbers in section 2 come from existing 2-3-order pilot artifacts, not from the battery. Code is committed locally on `experiment/position-bias-hard-gates`, not pushed.

## 0. Answers first

1. **Is there position bias in the existing 0.6B arms?** Yes, large, on JevBench-public (231 items, K 2-6, 2-3 orders per item). Top-1 pairwise flip between orders is 0.25-0.70 across the arms in the table below, against a gate of 0.10 (section 2). Only the tree-masked list arm has near-uniform predicted slots (slot TV 0.03-0.07), and it still flips 0.25-0.51 of top-1 decisions. This is a diagnostic, not a gate result: `INSUFFICIENT` by the gate's own rule (fewer than 12 orders).
2. **Which design is order-equivariant by construction?** None of the existing arms. `list_score_tree` isolates slots from each other but candidates are still causal in list order, with position ids that depend on list order. `list_score_cand_tree` (new) gives candidates the same start position id and hides them from each other, so permuting the list permutes only tensor rows. The segment-level spec is tested for exact equivariance (`tests/test_position_bias.py`). The torch forward is `未验证`.
3. **GO or STOP for K256?** STOP for every frozen 0.6B arm tested: all fail the hard gates at K=8 and K=32 (n=100), and the K=256 cells (n=40, underpowered) point the same way (flip 0.93-0.99). See section 8.

## 1. Protocol

Scorer contract: `(item, display_to_natural) -> one score per natural candidate`. Candidates keep stable ids; scores are remapped to canonical ids before any comparison.

Battery per item (`position_bias.build_battery`): canonical, reverse, 4 cyclic rotations, 8 orders with gold slot spread evenly from first to last, 10 seeded random permutations (24 orders at K>=8; K=2 has exactly 2). Cells: K in natural, 2, 8, 32, 64, 128, 255, 256, 512, n>=100 items per cell, with `random` or `hard` (Jaccard-nearest) distractors, `long_factor` 1 or 4. Content-null items (K unrelated candidates, nominal gold) measure the pure prior.

Arms: native (control), panel2, panel2_codeshuf (codes decoupled from slots), marker_causal, list_score_chain, list_score_tree, list_score_cand_tree, pairwise. Heads: retained reranker, Qwen3-0.6B-Base.

Metrics (item-cluster bootstrap 95% CI for all): accuracy; pairwise top-1 flip; mean pairwise Spearman and top-5 Jaccard; gold rank; predicted-slot histogram TV distance to uniform (8 relative bins); standardized positional logit bias per slot bin; generalized JS across orders; ECE by gold half; accuracy by gold slot; subgroup (tier, K).

**Shortcut vs discrimination.** (a) Primacy gap: accuracy with gold in slot 0 minus elsewhere. (b) Off-modal accuracy: accuracy when gold is outside the most-voted slot bin; a pure shortcut scores about 0 there. (c) Debiased accuracy: leave-one-item-out additive slot-bin offsets removed, then re-scored; a large gain means the signal is there under an additive prior. (d) Content-null prior with `panel2_codeshuf`: slot TV high and code TV low is an attention/position prior; the reverse is a label-code prior. (e) Native control: one forward per candidate, so order can only act through batch padding; its flip rate is the numerical floor.

## 2. Existing artifacts (diagnostic, not a gate)

Source: `results/lmhead/zeroshot_*.json`, analysed by `model/scripts/position_bias_artifacts.py` into `results/position_bias/offline_jevbench_orders.json`. Display orders for shuffle are rebuilt from the item-id seed exactly as the pilot did. Natural K is 2-6, so slot bins are coarse; primacy gap and logit bias at n=231 are noisy (CIs are in the JSON). Only `plain` panel2 and the list arms are shown; other panel2 templates flip 0.54-0.93.

| source / head | arm | orders | acc | top-1 flip | slot TV | logit bias (SD) | primacy gap |
|---|---|---|---|---|---|---|---|
| reranker / base | list_score_chain | canonical+reverse+shuffle | 0.338 | 0.635 | 0.360 | 0.82 | +0.494 |
| reranker / base | list_score_tree | canonical+reverse+shuffle | 0.414 | 0.492 | 0.052 | 0.15 | +0.045 |
| reranker / base | marker_causal | canonical+reverse+shuffle | 0.429 | 0.468 | 0.168 | 0.58 | +0.267 |
| reranker / base | pairwise | canonical+reverse+shuffle | 0.470 | 0.537 | 0.224 | 0.46 | +0.383 |
| reranker / base | panel2 | canonical+reverse+shuffle | 0.444 | 0.577 | 0.062 | 0.58 | +0.007 |
| reranker / base | verbal | canonical+reverse | 0.470 | 0.463 | 0.033 | 0.55 | +0.064 |
| reranker / retained | list_score_chain | canonical+reverse+shuffle | 0.345 | 0.625 | 0.315 | 0.75 | +0.430 |
| reranker / retained | list_score_tree | canonical+reverse+shuffle | 0.417 | 0.506 | 0.066 | 0.13 | +0.074 |
| reranker / retained | marker_causal | canonical+reverse+shuffle | 0.440 | 0.437 | 0.116 | 0.43 | +0.191 |
| reranker / retained | pairwise | canonical+reverse+shuffle | 0.476 | 0.550 | 0.224 | 0.44 | +0.368 |
| reranker / retained | panel2 | canonical+reverse+shuffle | 0.473 | 0.577 | 0.096 | 0.55 | -0.102 |
| reranker / retained | verbal | canonical+reverse | 0.491 | 0.468 | 0.042 | 0.53 | -0.007 |
| base_model / retained | list_score_chain | canonical+reverse+shuffle | 0.380 | 0.703 | 0.540 | 1.18 | +0.827 |
| base_model / retained | list_score_tree | canonical+reverse+shuffle | 0.440 | 0.254 | 0.028 | 0.18 | +0.052 |
| base_model / retained | marker_causal | canonical+reverse+shuffle | 0.404 | 0.579 | 0.346 | 1.05 | +0.514 |
| base_model / retained | pairwise | canonical+reverse+shuffle | 0.436 | 0.583 | 0.333 | 0.58 | -0.507 |
| base_model / retained | panel2 | canonical+reverse+shuffle | 0.509 | 0.388 | 0.131 | 0.49 | -0.241 |
| base_model / retained | verbal | canonical+reverse | 0.519 | 0.281 | 0.073 | 0.49 | -0.009 |

Reading: (i) `rubric_first` and `list_then_query` panel2 templates are far worse (flip up to 0.93, slot TV up to 0.57), so template choice moves bias more than head choice. (ii) The causal chain arm is the most positional (slot TV 0.32-0.54). (iii) The tree arm has the flattest slot profile but low accuracy (0.41-0.44), so flat slots do not imply good discrimination. (iv) Flip is not accuracy: panel2 is 0.47-0.51 accurate and flips 0.39-0.58. A flip above 0.1 at accuracy near 0.5 means many decisions are order-dependent coin flips.

## 3. Pre-registered hard gates

Fixed in `position_bias.GATES` and pinned by a test. They were written before the section 2 flip rates were computed (the earlier note 316 reports accuracies only). They are not tuned on JevBench.

A cell is evaluated only with n>=100 items and >=12 orders per item (capped at K! for K<=3). Fewer is `INSUFFICIENT`. PASS needs the 95% bound on the safe side; FAIL needs only the point estimate on the wrong side; otherwise HOLD.

| gate | metric | threshold | kind |
|---|---|---|---|
| G1 | pairwise top-1 flip | <= 0.10 | hard |
| G2 | abs primacy gap (gold slot 0 vs elsewhere) | <= 0.05 | hard |
| G2b | worst gold-slot bin vs overall accuracy | <= 0.10 | hard |
| G3 | predicted-slot TV vs uniform | <= 0.10 | hard |
| G4 | worst slot-bin mean z-scored score | <= 0.15 SD | hard |
| G5 | accuracy spread across permutation families | <= 0.05 | hard |
| G6 | vacuity: lower CI of accuracy >= chance+0.05 and >= native-0.10 | -- | hard |
| G7 | accuracy drop when gold is off the modal slot | <= 0.10 | hard |
| G8 | accuracy moved by additive slot debias | <= 0.03 | hard |
| S1-S4 | generalized JS <= 0.02 nat; Spearman >= 0.90; top-5 Jaccard >= 0.80; ECE gap <= 0.05 | soft, reported |

Verdict per arm over cells K <= K_target (256 for K256): **GO** only if every cell is PASS; **STOP** if any cell FAILs; **HOLD** otherwise, including any missing or underpowered cell. HOLD is not GO. `max_viable_k` is the largest K with all smaller cells PASS. Other clause: if nothing fires, the verdict is HOLD and the result is not read as support.

Controls required with every run: native control (G6 floor), content-null prior with code shuffle, `--random-ids`, and the same items with `hard` distractors and `long_factor=4`. JevBench items are item sources only; thresholds do not depend on them. Twenty synthetic rows never gate: n>=100 is enforced in code.

## 4. Train-time fixes (design; trainer integration `未开始`)

Library pieces exist and are tested; no loss is wired into a trainer. Pure-python reference definitions are in `position_bias.py` (`symmetric_ce`, `consistency_loss`); torch versions `未开始`.

| fix | where | controls what |
|---|---|---|
| Balanced gold slot (`balanced_gold_slots`, `training_orders`) | data | primacy / slot-0 gold prior |
| Multiple permutations per item, loss on canonical-remapped scores (`symmetric_ce`) | loss | slot prior in the head |
| Permutation consistency, generalized JS across orders (`consistency_loss`) | loss | instability; needs the CE term or collapses to a constant (G6 catches it) |
| Random code assignment (`random_code_assignment`) | data | label-code prior vs slot prior |
| Randomized fixed-width ids (`randomized_ids`) | data | id order leaking position |
| Candidate-wise tree mask with shared position ids (`attention_spec(..., "cand_tree")`) | architecture | removes order from candidate states, so no loss is needed for candidate-side bias; slot-side bias on the final read remains |

Train with the same battery held out. A fix counts only if it passes the gates on cells not used for tuning.

## 5. What was verified

- `python -m pytest tests/test_position_bias.py tests/test_lmhead_readout.py`: 97 passed (42 new + 55 existing). Toy scorers (invariant, slot-0, recency, constant, noisy invariant) must land on PASS/FAIL as designed.
- Mutation check: replacing `slot_of` with identity, forcing `_status` to PASS, and zeroing the flip counter each fail the suite.
- `position_bias_probe --selftest`: invariant PASS, first-slot FAIL.
- `未验证`: `position_bias_probe --run` (model scoring), the `cand_tree` torch forward, and the additive-mask path. Reason: no torch/GPU here. An eager-attention bool mask adds +1 instead of masking; the forward passes an additive bias (heads-up from the architecture-gate session). `lmhead_pilot.forward_tree` still passes a bool mask and is unchanged here; its eager-attention behaviour is `未确认`.

## 6. Cost of the battery (from `--dry-run`)

At n=100, 24 orders: one-forward arms need 2,400 forwards per K; native needs 100 x 4 orders x K forwards (204,800 at K=512), so native gets only 4 orders (`NATIVE_RUNS`). K=255-512 prompts may hit memory in the T x T mask; cells record `oom` or `refused`, never truncate.

## 7. Open / coordination

- GPU host and time budget: need the operator's designation (`machines.md` absent).
- Latency/architecture sessions: `list_score_cand_tree` cost is in `lmhead_readout.cost_model`; unified-interface session should reuse its `TreeInputs.attention_bias` once merged.
- Scale gap: the existing pilot has no K>6 order data, so there is no evidence yet for K256.

## 8. Real-checkpoint run (2026-12-19, dedicated GPU host, bf16, code `ed1fef1`)

Pinned checkpoints: `Qwen/Qwen3-Reranker-0.6B` retained head and the `Qwen/Qwen3-0.6B-Base` head swap, local snapshot, no training. Four concurrent jobs on four GPUs, 55 min wall budget each; artifacts in `results/position_bias/rbh_run/`. Distractors for K>natural are other JevBench choice options plus the dev-800 option pool, used here only as candidate text for a position diagnostic, not as train or eval data. Item counts are per cell; `budget` means the wall budget ended the cell early.

### What ran and what did not

- `已完成` natural K (n=100), K=8, K=32 for 8 arms on the retained head; natural K, 8, 32 for 7 arms on the base head; K=128 native and panel2 (n=100); K=256 for 6 arms (n=40, 18 orders); K=512 native (n=100).
- `跳过`/`失败`: **K=2** (item growth cannot shrink 5-option items; the sweep needs nested subsets, not built). **K=64** only native finished (69 items, budget). **K=128** only native and panel2 (the first job was stopped at K=128 to free GPU time for K=256). **K=512 hard distractors**: panel2 refused (the tokenizer has 304 single-token codes), tree reached 11 items, the rest hit the budget. **Content-null prior and its code-shuffle decomposition: not obtained**; the base-head job crashed in `null_items` (candidate pool too small for the requested count) before writing a final file. **hard vs random distractors: hard only attempted at K=512, no result**. **Long candidates: not run.** The pairwise arm ran only on the retained head at natural K, 8, 32.
- K=256 cells have n=40, below the 100-item floor, so they are `INSUFFICIENT` by rule. Their numbers are evidence, not a gate result.
- Natural-K cells are `INSUFFICIENT` because the battery does not saturate K=3 items (5 of 6 orders); fix is to enumerate all orders for K<=4 (`未开始`).

### Result

Every arm fails the hard gates at every K>=8 cell with n=100 and >=23 orders, so the gate verdict for every arm is **STOP** (`已验证` by the pre-registered rule, retained head, K=8 and K=32). Gate G1 (flip <= 0.10) fails everywhere except the native control. Section 5's pre-registered thresholds were not changed after seeing these numbers.

| head | K | arm | status | acc | chance | flip | slot TV | bias SD | primacy | gold rank | gate (hard fails) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | natural | list_score_cand_tree | ok 100it/5runs | 0.167 | 0.238 | 0.197 | 0.014 | 0.05 | +0.01 | 1.9 | INSUFFICIENT (G1,G5,G6) |
| base | natural | list_score_chain | ok 100it/5runs | 0.292 | 0.238 | 0.772 | 0.540 | 1.20 | +0.76 | 1.5 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G7,G6) |
| base | natural | list_score_tree | ok 100it/5runs | 0.398 | 0.238 | 0.559 | 0.104 | 0.21 | +0.12 | 1.2 | INSUFFICIENT (G1,G2,G3,G4,G5,G6) |
| base | natural | marker_causal | ok 100it/5runs | 0.437 | 0.238 | 0.562 | 0.198 | 0.74 | +0.27 | 1.1 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5) |
| base | natural | native | ok 100it/4runs | 0.530 | 0.238 | 0.000 | 0.048 | 0.04 | +0.00 | 0.8 | - |
| base | natural | panel2 | ok 100it/5runs | 0.458 | 0.238 | 0.547 | 0.072 | 0.45 | -0.07 | 1.1 | INSUFFICIENT (G1,G2,G2b,G4) |
| base | natural | panel2_codeshuf | ok 100it/5runs | 0.372 | 0.238 | 0.659 | 0.067 | 0.26 | -0.14 | 1.3 | INSUFFICIENT (G1,G2,G2b,G4,G6) |
| base | 8 | list_score_cand_tree | ok 100it/23runs | 0.107 | 0.125 | 0.211 | 0.021 | 0.03 | -0.01 | 4.0 | FAIL (G1,G6) |
| base | 8 | list_score_chain | ok 100it/23runs | 0.175 | 0.125 | 0.856 | 0.556 | 1.36 | +0.62 | 2.9 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 8 | list_score_tree | ok 100it/23runs | 0.246 | 0.125 | 0.735 | 0.147 | 0.30 | +0.18 | 2.6 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 8 | marker_causal | ok 100it/23runs | 0.377 | 0.125 | 0.674 | 0.262 | 0.46 | +0.41 | 1.7 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 8 | native | ok 100it/4runs | 0.510 | 0.125 | 0.000 | 0.142 | 0.36 | -0.00 | 0.8 | - |
| base | 8 | panel2 | ok 100it/23runs | 0.296 | 0.125 | 0.713 | 0.277 | 0.97 | +0.16 | 2.4 | FAIL (G1,G2,G2b,G3,G4,G5,G8,G6) |
| base | 8 | panel2_codeshuf | ok 100it/23runs | 0.275 | 0.125 | 0.781 | 0.029 | 0.10 | -0.08 | 2.6 | FAIL (G1,G2,G5,G6) |
| base | 32 | list_score_cand_tree | ok 100it/24runs | 0.006 | 0.031 | 0.270 | 0.022 | 0.02 | -0.01 | 19.9 | FAIL (G1,G6) |
| base | 32 | list_score_chain | ok 100it/24runs | 0.066 | 0.031 | 0.961 | 0.436 | 0.28 | +0.37 | 12.2 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 32 | list_score_tree | ok 100it/24runs | 0.064 | 0.031 | 0.934 | 0.298 | 0.34 | +0.27 | 16.0 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 32 | marker_causal | ok 100it/24runs | 0.248 | 0.031 | 0.831 | 0.300 | 0.55 | +0.47 | 6.1 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 32 | native | ok 100it/4runs | 0.530 | 0.031 | 0.010 | 0.412 | 0.51 | -0.16 | 0.9 | - |
| base | 32 | panel2 | ok 100it/24runs | 0.102 | 0.031 | 0.934 | 0.479 | 0.92 | +0.14 | 11.0 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| base | 32 | panel2_codeshuf | ok 100it/24runs | 0.060 | 0.031 | 0.960 | 0.056 | 0.10 | -0.03 | 13.9 | FAIL (G1,G5,G6) |
| retained | natural | list_score_cand_tree | ok 100it/5runs | 0.167 | 0.238 | 0.177 | 0.015 | 0.03 | +0.01 | 1.9 | INSUFFICIENT (G1,G6) |
| retained | natural | list_score_chain | ok 100it/5runs | 0.282 | 0.238 | 0.766 | 0.510 | 1.15 | +0.71 | 1.5 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G7,G8,G6) |
| retained | natural | list_score_tree | ok 100it/5runs | 0.392 | 0.238 | 0.564 | 0.116 | 0.25 | +0.13 | 1.2 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G6) |
| retained | natural | marker_causal | ok 100it/5runs | 0.437 | 0.238 | 0.556 | 0.150 | 0.63 | +0.17 | 1.1 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5) |
| retained | natural | native | ok 100it/4runs | 0.510 | 0.238 | 0.000 | 0.050 | 0.04 | +0.01 | 0.8 | - |
| retained | natural | pairwise | ok 100it/5runs | 0.494 | 0.238 | 0.497 | 0.138 | 0.30 | +0.15 | 1.0 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5) |
| retained | natural | panel2 | ok 100it/5runs | 0.465 | 0.238 | 0.543 | 0.112 | 0.40 | -0.14 | 1.1 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5) |
| retained | natural | panel2_codeshuf | ok 100it/5runs | 0.365 | 0.238 | 0.665 | 0.063 | 0.26 | -0.13 | 1.3 | INSUFFICIENT (G1,G2,G2b,G4,G6) |
| retained | 2 | list_score_cand_tree | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | list_score_chain | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | list_score_tree | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | marker_causal | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | native | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | pairwise | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | panel2 | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 2 | panel2_codeshuf | pool_exhausted: k=2 is smaller than the 5 base c |  |  |  |  |  |  |  |  |
| retained | 8 | list_score_cand_tree | ok 100it/23runs | 0.113 | 0.125 | 0.207 | 0.019 | 0.03 | -0.00 | 4.0 | FAIL (G1,G6) |
| retained | 8 | list_score_chain | ok 100it/23runs | 0.179 | 0.125 | 0.853 | 0.547 | 1.33 | +0.61 | 2.9 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 8 | list_score_tree | ok 100it/23runs | 0.252 | 0.125 | 0.719 | 0.138 | 0.34 | +0.18 | 2.5 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 8 | marker_causal | ok 100it/23runs | 0.382 | 0.125 | 0.660 | 0.182 | 0.24 | +0.26 | 1.6 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 8 | native | ok 100it/4runs | 0.510 | 0.125 | 0.000 | 0.147 | 0.36 | -0.02 | 0.8 | - |
| retained | 8 | pairwise | ok 100it/23runs | 0.377 | 0.125 | 0.624 | 0.198 | 0.41 | +0.24 | 2.3 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 8 | panel2 | ok 100it/23runs | 0.297 | 0.125 | 0.721 | 0.283 | 0.99 | +0.09 | 2.5 | FAIL (G1,G2,G2b,G3,G4,G5,G8,G6) |
| retained | 8 | panel2_codeshuf | ok 100it/23runs | 0.281 | 0.125 | 0.784 | 0.037 | 0.09 | -0.09 | 2.7 | FAIL (G1,G2,G5,G6) |
| retained | 32 | list_score_cand_tree | ok 100it/24runs | 0.011 | 0.031 | 0.264 | 0.026 | 0.02 | -0.00 | 19.6 | FAIL (G1,G6) |
| retained | 32 | list_score_chain | ok 100it/24runs | 0.072 | 0.031 | 0.958 | 0.362 | 0.16 | +0.31 | 12.1 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 32 | list_score_tree | ok 100it/24runs | 0.071 | 0.031 | 0.931 | 0.284 | 0.33 | +0.27 | 15.3 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 32 | marker_causal | ok 100it/24runs | 0.250 | 0.031 | 0.823 | 0.275 | 0.67 | +0.33 | 6.2 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 32 | native | ok 100it/4runs | 0.512 | 0.031 | 0.005 | 0.407 | 0.52 | -0.14 | 0.9 | - |
| retained | 32 | pairwise | ok 100it/24runs | 0.092 | 0.031 | 0.938 | 0.292 | 0.40 | +0.45 | 15.3 | FAIL (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 32 | panel2 | ok 100it/24runs | 0.104 | 0.031 | 0.930 | 0.422 | 1.01 | +0.07 | 11.1 | FAIL (G1,G2,G3,G4,G5,G6) |
| retained | 32 | panel2_codeshuf | ok 100it/24runs | 0.064 | 0.031 | 0.962 | 0.040 | 0.09 | -0.02 | 14.0 | FAIL (G1,G5,G6) |
| retained | 64 | list_score_cand_tree | budget |  |  |  |  |  |  |  |  |
| retained | 64 | list_score_chain | budget |  |  |  |  |  |  |  |  |
| retained | 64 | list_score_tree | budget |  |  |  |  |  |  |  |  |
| retained | 64 | marker_causal | budget |  |  |  |  |  |  |  |  |
| retained | 64 | native | budget 69it/4runs | 0.583 | 0.016 | 0.017 | 0.370 | 0.19 | -0.12 | 0.9 | - |
| retained | 64 | pairwise | budget |  |  |  |  |  |  |  |  |
| retained | 64 | panel2 | budget |  |  |  |  |  |  |  |  |
| retained | 64 | panel2_codeshuf | budget |  |  |  |  |  |  |  |  |
| retained | 128 | native | ok 100it/4runs | 0.490 | 0.008 | 0.000 | 0.410 | 0.12 | -0.12 | 1.3 | - |
| retained | 128 | panel2 | ok 100it/24runs | 0.068 | 0.008 | 0.978 | 0.548 | 1.32 | +0.13 | 57.1 | FAIL (G1,G2,G2b,G3,G4,G5,G8,G6) |
| retained | 256 | list_score_cand_tree | ok 40it/18runs | 0.032 | 0.004 | 0.441 | 0.031 | 0.04 | +0.06 | 95.2 | INSUFFICIENT (G1,G2,G6) |
| retained | 256 | list_score_cand_tree | budget |  |  |  |  |  |  |  |  |
| retained | 256 | list_score_chain | ok 40it/18runs | 0.028 | 0.004 | 0.989 | 0.347 | 0.71 | +0.13 | 126.9 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 256 | list_score_chain | budget |  |  |  |  |  |  |  |  |
| retained | 256 | list_score_tree | ok 40it/18runs | 0.032 | 0.004 | 0.977 | 0.403 | 0.25 | +0.20 | 131.1 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 256 | list_score_tree | budget |  |  |  |  |  |  |  |  |
| retained | 256 | marker_causal | ok 40it/18runs | 0.110 | 0.004 | 0.934 | 0.285 | 1.55 | +0.21 | 75.8 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 256 | marker_causal | budget |  |  |  |  |  |  |  |  |
| retained | 256 | native | ok 40it/4runs | 0.450 | 0.004 | 0.037 | 0.450 | 0.09 | -0.12 | 1.8 | - |
| retained | 256 | native | budget |  |  |  |  |  |  |  |  |
| retained | 256 | panel2 | ok 40it/18runs | 0.054 | 0.004 | 0.993 | 0.688 | 1.57 | +0.43 | 105.5 | INSUFFICIENT (G1,G2,G2b,G3,G4,G5,G6) |
| retained | 256 | panel2 | budget |  |  |  |  |  |  |  |  |
| retained | 512 | list_score_cand_tree | budget |  |  |  |  |  |  |  |  |
| retained | 512 | list_score_chain | budget |  |  |  |  |  |  |  |  |
| retained | 512 | list_score_tree | budget 11it/24runs | 0.057 | 0.002 | 0.945 | 0.205 | 0.09 | +0.10 | 193.1 | - |
| retained | 512 | marker_causal | budget |  |  |  |  |  |  |  |  |
| retained | 512 | native | ok 100it/4runs | 0.455 | 0.002 | 0.010 | 0.465 | 0.16 | -0.08 | 2.5 | - |
| retained | 512 | panel2 | refused: tokenizer offers only 304 single-token  |  |  |  |  |  |  |  |  |


(`gate` shows the status and the hard gates that FAIL; `-` is the native control, which is not gated. Chance is the mean of 1/K.)

### Readings

1. **Position-driven top-1 flips are large for every LM-head arm and grow with K.** At K=256 (n=40): panel2 flip 0.99, tree 0.98, chain 0.99, marker_causal 0.93. Accuracy is 0.03-0.11 against a chance of 0.004 and a native control of 0.45.
2. **The native control is order-stable and strong.** Flip 0.00-0.04 (batch-padding noise only), accuracy 0.45-0.58 up to K=512. The LM-head arms lose 0.4 or more of accuracy against it once K>=32, so at K>=32 the failure is mostly discrimination, not only position.
3. **Slot prior, not label prior.** `panel2_codeshuf` (codes decoupled from slots) has slot TV 0.03-0.06 versus 0.28-0.48 for position-coded panel2 at K=8/32, yet flips just as often (0.78-0.96) and is no more accurate. Removing the slot-to-code coupling removes the concentrated slot histogram but not the instability. The null-content control that would separate attention prior from label prior directly did not complete.
4. **The causal chain is the most position-driven** (slot TV 0.35-0.56, primacy gap +0.31 to +0.76) and tree isolation of slots only partly helps (TV 0.14-0.30).
5. **`list_score_cand_tree` is order-equivariant but unusable zero-shot.** fp32 check (K=8, n=50, 16 orders, `pb_fp32.json`): flip **0.000**, so the construction is exact; the 0.2-0.44 flips in bf16 are numerical noise on near-tied scores. Accuracy is at or below chance (0.11-0.17 at K=8) and gold rank is about 4 of 8: the frozen checkpoint was never trained under that mask. Invariance without discrimination fails G6, as designed. The fp32 tree control flips 0.74, so the difference is the mask, not the precision.
6. **K=512 cannot use panel-2 codes** with this tokenizer (304 single-token codes), independent of position bias.

### Caveats

- Distractors from other items can be trivially easy, which flatters native and does not bound LM-head difficulty; `hard` distractors at K<=256 were not run.
- 0.6B frozen zero-shot only. Nothing here says a trained arm fails; it says the frozen arms do and sets the gates a trained arm must pass.
- bf16 throughout except the fp32 check; K=256 used 40 items and 18 orders.
- `lmhead_pilot.forward_tree` still passes a bool mask; whether `list_score_tree` numbers are affected under eager attention is `未确认` (SDPA is the default here).

### Next (`未开始`)

Enumerate all orders for K<=4; K=2 via nested subsets; rerun K=64/128/255/256 at n=100 with hard and long candidates; fix the null-item pool and rerun the prior decomposition; train a candidate-wise tree-mask arm with balanced slots and the consistency loss, and gate it with this same battery.

## 9. Trained arms, smoke only (V3 rows, producer gate only)

**Status:** `已完成` for the 4 arms x K=8/32/64/256 cells below; every number is **smoke**. The 477 four-option V3 choice rows passed only the producer's own gate (`accepted: false`, empty `checks`); the independent leakage report does not exist, so the loader forced smoke mode (`leakage_gate: UNVERIFIED`). Do not quote these as a result. Code `11c81c2`, local only. Artifacts: `results/position_bias/trained_smoke_v3/<arm>/{result.json,train_log.jsonl,gate_k*.json}`; the LoRA adapters are on the GPU host only (5.3 MB each, not committed).

**Setup.** Qwen3-Reranker-0.6B retained head; LoRA rank 16, alpha 32, last 8 blocks, q/k/v/o; 200 steps x 4 items, lr 1e-4, seed 42; same plan for every arm (`plan_sha256` `c7d91d5e4fad…` in each `result.json`). Per item: K in {8,16,32,64}, half hard and half random distractors, two orders (one with gold at a balanced random slot), loss = symmetric CE + 0.5 x generalised JS. Split by cluster; 16 producer-dev rows are test-only. Gate: n=100 items, 6 random orders + battery, native control on the same items, bf16.

| arm | K | acc [95% CI] | native acc | top-1 flip | slot TV | primacy gap | hard gates failed |
|---|---|---|---|---|---|---|---|
| cand_tree | 8 | .198 [.138, .271] | .370 | .166 | .045 | -.010 | G1, G6 |
| cand_tree | 32 | .191 [.129, .248] | .352 | .204 | .074 | -.014 | G1, G6 |
| cand_tree | 64 | .265 [.189, .355] | .343 | .163 | .049 | +.010 | G1 |
| cand_tree | 256 | .264 [.188, .350] | .295 | .199 | .082 | +.013 | G1 |
| panel2 | 8 / 32 / 64 / 256 | .345 / .282 / .199 / .084 | .36 / .35 / .34 / .29 | .56 / .64 / .83 / .97 | .10 / .09 / .15 / .74 | -.10 / -.10 / -.08 / +.40 | 7 to 11 each |
| chain | 8 / 32 / 64 / 256 | .225 / .236 / .233 / .186 | .37 / .37 / .35 / .32 | .73 / .68 / .74 / .82 | .18 / .12 / .10 / .14 | -.18 / -.25 / -.24 / -.20 | 9 to 10 each |
| marker_causal | 8 / 32 / 64 / 256 | .297 / .298 / .278 / .265 | .36 / .36 / .35 / .32 | .61 / .61 / .60 / .62 | .07 / .09 / .06 / .15 | -.04 / -.18 / -.18 / -.20 | 4 to 9 each |

**Readings (smoke, n=100 per cell).**
1. Training did not make the causal arms order-robust: chain, panel2 and marker flip the top-1 in 56-97% of order pairs at every K, all above the 0.10 gate.
2. cand_tree is the only arm with flip near the gate (0.16-0.20) and the only one with flat slot histograms and no primacy gap. Its earlier fp32 check gave flip 0.000, so the remaining flip is probably bf16 noise on near-tied scores; that is `未验证` for the trained adapter (no fp32 rerun yet).
3. cand_tree accuracy is below native at K=8 and K=32 (vacuity gate fails) and within the CI of native at K=64 and K=256. Chain and marker accuracy sit below native at every K.
4. Panel2 at K=256 collapses (acc .084, slot TV .74), the same as the frozen arm.
5. The chain and marker primacy gaps are negative: gold is less often ranked first when it is displayed first. Reading that as a position effect is `未确认`; with 4 base options and easy distractors it may also reflect the training mix.

**Not established.** Nothing here supports a K=256 GO or STOP verdict for any trained arm: the data are four-option items with easy distractors, 200 steps, one seed, and the manifest is unverified. A real run needs a larger batch that passes the independent leakage gate, 2+ seeds, an fp32 cand_tree rerun, and the content-null prior decomposition.

## 10. Trained arms on the leakage-gated V3 choice rows, two seeds (small-n)

**Status:** `已完成` for 4 arms x 2 seeds x K=8/32/64/256. Data: the 435 four-option choice rows of production's `train.independently_gated.jsonl` plus 13 dev choice rows (flat rows digest `d1244b21de4ce93e…`). Eval's V3-only leakage report (`report_sha256 b67f9e6a…`, file sha `8661408b…`) verifies against these files with eval's `verify_report` (`已验证` locally, bound on `train_file_sha256` and `dev_file_sha256`; a tampered copy is refused). The runs themselves started under a `--smoke` manifest, so the run JSONs say `smoke: true`; the rows digest is the same one later verified. **Scope of the pass: leakage only.** Generator terms and licences are unconfirmed, and the test split shares the producer's generators and templates (so "leakage-gated, producer-shared-source"). Code `d309efd` for training; loader fixes in `c4127d8`. Artifacts: `results/position_bias/trained_gated_v3/s{42,43}/<arm>/`.

**Setup.** As section 9 (LoRA rank 16 on the last 8 blocks, 200 steps, symmetric CE + 0.5 JS, same plan per seed). Gate: n=100 items per cell drawn from a 139-row holdout (126 cluster-split rows plus the 13 dev rows; the first 100 in file order are used, none of them dev rows; corrected in note 317a), bf16, native control on the same items. Seeds 42 and 43 differ in plan and LoRA init.

| arm | K | acc s42 / s43 | native acc | top-1 flip s42 / s43 | slot TV s42 / s43 | hard gates failed |
|---|---|---|---|---|---|---|
| cand_tree | 8 | .204 / .209 | .40 | .14 / .16 | .035 / .038 | 2 / 3 |
| cand_tree | 32 | .211 / .201 | .37 | .22 / .16 | .054 / .059 | 3 / 2 |
| cand_tree | 64 | .223 / .228 | .38 | .18 / .18 | .051 / .059 | 2 / 2 |
| cand_tree | 256 | .223 / .274 | .33 | .27 / .26 | .071 / .071 | 2 / 1 |
| panel2 | 8 | .343 / .348 | .39 | .55 / .54 | .12 / .11 | 4 / 5 |
| panel2 | 32 | .284 / .281 | .37 | .66 / .68 | .09 / .08 | 4 / 4 |
| panel2 | 64 | .191 / .199 | .36 | .84 / .84 | .19 / .18 | 6 / 7 |
| panel2 | 256 | .093 / .086 | .34 | .96 / .97 | .73 / .72 | 8 / 8 |
| chain | 8 / 32 / 64 / 256 | .236 / .242 / .239 / .190 (s42) | .41 / .39 / .37 / .35 | .73 / .69 / .75 / .82 | .17 / .15 / .14 / .18 | 7 each |
| marker_causal | 8 / 32 / 64 / 256 | .329 / .296 / .267 / .281 (s42) | .40 / .39 / .37 / .34 | .63 / .60 / .60 / .60 | .09 / .10 / .08 / .14 | 2 to 6 |

(Seed 43 for chain and marker_causal agrees with seed 42 to within about .03 accuracy and .06 flip; see the artifact files.)

**Readings.**
1. The two seeds agree closely, so the section 9 picture is not a one-seed accident: causal arms (panel2, chain, marker) stay at flip 0.55-0.97 at every K, far above the 0.10 gate; panel2 collapses at K=256 (acc about .09, slot TV .72).
2. cand_tree has the flattest slots (TV below .08) and the lowest flip (0.14-0.27), but it fails G1 at every K and its flip grows with K. Its fp32 equivariance was shown for the frozen model (note 317 section 8), not for these adapters (`未验证`); a bf16 near-tie origin for the remaining flip is a hypothesis.
3. No trained arm reaches native accuracy at any K (native .33-.41 on the same items). cand_tree at K=256 (.22-.27 vs native .33) is closest in relative terms.
4. These are n=100 cells on four-option items with easy distractors; they support no K=256 GO or STOP verdict and no ranking between arms beyond "causal arms flip heavily, cand_tree much less".

**Still open.** Independent dev pool (none exists), fp32 rerun of the cand_tree adapters, seed 44, longer training, harder and longer distractors, the content-null prior decomposition, and a non-synthetic K>=8 training batch from the intake pipeline.
