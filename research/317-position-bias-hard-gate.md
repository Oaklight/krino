# 317 — Position bias as a hard STOP/GO gate: battery, metrics, pre-registered thresholds, train-time controls — 2026-12-19

**Status:** harness and tests `已完成` and `已验证` offline. The GPU battery is `未开始` (`阻塞`: this host has no torch, no GPU and no `machines.md`). The numbers in section 2 come from existing 2-3-order pilot artifacts, not from the battery. Code is committed locally on `experiment/position-bias-hard-gates`, not pushed.

## 0. Answers first

1. **Is there position bias in the existing 0.6B arms?** Yes, large, on JevBench-public (231 items, K 2-6, 2-3 orders per item). Top-1 pairwise flip between orders is 0.25-0.70 across the arms in the table below, against a gate of 0.10 (section 2). Only the tree-masked list arm has near-uniform predicted slots (slot TV 0.03-0.07), and it still flips 0.25-0.51 of top-1 decisions. This is a diagnostic, not a gate result: `INSUFFICIENT` by the gate's own rule (fewer than 12 orders).
2. **Which design is order-equivariant by construction?** None of the existing arms. `list_score_tree` isolates slots from each other but candidates are still causal in list order, with position ids that depend on list order. `list_score_cand_tree` (new) gives candidates the same start position id and hides them from each other, so permuting the list permutes only tensor rows. The segment-level spec is tested for exact equivariance (`tests/test_position_bias.py`). The torch forward is `未验证`.
3. **GO or STOP for K256?** `未确认`. No K>=8 cell has run, and a missing cell is HOLD, never GO.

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
