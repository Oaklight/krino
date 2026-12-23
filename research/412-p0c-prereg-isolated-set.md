# P0-C Prereg: candidate-isolated states × scalar vs set head (2x2)

> **Status update (2026-12-23):** the causal cell was never run on the
> registered `tree` slot states. The implemented causal cache used
> `extract_panel2_states.py` (Panel-2 option-end states) while the evaluator
> used `tree` slot states, so the 2x2 is INVALIDATED for the registered
> contrast. See `research/416-p0c-representation-mismatch-invalidation.md`.
> The isolated arms match and are descriptive only. Repair requires a matched
> `tree` state extraction and is `未开始`.

**Date:** 2026-12-22 | **Branch:** experiment/rq2-isolated-set-head | **Status:** preregistered, CPU tests pending, GPU pending round4 release
**Owner:** isolated-set lane (GPU 2-3 only after round4 complete)

## Hypothesis
Historical SetHead was equivariant but inputs were not (causal option states). Isolating candidate states (cand_tree local positions + attention) should make end-to-end logits equivariant up to bf16 ties; set interaction may then help vs scalar readout.

## Design
2x2 = {causal states, isolated states} × {scalar head, set head}. All use same frozen backbone Qwen (same revision as note 326/338), same Tree machinery via model/evaluation/position_bias.attention_spec and model/src/set_head.py.

- **Isolated states:** cand_tree mask: candidates see head+self only, same start pos = head_len, judge after max cand len. Causal states: tree mask (causal among candidates).
- **Scalar head:** shared linear W: (B,K,H)-> (B,K) dot, then softmax over valid.
- **Set head:** existing SetHead width 192/2 layers/4 heads/FFN384 (note 41).

Frozen backbone; only heads train. 4 cells total.

## Data (V2 exploratory only, no contamination claim)
- **Train/val:** V2 train split rows (canonical flat rows sha a884281...), Choice only. Split 90/10 by item group (leakage groups co-located). Held-apart diagnostic Choice rows (dev_800-equivalent distinct items) NEVER for fitting/tuning.
- **Eval:** native K + K=32/256 hard-distractor battery on diagnostic rows only, matched balanced permutations (canonical/reverse/bal/random). Noul/Score not widened.
- **IDs/roles recorded** in manifest with hf.lock-style digests + teacher_probs namespacing.

## Matched budget
Same optimizer (AdamW 1e-3, wd 0.01), batch 64, epochs chosen by val NLL, same item exposure (tokens) across 4 cells, seeds 44/45. Report actual steps/tokens/wall_s.

## Tests (CPU, before GPU)
- Permutation equivariance: permuted aligned logits equal (fp32 exact, bf16 tie-tolerant), masks/padding/variable K&length.
- Same-layout cached vs runner parity, fp32/bf16 tie cases.

## Metrics
Per-item accuracy, flip/TV/primacy, raw NLL/Brier, margins, p50/p95, peak VRAM; paired bootstrap CIs.

## Stop rule
If isolated+set not better than isolated+scalar and scalar-isolated not better than causal-baseline (within CI), stop without widening architecture.

## Artifacts
PID, logs, checkpoints, raw per-item JSONL, paired CIs; no claim files.
