# Unified architecture interface (pre-requisites for scaling)

Status: code and CPU tests `已验证` on a tiny random Qwen3 (torch 2.16 CPU, transformers 5.27.1). No GPU job, no training, no real checkpoint was run. Accuracy, K=256 training memory and wall time on real hardware are `未验证`. Full GPU training waits for approval and the stage-68 preregistered gates.

## What was built

| module | role |
|---|---|
| `model/src/unified_arch.py` (torch-free) | Declares families (`base`, `reranker`) and readouts (`pointwise`, `panel2`, `chain`, `tree`, `joint_marker`; `pairwise` is a diagnostic multistage arm). Per readout: forwards, sequences, candidate visibility, mask, vocabulary, trained-head flag, primary flag. Also `to_outputs` (choice / noul `[no, yes]` / score → one score vector → task outputs), `ContextBudgetError`, `MatchedBudget`, `build_plan` (family x readout grid), `assert_matched`, `factorial_effects`, `paired_counts`. |
| `model/src/readout_ops.py` | Hidden-state-only encode and head-row reads, tree mask (additive float), `forward_tree` and the exact `forward_tree_replicated` fallback, `ForwardGuard` (calls and sequences), `parity`. |
| `model/src/unified_runner.py` | `score_item(reader, item, readout, order)`: one entry point for the four frozen LM-head readouts, any family. Enforces the single-joint contract, no truncation, natural-order remap, exactly K finite scores. `score_joint_marker` guards the trained Decision V1 path. |
| `model/evaluation/lmhead_readout.py` | Layouts, ids, orders, remap, cost model. Imported byte-identical from `914d56c` (peer branch `experiment/0p6b-lm-head-readout`); not edited here, so the branches merge without a fork. |

Not duplicated: losses (`model/training/decision_v1_losses.py` already does hard, soft, fractional, RPS and abstain on `cand_logits`), the joint variant models (`joint_variants.py`), the exact budget arithmetic (`option_budget.py`).

## Blocking items found, and their state

| # | item | state |
|---|---|---|
| 1 | A boolean tree mask passed to a HF backbone is correct under SDPA but silently masks nothing under eager attention (eager adds the mask to the scores). Both peer branches pass a bool mask. | Fixed here: additive mask. Test with a negative control. Peers messaged. |
| 2 | `flash_attention_2` cannot take a tree mask. | `forward_tree` raises and names `forward_tree_replicated` (exact, K x prefix tokens). A cached-prefix fallback is not built. |
| 3 | No check that a "joint" readout is one forward; a batch of K pointwise rows is one call. | `ForwardGuard.require_joint`: one call and one sequence per item. Tested: K=8 pointwise batch fails. |
| 4 | Two budget exceptions (`PromptTooLong`, `OptionBudgetError`). | `ContextBudgetError` is both. The window check runs before any forward (tested). |
| 5 | v0 `JointDecisionModel` builds `[B, L, vocab]` logits and all hidden states. | Tested: the LM head runs on every position in v0 and never in `JointVariantModel`. Use the variant or `readout_ops` at large K. v0 not changed. |
| 6 | Backward at K=256. | Gradients reach head, marker rows and LoRA and are finite (CPU, tiny). Gradient checkpointing (non-reentrant) gives the same gradients as without. **Peak memory is `未验证`**: no GPU here. |
| 7 | fp32 vs bf16. | Bounded on the tiny model (kernel level and full joint readout); decisions agree. Not shown for the real 0.6B. |
| 8 | Panel-2 codes past capacity. | Unchanged: `select_single_token_codes` raises (84 shipped, 304 extended); runner never falls back. |

Mask tests were mutation-checked: letting slots see each other fails 3 tests; dropping the position-id restart fails 4.

## Visibility, as measured

* `pointwise`: sees only itself (score unchanged when another candidate changes; tested).
* `panel2`, `chain`, `tree`: the read follows the whole list, so every score moves when any candidate changes (tested).
* `joint_marker`: `[CEND_i]` sees candidates ≤ i (states before a changed candidate are bit-identical); `[DECIDE]` sees all, and the head concatenates it, so a late change reaches early scores (tested at K=256).

## Factorial use

```python
cells = build_plan(["base", "reranker"], ["pointwise", "tree", "joint_marker"], MatchedBudget(...))
assert_matched(cells)                      # names the first differing field
effects = factorial_effects(acc, "pointwise")   # family effect, interaction, readout effect
paired_counts(correct_a, correct_b)        # same-item McNemar
```

Both families share one prompt style so family is not confounded with prompt. `pairwise` needs `include_diagnostic=True` and is excluded from the primary contrast.

## Not done

* `lmhead_pilot.py` still carries its own `Reader`/`forward_tree`; switch it to `readout_ops` after both branches land.
* Pairwise runner, `cand_tree` (peer work) mask, cached-prefix tree fallback.
* Real-model parity, K=256 backward peak memory and step time, accuracy of any trained arm.
* `tests/test_marker_hybrid_cache.py::test_sequential_marker_matches_the_no_cache_readout` fails under transformers 5.27.1 (legacy `DecisionModel` path, file untouched). Unverified under the repo's pinned range.
