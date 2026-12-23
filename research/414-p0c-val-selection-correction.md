> **INVALIDATED (2026-12-23): representation mismatch.** Val-only checkpoint
> selection is necessary but does not repair the causal arms: their training
> cache is Panel-2 option-end states while the evaluator reads `tree` slot
> states. The isolated arms use `cand_tree` slot states in both paths and
> match. See `research/417-p0c-representation-mismatch-invalidation.md`. The
> factorial contrasts and the causal counts below are invalid for inference;
> the isolated counts are descriptive only. Raw artifacts are preserved.

# P0-C correction: val-only checkpoint selection and corrected evaluation

**Date:** 2026-12-22 | **Branch:** experiment/rq2-isolated-set-head
**Supersedes:** `research/413-*` for inference. Original 413 and its artifacts are
preserved unchanged, but are marked **INVALID for test-selected inference**.

## What was wrong
Supervisor review caught an actual evaluation leak, not a prose issue:
`p0c_train.py` (old revision) set `ev = load_groups(cache, "test")` and chose
`best` by minimum `ev_m["nll"]` (lines 56, 85-87), then reported the same test
split (line 90). All 8 original head fits selected on test NLL.

## Fix and re-run
- `p0c_train.py` now takes `--selection-split val` (default) and
  `--final-split test`. Best state uses val NLL only; the test split is read
  once after selection. New checkpoint/JSON record both splits and
  `selection_nll`.
- All 8 fits re-ran on the same cached states with identical optimizer/budget
  and seeds, on remote CPU (GPU2/3 were free; GPU0/1 belonged to another owner).
  No architecture or data change.
- 7/8 val-selected epochs match the invalid test-selected epochs. The only
  change is `isolated_set_s42`: epoch 2 -> 3. Its test accuracy is unchanged
  (0.294964). See `results/p0c_isolated_set/valselect/epoch_comparison.json`.
- Corrected frozen-checkpoint evaluation ran on GPU2/3 only: seed42 on GPU2,
  seed43 on GPU3. PIDs 3393347/3393346 (hard), 3410285/3410286 (random).
  Logs and raw per-item outputs are in `valselect/`; original `runs/` and
  `full_equiv_eval*.json` are untouched.

## Corrected results (test n=139, group-split; val-selected)

| K | distractors | causal scalar s42/s43 | causal set s42/s43 | isolated scalar s42/s43 | isolated set s42/s43 |
|---|---|---|---|---|---|
| native | n/a | 0.209 / 0.317 | 0.259 / 0.230 | 0.288 / 0.288 | 0.295 / 0.302 |
| 32 | hard | 0.014 / 0.115 | 0.108 / 0.058 | 0.014 / 0.000 | 0.022 / 0.000 |
| 32 | random | 0.007 / 0.129 | 0.079 / 0.108 | 0.000 / 0.022 | 0.007 / 0.000 |
| 256 | hard | 0.007 / 0.043 | 0.050 / 0.014 | 0.000 / 0.007 | 0.000 / 0.000 |
| 256 | random | 0.007 / 0.101 | 0.058 / 0.014 | 0.000 / 0.036 | 0.000 / 0.029 |

Hard distractors come from the train pool via `position_bias.rank_distractors`
(lexical similarity to gold), not random sampling. High-K accuracy is
near-chance for all arms and is diagnostic only. Paired item bootstrap (2000)
is stored per contrast in each JSON; per-item ids/predictions are raw.

## Verification
- **Identity/order:** independent script `verify_per_item.py` checks all 139 ids
  unique and equal to the test partition, gold matches source rows, every arm
  prediction is in range, native K=4 and K=32/256 exactly. Recomputed
  bootstrap CIs match the evaluator's contrasts.
- **Candidate isolation:** candidate state equals the state from a head +
  that-candidate-only forward under local positions (maxdiff 0.0, exact) for
  the checked case; slots see head + self only and judge starts after the
  longest candidate.
- **fp32:** permutation aligned-state maxdiff 6.4e-5 to 1.3e-4 on checked
  items (near-tie/numeric tolerance), not bit exact.
- **bf16:** not permutation bit-exact. Max abs diff 1.5-2.5 on states with
  mean abs ~2.2 (max 66); same-call repeat is exact. The difference is
  consistent with shape-dependent bf16 kernels rather than semantic leakage;
  fp32 is near-equivariant. Report bf16 as tolerance-bound, not exact.
- **Cache parity:** cached isolated states equal fresh bf16 extraction exactly
  (`maxdiff 0.0`, `torch.equal=True`).
- **Near-chance high K:** all K32/256 accuracies are 0.000-0.129; treat as
  diagnostic, not evidence of learning.
- **Conclusion unchanged but narrowed:** isolated states improve order
  robustness; no accuracy gain is established by paired CIs. Test-selected
  413 numbers must not be cited; use this note's val-selected artifacts.

## Artifacts
`results/p0c_isolated_set/valselect/` (4 eval JSONs with per-item + paired CIs,
`epoch_comparison.json`, `parity_check.json`, `fp32_perm_parity.json`, logs);
remote checkpoints `valselect/runs/`, logs `valselect/logs/`.
