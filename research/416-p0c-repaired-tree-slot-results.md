# P0-C repaired results: causal tree-slot states, val-only fits

**Date:** 2026-12-23 | **Branch:** experiment/rq2-isolated-set-head
**Corrects:** `research/415` (invalidated causal arms); preserves `research/413`,
`research/414`, `results/p0c_isolated_set/valselect/` unchanged as invalid
evidence.

## What changed

The causal cache was rebuilt from `layout_list_score(..., "tree")` slot states
with the fixed `extract_p0c_states.py --mask tree` (shared extractor, commit
`e98d3740`), not from the old Panel-2 option-end cache. Only the four causal
heads were re-fit, with `--selection-split val --final-split test` and the same
optimizer/budget/seeds. Isolated caches and heads are untouched.

- Rows: `rows_split4.jsonl` sha256 `5bf8ed0d...`, 448 rows / 263 train /
  46 val / 139 test, 0 mixed groups.
- New cache: `cache3/tree/states.pt` (448 items) and `cache3/tree/npz/`.
- New causal checkpoints/logs: `repair/runs/`, `repair/train_logs/`.
- New eval: `repair/eval_s{42,43}_{random,hard}.json`.
- Remote PIDs: tree extraction 633566 (GPU2); parity 641810 (GPU3); causal
  fits 643473-643476 (GPU2/3); evals 650172-650175 (GPU2/3). All rc=0.

## Verification

- Tree cache vs tree eval states: exact (`maxdiff 0.0`, `torch.equal=True`) on
  the checked test items; the old Panel-2 cache differs by 47.75-84.125.
  Isolated cache vs isolated eval states also exact (`cand_exact=True`).
  `repair/tree_cache_parity.json`.
- Regression check: isolated-arm metrics in all 4 repaired evals equal the old
  `valselect` metrics exactly (accuracy, top-1 agreement, NLL, Brier).
- `repair/verify_per_item.py` independently recomputes ids, gold, K,
  prediction ranges, every accuracy and every paired 2,000-resample CI from
  the raw per-item rows: all match (max abs diff 0.0).
- 139 unique test ids per file; predictions in range; native K=4, K=32/256
  exact.

## Corrected results (test n=139, val-selected, tree causal states)

| K | distractors | causal scalar s42/s43 | causal set s42/s43 | isolated scalar s42/s43 | isolated set s42/s43 |
|---|---|---|---|---|---|
| native | n/a | 0.388 / 0.424 | 0.460 / 0.446 | 0.288 / 0.288 | 0.295 / 0.302 |
| 32 | hard | 0.007 / 0.050 | 0.079 / 0.058 | 0.014 / 0.000 | 0.022 / 0.000 |
| 32 | random | 0.022 / 0.094 | 0.079 / 0.072 | 0.000 / 0.022 | 0.007 / 0.000 |
| 256 | hard | 0.007 / 0.029 | 0.029 / 0.014 | 0.000 / 0.007 | 0.000 / 0.000 |
| 256 | random | 0.007 / 0.043 | 0.072 / 0.029 | 0.000 / 0.036 | 0.000 / 0.029 |

Order agreement (top-1 over canonical/reverse/random):
- Native: causal 0.50-0.53; isolated 0.62-0.71.
- K=32: causal 0.04-0.18; isolated 0.35-0.51.
- K=256: causal 0.007-0.043; isolated 0.08-0.21.

## Reading

The earlier "isolated states improve order robustness" observation survives, but
the accuracy direction reverses: with matching tree-slot causal states, the
causal arms are more accurate at native K, not less. Native causal-minus-
isolated paired deltas are +0.09 to +0.17; several CIs exclude 0. At K=32/256
accuracy is low (0 to 0.0935) but not uniformly at chance: chance is 0.03125
at K=32 and 0.00390625 at K=256, and some cells are 2-18x chance. Those
cells are diagnostic only.

The factorial therefore does not show an isolated-state accuracy advantage.
Its valid signal is a trade-off: candidate isolation improves permutation
robustness while causal candidate states retain more decision signal at native
K. This is exploratory V2-derived evidence only, not a formal contamination
claim or a Noul/Score result. The earlier val-selected causal numbers in
`research/414` must not be cited as causal baselines.

## Artifacts

`results/p0c_isolated_set/repair/` (4 eval JSONs with per-item + paired CIs,
`tree_cache_parity.json`, train/eval logs, independent verifier). Remote
checkpoints `repair/runs/`; old `valselect/` and `cache2/` untouched.
