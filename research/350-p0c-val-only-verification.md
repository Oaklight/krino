> **INVALIDATED (2026-12-23): representation mismatch.** The verified
> val-only selection and exact evaluator arithmetic do not cover the causal
> training cache. That cache is Panel-2 option-end states; the evaluator reads
> `tree` slot states. The isolated arms use `cand_tree` slot states in both
> paths and match. See `research/415-p0c-representation-mismatch-invalidation.md`.
> The 2x2 factorial is invalid for inference; isolated counts are descriptive
> only. Raw artifacts are preserved.

# 350 — P0-C val-only correction independently verified

Status: P0-C arithmetic and corrected val-only selection `已验证`; result remains
`EXPLORATORY` V2-derived, not formal. Original 413/test-selected fits preserved
and **INVALID for inference**. No GPU training; no source evidence modified.

## Verification

- `7cffd56` changes `p0c_train.py` to `--selection-split val` (default) and
  `--final-split test`; best state uses val NLL only; test is read once after
  reload. Checkpoint/JSON records both splits and `selection_nll`.
- Train logs (`valselect/train_logs`, host `valselect/logs`) show
  `selection_split=val`, val `n=46` per epoch, and final test `n=139` only
  after selection. Seed 43 logs on the host confirm the same. 7/8 epochs match
  the old test-selected epochs; `isolated_set_s42` changes 2→3 with unchanged
  test accuracy 0.294964.
- Split integrity from `rows_split4.jsonl`: train 263 / val 46 / test 139;
  448 `cluster` groups, **0 mixed-split groups**.
- Independent recompute of all four corrected evals
  (`eval_s{42,43}_{random,hard}.json`): 139 unique test ids each, native/K=32/
  K=256 per-item accuracy exact (max abs diff 0.0), every paired
  2,000-resample CI exact (max abs diff 0.0), prediction range and K checks
  pass. Artifact hashes: random42 `2b564625...`, hard42 `a4ba64d7...`,
  random43 `1e9f9a75...`, hard43 `9b1bc0de...`; epoch comparison `ea7dfb77...`.
- CPU tests at `0a6f6aa`/`7cffd56`: `8 passed` with
  `CUDA_VISIBLE_DEVICES=''` (1.48s).
- Audit record: `experiments/rq3_p0c_valselect_independent_audit_2026-12-22.json`.

## Scope

Val-only checkpoint selection is now demonstrated. Isolated states improve
order agreement, but paired CIs do not establish an accuracy gain; K=32/256 are
near chance. fp32 permutation alignment is near-exact (6.4e-5…1.3e-4), bf16 is
tolerance-bound rather than bit-exact, and cache parity is exact. The corrected
results are valid exploratory diagnostics, not formal P0/P2 evidence. Original
`0a6f6aa`/`research/413` remains invalid and must not be cited; raw artifacts
are retained for provenance.
