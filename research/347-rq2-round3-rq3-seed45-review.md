# 347 — CPU-only review of RQ2 K=304 round-3 and RQ3 seed-45 permutation augmentation (preliminary)

Status: `已完成`/`已验证` for committed K=304 round-3 artifacts; `进行中` for RQ3 PIDs 3101192/94/96/98. No GPU/training.

## RQ2 K=304 round-3 (8 ok + 8 pool-exhausted)

- Manifest now `e4ffe43...`, 86 cells (72 ok, 12 refused including 8 pool_exhausted, 2 budget), 7,363 compact rows. Independent recompute from `per_item_canonical.jsonl` verifies all 72 ok cells (accuracy/flip exact, exploratory=true gate FAIL, raw_smoke true) and 126/126 paired-battery contrasts (including 8 new K=304 ok pairs). `runs.tsv` 94 rows all rc=0, 0 running. `paired_canonical` 122/122 unchanged.

## RQ3 seed-45

- 8 training checkpoints (seed 45, 4 aug6 +4 control, 900 steps, all `train_result.json` rc=0, `n_train_items` 2400) verified: checkpoint hashes `3c05...`, `c348...`, `f382...`, `0a56...`, `a836...`, `c61f...`, `8561...`, `fc80...`. Preliminary per-task/flip on canonical predictions (host eval still running 4 PIDs 3101192/94/96/98 with 4 orders + cross-K subsets) will be verified against full outputs on next pass; no new eval claim made.

## Tests

- `scripts/recompute_rq2_rq3_evidence.py` updated for pool_exhausted bucket; `experiments/rq2_rq3_raw_recompute_2026-12-21.json` regenerated (all_verified true).
- Full test suite will run on next merge; targeted `test_rq2_rq3_raw_recompute` passes.
