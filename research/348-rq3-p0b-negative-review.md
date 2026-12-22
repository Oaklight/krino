# 348 — Independent CPU-only review of P0-B negative result, P0-A/P0-C status, and R5

Status: P0-B raw paired `已验证` / negative closeout `已验证`; P0-C CPU tests
`已验证`, no P0-C run; P0-A run `未开始`; R5 `阻塞` (no PASS). CPU-only;
no GPU, training, source-evidence mutation, or smoke-as-formal claim.

## 1. P0-B raw/statistics

Commits `5d9e36a` and `97c7357` add `results/rq3_perm_analysis.json`
(`8512a9fe...`) and `results/rq3_perm_equal_analysis.json` (`b51b6725...`)
plus four evidence indexes. Independent verification on host-copy raw files
(`eval_orders_k_perm`, `eval_equal`, `runs_perm`, `runs_perm_equal`):
- 8 arms per seed; 40 eval files per seed; all meta SHA-256 match; 3,000
  rows per order; same ID set across all 4 orders; 3,616 cross-K rows; 2,999
  primary rows; cross-K n = 1,426/1,426/764.
- Independent raw recompute of `eval/predictions.jsonl` per-item correct,
  flip, RPS and the 4-order/cross-K paired stats (4000-resample, seed-0 item
  bootstrap) matches both committed paired JSONs: **52/52 seed-45 pairs and
  52/52 seed-46 pairs, max absolute delta and CI difference 0.0**.
- Training checkpoints (8 seed-45 + 8 seed-46) and 4-order outputs all exit
  rc=0; PIDs 3101192/94/96/98 are finished; GPU lane release is recorded.
- Audit record:
  `experiments/rq3_p0b_independent_audit_2026-12-22.json`.

Result is negative/mixed, not a successful augmentation:
- seed 45 matched updates (900 each; 43,200 vs 14,400 order forwards) gives
  no consistent order/cross-K/task advantage and trades accuracy between
  arms (pooled top-1/c choice deltas verified exact in research/334);
- seed 46 equal forwards (14,400 each; 900 vs 300 updates) reduces or
  flattens order-averaged accuracy for all arms (three CIs exclude 0
  negative; Panel-2 joint −2.90 pp, order TV +0.071) while order TV rises for
  3 arms; update count is confounded by design;
- no fresh-seed replication is justified. No smoke or formal/P2 claim.

**Review discrepancy**: the committed `paired` metric `flip` is computed
over all 3,000 q_type rows, but research/334 labels it "choice flip".
All-q_type values match the table; choice-only flip uses n=1,427 and differs
(seed-45 Marker joint −0.56 pp vs table −9.13 pp; seed-46 Marker joint −3.71
pp vs +4.67 pp). Audit records all four choice-only deltas per seed. This is
report label/metric-scope wording only; it does not change the negative
closeout, and no source artifact was modified.

## 2. P0-A / P0-C status

P0-A has no committed run artifact in the reviewed refs; no result is
claimed. P0-C now has factorial artifacts (`0a6f6aa`,
`research/413-p0c-isolated-set-factorial-results.md`), but only arithmetic is
verified: per-item accuracy and paired CIs match raw rows exactly, and the 8
CPU tests pass with `CUDA_VISIBLE_DEVICES=''` (`8 passed in 1.48s`). P0-C
validity is **blocked**: `p0c_train.py` selects the best epoch by test NLL and
reloads it, with no validation split; it is not a validated result until
val-only checkpoint selection is demonstrated (note 349). Local laptop cannot
collect the torch test because torch is not installed.

## 3. R5

V1 remains FAIL (47 option overlaps + 240 near-duplicate pairs). `03403d4`
co-locates the two near-duplicate group components into calibration
(calibration 398 / eval 394) but leaves 47 option overlaps. `27f47ca` freezes
v3 with that co-location plus the shared-option choice filter, all four
shared score scales still >=200; status `FROZEN_PENDING_GATE` / `未验证`.
No v3 plan/gate PASS is committed/available; manifests remain
UNVERIFIED/no independent PASS, no fit/apply or calibrated metric. No
threshold lowering or cross-rubric pooling.

## 4. Paper/evidence integration

- Paper manuscript section 6.6 now records the P0-B negative result and its
  forward/update caveats instead of "results not claimed"; section 6.5 now
  records round-4 K=304/order-seed/code-shuffle results.
- Evidence index and matrix add `rq3_permutation_p0b`; round-4 stats are
  already in the verified RQ2 row.

## 5. Verification commands

- `python3 scripts/recompute_rq2_rq3_evidence.py --out ...` →
  `all_verified true` (RQ2 94 cells/80 ok/126 paired, RQ3 orders/k 36 arms,
  P0-B 8 arms/seed + 52 pairs/seed).
- Raw host recompute: 52/52 seed-45 and 52/52 seed-46 exact, denominators
  3000/2999/1426/1426/764.
- P0-C CPU on host: `CUDA_VISIBLE_DEVICES='' ... -m pytest
  tests/test_p0c_isolated_set.py -q` → 7 passed, exit 0.
- Targeted tests → exit 0 (final full-suite result to be recorded with the
  commit).
