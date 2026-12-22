# 349 — Independent RQ2 alias repair, raw round-4 re-collection, P0-C validity hold, and R5 status

Status: RQ2 raw round-4 re-collection/alias repair and paired contrasts
`已验证`; P0-C arithmetic `已验证` but result `阻塞` (test-NLL checkpoint
selection); R5 `阻塞`/`未验证`; P0-A `未开始`. CPU-only; no GPU rerun,
source evidence retained; no smoke-as-formal claim.

## 1. RQ2 94/80 was a collector artefact; raw round-4 now re-collected

`/tmp/krino-paper-evidence-precedence.md` correctly identified 8 K=304 aliases.
Independent verification on `experiment/rq2-highk-20261221@6054ac6` and the
host-copy raw files shows:

- Old collector looped over `--repeat-ks ...304...` and then added explicit
  `repeat_k304_s{seed}/{arm}/k304` specs for the **same physical runs**, so
  cells appeared as both `s44/<arm>/k304` and
  `repeat_k304_s44/<arm>/k304` (and s45), with identical per-item bytes.
  Old counts 94/80 ok therefore contained **72 unique** ok per_item hashes.
- Old `cells.json` also had **no round-4 cells**: no `order_s1_k304*` or
  `codeshuf*` entries, and no K=304 order-seed-1 paired contrast. The raw
  round-4 files exist on the host; no rerun was needed.
- Repair in `experiments/rq2_scale_20261221/collect.py`: skip K=304 in the
  generic repeat loop; add 8 order-seed-1 K=304 cells and 4 codeshuf
  K=256/K=304 cells; dedupe by physical base path. `battery_pairs.py` adds the
  codeshuf condition and `codeshuf_minus_lf1` contrast.
- Re-collection: **98 cells = 84 ok + 12 refused/pool_exhausted + 2 budget**;
  8,563 compact rows; **84/84 unique ok per_item SHA (0 aliases)**; 150 paired
  contrasts (110 arm-within, 20 order seed1, 16 length, 4 codeshuf). All
  common pre-existing cells are byte-identical to the old 94-cell file; 8 alias
  names removed and 12 raw round-4 cells added.
- Raw output hashes: cells `adecf4cb...`, manifest `cc912f85...`,
  paired_battery `23357dc8...`, per_item `b513f1d6...`, runs `12825aca...`,
  trains `5d094273...`. Independent recompute from compact rows:
  84/84 cells exact, **150/150 paired contrasts** exact (deltas/CIs),
  122 canonical comparisons unchanged, 0 aliases, 0 mismatches.
- Round-4 paired results: K=304 order seed1 deltas are small/mixed
  (acc −0.0042…+0.0042; flip −0.0070…+0.0072), no gate rescue. Codesuffle
  (K=304) lowers accuracy (−0.0492/−0.0504) and raises flip
  (+0.0173/+0.0189) vs panel2; **not a mitigation**. All cells
  `exploratory=true`, gate FAIL, manifest `leakage_gate=UNVERIFIED`, smoke;
  no formal claim.
- Audit record: `experiments/rq2_round4_recollect_independent_2026-12-22.json`.

## 2. P0-C: arithmetic verified, validity blocked by test-NLL selection

`0a6f6aa` raw artifacts were checked independently from committed per-item
rows (139 test rows, unique ids, seeds 42/43, native/K32/K256):
- per-item accuracy and all paired 2000-resample CIs match **max abs diff
  0.0** for both seeds; 8 CPU tests pass with `CUDA_VISIBLE_DEVICES=''`
  (`8 passed in 1.48s`).
- **Validity blocker**: `model/scripts/p0c_train.py` loads `train` and `test`
  only, evaluates test NLL every epoch, selects the best epoch by that test
  NLL, reloads it, and reports the same test set. There is no validation
  split or val-only checkpoint selection. This is test-set checkpoint
  selection, so P0-C is **not a validated result** even though its arithmetic
  and reported paired CIs are exact. Author is investigating. Do not use its
  accuracy/equivariance outcomes as validated claims until val-only selection
  is demonstrated.
- Audit record: `experiments/rq3_p0c_independent_audit_2026-12-22.json`.

P0-A has no new run artifact; no claim. R5 v3 remains FROZEN_PENDING_GATE with
no plan/gate PASS; v2/v3 attempts do not validate the old FAIL; no fit/apply.

## 3. Paper/evidence precedence changes applied

- Restored the corrected title/RQs from `main@53b002a`; did not rewrite the
  manuscript prose. Updated only verified items in manuscript/index/ledger:
  98 cells/84 unique ok, raw round-4 paired evidence, P0-B negative, P0-C
  validity hold.
- Ledger/index now use `results/rq2_arch_scaling.json` sha `cb527e7e...`
  (321 §9 raw-state near-duplicate caveat; `926ac99f` superseded).
- Tree latency: old 322 `655.8 ms` was slot-only layout, not the
  `list_score_cand_tree` accuracy layout. Index/ledger now cite 326
  cand-tree K=256 p50 `1,099.9/1,119.9 ms` vs slot-only `643.7/650.2 ms`;
  cross-run chain ratios are not headline.
- Evidence index/matrix include `rq2_p0c_isolated_set` and
  `rq3_permutation_p0b`, with negative/validity scopes explicit.

## 4. Verification

- `python3 scripts/recompute_rq2_rq3_evidence.py --out ...` →
  `all_verified true`; 98 cells/84 unique ok, 8,563 compact rows, 150 pairs.
- P0-C independent per-item/paired check: max diff 0.0; P0-C test suite on
  CPU host: `8 passed`, exit 0.
- Targeted tests include alias-free cell assertion, audit hashes, and P0-C
  validity hold. Full suite (except local torch-less P0-C) to be recorded at
  commit; P0-C own CPU suite is independently run.
