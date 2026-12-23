# Marker-local audit artifact: native-only scope correction

**Date:** 2026-12-23 | **Branch:** fix/marker-local-audit-labels (consolidated #438/#439/#440)
**Status:** correction `已完成`; independent native-K evidence `已验证`

## Finding

`results/marker_local_hybrid_audit/correct_metrics_s42.json` in PR #437 held
keys `random:32`, `random:256`, `hard:32` and `hard:256` in both `metrics`
and `per_item`. Every key repeated the native-K new-arm predictions (for
example `local_scalar` accuracy 0.5539568345 in all six `metrics` cells). The
independent CPU merge loaded `states_test_K4_natural.npz`; it did not compute
K=32 or K=256 metrics.

The defect was not only in the aggregate `metrics` block. The `per_item`
cells for `random:32`, `random:256`, `hard:32` and `hard:256` carried
`K=32`/`K=256` fields and P0-C baseline predictions, but their four new-arm
prediction columns were row-for-row the native-K values. A reader could
re-derive the same false high-K numbers from `per_item`.

## Correction

The file is now native-only in both blocks:

- `metrics` holds only `native`;
- `per_item` holds only `native` (the original `random:native` rows);
- `meta` records the removed keys and the reason. The P0-C per-item
  predictions remain available in their canonical artifacts
  (`results/p0c_isolated_set/repair/` and `valselect/`); they are not
  duplicated here;
- the retained native metrics and the retained native `per_item` rows are
  unchanged from the PR #437 artifact.

K=32/256 evidence comes only from the dense evaluator's raw per-item JSONL
(`results/marker_local_hybrid/raw/*.jsonl`) and the merged tables in
`results/marker_local_hybrid/evals/merged_new_s*.json`, which
`results/marker_local_hybrid_verify.py` recomputes. Those artifacts are
unchanged by this correction.

## Consolidation

PR #438 and PR #439 are consolidated into one correction. The artifact is
native-only in both blocks, note 420 records the whole-file scope, and note
419 records the original labeling error and the valid high-K artifacts. The
evidence matrix, evidence index and ledger point to this artifact and to the
dense K=32/256 evidence.

## Review

PR #439's first review correctly rejected the metrics-only fix. The second
version restricts the whole artifact to its actual native-K scope. The
consolidated PR keeps that correction, adds the evidence-index/ledger entry,
and adds a regression test that rejects any K-labelled new-arm cell.
