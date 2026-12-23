# Marker-local audit artifact: K-label correction

**Date:** 2026-12-23 | **Branch:** fix/marker-local-audit-labels
**Status:** correction `已完成`; independent native-K evidence `已验证`

## Finding

`results/marker_local_hybrid_audit/correct_metrics_s42.json` in PR #437 held
keys `random:32`, `random:256`, `hard:32` and `hard:256`, but every one of
them repeated the same native-K training-cache values (for example
`local_scalar` accuracy 0.5539568345 in all six cells). The independent CPU
merge loaded `states_test_K4_natural.npz`; it did not compute K=32 or K=256
metrics. The K-specific labels were therefore wrong.

## Correction

The file now contains only `metrics.native`. Its `meta` records the scope and
the removed keys. No value in the retained native cell changed. The
K=32/256 evidence is the dense evaluator's raw per-item JSONL
(`results/marker_local_hybrid/raw/*.jsonl`) and the merged tables in
`results/marker_local_hybrid/evals/merged_new_s*.json`, verified by
`results/marker_local_hybrid_verify.py`.

The file's `per_item` block was already native-K only and is preserved
unchanged.

## Why the previous review missed it

The review verified native-K cache parity (dense exact 139/139, fast 0/139)
and the merged evaluator arithmetic. The independent native-only control was
not compared against its own key labels. The correction does not change the
pilot's native-K conclusion, the dense K=32/256 results, the latency table,
or the merged P0-C controls.
