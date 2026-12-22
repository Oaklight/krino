# 354 — P0-A c61c6b24 independent raw recompute and RQ4 label removal

Status: P0-A raw-per-item re-verification `已验证`; evidence-index RQ4 label
removal `已完成`/`已验证`; PR `未开始`. CPU-only; no GPU/training; exploratory
only. PR #421 was merged normally as `1c937799` after exact-head approvals and
green CI.

## P0-A independent raw recompute

The c61c6b24 P0-A artifacts were re-read from the host raw run directories,
not from the earlier derived-only local copies. Raw roots contain 125
(seed42) and 77 (seed43) relevant files, including 32 and 20
`per_item.jsonl` logs respectively, gate JSONs, split files, result/training
logs, exposure files and metrics. SHA-256 and byte counts for all 202 files
were recorded during the audit.

The canonical raw inventory is the pair of `raw_per_item_manifest.json` files
committed at `58c4c2c` (seed42 file `2235de4d...`, 32 files; seed43
`fde90b6f...`, 20 files). The registry owner confirmed that no P0-A entry
exists in the V3 registry inventory and that the canonical host roots are the
ones used here. All 52 raw files match their manifest SHA-256/bytes. Every
file maps to exactly one committed metric cell: 104/104 cells are covered,
with 0 missing, 0 extra, 0 per-item SHA mismatches, 0 per-K row mismatches and
0 adapter/config/rows/pool hash mismatches. Every K has
`distinct_items * 24` rows; totals are 109,440 (seed42) and 62,208 (seed43)
item rows. `tests/test_p0a_raw_manifests.py` pins the committed manifests and
their cell mapping.

- `experiments/rq2_scale_20261221/p0a_metrics.py` at the audited code hash
  `9e24e8ac...` was rerun on CPU with `--root` pointing at each raw directory.
- Python 3.10 reproduces seed42 `cells.json`, `manifest.json`, `paired.json`
  and `per_item_metrics.jsonl` byte-for-byte, and likewise for seed43:
  seed42 cells `54c2cbd5...`, manifest `870cc5a1...`, paired
  `16744ea9...`, per-item `6c1c28c3...`; seed43 cells `2e4ca04e...`,
  manifest `06b27f28...`, paired `e95c8c2a...`, per-item `50e09a1e...`.
- Counts: seed42 64 cells / 80 paired contrasts; seed43 40 / 20. All 100
  contrasts, deltas, 2,000-resample CIs, per-item metrics and cell summaries
  match the committed bytes exactly.
- A local Python 3.14 rerun differs only in last-bit floating accumulation:
  max absolute difference 1.4e-15 in cells/paired, per-item rows equal within
  1e-12, 0 structural/non-float mismatches. Do not report Python 3.14 as
  byte-identical; the exact-byte claim is pinned to the run-time Python 3.10
  accumulation order.
- Split audit: train 263 / val 46 / test 139 unique IDs, all pairwise
  disjoint. `test_tail39.jsonl` is exactly `test.jsonl[100:]` (39 IDs); it is
  therefore a subset of the full test file but has 0 overlap with the primary
  first-100 eval IDs. Metric rows match val 46, primary test 100 and tail 39
  exactly, with 0 misassigned IDs in either seed. Split hashes are recorded in
  the audit.
- Exposure remains as previously verified: seed42 marker varK 3,674,490 vs
  natural-long 3,639,922 (0.991), panel2 1,649,518 vs 1,641,356 (0.995);
  seed43 marker 3,649,114 vs 3,716,394 (1.018), panel2 1,624,142 vs
  1,647,614 (1.014); plan/result plan hashes match.
- Tradeoff unchanged: Marker varK wins K32/K256 in both seeds and the fresh
  tail; Panel-2 K32 is robust; Panel-2 K256 is small (seed42 CI includes
  zero; seed43 and tail exclude zero), not a strong K256 claim.

`experiments/p0a_independent_audit_2026-12-22.json` now records the rerun
command/interpreter, raw/recomputed hashes, split recheck and the 3.14
last-bit caveat. `tests/test_p0a_independent_raw_recompute.py` pins these
checks; `tests/test_p0a_independent_audit.py` accepts the new verdict text.

The committed tests verify audit self-consistency and the committed
metric/split bytes. They do not read the host raw roots and therefore do not
independently reproduce the raw-per-item rerun. A reviewer without those
host-copy raw roots can verify the audit's internal consistency and the
committed artifacts, not the raw recompute itself. The raw rerun was performed
by the independent reviewer against the host-copy directories; the 202 raw
files remain host-only.

## RQ4 label removal

The evidence matrix row `rq4_latency_scaling` is now
`rq2_resource_scaling`: "RQ2 resource scaling: latency/throughput/VRAM as
architecture metrics (no separate RQ4)". The scientific evidence matrix and
§1a rows in `paper/evidence-index.md` use RQ2 resource-scaling wording. The
§1a table was regenerated from the matrix. `paper/evidence-ledger.md`,
`paper/gap-matrix.md` and `paper/next-phase-experiments.md` preserve the
latency/throughput/VRAM results while removing the standalone RQ4 label.
Historical research notes and archived artifacts keep their original wording
as historical records.

## Scope

All P0-A results remain exploratory (`--smoke`, V3-generator manifest
UNVERIFIED, train-only distractors). No calibration, gate admission, fit/apply,
operator key or formal claim follows. Full per-item logs and adapters remain
host-only.
