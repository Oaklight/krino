# Corrected matched 0.6B/4B scale grids — 2026-12-23

**Status:** final grids complete and independently recomputed; exploratory evidence only.
**Issues:** none.
**PRs:** pending at note creation.

## Result

Four final artifacts cover Qwen/Qwen3-Reranker-0.6B and Qwen/Qwen3-Reranker-4B, random and hard distractors, seeds 42/43, and native/K32/K256. Every cell has 46 validation rows. The verifier recomputes per-item metrics and paired contrasts from raw scores; pairwise checks also require native-K random/hard equality within each model. A separate implementation reproduced all 48 stored seed-indexed rows, including 5,000-resample intervals. The unique-view report contains 42 comparisons: 36 trained-head contrasts and six native comparisons, because native scores are shared across seeds.

All 42 unique-view deltas favor 4B on this candidate-local exploratory sample. Random deltas range from 0.10144927536231883 to 0.4927536231884058; hard deltas range from 0.10869565217391304 to 0.4782608695652174. These are 46-item order-mean accuracy differences, not pooled seed items and not a formal scaling law. All 36 trained-head intervals exclude zero; two of the six native K256 intervals include zero. The original 48 seed-indexed rows remain in `final_matched_scale_comparison.json`; the deduplicated values are in `final_matched_scale_unique_views.json`.

## Execution and provenance

- Executed runner SHA-256 `76ec00807157df35fcca8c1b7596739506352bcb566c900efa4a176de4bc09e4`; comparator `d58e34c9a481be4373ac31674b5b31eb5a6d60beb444204d165a44578eec61fc`.
- Executed source snapshot is `caa11afe6544d1c9b5a09cfb9f9fbdac86b9e0a7`. The PR is rebased onto current main for CI; this does not relabel the executed snapshot.
- 4B revision `22e683669bc0f0bd69640a1354a6d0aebcfeede5`; 0.6B revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`; bf16; three timing repetitions; no row limit.
- Actual evaluation PIDs were 2300571 (4B random), 2300654 (4B hard), 2300732 (0.6B random), and 2300739 (0.6B hard). All four logs end in `DONE` and contain no error signature. Their original launchers did not capture numeric exit statuses, recorded here as `not_captured`, not `rc=0`. No cell was rerun.
- Raw SHA-256: 4B random `f02d4570aad88b4017da93bf4e725f3e8d1353a97591218a09d08ec1f6caec49`; 4B hard `c4510f93d4584d5c3d26180f67f51a86252820d9e9c87d3d7917e030c6c719f8`; 0.6B random `ef29f0f8a0c8cb98d86141bf1367841a0e26d7f22bc1390abcb875218e33c425`; 0.6B hard `9ebc4d0bd5f480226cbbe01a1a40c864f2706108aaccd75c0fe880f16904598f`.
- All 12 head checkpoints matched their registered model, revision, data, dtype, seed, representation, extraction-runner, and file hashes before evaluation.
- Exact extraction/training runners are preserved under `provenance/code/`: 4B SHA-256 `9aca4ebcd1239ecbd57646f795030a2c4d723c7b6ba92e6b6bf6a8b061ef4417`; 0.6B SHA-256 `44a30cd52fe15cf1d6d02e8eb9f65154168d3b3a95af4636317e62455f808add`. These are distinct from the corrected final evaluation runner.
- Six original train caches and all 12 checkpoints are preserved under `provenance/`. Every cache hash matches checkpoint and raw-artifact metadata. The 4B tree cache is the immutable retry, not the quarantined runner-race attempt.
- CPU retraining with the exact runners reproduced all 12 heads with exact state_dict, five-epoch history, and registered metadata. Checkpoint file bytes differ because `wall_s` differs. GPU hidden-state extraction was not rerun in this verification; `final_provenance.verify.json` records that scope.

## Data scope and limits

The source manifest SHA-256 is `cc8568433a3d9c1bcb36a7d5db940e11270c92552da893428bd7e3c0d58a73e1`; it identifies source SHA-256 `5bf8ed0ddb015e4d8ca9ae4a8e29be59ef0b8b3987e42a0f442b583e591842ce`, with 263 train, 46 val, and 139 protected test rows. Train SHA-256 is `16850f5a6a3054ad1d2f4d50d1b46930af82d8ae79f9f6aa8054ee812a2c6c83`; val SHA-256 is `5bfe19c6cc3a6ef25c80e0a5298f9e9cbdeb6564fec86d9669354d55032fad02`. The val files retain `origin_split=train` while their registered evaluation role is `split=val`; these labels are not conflated.

Independent checks found 46 unique source IDs per artifact and zero whole-row ID or source-content overlap with the 139 protected test rows in every cell. Candidate-level separation is not claimed: expanded distractors repeat protected-test gold strings, with 27 distinct strings at random K256 and 10 at hard K256. K32 has 26 random and one hard distinct protected-gold strings. These are shared answer strings, not shared questions or states; their effect is not estimated. This does not resolve the pool’s unresolved admission and source-label discrepancy. Results are exploratory, not clean-V3, production-admitted, calibrated, JevBench, or formal P2 evidence. Hard distractors come from the registered train pool; high-K order metrics retain the expanded-option primacy/position caveats. Timing is a single-item microbenchmark, not cell throughput.

The separate R5 candidate-local Train06b pilot uses different data, code, and protocols. Its artifacts are not included or combined with these scale grids. Quarantined pre-review and diagnostic artifacts are excluded and preserved unchanged.

## Reproduce

From the repository root:

```bash
python -I experiments/matched_scale_corrected_20261223/verify_final_artifacts.py
python -I -m pytest -q tests/test_scale_matched_artifacts.py tests/test_scale_matched_corrected.py
```

The first command verifies without modifying committed reports, independently checks all 48 stored rows and 42 unique views, discloses candidate overlap, and verifies runner/cache/checkpoint lineage. The second runs seven dependency-free artifact tests plus the torch-dependent contract tests when torch is installed. The pinned remote environment reported 24 passed for the contract file and 38 passed for the separate Train06b suite; the laptop non-torch run skips the contract file by design.

## Verifier correction

The original `verify_native_shared_orders` returned unless exactly two payloads were supplied, so a four-artifact invocation skipped native random/hard equality. It now groups by model/revision/data/seeds and checks every cross-mode pair. Two regression tests cover four-input acceptance and deliberate mismatch rejection; a separate mutation check also rejected a changed second-model score. The executed runner and raw predictions were not changed. After the fix, the complete verification command passes all four artifacts and both pairwise checks.

## Independent review findings and fixes

One local read-only review independently reproduced the raw metrics and contrasts. It found a provenance blocker, a stale-check bug, and reporting issues. Fixes in this revision:

1. Added the exact extraction runners, six train caches, 12 checkpoints, sanitized execution logs, and a provenance verifier. CPU retraining reproduced every head’s state, history, and metadata exactly; GPU extraction was not rerun.
2. Made `--check` read-only. Missing or stale derived reports now fail without being recreated or overwritten; mutation tests cover both cases. Primary verification also writes only to a temporary directory.
3. Limited protected-separation claims to whole-row identity and added explicit candidate/gold overlap counts. No contamination-free or candidate-level separation claim is made.
4. Replaced the retired order-seed test with the production seed and the actual two duplicate-order rows in all four raw artifacts.
5. Added a 42-row unique-view report. The original 48 rows remain available for audit, but native seed-indexed duplicates are not counted as independent comparisons.

The targeted recheck confirmed the original provenance blocker and stale-check bug were resolved and independently matched all original/retrained tensors. It found two remaining verification/packaging gaps and a nested-manifest issue. The final revision:

1. Compares every primary and pairwise temporary report with its committed counterpart; stale-report mutation coverage passes.
2. Preserves a reduced runner-dependent source layout. Both exact runners completed CPU head training from a clean copied layout. Unrelated historical modules with private infrastructure text are excluded.
3. Compares original/retrained tensor storage and semantic metadata directly instead of trusting report flags. Altered-flag mutation coverage fails as required.
4. Repairs nested checksum paths, includes them in the root manifest, and validates every recorded symlink target.

The narrow confirmation found no substantive blocker in those three areas and independently mutation-tested all four primary reports, tensor/metadata changes, and symlink targets. It noted one minor label issue: the reduced dependency tree includes later `marker_local.py` shared-prefix/parity additions from `f2e827b4b3b307cb6960dd095055bd9c9f36b355`, while the executed snapshot is `caa11afe6544d1c9b5a09cfb9f9fbdac86b9e0a7`. Both revisions are now recorded in `layout-verification.json`; the reviewer confirmed the executed dense extraction functions are byte-identical and the additions are unused. No external review channel was used.
