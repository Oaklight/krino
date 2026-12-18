# 72 — Public Bench 1 and Krino Bench 1: immutable benchmark artifacts and fail-closed overlap gates

**Status:** `已完成` for the two artifacts, immutable manifests, reusable overlap
gate, whole-cluster selection, fail-closed plan hook, and focused tests; `已验证`
for the focused pytest set and the recorded CPU-host gate runs below. The
independent leakage-audit agent's full overlap report was not yet available at
commit time, so no claim is made that it agrees with these gates; canonical v2
and all pre-existing benchmark bytes were left unchanged. **Issues:** owner P0
benchmark-artifact mandate. **PRs:** none; local commit only. No HF publish, no
branch push, no new train plan.

## 1. What was built

Two distinct eval-only artifacts with immutable, sidecar-checksummed manifests:

- **Public Bench 1** — 3,250 items (choice 2,000 / noul 1,063 / score 187),
  250 deterministic eval rows from each of 13 actual public leaderboard
  benchmark datasets with verified permissive licences: MMLU, ARC, WinoGrande,
  CommonsenseQA, PIQA, SWAG, Banking77, TabFact, BoolQ, FEVER, MNLI, HotpotQA,
  DROP. Provenance records each HF dataset/config/split/loader, per-source task,
  URL, licence verdict/evidence, stats and the SHA-256 of every eval parquet
  file used (10 matched the pinned cache manifest, 8 were not in that manifest,
  0 mismatched). It does **not** use the local 231-item JevBench proxy or
  Benchmark Heaven's versioned JevBench; research/64 distinguishes them.
- **Krino Bench 1** — 6,000 golden items (noul 2,412 / choice 2,760 / score
  828; 1,468 clusters; synthetic 2,499 capped below the non-synthetic source
  share) carved from frozen canonical v2 `c4c07861…`, selected by whole
  semantic/source/template clusters: exact normalized state, #235 near-duplicate
  cluster, and `(source, group)` template/family cluster, transitive closure,
  whole cluster only. Clusters touching existing eval sets (heldout_6400,
  dev_800, authored_holdout, authored144, JevBench 231), size >250, invalid gold
  or non-gold provenance rows were rejected whole. Canonical v2 was opened
  read-only; no frozen bytes changed.

The manifests pin every excluded id, normalized state key, source/group key,
near-duplicate cluster and artifact SHA-256. Artifacts and verification reports
live under the shared `krino-data` root namespace `benchmarks/{public_bench_1,krino_bench_1}/`;
only manifests and `.sha256` pins are tracked in the repository.

## 2. Reusable gate and fail-closed hook

`data/benchmark_gate.py` implements:

- normalized exact matching (NFC, casefold, `[\W_]+` -> one space, strip),
  distinguishing identical, label-conflict and state-repeat;
- MinHash LSH candidate discovery (character 5-grams, 128 permutations,
  32 bands, seed 42; vectorised 31-bit-prime MinHash) followed by **exact**
  character 5-gram Jaccard confirmation at >= 0.7;
- false-positive recording (candidates below exact threshold are counted and
  sampled, not treated as leakage);
- hard-zero exact-overlap and cluster-sibling gate; fail-closed on missing or
  tampered manifest/sidecar/artifact;
- `exclude_benchmark_items` hook, now called by `model/scripts/build_judgement_plan.py`
  for every future plan (no bypass flag; missing manifests or unexcluded
  overlap abort).

## 3. Measured evidence (CPU host, 36 worker processes)

- Public Bench 1 vs full canonical v2: **passed** — 0 exact state matches, 0
  id matches, 0 near-duplicate confirmed pairs; 22,005 LSH candidates all
  rejected by exact Jaccard (false-positive rate 1.0). 111 near-duplicate
  states (123 + 4 confirmed pairs over two exclusion rounds) were excluded
  before freezing and listed in the manifest; raw inputs were not edited.
- Public Bench 1 vs current v3 full and a20k prompt plans: passed, 0 hits.
- Public Bench 1 vs Krino Bench 1: passed, 0 exact/id/near-duplicate hits.
- Krino Bench 1 vs full frozen canonical v2 (raw population): **expected
  failure** — all 6,000 ids/state matches and 1,485 source/group hits are present
  because the benchmark is carved from v2; the full id list and counts are
  recorded in `overlap_vs_canonical_v2_full.json` and
  `overlap_vs_canonical_v2_full_exact_ids.json`. Frozen data was not altered.
- Krino Bench 1 vs effective training population (canonical v2 minus the 6,000
  manifest ids): **passed** — 0 exact/id/cluster/near-duplicate hits; 33,346
  LSH candidates rejected exactly. One exact-confirmed 0.7416 pair missed by the
  #235 MinHash-estimate clustering was found, its whole cluster avoided, and the
  rebuilt artifact re-passed with zero confirmed pairs.
- Krino Bench 1 vs current v3 full plan: **fails closed as expected** —
  5,446 exact state hits / 4,430 id hits / 1,485 source-group hits; a20k plan:
  1,271 / 732 / 485. After excluding the manifest ids, both plans pass with
  zero hits, showing the required future plan exclusion. No new plan was built.

## 4. Files

- `data/benchmark_gate.py`, `data/benchmark_artifacts.py`
- `scripts/check_benchmark_gate.py`, `scripts/build_benchmark_artifacts.py`
- `data/benchmarks/public_bench_1/manifest.json` + `.sha256`
- `data/benchmarks/krino_bench_1/manifest.json` + `.sha256`
- `model/scripts/build_judgement_plan.py` (fail-closed exclusion hook)
- `tests/test_benchmark_gate.py`, `tests/test_benchmark_artifacts.py`
