# V3 external-source intake: audit and pipeline

Status: tooling built; no external data collected. Retained counts against the 20,000-row target are 0 for every task type.

## Owner policy (2026-12-18)

New V3 training data is not sourced from common public benchmarks or their families, including train splits and derivatives. `data/intake/families.py` holds the denylist and a fail-closed gate that runs before the licence and dedup gates. An unknown source, an uncleared `benchmark_screen`, or a benchmark ancestor in `derived_from` fails the gate.

## Inventory (`data/intake/source_inventory.json`)

- 30 sources: 20 benchmark families (`evaluation_only`), 3 evaluation references (`heldout_excluded`), 7 non-benchmark candidates.
- The 7 candidates are public API specs and docs, maintainer-labelled issue triage, and CFPB complaints. Their licences are unverified claims from memory. All 7 have an unset benchmark screen. 0 sources are ingestable.
- An operator must set `licence_status=verified`, a `not_benchmark` screen with evidence, and a label basis before any source unlocks.

## Pipeline (`python -m data.intake {audit,build,report}`)

Reads local files only; it never downloads. `sample` mode caps 200 rows per source, refuses benchmark families, and counts nothing toward targets. `build` mode requires an ingestable source. Stages: normalise, adapt, row-level family screen, structural/PII/exact/label-conflict/near-duplicate screen with clusters, train/eval leakage gate (fails with no reference loaded), deterministic option shuffle with a gold-position gate, task and capability labels (`tool_api` is an orthogonal tag).

Outputs follow the registry contract: `rows.jsonl`, `meta.jsonl`, `quarantine.jsonl`, `manifest.json`, `protected_hashes.txt`, `benchmark_families.json`.

## Verification

`python -m pytest tests/` — 1962 passed, 63 skipped. `tests/test_intake.py` has 19 tests on fixtures. Mutation check: forcing the family gate to pass fails 3 tests.

## Limits

- Near-duplicate Jaccard 0.8 on word 5-shingles misses rewrites of short items.
- The leakage check compares only against reference files the operator supplies. Protected hashes cover those files, not the V2 heldout ids.
- PII detection is regex-based and does not redact.

## Canonical V2 quarantine (owner hard gate, 2026-12-19)

The canonical V2 leakage gate is FAIL and intake does not evaluate, waive, or change it. `canonical_v2` is `split_policy=quarantined`. `pipeline.v2_guard` refuses any source or reference file whose bytes match a sha256 pinned in `data/canonical.freeze.json`, or whose name matches `canonical_v1/v2`. `manifest.json` records `canonical_v2.used=false`, exact exclusion counts (`exclusions.by_reason`, `by_source`, with `input_rows_read == excluded_total + written`) and lineage. Leakage remediation of V2 belongs to the separate leakage-audit worktree; intake only re-evaluates against data that session reports as corrected, under unchanged criteria.

Open question for the owner: `data/benchmarks/dev/dev_800.jsonl` is carved from the V2 heldout. Using it as a protected-hash reference is protective, not training use, but it is V2-derived, so intake does not load it until the owner confirms.
