# V3 data recipe and batch registry

Stdlib-only core for building the V3 training set. It plans and tracks data. It
holds no rows, and a plan is never an acquisition. Nothing here reads or writes
the pinned V2 plans or the canonical corpus.

## Policy (owner-approved)

- Three mutually exclusive task types: choice 45%, noul 30%, score 25%.
  First target is 20,000 effective eligible rows, 9,000 / 6,000 / 5,000.
  The target is a target. The registry never invents rows to reach it.
- `tool_api` is an orthogonal capability tag on rows and sources. It takes no
  quota and is not a fourth task type.
- Benchmark families are `evaluation_only` in every split, including public
  train splits and derivatives. This is a hard fail-closed gate, separate from
  license and from exact dedup. A source is training-eligible only if
  `source_kind` is allowed, `benchmark_family` is null, and `benchmark_screen`
  has `verdict: not_benchmark` with evidence. Missing or unknown fails closed.
  A `synthetic_derived` source must list `derived_from`, and an uncleared or
  denylisted ancestor excludes it. Name matching uses tokens, so `mmlu_train`
  is caught and `search_api` is not caught by `ARC`.
- Preferred sources: raw operational data, public API/tool specs and docs,
  authentic workflow records with license and provenance, independently
  verified labels.
- Effective eligible = `accepted` and not `protected_eval`. Rows that are only
  candidates, quarantined or rejected never count.

## Files

| File | Role |
|---|---|
| `recipe.v3.0.json` | the versioned recipe; its sha256 is pinned in `recipe.v3.0.sha256` |
| `recipe.schema.json` | vocabulary and the invariants (enums are tested against code) |
| `recipe.py` | validation, benchmark gate, deterministic allocation, candidate order |
| `registry.py` | manifests, lifecycle, screening, cluster-first split, progress, select |
| `__main__.py` | CLI |
| `example/catalog.example.json` | ILLUSTRATIVE placeholder sources, none real |
| `example/allocation.example.json` | plan from the example catalog: 20,000 planned, 0 acquired |

A changed recipe is a new file (`recipe.v3.1.json`) with its own hash. Do not edit
`v3.0`; the test fails.

## Allocation

1. Task quotas are exact from the mix (`int(target * share)`).
2. Per source cap = min(`max_rows`, `available_rows`, 30% of the task quota,
   10% of the target). Both shares are recipe defaults and a source can lower them.
3. Quota goes to sources in proportion to `weight`, with largest-remainder
   rounding and ties broken by source id. A capped source's excess flows to the rest.
4. A shortfall is reported per task (`--strict` exits 2). It is never filled.
5. Sources that fail the benchmark gate, the license policy (allowed:
   permissive, restrictive; unresolved and prohibited get nothing) or are
   `eval_only` get no quota, and the plan lists each with its gate.

Candidate order: `sha256(seed|source_id|row_id)`. It does not depend on input
order, and `select` takes the first N per source in that order.

## Batch lifecycle

Row states: `candidate -> accepted | quarantined | rejected`;
`quarantined -> accepted | rejected`; `accepted -> quarantined | rejected`;
`rejected` is terminal. Every move needs a reason. Accept needs a cluster id,
so `screen` runs first.

A manifest holds ids and hashes only. Its `manifest_sha256` covers all other
fields. Each change writes a new manifest with `parent_sha256` and a `changes`
list. Writers never overwrite a file, and `verify` re-hashes.

```bash
python -m data.v3 validate-recipe data/v3/recipe.v3.0.json --denylist benchmark_families.json
python -m data.v3 allocate --recipe R --catalog C --out plan.json [--strict]
python -m data.v3 build-batch --recipe R --catalog C --batch-id b1 --intake DIR --out m0.json
python -m data.v3 screen m0.json --recipe R --protected-hashes protected_hashes.txt \
    [--known-manifest earlier.json] --out m1.json
python -m data.v3 transition m1.json --to accepted --all-in-state candidate --reason "..." --out m2.json
python -m data.v3 split m2.json --recipe R --catalog C --out m3.json
python -m data.v3 check-split m3.json --catalog C --protected-hashes protected_hashes.txt
python -m data.v3 progress --recipe R --plan plan.json m3.json
python -m data.v3 select --recipe R --plan plan.json m3.json
```

`build-batch` quarantines, with a reason, every row of a source that fails a
gate and every row that names a `benchmark_family`. `screen` clusters rows (exact
duplicates, plus intake `cluster_id` hints, merged), rejects exact duplicates
(first in candidate order wins, also against `--known-manifest`), and
quarantines a whole cluster that holds a protected hash. Near-duplicate clusters
stay whole; they are not thinned. `screen` refuses an empty protected-hash list because it would protect nothing. `--allow-unprotected` overrides this, and the manifest then records `unprotected: true`.

## Split and protected evaluation

The split unit is the cluster. A cluster goes whole to `eval` or `train` by a
seeded hash of its id (`eval_fraction` 0.05; the fraction is per cluster, so
row counts are approximate). A cluster that holds any row of an `eval_only`
source goes whole to `protected_eval`. A split never changes once set.
`check-split` fails if a cluster or a content hash spans two splits, if an
`eval_only` source or a protected hash is in train, or if an accepted row has no split.

## Interface with the other V3 workers

Intake directory (frozen with the intake worker): `rows.jsonl`
(`TypedQuestion.to_dict()`), `meta.jsonl` keyed by `id`, `quarantine.jsonl`,
`manifest.json`, plus `protected_hashes.txt` and `benchmark_families.json`.

- Registry key: `id` (stored as `row_id`). Content identity: `norm_sha256`.
- `meta.jsonl` fields read: `source` (= `source_id`), `task_type`, `norm_sha256`,
  `tool_api` (bool, becomes tag), `cluster_id`, `benchmark_family`,
  `provenance_tier`. `order_seed` is ignored; order comes from the recipe seed.
- `license_status` vocabulary: permissive, restrictive, unresolved, prohibited.
- `quarantine.jsonl` lines need `id`, `source`, `task_type`, `reason`, `norm_sha256`.
- `validate-recipe --denylist` fails when intake's family list differs from the recipe's.
- Evaluation holds: the `eval` and `protected_eval` splits, and every benchmark
  family, are never training data. Evaluation consumers read `split` from the manifests.

The example catalog is a placeholder to exercise the allocator. No source in it
is real, and "20,000 planned" is not "20,000 acquired".

## Evaluation export

`python -m data.v3 export-eval` emits `krino.v3.batch_registry/1` for the
evaluation worker (`model/docs/v3-batch-evaluation.md` on `feat/v3-batch-evaluation`).
Inputs it will not guess: `--assignment` (row_id to evaluation batch id),
`--batch-role ID=ROLE`, and `--token-counts` (made with the spec tokenizer, since
the registry holds no text). Only accepted `train`-split rows can be batched. A
missing token count, an unknown row, a task or tag mismatch with the batch role
all raise. Audit fields (benchmark gate count, lineage, overlap with `eval`,
`protected_eval` and other batches by content hash) are recomputed from the
rows. `content_sha256` is the digest of the batch's sorted (row_id, content
hash) pairs. Lineage means the row carries `source_row_id`; `fabricated_rows`
counts rows that intake flagged `fabricated`, so it is only as good as that flag.

## Canonical V2 quarantine (owner hard gate)

The Canonical V2 leakage gate is FAIL. The recipe records this under
`quarantined_corpora`, and `validate_recipe` rejects any recipe that sets the
status to anything else or that does not list `canonical_v1` and
`canonical_v2` as quarantined. The registry does not change, waive or
re-evaluate the gate. A source is excluded (`quarantined_corpus` gate, apart from
the benchmark, license and dedup gates) when its id, `derived_from` or
`corpus_lineage` names a quarantined corpus by id, alias or sha256. A row can
carry its own `corpus_lineage`, and such a row is quarantined at build time.
`export-eval` raises if any row traces to a quarantined corpus, even one forced
to accepted by hand. The V2 files, hashes and pinned plans are never read or written here.

Re-evaluating the gate is a separate job on genuinely corrected data, with
before/after evidence. If the owner records a pass, the change lands as a new
recipe version, never as an edit to `v3.0`.

`python -m data.v3 report --recipe R manifests...` writes exact exclusion counts
by gate, by reason and by source, lineage coverage (`rows_without_lineage`), the
manifest hashes, and any batch screened with no protected hashes. It counts only
the rows in the manifests it is given.

## V2 root-cause fixes and row-level salvage (owner approval 2026-12-19)

The V2 FAIL and its pinned sha256 stay unchanged. Recipe `v3.1` adds
`quarantined_corpora.row_level_salvage`. `v3.0` stays as it is and refuses all V2.
Salvage is not a whitelist. A source with `migration: true` and V2 lineage gets
no quota decision at source level, and each of its rows needs its own
`migration` record: `v2_id`, `v2_corpus_sha256` (must be a pinned V2 hash),
`v2_row_sha256`, `legacy_split` (audit only, never used to place the row) and
all eight screens (`exact_dedup`, `near_dup`, `benchmark_family`, `license`,
`protected_refs`, `label_validity`, `sentinel_labels`, `template_cluster`)
passed with an `evidence_sha256`. A missing or failed screen quarantines the
row with `migration_gate:<reason>`. Ingest runs the screens and writes the records.

| V2 root cause | Registry fix | Test (seeded from the V2 failure) |
|---|---|---|
| Split by legacy/family, same state on both sides | split key = smallest content hash of the cluster, so identical content gets the same split in every batch; `split --known-manifest` inherits earlier splits; legacy split ignored | `test_root1_*` |
| Public benchmark test/validation splits | benchmark gate matches tokens and ignores the split name | `test_root2_*` |
| JevBench shingle overlaps | `screen --overlap-flags --adjudications`: an unadjudicated flag quarantines the row and its cluster; `cleared` needs evidence and an adjudicator | `test_root3_*` |
| STS-B zero-label sentinels | rows with `label_sentinel` or `label_status != verified` are quarantined at build | `test_root4_*` |
| No fail-closed dedup gate | `ci-gate`: hashes, recipe pin, per-row gates, screening evidence, no empty protected list, no exact duplicate across manifests, split purity | `test_root5_*` |

`migration-ledger` writes the old-to-new id ledger (`v2_id`, `v3_id`, source,
task, state, reason, hashes, legacy and V3 split) with its own sha256. `report`
adds counts by reason and task type. `export-leakage-rows` joins clusters and
splits with intake text into `krino.v3.leakage_rows/1` for the independent gate.
`export-eval` reports `quarantine_audit.canonical_v2_rows` (V2 rows without a
valid record; any such row raises) apart from `v2_migrated_rows`.

Batch `content_sha256` is `sha256(json.dumps(sorted([[row_id, content_sha256], ...]),
sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))`.
