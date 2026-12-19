# V2 -> V3 migration: out_full3 verification (read-only), 2026-12-19

Addendum to `migration_reconciliation_2026-12-19.md`. Nothing was admitted, no batch was
written, and no run directory was modified. The registry checks ran into a temporary
directory that was deleted afterwards (build-batch and screen only, no accept step).

## Verdict

`out_full3` stages **1,108** rows (choice 296, noul 736, score 76), not 1,106. It is the
`out_full2` staged set minus the 30 fractional-score rows, **plus 2 noul rows**. All 1,108 stay
**QUARANTINED**: licence verdict `restrictive` (generator terms) is not authorised, and the
independent evaluation gate has not been run on `out_full3`. The 30 fractional rows are
excluded in `out_full3` and remain quarantined under the same hold.
No clean eligible batch exists; admitted rows: **0**.

## Verified

| check | result |
|---|---|
| `files_sha256` in the manifest recomputed for all 6 files | 0 mismatches |
| ledger sha256 vs `migration_ledger_sha256` | equal (`f438b97bf32db1e94e5b0d88acee2139259d969fa036760459e0fb915fe7d326`) |
| rows read / eligible / quarantined / rejected | 234,285 / 1,108 / 59,566 / 173,611 (sum 234,285) |
| V2 input | pinned file, sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` |
| fractional (non-integer) score labels among staged rows | 0 (`include_fractional_scores: false`) |
| pending licence groups | `project` only |
| ingest's own gates (5, all `passed`) | benchmark_family, candidate_order, ledger_balance (234,285), reference_coverage (71,334 protected hashes), train_eval_leakage (24,967 quarantined as leaks, 93,825 reference rows) |
| `protected_hashes.txt` | byte-identical to `out_full2` (`4c6aa0704191fa847782c58e27364bc8a35e73147ad84ccf667b6c4b2f72a881`) |
| registry build-batch + screen on the 1,108 | 0 changes; 0 exact protected-hash hits; 19,750 overlap flags, none on staged rows; 298 clusters |
| `independent_gate` field in ingest's manifest | still "pending" |

Note: ingest's manifest has five gates. The seven checks belong to the independent evaluation gate, which has run only on `out_full2` (report `e93317404a361888aca97530f3c80471c8e2100a8d965647531ccd291920db2e`, unbound) and not on `out_full3`.

File hashes (`out_full3`): manifest `73ece5694ddb68d73805e7c594626eaa29594818c47cd7894016d833a25c98c1`
(`migration_report.json` is byte-identical), rows `2011c160e0f2426797aa62403a2c1f131e5cac3701a97ecebee03e604ac20ea2`,
meta `08b6dbbd39ea0a1f67ff431e0c2de30c0e2de3d7bad0c69b05ce1f4e294ecd74`,
TEXT `43ff9c92e0a4f8c2473a6ea1971a57d6c4286d1cf459baccbdaaa34589207e56`,
quarantine `9b1fef3b564d21359de91af59231c806f9b04aa914947a0a5e925ff779a16d35`,
overlap_flags `f6f0ba3303bcc7693c6f3e04bfc9766a11986249dc1b9a3f0af4cd2ee21a802e`,
adjudications (empty) `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`,
catalog_fragment `19ef359c2b25b92e90ead6f5d88d6094b679e1874f22d508ef452cdfadfed898`,
benchmark_families `c454fed921742b44f34a984f028fc5cec920bc60ab16e228e49bdd1ddb45f5ac`.
Ingest also lists one adjudication phrase with status `proposed`; it counts for nothing (0 approved adjudications).

## Comparison with out_full2

- Common v2 ids: **1,106**, with identical state and label. Only in `out_full2`: 30 (exactly the fractional rows). Only in `out_full3`: **2**.
- The 2 added rows are both noul, domain `multi_agent_coordination`
  (`...-0019-para-state-noul-possibility`, `...-0114-para-state-noul-fact_verification`).
  In `out_full2` each was quarantined as `near_duplicate`. Each is a near-duplicate of a
  fractional-score row (5-word shingle Jaccard 0.924 and 0.976; partners
  `...-0019-para-state-score-0` and `...-0114-para-state-score-1`) that is not one of the 30 staged rows. `out_full3` drops fractional rows before
  clustering, so the noul twin becomes the cluster representative. Neither twin is protected, so this is not a leak, but it means `out_full3` is **not a subset** of the set the evaluation gate has already passed.
- Ledger changes `out_full2` to `out_full3`: 1,970 rows. Almost all are reason relabels to `rejected/fractional_score_label` (1,903 in total in `out_full3`:
  916 leakage, 726 near_duplicate, 227 benchmark_family, 30 formerly eligible, 2 legacy_eval_split, 2 other), plus 64 near_duplicate -> leakage, 1 label_conflict -> leakage and the 2 near_duplicate -> eligible above.

## Open items (unchanged by this run)

1. Owner authorisation of the `restrictive` generator-terms verdict.
2. Evaluation gate on `out_full3` (the 2 added rows are not covered by the `out_full2` PASS). Owned by the evaluation session; not duplicated here.
3. Decision whether the 2 near-twin rows should stay (1,108) or be removed to make the set an exact subset of `out_full2` (1,106); this is an ingest ordering choice (apply the fractional exclusion after clustering to get 1,106).

## Evaluation gate on out_full3 (added after the evaluation session ran it)

Re-read from the report files, not from the session's summary:

- `out3_gate_salvage_only.json`: result **PASS**, `report_sha256` `6327a80803bf3cc54e62c83e9cd36b253c53e3cf13f87a318892c5c38ebb0cae`
  (file sha256 `4cbe07e70a04080fa39df379eb14031043a4cf0e0f6c1f7a9dd7235c3373b09c`). All seven checks (provenance, split_disjoint,
  exact_overlap, near_duplicate, jevbench_overlap, stsb_sentinels, protected_hashes) report 0 violations. The input digests it records match
  `out_full3`'s `TEXT.jsonl`, `meta.jsonl`, `rows.jsonl` and the 71,334-hash `protected_hashes.txt`.
- It covers the 2 rows added in `out_full3`. Caveats: **unbound** (`binding` is empty, so `decide` will not accept it); leakage only (no licence, generator-terms or label-validity check);
  the 2 added rows had no registry split and were placed in train provisionally with intake's cluster ids, so `split_disjoint` cannot judge them and their cross-split protection rests on the near-duplicate check (no pair found);
  the 1,106 common rows took split and cluster ids from the registry's `out2` export.
- `out3_gate_salvage_plus_generated.json`: result **FAIL** (`report_sha256` `a5e1b3b54d8654af0f901fcfa1f881724536b7e7b65e68ae142cccad8dbe797b`): `protected_hashes` fails because the generated rows carry no item hash and no protected list was given; the other six checks show 0. It is not a pass and must not be cited as one.

Net effect on the open items: item 2 (a gate run covering the 2 added rows) is now done for leakage, unbound.
Items 1 and 3 and the licence/label authorisations are unchanged. All 1,108 rows stay QUARANTINED; admitted rows: 0.
