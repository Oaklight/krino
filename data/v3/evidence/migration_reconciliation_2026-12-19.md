# V2 -> V3 migration reconciliation (read-only), 2026-12-19

Scope: compare the pilot, `migration_run1`, `migration_run2_provisional` (production),
ingest's `out_full_c8fd483` / `out_full2` and the registry's manifests over the pinned
V2 file (sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`,
234,285 rows, V2 leakage gate status FAIL and unchanged). Nothing was written to any
run directory, to protected data or to the V2 file. Numbers below were recomputed from the
artifacts named in the tables. Directory names are relative to the shared V3 work area on the CPU host.

## Verdict

**No clean eligible V3 batch exists.** Admitted rows: **0**.

- The 1,136 ingest-staged rows (registry manifest `d8cc3371...`) are held as **QUARANTINED, not admitted**: licence verdict `restrictive` (generator provider terms) is not authorised, and the independent evaluation gate has not been run on them.
- The 30 fractional-score rows among them (labels 0.5 x4, 1.5 x14, 2.5 x12) are **QUARANTINED**: ambiguous labels, owner decision pending. The set without them is 1,106 rows (choice 296, noul 734, score 76), equally held.
- Production's provisional batch (8,933 rows) is not clean either (below).

**Correction to my own earlier report:** the registry manifest `m3.json` marks the 1,136 rows `accepted` (recipe v3.2 permits `restrictive`). Ingest's contract says the registry accepts only after the independent gate passes, and the owner's rule says to write a batch only after the V3 gate passes. That acceptance was premature. For every purpose they are QUARANTINED until the owner authorises them and the gate passes. The manifest was not altered.

## Runs

| run | rows read | eligible | pending licence | quarantined | rejected | manifest sha256 | ledger sha256 |
|---|---:|---:|---:|---:|---:|---|---|
| `migration_pilot` | 234,285 | 0 | 54,343 | 128,133 | 51,809 | `8b950168f830a90c03abb873ce23a5c340a7e18934fb30494d6f31fd7b9ca602` | `5a3a0a29655ff4ba9073cd5bfb567ab1248ab6eba59f61f09aa895e932e6ab87` |
| `migration_run1` | 234,285 | 0 | 16,718 | 175,361 | 42,206 | `e22fd130213576add33357fb79e67fa2e04068918b2985ca6ed299484c892b16` | `cbe75a6fd778b44bf5b21cad37f4ddff0bccf4aa8ecb46b792dd92d07199fbe1` |
| `migration_run2_provisional` | 234,285 | 8,933 | 7,785 | 175,361 | 42,206 | `f7099492eba9ea30ca3f412baff6bf5b649f8cbe66f2c23fafcbe121f4907b76` | `bcc05e33a417812e3a0b7cbe6f7bbcfea443b0884f1b45898e0aa6c956d85110` |
| ingest `out_full_c8fd483` | 234,285 | 1,136 | n/a | 61,212 | 171,937 | `f0ff654de3b67679022966e046af08470a6c763510c8d525c3795e1c8d4bd27c` (staged dir) | `ad26768c7c5b979c50497d1c9a4d7eccfcaccdec7ec21f671471bef050dfa8dd` |
| ingest `out_full2` (NFKC fix) | 234,285 | 1,136 | n/a | 61,212 | 171,937 | `3d4ef821d42fb7a64e194b11e052a00e95a98f24b0cc8dd3d8ed47b99f9ad51d` (staged dir) | `ad26768c7c5b979c50497d1c9a4d7eccfcaccdec7ec21f671471bef050dfa8dd` |

Other hashes: `migration_run2_provisional/rows.provisional.jsonl` `807b3b4362d8f2e9b5e5a216590cb1b8cc46fcbecd69a85d281af8edb5ba7fac`;
registry `out2/m3.json` file `30bef61aa442b5870b1bcdae6212b74cce28925cde334f422532c391d158a4ea`, sealed `manifest_sha256` `d8cc33710bf51311eb5aa8f71f4989ea628c7eeb434b14c2d47e89f6c4d9bd32`
(first run `out/m3.json`: sealed `a03c1c80eb9bd38608003db4723048ff3f258b836a46e557a839b9e37790aab4`);
`out2/leakage_rows.jsonl` `f41413bc887c793f5d48f5a1b0f9d8c5bb59d9e2d6ac532fbffbefbc5f10ba8f`;
`out2/report.json` `46a29407f0b5e53dd4d06da54eb435e7aeaed277ce1d2dc60fe341090b6dc0d6`;
`out2/ledger_registry.json` `464544ff45b3b4a527e565f67c3eaef19bc67328df17c7eb550068995b96d413`;
ingest `protected_hashes.txt` of `out_full2` `4c6aa0704191fa847782c58e27364bc8a35e73147ad84ccf667b6c4b2f72a881` (71,334 lines; the `out_full_c8fd483` file had 71,822, so the NFKC-inside-hash change merged 488 variants).

The two ingest ledgers are byte-identical, so the NFKC fix changed stored text and hashes of
protected references only, not a single row disposition.

## run1 versus run2_provisional (the only difference)

`migration_run1` pending 16,718 = 8,933 (blocked only by `license_unresolved:_generator_terms`) + 5,665 `synthetic:code_review`
(unresolved) + 1,853 `synthetic:numerical_reasoning` (conditional) + 170 `2wiki_long_choice` (conditional) + 97 `synthetic:long_document` (unresolved).
`run2_provisional` flips exactly the 8,933 generator-terms rows to `eligible` through
`provisional_assumption: {"_generator_terms": "permissive"}`. That assumption contradicts the evidence file
(`data/v3/evidence/license_evidence.v2_salvage.json`: Anthropic and OpenAI terms forbid training competing models, verdict restrictive).
Its gate reports `passed: true` with `checks: {}`, which is a vacuous pass. By task it is choice 2,844, noul 4,223, score 1,866.
The 7,785 still pending are seeded-domain rows (codesearchnet, drop, quality, 2wiki seeds), which are benchmark derivatives under the owner rule and are excluded by ingest.

## run2_provisional (8,933) against ingest's ledger (same v2 ids)

| ingest disposition / reason | rows |
|---|---:|
| quarantined / leakage | 5,238 |
| quarantined / near_duplicate | 2,288 |
| eligible / migrated | 881 |
| quarantined / exact_duplicate | 364 |
| rejected / benchmark_family | 148 |
| rejected / legacy_eval_split | 11 |
| quarantined / pii | 3 |

Independent check that does not depend on either pipeline's shingle logic: **1,781** of the 8,933 provisional rows have a `norm_sha256`
that is an exact member of ingest's protected-hash list (reasons in ingest's ledger: exact_content 1,211, near_duplicate 436, exact_duplicate 83, typed_decisions 40, legacy_eval_split 11).
The registry's 1,136 have 0 exact protected-hash hits. So the provisional batch is not a clean batch, and only 881 of its rows are in the 1,136.

## The 1,136 rows (registry `out2`)

- choice 296, noul 734, score 106; split train 1,040 (281/658/101), eval 96 (15/76/5); 301 clusters, 16 eval clusters.
- Registry steps: build-batch, screen, accept, split, `ci-gate`, `verify` all ok. Exclusion counts per reason match ingest's ledger row for row (233,149 rows, 15,052 reasons).
- 0 exact, 0 near and 0 shared 8-gram overlap with the 998-row V3 synthetic staging; 0 pairs with Jaccard >= 0.8 inside the set.
- Against production's batch: 907 content hashes in common (881 shared v2 ids with identical `norm_sha256` after the NFKC fix), 229 only in the registry set (192 production near-duplicate representative differences, 30 fractional score labels, 7 resolved by the NFKC fix).
- 1136 rows x licence `restrictive` and 30 fractional rows: held as QUARANTINED as stated above.

## Evaluation gates

- The independent leakage gate and the bound-PASS rule for `decide` exist on branch `feat/v3-batch-evaluation` (commits `5dc1ed5`, `714594a`).
- **No gate report (PASS or FAIL) exists** in the repository or the run directories I could read, so no result is claimed. The V2 leakage gate script's FAIL on Canonical V2 is unchanged.
- Until a PASS report bound to the registry manifest sha exists, nothing here is promotable.

## What would change the verdict

1. Owner authorises the `restrictive` (generator terms) verdict for the 9 pure-generation domains, or rules it out.
2. Owner or evaluation decides the 30 fractional-score rows (exclude -> 1,106 rows).
3. The independent gate runs on `out2/leakage_rows.jsonl` and returns PASS, bound to manifest `d8cc3371...`.
4. Only then is the batch written; until then the count of admitted rows stays 0.
