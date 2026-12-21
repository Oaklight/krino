# V2 utilisation forensics (2026-12-19)

Scope: all 234,285 rows of the pinned Canonical V2 corpus (sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`). V2 stays FAIL and unchanged. Every V2 row keeps a ledger entry with every reason that fired. Nothing here admits a row: all outputs are `candidate_not_accepted`, and the license axes are unresolved or restrictive.

Method (`evidence/forensics/`): `causes.py` records every rule per row, with one index per reference (no short-circuit). `attrition.py` and `scenarios.py` aggregate and re-screen. `finalize.py` re-checks the output independently and writes the split files. Status: 已验证 for the numbers below unless marked.

## 1. Reproduction of run2

First-match reasons derived from the recorded causes equal the run2 ledger on all 234,285 rows (0 mismatches). The dedup stage reproduces run2 only with the seed string `None`: `screen()` rebinds its `seed` parameter in the row loop (`elif (seed := seed_source(row))`), so run2's dedup order used the last corpus row's seed source, not the recipe seed. With `None` the kept set is identical (22,645, 0 differences); with the recipe seed it differs on 3,265 representatives. Production fixed this (rename, regression test) and reran as run3/run4. Run1, run2 and the integrated run built on them are superseded.

## 2. First-match reason versus independent causes

| first reason (run2) | rows | also has another independent cause | first reason is the only cause |
|---|---:|---:|---:|
| benchmark_family_seed | 61,060 | 13,832 | 47,228 |
| benchmark_family | 51,893 | 29,627 | 22,266 |
| protected_shingle_hard | 46,242 | 2,902 | 43,340 |
| invalid_label | 22,744 | 21,622 | 1,122 |
| protected_shingle_needs_adjudication | 9,787 | 27 | 9,760 |
| protected_near_duplicate | 3,689 | 3,689 | 0 |
| protected_exact_content | 1,394 | 1,394 | 0 |
| public_eval_split | 816 | 726 | 90 |
| protected_heldout_id_or_cluster | 480 | 109 | 371 |

Independent causes per row: 0 causes 36,180; 1 cause 124,177; 2 causes 44,677; 3 causes 14,920; 4 causes 8,788; 5 causes 4,923; 6 or more 620.

## 3. Circular `abstention_eval`

The instrument (11,262 rows) is drawn from the canonical corpus itself: its ids are V2 ids and 10,399 of its rows are in this corpus. It is a diagnostic, not a gate.

- 110,865 rows have a cause from it; 55,337 rows have it as their only cause (43,326 shingle_hard, 9,710 adjudication, 758 exact, 1,543 near).
- Of those 55,337 rows, 8,394 are inside the instrument's 1,744 clusters and 46,943 are not (46,937 synthetic, 6 `2wiki_long_choice`).
- Against the independent references (JevBench, dev_800, authored) a shingle_hard hit is the only cause for about 14 rows. The "false positive" mass of protected_shingle_hard is the abstention instrument.
- Consequence of unprotecting it: a model trained on the freed rows contaminates the instrument for later use (scenario S5).

## 4. Labels

invalid_label 22,744 first-match rows: `not_gold_or_unanswerable` 15,266 (all `provenance=execution`; 5,765 are `-abstain-` variants, 9,501 are apigen), `score_not_level` 5,087, `noul_not_bool` 2,391. Lossless repairs implemented: noul `'true'/'false'` strings and integer-string score labels inside `0..n-1` (a `'0'` occurs, so the base is 0). Not repaired: fractional scores (0.5, 1.5, 2.5, 3.2 ...) and execution-provenance rows (no independent verification). Repair adds 0 kept rows while the abstention instrument is protected (the repaired rows are also blocked elsewhere) and 3,287 rows when it is not (S5).

## 5. Benchmark-family rows and split provenance

`source_split_gate` returns `benchmark_family` before it reads the id split token. 56,088 rows carry the family cause; 41,261 have a `-train-` or `auxiliary_train` token and no test/validation/dev token (public train provable). `mmlu_pro_short_reasoning_choice` (9,961), `hotpotqa_long_choice` (899), `race_short_passage_choice` (498) and `longbench_long_choice` (426) have no provable public split and stay excluded. The V2 `legacy_split` is a V2 re-split, not the benchmark's split (for example `-train-` ids with legacy `test`).

## 6. Protected sets used

Independent: JevBench easy/hard/original (231), dev_800 (828), authored_holdout (255), authored144 (144), frozen heldout (6,424 ids). V2-derived: abstention_eval (11,262), V2 plan external/val pool (58,708), V2 legacy eval rows (17,668), heldout rows (6,424). The aligned runs protect all of them (exact and near for the V2-derived ones; shingles only for the independent ones and the abstention instrument in run2 mode), so output rows have 0 hits against ingest's 71,334 protected hashes. A first run that did not include the three V2-derived sets had 8,784 (STRICT) and 17,204 (TRAIN_ONLY) hits against that list; the output check refused to write files. Those numbers are kept as a sensitivity run (`out1`), not as deliverables. Whether the V2 plan external/val pool is a real independent eval is an owner decision; the eval agent treats it as V2-derived.

## 7. Scenarios (aligned, deduplicated, global cross-source)

Each step relaxes one rule; dedup priority follows the step, so each set contains the previous one.

| scenario | change | screened pass | kept | choice / score / noul |
|---|---|---:|---:|---|
| R0 run2 (recipe seed) | all rules | 36,180 | 22,623 | |
| S1 | abstention_eval by cluster only | 63,927 | 35,197 | 10,911 / 6,354 / 17,932 |
| S2 = STRICT | + lossless label repair | 63,927 | 35,197 | 10,911 / 6,354 / 17,932 |
| S3 | + family rows with provable public train split | 66,549 | 37,806 | 12,219 / 7,210 / 18,377 |
| S4 = TRAIN_ONLY | + benchmark-seeded synthetic rows | 110,356 | 66,819 | 19,688 / 12,200 / 34,931 |
| S5 (option) | abstention_eval unprotected | 136,391 | 89,441 | 31,451 / 14,776 / 43,214 |

Sensitivity (`out1`, V2-derived external/val, legacy-eval and heldout-content not protected, not a deliverable): S1 44,038; S3 47,289; S4 84,118.

STRICT (S2) is 35,197 rows, all unseeded generated synthetic, 2,384 clusters, planned split train 33,544 / eval 1,653 (123 eval clusters). TRAIN_ONLY (S4) is 66,819 rows: 35,197 strict, 2,609 family-train (`benchmark_provenance.kind=source`), 29,013 seed-family synthetic (`kind=seed`), 4,897 clusters, train 65,166 / eval 1,653. Every exploratory row has `train_only: true` and is in train; a cluster holding an exploratory row goes whole to train (0 mixed clusters). The seed-family rows take the seed benchmark's train-split status from the domain template, not per row: 未确认 per row.

## 8. Licenses

No row is admissible. Under the verdict file as is (`_generator_terms` unresolved): S2 unresolved 27,380, conditional 1,978, restrictive 5,839, permissive 0. With `_generator_terms` set to restrictive (the evidence in `license_evidence.v2_salvage.json`): all 35,197 STRICT rows restrictive. Uncertain licenses are never recorded as permissive.

## 9. Checks run on the output

Independent re-screen of the kept rows through `ReferenceIndex` (six independent references) and ingest's protected-hash list: 0 hits for S2 and S4. Cluster and content hash each in one split only; no exploratory row and no benchmark-derived row in eval: 0 errors. The eval agent's gate fails any benchmark-derived row in the train pool by design, so S4 cannot pass it without an owner waiver.

## 10. Artifacts (not in the repo; sha256)

- STRICT manifest `510728f743866d9019fa0b6d25c6ea6ac87ae97d3e6a5dd490ef233bf3ac89e1` (self hash `a19137165616cc96e10a8343d3f3b4e1ac86d0c4c394406f29f742a6e2555726`); ledger `8c5f5d53...`; train `d3080bf0...`; eval `2ce62c8a...`; rows `64815884...`.
- TRAIN_ONLY manifest `5ebd0f859c0f1e871557ede481e713b1ff0da33753a477b23ff9d860ce7c40bc` (self hash `48c209d03fb834674a2240f13b66f6df4fd692ba65bc7b4f7178b765c7e065fb`); ledger `651931fb...`; train `edafda3b...`; eval `2ce62c8a...` (same eval rows); rows `78637c65...`.
- causes `436ec090cc4fc7e58cfb3f29d575708aa7107241f134c3a7d7c64ab1af0f4799`; scripts: causes `bc85ddd0...`, scenarios `47d52811...`, finalize `8075ef97...`, mkv2refs `5cb4ccc9...`.
- Each ledger has one line per V2 row (234,285), with state and every reason.

## 11. Owner decisions

1. Accept `restrictive` generator terms, or none of these rows can be admitted.
2. Whether the V2 plan external/val pool and the V2 legacy eval rows are protected references.
3. Whether the exploratory tier may exist at all, and a waiver of the benchmark-family floor for it.
4. Whether abstention_eval stays protected by cluster (S1 to S4) or is released (S5, instrument contaminated).
5. Fractional scores and execution-provenance labels.

## 12. Independent gate result and repair (supersedes the S2 and S4 files in section 10)

The eval agent's leakage gate FAILED the first STRICT set (S2, 35,197 rows). With only the independent references plus ingest's protected hashes it passed provenance, split disjointness, exact overlap, JevBench, STS-B and protected hashes (0 item hits), and failed near-duplicate: 27 train-versus-eval pairs at character 5-gram Jaccard >= 0.7, across different groups that the cluster split had separated (report sha256 `e72bd4d117b4704acef9d88162b215559faba7cf640395fd3f942b9a9ffbf3fa`). With the V2-derived pools added as informational references it found 85 exact pairs (80 label conflicts) and 168 near-duplicate pairs (report sha256 `71f82d29bc13204e51c51cd4c6f54343abeb37a088f2c446614e78a29a7c8ec7`). The exact pairs are synthetic rows whose state equals a ContractNLI row: the seed map labels those domains as unseeded, so the family and seed screens could not see it. My earlier "0 hits" check covered only references and hashes, not train-versus-eval near-duplicates, so it could not catch this.

Repair (`forensics/repair.py`), new files only:

1. Lineage screen of strict-tier rows, independent of the seed map: state text equal to, or at least 50% 8-gram covered by, any non-synthetic V2 row is dropped. 1,780 of 35,197 rows dropped (666 exact state matches). List: `dropped.lineage_screen.jsonl`, sha256 `852cbabb38af6ce86f9420d66ac6d3990e56e67d114db1963fe59237539190c3`.
2. Clusters are merged before the split when any two rows have character 5-gram Jaccard >= 0.7 (60 merges for STRICT, 119 for TRAIN_ONLY). Pairs between 0.6 and 0.7 are not merged (32,283 and 63,657 pairs); they are a known residual.
3. Split by merged cluster, same seed and fraction; a merged cluster with an exploratory row goes whole to train.

| set | rows | train / eval | manifest sha256 |
|---|---:|---|---|
| STRICT (S2R) | 33,417 | 31,784 / 1,633 | `6b7ac60fe2a176135428b0f369c43d2fa662fe81b393a772903d47978ba294f4` |
| TRAIN_ONLY (S4R) | 65,039 | 63,406 / 1,633 | `e564782e0c6646dd8503a33c5e89d0e137a39685872fc11d7d8510efdf021d13` |

Files: train S2R `1f6b72f777fa3664c85e23aaa7fc319ed15f922509f808065047012b57554c8d`, eval (both sets) `75e4971f94a171305209e8f361bb8c6066726292a2e7ccf51311e7caf60cbaa8`, train S4R `477852d35226f4d502e1e262350b9f6c65e3573fe2bc6e12bac6de8d3774c6d9`. Own checks on the repaired sets: 0 cross-split pairs >= 0.7 (same candidate generator as the merge, so not independent), 0 hits against the six independent references and ingest's hash list, no cluster in two splits. 已验证 for those checks; the independent gate on the repaired files is 未验证 until the eval agent reruns it. The TRAIN_ONLY seed-family rows still carry verbatim benchmark text by design.

## 13. Second gate result and repair (supersedes the S2R and S4R files in section 12)

The eval agent's gate on the S2R STRICT set still FAILED on near-duplicates only: 9 train-versus-eval pairs at Jaccard 0.7088 to 0.7528 (report sha256 `cd9f3aac180812fc472852bc86826a755a686525a1e69c9970b0cdad6db35c6a`). All other checks passed, item-hash audit 0 hits. Cause: my merge shingled state plus instructions with a different normalisation; the gate shingles the normalised state alone (NFC, casefold, non-word characters to space, whitespace collapsed, character 5-grams). `forensics/repair2.py` merges clusters when either definition gives Jaccard >= 0.7 (66 merges for STRICT, 132 for TRAIN_ONLY). The lineage screen is unchanged (same 1,780 rows, same list hash).

| set | rows | train / eval | manifest sha256 |
|---|---:|---|---|
| STRICT (S2R2) | 33,417 | 31,805 / 1,612 | `20c07194c6437251e555b0f83b6c466a351ce610287072cf050305925fab516e` |
| TRAIN_ONLY (S4R2) | 65,039 | 63,427 / 1,612 | `180fafc6db8e46f36adb1eb6d7db22eef7ad142a5d9945a0a0a5d6187f9c77e7` |

Files: train S2R2 `32ff5a3513ab52dd15af6b0722e5fb78d6a0e16fd0c6581fdac9acebaba85c27`, eval (both) `a24e967ef6349c94336cf6fb7d059faa912fd74f720c31d9d488af49b8198847`, train S4R2 `74c230a81d358f1983197909979d566ae3fa3e701cc939ebe432ac5e1017ef00`. Own checks: 0 cross-split pairs under both definitions, 0 protected hits, 0 clusters in two splits. The independent gate on these files is 未验证 until the eval agent reruns it.

## 14. Third gate result and exhaustive repair (supersedes section 13)

The eval agent's gate on S2R2 STRICT still FAILED on near-duplicates: 3 pairs (report sha256 `fac613f40a44c70f956be5a077a024ef67d6d6e31088ef84a95da41d16c6809e`). It recomputed two of them by hand with the definition I had stated, so the definition was not the cause. The cause was my candidate search: it indexed a bottom-128 sketch of rare character 5-grams (document frequency <= 60), which loses sibling variants that share mostly common grams. `forensics/repair3.py` replaces it with an exhaustive comparison of every train-versus-eval row pair (size-bounded only, no sketch) under both the gate's and the registry's shingle definitions. It merged the clusters of every pair with Jaccard >= 0.7, re-split, and repeated: 382 row pairs in the first pass, 0 in the second (both sets share the same eval rows).

| set | rows | train / eval | manifest self hash (`manifest_sha256` field) |
|---|---:|---|---|
| STRICT (S2R3) | 33,417 | 31,840 / 1,577 | `a0b67d7a69f61b98adb6a71478999e3fcbe51baa0290b7255d1b34628997346c` |
| TRAIN_ONLY (S4R3) | 65,039 | 63,462 / 1,577 | `a820cb756b1de1cfee982e722e6588ebf0ba321d033a8354ff613249a7a2144a` |

Files: train S2R3 `bb629f5dc2aac58359d9b18e4e0681d5f2a0fceb0a29da8cd1726dfbb33e9531`, eval (both) `605cfa2766ac078b0beb5a20f00a4170fc78b8ce792c9be3951dcb76ef27f7d8`, train S4R3 `40c724cbe645c6dd2e9b8c9173950ce64a1b5e0fa50ed978ab34a958f8716ef2`. Own checks: 0 cross-split pairs >= 0.7 by exhaustive comparison, 0 protected hits, no cluster in two splits, no exploratory or benchmark-derived row in eval. Pairs between 0.6 and 0.7 are not merged. The independent gate on S2R3 is 未验证 until the eval agent reruns it. Run B (V2-derived pools) for earlier versions reported 57 exact and 109 near pairs for S2R; those pools are informational and I have not tried to remove them.

## 15. Independent gate on S2R3 STRICT: leakage PASS (not admitted)

The eval agent's gate, run A (independent references only), PASSED on S2R3: 7 of 7 checks with 0 violations, item-hash audit 0 hits against the independent references, V2's official heldout and non-train items, and ingest's 71,334 hash list. Report `report_sha256` `1dc7464a4486a72efaed072a59a901c309048eea4633c141b73804bf6add8127`, report file sha256 `906f0c7d91c466296e146cfa0ee7362eb9f41c4838cde24f0e3151098f9e8ecc`. It bound train `bb629f5dc2aac58359d9b18e4e0681d5f2a0fceb0a29da8cd1726dfbb33e9531` and eval `605cfa2766ac078b0beb5a20f00a4170fc78b8ce792c9be3951dcb76ef27f7d8`, with `refs_mode=independent` and `admitted=false`.

What the pass does not cover: licenses and generator terms (all 33,417 rows stay restrictive or unresolved, so none is admitted); the state-level checks ran on one row per distinct state (27,984 sibling rows share a state with a gated row and are covered by the item-hash audit only); near-duplicates inside train are not checked; run B (V2-derived pools) was not run on S2R3 and earlier run B results still showed V2 sibling pairs. S4R3 (TRAIN_ONLY) was not gated: it fails the benchmark-family floor by design.

## 16. Correction (2026-12-20): S2R3 is not lineage-clean

10,721 of the 33,417 S2R3 rows come from seeded synthetic domains whose seed benchmarks were missing from the family list used by my screen. Sections 12 to 15 describe leakage checks against references and are accurate for that, but "STRICT" for S2R3 and S4R3 was wrong. The corrected sets are S2R4 (22,696 rows) and S4R5; see `s2r4_s4r5_milestone_2026-12-20.md`.
