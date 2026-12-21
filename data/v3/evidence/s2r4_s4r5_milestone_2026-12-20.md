# S2R4 STRICT and S4R5 TRAIN_ONLY: milestone status (2026-12-20)

Every number here was read from files by `forensics/verify_all.py`, run end to end once on the final files: 44 checks PASS, 0 FAIL, exit 0, no process left. Output file sha256 `736f389345171fc16584c28e525607e132b8edd3ddcb5780e220a4a18884b496` (kept beside the artifacts on the host as `verify_all3_out.txt`). The script ran three times; the first two runs found real problems (below), the third is the one cited.

## Status: accepted versus pending

| set | rows | accepted | pending | why not accepted |
|---|---:|---:|---:|---|
| S2R4 STRICT | 22,696 (train 21,635, eval 1,061) | 0 | 22,696 | all synthetic from unseeded domains; ingest verdict for licence group `project` is restrictive, status verified, staged for the owner; the generator terms are unresolved (V2 records no generator per row) |
| S4R5 TRAIN_ONLY | 65,039 (train 63,978, eval 1,061) | 0 | 22,696 strict-tier | same reason |
| S4R5 exploratory tier | 42,343, train only | 0 | not admissible | benchmark-derived (2,609 source family rows, 39,734 seeded-domain rows); the eval gate floor fails them by design, with no override |

Admission is not lawful today: it needs the owner's licence decision, and no peer message or check changes that. Nothing was admitted, trained, pushed or merged.

## What went wrong, and the fix

1. S2R3 was called STRICT but 10,721 of its 33,417 rows (domains code_review 4,291, medical_triage 3,472, numerical_reasoning 1,958, legal_judgment 893, long_document 107) come from seeded domains (CodeSearchNet, MedNLI, DROP, ContractNLI, QuALITY). Cause: my seed screen used the v3.0 family list, and even the v3.2 list lacks DROP and QuALITY. The ingest agent reported it; I checked its three file hashes and joined its list to my files (10,721 of 10,721 ids found).
2. Fix, as new immutable files: `S2R4_strict` = S2R3 minus those rows, split and clusters unchanged; `S4R5_train_only` = S4R4 with those rows retiered as exploratory seed-family, `train_only` true, their clusters moved to train (516 rows moved from eval), exhaustive near-duplicate search re-run to a fixed point (0 pairs). The seeded test is the domain template's `seed_source`, independent of any denylist.
3. `S4R3` lacked the `train_only` mark on all 31,622 exploratory rows (the repair step read a rows file written before the mark was added). `S4R4` adds the mark and a bound `source_family`, but kept the tiering error of item 1, so it is superseded by S4R5 and must not be gated.
4. Recipe `v3.3` (pinned, new version; v3.2 untouched) adds DROP and QuALITY to the family denylist. A new test requires every seed in the evidence file's domain-to-seed map to hit the v3.3 list and pins that v3.2 misses exactly `drop` and `quality`; reverting `v3.3` to the v3.2 content makes it fail (mutation check done). Matching is by whole token, so a source id containing the word `drop` or `quality` is excluded too; this errs closed. Registry tests: 79 pass.

## Artifacts (host path `registry_run/forensic/out2/`, not in git)

| file | sha256 |
|---|---|
| manifest.S2R4_strict.json (self hash `manifest_sha256` `49d834d2c6252b421d350785d03325e0bf652b6446f33b6afef4a6bccaa65379`) | `1286a688b108603e7088ae58700a1aa9722cfc89d63a2fb34ad10fec3ad8835f` |
| train.S2R4_strict.jsonl | `0a68fd4c35d3980041f5dd3c4ef7183c7594c6709da8d63fb08c2a960a861883` |
| eval.S2R4_strict.jsonl (same file in S4R5) | `e4d31d1601b6d318bd12b8fb37aa6fb1752fd33854b1c0d93d4fa84710aab0d6` |
| dropped.seed_template_lineage.jsonl (10,721 ids) | `77eb83c14a9e18764f2e5d22a8821c3ff30d39aed9de8a49ef95eaa65ef4665d` |
| manifest.S4R5_train_only.json (self hash `a64f7eb5ad300351c35696f946c9ffd52427cdd180940bf24fbce8a78f576cd9`) | `d31306f6a50920390a76e43c14bc6b1ea4228bad9a09747758c8261ba8f42fc4` |
| train.S4R5_train_only.jsonl | `4feb7e3a6c667d80c8cc606929197ccd175e51dcd475813ffc867f26090e699c` |

Earlier files (S2R3, S4R3, S4R4) are unchanged and checked by hash. The self hash is the `manifest_sha256` field recomputed with `sha256_json`; the manifest file hash is a different quantity.

## What the final run checked

Manifest self hashes, file hashes, row counts, parent binding, earlier files unchanged; every exploratory row `train_only` and in train; no strict row with the mark; no exploratory or benchmark-derived row in eval; every benchmark-derived row's `source_family` hits the v3.3 denylist; no duplicate content hash in either set; every merged cluster in one split; exhaustive train-versus-eval near-duplicates under the gate and registry definitions (S2R4 1,061 x 21,635, S4R5 1,061 x 63,978): 0 pairs; 0 hits against the six independent references, ingest's 71,334 hash list, the abstention instrument and the V2 plan external/val pool; no seeded-domain row in S2R4; S4R5's exploratory set equals ingest's independent `lineage_exclusions.S4R3` list (42,343 ids); S2R4's nine domains are disjoint from the evidence file's seeded-domain map.

Not checked here: the independent gate on S2R4 and S4R5 (not run yet; the eval agent holds the paths), the exact-duplicate key difference with ingest (its key is content plus label over the whole pool; mine is content only inside the set), and the licence of production's V3-only package pool (未确认, its owner's note).

## Eval gate history for the record

S2R3 run A PASS (leakage only, report `1dc7464a4486a72e...`), not lineage-clean and not to be cited as a clean STRICT. S4R3 run A with independent references: provenance FAIL, 2,602 benchmark_family rows, other six checks 0. Both superseded.

## Independent gate results on S2R4 and S4R5 (read from the report files; report hashes read, not recomputed)

| set | mode | result | report_sha256 | detail |
|---|---|---|---|---|
| S2R4 STRICT | independent refs | PASS | `ae7910ff4909d86361875df2567eee039b3b409a3ee36c0fcb457eb4c762ab34` | 7 of 7 checks, 0 violations, item audit 0 hits; binds train `0a68fd4c35d3...`, withheld `e4d31d1601b6...`, `train_only_rows` 0 |
| S2R4 STRICT | V2-derived refs added (run B) | FAIL | `d25cca3a5cdbe3d0c7d01185fb9e54ca3dd5e2bdce16ecc8d78a34d41ae4b486` | exact 41, near 84, against abstention and external/val rows; all other checks 0 |
| S4R5 | independent refs | FAIL | `91ba0c3efcb793a457f46b409ee51b2282a78384087241ddc23e27afc448d71a` | provenance 6,281 (`benchmark_family`); six other checks 0; binds `train_only_rows` 42,343 |
| S4R5 | all refs | 进行中 | no report file yet | |

Reading: S2R4 has no leakage against the independent references. It is not disjoint from V2 text: 41 exact and 84 near pairs against V2-derived pools remain, as S2R3 had 57 and 100. Those pools are V2-derived, and whether they are protected is an owner decision. Licences, generator terms and near-duplicates inside train are not covered by these gates, so S2R4 stays 0 accepted, 22,696 pending.

Gap: the gate's benchmark floor flags 6,281 of the 42,343 exploratory rows. The rest are seeded from ContractNLI, MedNLI, CodeSearchNet, DROP and QuALITY, which are absent from the gate's floor list; they are caught only by the `train_only` mark plus the gate's `train_only_outside_train` check. A smaller provenance count is not a smaller exploratory set. The registry's recipe v3.3 list (sha256 of the file `b174b1fc9b46b56cfcd6067afe1f7be37479198a704e02e32e5de4f9cc6595b7`) covers all five sources; the gate takes its list as input, so using that list would close the gap without a code change.

## Rerun on the corrected gate floor (read from the report and audit files)

The eval agent fixed two gate bugs of its own (the built-in floor lacked mednli, contractnli, codesearchnet, drop, quality, musique, 2wiki and typeddecisions; and `run_gate` did not normalise mixed-case names such as "MedNLI") and added a full-row provenance audit, because the gate's state checks run on one row per distinct state. Its code commit is `d803e1f` (suite 2125 passed, its own report), rerun code `f1ebbda`. I did not run that code.

| artifact | result | detail |
|---|---|---|
| S2R4, independent refs, new floor | PASS, `0738e1102a4a3f5850ffa400d973ee6a34c7e656b064bfdcb87a2407a45ddad9` | 7 of 7 checks 0; train `0a68fd4c35d3...` |
| S4R5, independent refs, new floor | FAIL, `b696c41b6e8e35b062d15c803a622c7373e2c9d2d1ce661eac665a554b4b97c7` | provenance 7,772 (representative rows); other six checks 0 |
| S4R5, all refs, older floor | FAIL, `638dd283bb59281d6ab9a4c9254d393e3ce901d35649ccc7b4ecedc4ef2be0c8` | provenance, plus 235 exact and 243 near pairs against V2-derived pools |
| full-row audit S4R5 (`audit_prov_S4R5_train_only.json`) | 42,343 violations, all `benchmark_family`, over 63,978 train rows | equals the `train_only` count exactly; no strict row hit |
| full-row audit S2R4 / S2R3 | 0 violations / 0 violations | rows 21,635 / 31,840 |

Correction to the eval message: S2R4 train rows do carry a `source_family` key (21,635 of 21,635, value `synthetic`). The value is what matters: it hits no list. The S2R3 audit also passes with 0 violations although 10,721 of its rows were seeded, which shows that a source-name floor cannot see synthetic seed lineage. The lineage of S2R4 therefore rests on the domain-template screen and its agreement with the ingest lineage lists (section above), not on the gate. The results are sealed by the eval agent in `OUTPUTS_p0b.sha256` (8 lines, sha256 prefix `3a53888658c42e66`).

Status is unchanged: 0 accepted, 22,696 pending in S2R4, nothing admitted.
