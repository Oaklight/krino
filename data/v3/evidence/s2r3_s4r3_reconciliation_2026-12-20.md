# S2R3 versus S4R3: read-only final reconciliation (2026-12-20)

Scope: the two candidate sets on the CPU host under `registry_run/forensic/out2/`, the eval gate reports under `eval_gate/run4_v3only/`, and the commits `3ddbac3` (registry, this branch) and `408b95c` (ingest, branch `feat/v3-ingestion-audit` only). Nothing was written to any dataset, nothing was admitted, trained, pushed or merged. The checks wrote to stdout only; the verification script was copied to a temporary file on the host and removed afterwards. Script: `forensics/verify_final.py`. Its sections ran in two invocations (the first stopped at a list-typed `near_pairs.json` while reading gate reports, which I fixed); the committed script is the union, and the combined form was not run end to end.

## Verdict

No set is admitted and none is admissible: license axes are unresolved or restrictive for every row. S2R3 (STRICT) passed the independent leakage gate, run A only. S4R3 (TRAIN_ONLY) has no gate report. One defect found in S4R3 (section 5).

## 1. Manifests, files and counts (已验证)

Commands (host paths relative to the registry scratch tree): `sha256sum manifest.*.json train.*.jsonl eval.*.jsonl dropped.lineage_screen2.jsonl`; `wc -l` on the same files; manifest self hash recomputed with `data.intake.normalize.sha256_json` over the manifest without its `manifest_sha256` field.

| set | manifest self hash (`manifest_sha256`, recomputed = field) | manifest file sha256 | train | eval |
|---|---|---|---|---|
| S2R3 STRICT, 33,417 rows | `a0b67d7a69f61b98adb6a71478999e3fcbe51baa0290b7255d1b34628997346c` | `a990023659bfc2aeec5c82b0dc010b386bc8fe238d4cac4fcaff1d641eb2a66c` | 31,840 rows, `bb629f5dc2aac58359d9b18e4e0681d5f2a0fceb0a29da8cd1726dfbb33e9531` | 1,577 rows, `605cfa2766ac...` |
| S4R3 TRAIN_ONLY, 65,039 rows | `a820cb756b1de1cfee982e722e6588ebf0ba321d033a8354ff613249a7a2144a` | `4ffddd778e1f9289a03448b8f4512b983da25b1ab633a33528a66bc4cd5e203d` | 63,462 rows, `40c724cbe645c6dd2e9b8c9173950ce64a1b5e0fa50ed978ab34a958f8716ef2` | 1,577 rows, `605cfa2766ac...` |

Full eval hash (both sets, one file): `605cfa2766ac78b0beb5a20f00a4170fc78b8ce792c9be3951dcb76ef27f7d8`. Line counts equal the manifest counts for all four split files. Lineage drop list: 1,780 lines, `852cbabb38af6ce86f9420d66ac6d3990e56e67d114db1963fe59237539190c3`. Both manifests have `status=candidate_not_accepted`. S2R3 tiers: strict 33,417. S4R3 tiers: strict 33,417, exploratory family-train 2,609, exploratory seed-family 29,013. The manifest self hash and the manifest file sha256 are different quantities; earlier messages named the self hash.

## 2. Processes (已验证)

`pgrep -u <user> -fa` on the patterns repair, scenarios, causes, finalize, train: 0 matches. One unrelated long-running forensic process of another session was visible (`run_forensics2.py`); it is not mine and I did not touch it.

## 3. Gate statuses (已验证 from the report files; report hashes were read, not recomputed)

| set | run | result | detail | report_sha256 prefix |
|---|---|---|---|---|
| S2R | independent | FAIL | near_duplicate 9 | `cd9f3aac180812fc` |
| S2R | all refs | FAIL | exact 57, near 109 | `a1300695aebc7554` |
| S2R2 | independent | FAIL | near_duplicate 3 | `fac613f40a44c70f` |
| S2R2 | all refs | FAIL | exact 57, near 103 | `f82cadefd656edd4` |
| S2R3 | independent | PASS | 7 of 7 checks, 0 violations | `1dc7464a4486a72e` (file sha256 `906f0c7d91c46629...`) |
| S2R3 | all refs | not run | | |
| S4R, S4R2, S4R3 | any | not run | no report file | |

The S2R3 report binds train `bb629f5dc2aa...`, withheld `605cfa2766ac...`, `refs_mode=independent`, `admitted=false`, `train_only_rows=0`, `same_state_siblings_not_state_gated=27984`; both prefixes equal the files in section 1. Scope of the pass: leakage only, one row per distinct state for the state checks, no in-train near-duplicate check.

## 4. Benchmark-floor reason for S4R3 (counts 已验证; gate outcome 未验证, not run)

`check_provenance` in the eval gate (`model/evaluation/v3_batch/leakage_gate.py`) fails a train-pool row when its `source_id` or `source_family` hits the family denylist (`benchmark_family`) or its origin split is not a train split. Applying the production family list to the `source` of every S4R3 train row: 2,609 rows hit (STS-B 856, PIQA 766, TabFact 445, SWAG 256, HellaSwag 162, LogiQA 69, CommonsenseQA 55), all in tier `exploratory_family_train`. S2R3 has 0 hits. So S4R3 would fail the floor because of those 2,609 rows. The 29,013 seed-family rows have `source=synthetic`: the source-based floor does not see them, and their benchmark lineage exists only in the `benchmark_provenance` field. A pass on provenance would therefore not mean those rows are free of benchmark text. The gate takes its denylist as an input, so its list may differ from the production list used here (未验证).

## 5. Defect: `train_only` mark missing in S4R, S4R2 and S4R3 (已验证)

The eval contract wants `"train_only": true` on every exploratory row. Counts of exploratory rows carrying it: original S4 train file 31,622 of 31,622; S4R, S4R2 and S4R3 train files 0 of 31,622. Cause: `finalize.py` added the mark to its own output only, while `repair*.py` read the earlier `rows.S4_seed_family.jsonl`, which has none. My messages to the eval agent that said exploratory rows carry the mark are wrong for S4R, S4R2 and S4R3. The `tier` field is present on every row and is the only marker. Fix (not applied, because datasets are not to be modified in this task): set `train_only=true` where `tier != "strict"` in the repair step and write a new file set. A gate on S4R3 as it stands would not exercise the eval rule that fails a train-only row outside the train pool.

## 6. Comparison with the commits

- `3ddbac3` (this branch, report section 15): the S2R3 figures it records equal the files: train/eval hashes, manifest self hash, report hash prefix, 7 of 7 checks, `admitted=false`. Its statement that S4R3 was not gated is true (no report). Section 7 of the same report says every exploratory row has `train_only: true`; that holds for the superseded S4 files only.
- `408b95c` (ingest, local to `feat/v3-ingestion-audit`): under `train_only`, exact and near overlap with V2-derived references now block as in `strict`; only phrase overlap with V2-built sets is released; the forensic cause table records `id_split_token`. Check against my sets with `ReferenceIndex` (exact and near, original definition): S2R3 and S4R3 each have 0 overlaps with the abstention instrument and with the V2 plan external/val pool, and no row is its own reference. So both sets are consistent with the blocking rule `408b95c` adds. I did not run ingest's code, and I did not compare its `id_split_token` with my train-token rule row by row (未验证).

## 7. Still open

License verdicts (`restrictive` generator terms), the exploratory tier and the family floor, the V2 external/val pool as a protected reference, the fate of the abstention instrument, fractional and execution-provenance labels: owner decisions. The 0.6 to 0.7 near-duplicate band is not merged.
