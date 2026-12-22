# 82 — V3 clean salvage audit and wave2 production (2026-12-22)

Scope: CPU host only. V2 leakage FAIL and its pin are unchanged. Nothing in this note is admitted; all batches stay `accepted: false` pending the owner's generator-terms/licence decision. Artifacts are under `results/v3_production/`.

## 1. Independent registry audit (`已验证`)

Re-ran `data/v3/evidence/forensics/verify_all.py` from `main` (53b002a) on the current S2R4_strict and S4R5_train_only artifacts (read-only, 8 worker processes to avoid load):

- 44 PASS, 0 FAIL, exit 0; report `results/v3_production/registry_verify_all.out` (sha256 `42a42f19d362d25602f379c858b3bbc1bf8cbd87ee7d945ddc93f0555502debb`).
- Covers manifest self-hashes, file hashes, counts, parent binding, S4R5's 42,343 exploratory rows all `train_only` and in train, no exploratory row in eval, v3.3 family binding, duplicate-content checks, every cluster in one split, exhaustive train-vs-eval char-5-gram Jaccard >=0.7 under both definitions (0 pairs), independent/abstention/external-val reference hits (0/0/0), seed-template lineage (39,734 seeded-domain rows all exploratory), and the ingest `lineage_exclusions` sets.
- This is the current registry state: S2R4 = 22,696 strict, S4R5 = 65,039 (63,978 train / 1,061 eval). It is an integrity check, not admission.

## 2. Clean eligible V2 salvage (reproducible run)

Ran `data.v3.migrate_v2` on the pinned V2 corpus (sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`) with `results/v3_production/v2_license_verdicts.json`, no `--assume-generator-terms`, protected references = JevBench easy/hard/original, dev_800, authored holdouts, abstention eval, plus the 6,424-id heldout list. Output `clean_salvage/run1` on the CPU host.

- `eligible` = 0, `eligible_pending_license` = 16,693, `batch_written` = false, gate vacuously false, `accepted` = false. Every row is ledgered with old id, state and reason (`results/v3_production/v2_clean_salvage_manifest.json`, manifest sha256 `ae1c715ed8fcbcbda8814c497d9775aac8823f51037d67fb4613ea153880aa48`, ledger sha256 `2a4570b60a3bc46d9fcf624a372f323546550a3a8963abf903a3aaed73251cfc`). This is what the evidence permits; there is no clean V2 eligible row today.
- `results/v3_production/clean_salvage_audit_manifest.json` compares it with `migration_run4_seedfix_provisional` (sha256 `166db029bcd45ef0608e157cd20fcbef83a75c93609d96ad6b3582ee8728e5bc`): the provisional run admitted 8,907 rows with `_generator_terms: permissive`. All 8,907 are `eligible_pending_license / license_unresolved:_generator_terms` under the clean policy. No non-eligible row changes state or reason, and the other 7,786 pending rows are unchanged. `migration_run4_seedfix_provisional` and `integrated_provisional_v2plus_v3gen` must not be treated as clean or accepted.

## 3. V3-only production wave2 (independent, CPU host)

Built a fresh 2,400-prompt plan (seed 20261222, prefix `w2`, `data/generator_bakeoff/scale_cli.py`) and ran 8 deterministic shards with the Rosetta-approved free generators only (`inkling-2-small`, `ergo`, `nemochonk-flash`, `nemochonk-nano`; no other model). The key was passed through a FIFO and never written to disk. `summary`: `results/v3_production/wave2/generation_summary.json` (sha256 `6594199379c7c097a07d4ba97529ddcabb3c18692a54034d5aa24ef87b36eabf`).

| metric | value |
|---|---:|
| prompts | 2,400 / 2,400 |
| requests | 5,200 |
| elapsed (max shard) | 859.3 s |
| throughput | 6.05 req/s overall (5,200 requests / 859.3 s); shard-rate sum 6.69 req/s |
| errors | 27 (0.52%), all retried; 0 prompt failures, 0 circuit-breaker trips |
| gold-verified items (pre-final gate) | 1,955 |
| concurrency | 8 workers per shard; per-model max 16; peak in-flight 8 |
| model requests ok / errors | ergo 1,438/20; inkling-2-small 1,456/0; nemochonk-flash 1,269/7; nemochonk-nano 1,010/0 |
| latency p50 / p95 | ergo 11.0/26.4 s; inkling-2-small 4.7/9.8 s; nemochonk-flash 9.2/31.8 s; nemochonk-nano 3.2/12.1 s |

Finalised with the production gates and dedup against the full V2 corpus plus both earlier V3 generations (`results/v3_production/wave2/final_manifest.json`, sha256 `143580d505893a5b6931b7ebc1333f7ac3ac008a17918bb214d640a7b50a60ef`): `rows.jsonl` sha256 `f326bc342f8febafc12e647c14b27bf464d1a0e9221adf07ad62c9ab3a88f1b1`). 726 gate-passed, 645 selected (choice 213, noul 297, score 135), 1,678 rejected, 4 corpus near-duplicates, 0 8-gram leakage hits. Gold is program-computed; options are shuffled after generation with exact position balance.

Integrated with the earlier V3-only stage100 (100 rows) and stage1000 (998) into a new 1,743-row batch (train 1,675, dev 68 after repair), keeping V2 out:

- First independent gate result: FAIL on 3 near-duplicate pairs across train/dev (J = 0.7252, 0.7910, 0.7319); the other six checks pass.
- Repair (`data/v3/evidence/forensics/repair_wave2_split.py`): moved the 3 eval-side clusters (3 eval rows) wholly to train, totals unchanged at 1,743 and cluster-disjoint; manifests preserve every moved id.
- Re-run independent gate: PASS 7/7, report_sha256 `7af25318f352ade6c405788503dedfff87f3e2a5c87b42cea41b6aba632949f9`; item audit 0 protected hits over all 1,743 rows (139 same-state siblings audited). `results/v3_production/wave2/gate_v3wave2_r1.json` (sha256 `2b0aeecdbeff91cb54f8a1dee097d339bea2a6daab15eb42bcb1098b67c57eaa`) and item audit (sha256 `7f39ed3e735a5da126250f93fc07f7112040d070fceffba45d2c48a5d8f0fb37`).
- Final `integrated_v3wave2_r1/BATCH_MANIFEST.json` (sha256 `f9017446e777ef243ef03dbde165441ec8bb7f1d500b0c92a301ce0715dd48ca`): train.jsonl sha256 `aa9c4190b64e2927a7140a8cea1e6f4fe6362d744cf1fb0079c5dad548c8bab4`, dev.jsonl sha256 `ebf0dc3536510afc5dd32436df1aeb31ca3c1c1df75a0956c4a85c5cb4969e30`, repair_manifest.json sha256 `e487fcedac34fa3116a7511169628d9c9300e32bc91a52e6f8b66ae266c7f0c6`. `accepted: false`; only the independent leakage gate passed, not generator terms/source licences.

Code: the split repair lives in `data/v3/evidence/forensics/repair_wave2_split.py` with regression test `tests/test_v3_wave2_split_repair.py` (moved eval rows are not double-counted; moved id, cluster and totals).
