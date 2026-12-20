# V3 research-only leakage audit: strict5, repaired strict5 and R1 (v1, 2026-12-20)

Evidence class: `research_only`. This is a leakage audit against independent references. It is not publication evidence, and it admits no data.

Standing status: canonical V2 global leakage gate stays FAIL, V2 stays quarantined, formal P2 stays blocked. No protected reference, dataset or worktree was changed.

## Result

| Item | Result | Evidence |
|---|---|---|
| strict5 original (1,212 rows), separate seen sets | FAIL | 17 exact + 2 near against S2R4 eval. Gate report `1ccdabbb9e66436e16dbce09c3801cb02c8397caa83542efc6f76ca712733c86` |
| strict5 repaired `STRICT5_R1_eval_disjoint` (1,150 rows) | PASS (leakage only) | 0 exact, 0 near. Gate report `000696a69ebb5f2775d13cf8a7b0e8b11e64f6625d5d244d7187d48bc5788294` |
| R1 train vs R1 eval and protected pools | PASS (near/exact only) | 0 exact, 0 near |
| R1 gate, all 7 checks | FAIL | provenance only: `104d4e79ab928a12eae827e71fff7e5266df25685f65f82938694619834da8c4` (7,772 representative rows; 42,343 `benchmark_family` rows in the full-row audit) |
| `OUTPUTS_p0c.sha256` against actual files | PASS | 11 entries, 0 not OK, recomputed by independent code |

The independent script and the gate driver agree on the strict5 pair counts (17 exact, 2 near), so the earlier hidden-pair bug is reproduced by two implementations.

## Method

`model/scripts/v3_salvage_audit/independent_near_audit.py` (sha256 `5b731eaee960dcc98a72a944e030352baa5eb1fe759968a3c2e40b39205c75f4`) uses only the standard library. It re-implements `normalize_state` (NFC, casefold, non-word characters to space, whitespace collapsed) and the character 5-gram Jaccard test (threshold 0.7). It does not import the gate. Train and other-pool state sets are kept apart, so an eval state equal to a train state is reported as an exact pair and never dropped. Near pairs are counted over distinct states, so the counts are state pairs, not row pairs.

Run with `python3 -I independent_near_audit.py CONFIG OUT` on the CPU host (exit code 0, about 78 s). The seal check ran `sha256sum -c` (0 non-OK lines) and the script's own recomputation (same result).

## Near and exact pairs (distinct states)

| Train set | Other pool | rows / distinct states | exact pairs | near pairs |
|---|---|---|---|---|
| strict5_original | authored144 | 144 / 108 | 0 | 0 |
| strict5_original | authored_holdout | 255 / 198 | 0 | 0 |
| strict5_original | dev_800 | 828 / 789 | 0 | 0 |
| strict5_original | eval_S2R4 | 1061 / 191 | 17 | 2 |
| strict5_repaired | authored144 | 144 / 108 | 0 | 0 |
| strict5_repaired | authored_holdout | 255 / 198 | 0 | 0 |
| strict5_repaired | dev_800 | 828 / 789 | 0 | 0 |
| strict5_repaired | eval_S2R4 | 1061 / 191 | 0 | 0 |
| R1_train | authored144 | 144 / 108 | 0 | 0 |
| R1_train | authored_holdout | 255 / 198 | 0 | 0 |
| R1_train | dev_800 | 828 / 789 | 0 | 0 |
| R1_train | eval_R1 | 1061 / 191 | 0 | 0 |

Train sizes (rows / distinct states): strict5 original 1212 / 425, repaired 1150 / 408, R1 63978 / 11523.

The two near pairs in strict5 original are the synthetic groups `game_strategy-0122` (Jaccard 0.9893) and `safety_moderation-0062` (0.9329).

## R1 ids, checked on R1's own files

| Check | Value |
|---|---|
| train / eval rows | 63978 / 1061 |
| ids unique in train / eval | True / True |
| train-eval id, cluster, merged-cluster and state overlap | 0 / 0 / 0 / 0 |
| ids in `heldout_6400` (train / eval) | 0 / 0 |
| ids in JevBench easy, hard, original, dev_800, authored sets | all 0 (train and eval) |
| train research tier | {'benchmark_derived_train_only': 42343, 'synthetic_provider_terms_unresolved': 21635} |
| eval research tier | {'synthetic_provider_terms_unresolved': 1061} |
| train rows with `benchmark_provenance` / eval rows | 42343 / 0 |
| `research_only` true on every row | True |
| rows with `releasable` true | 0 |
| id sets versus parent S4R5 (only in R1 / only in parent, train and eval) | {'eval_only_in_parent': 0, 'eval_only_in_r1': 0, 'train_only_in_parent': 0, 'train_only_in_r1': 0} |

The id checks are id-level. The state, cluster and near checks above cover the content level.

## Artifacts (sha256)

| Artifact | sha256 |
|---|---|
| independent audit output `indep_near_audit.json` | `c3571634617bc52f27591a5a23634008c0f92c8fd87695c0d891cfe71778e7de` |
| strict5 original gate (driver `f11_gate_ingest.py`) | file `7f40d2273044eb4079f3b5db12aa92dddbfd32bba2b7ced29bc2b648b66dd23c`, report `1ccdabbb9e66436e16dbce09c3801cb02c8397caa83542efc6f76ca712733c86` |
| strict5 repaired gate | file `ce1cef1892464442e333555602371a67b2df5c898ae762d12223836cc6592bfe`, report `000696a69ebb5f2775d13cf8a7b0e8b11e64f6625d5d244d7187d48bc5788294` |
| R1 independent gate | file `373641817edc2dfd527cc438001bf1cd9a3942178a3ff5f618340b31eff339d0`, report `104d4e79ab928a12eae827e71fff7e5266df25685f65f82938694619834da8c4` |
| seal `OUTPUTS_p0c.sha256` | `3c7b534911d9634e4186c0cead1f6d468c5ceebaa22829501d8348e000e4ed3d` |
| seal `OUTPUTS_p0d.sha256` (covers the script copy, config and audit output) | `d033ffaec6968cbae518c9ca3be6aad6865ec79d4eb1f7fc802459d7f3acb689` |

Inputs: S2R4 eval `e4d31d1601b6d318bd12b8fb37aa6fb1752fd33854b1c0d93d4fa84710aab0d6`; R1 train `b48757b5c4c9609f84f354f3958d4955eac2cd5f3c464f26a00e9c81f9edf176`; R1 eval `8e9fdf891c3901017c2d3fc8d544ecf9a0ecca500fb4c3f82e1bbf446c9d128d`; repaired strict5 rows `5c0a079dd7099fbba5f6b215b266da1640606af35c09958bc1e1e7496c8ee4dc`.

## Limits

- Pairs are against independent references only (S2R4 eval, R1 eval, dev_800, authored sets). The V2-derived pools are not part of this audit.
- Licence and generator terms are not gated here. Provider terms for synthetic rows stay unresolved.
- Within-train near-duplicates are not checked.
- A PASS says nothing about admission. The 42,343 benchmark-derived R1 rows still fail provenance and can never appear in an eval.
- Exit codes: independent audit 0, both `f11` gate runs 0. The earlier registry gate runs did not record exit codes.
