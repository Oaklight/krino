# Canonical v2 leakage audit and fail-closed gate — 2026-12-18

**Status:** FAIL — residual exact and near-duplicate overlap remains in active scored evaluation sets; no data or plan file was modified.
**Issues:** data-leakage audit follow-up (owner-critical); canonical v2 freeze and evaluation-plan contamination review.
**PRs:** none (isolated worktree only; no push).

This note audits canonical v2 (`c4c07861...`), the active 20k judgement plan (`e191cd4c...`), the evaluation plan (`6388641e...`), heldout IDs, JevBench public, and every source benchmark test split scored by the legacy source-evaluation path. It reproduces the historical 100 exact duplicates and the STS-B sentinel finding, then distinguishes fixed items from residual items. It also adds a fail-closed gate and regression tests. The gate verdict on the audited configs is **FAIL**; fixes require reviewed data/planner/split actions and are not applied here.

## 1. Inputs, pins, and scope

| input | rows | sha256 |
|---|---:|---|
| canonical v2 | 234,285 | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` |
| canonical v1 (historical archive only) | 243,366 | `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6` |
| plan `e191cd4c` (20k, all splits) | 20,000 (usable 19,392) | `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844` |
| evaluation plan `6388641e` | 130,701 (prompts 677,369) | `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334` |
| heldout manifest | 6,424 IDs | `aeb3c43b6a36ef50c58004b84493782e637fb244c7504e4f22ca037901391221` (ids `492ee0afd47bfe819dee690127b8cfc2fab8c39fe10c4ebd6293754a53dcf87b`) |

Scored sets discovered and checked: JevBench public (231), dev_800 (828), authored_holdout (255), authored144 (144), heldout_6400 ID manifest (6,424 IDs), abstention eval (11,262), evaluation-plan `val` usable (41,232), `val` non-synthetic usable (9,923), `external` usable (16,688), and 28 source benchmark files with `split=test` (262,468 rows). The 25-file `research/16` universe (253,470 test rows) plus JevBench 231 equals 253,701. Three extra files present in the data directory (`helpsteer`, `wmt_da`, `ultrafeedback`) are included in the 28-file table; they add zero exact overlaps.

Active training sets indexed for comparison:

| training set | rows | ids sha256 | qtypes |
|---|---:|---|---|
| `plan_a20k_usable` | 19,392 | `02a75b6fcebf0f2865b3e4500c4575f259dcbba7336f33190ec066a976109621` | `{'choice': 9888, 'score': 3570, 'noul': 5934}` |
| `evalplan_train_usable` | 69,644 | `79ccf3e1e31b81c6e8e92f72a632a67f0a61ee850fd83c851f6e41e16bdbce40` | `{'choice': 34753, 'noul': 21863, 'score': 13028}` |
| `canon_v2_train_nonheldout_usable` | 206,121 | `eab792df3bda9205665db8c21e317b757f1af22569df54d02bba944bca716a9f` | `{'choice': 74899, 'noul': 103771, 'score': 27451}` |

Plan/eval-plan split shape: eval plan `train` 71,993 (usable 69,644, masked 2,349), `val` 41,871 (usable 41,232, masked 639), `external` 16,837 (usable 16,688, masked 149). Masked rows are `answerable=false` noul rows. The 20k plan has 20,000 rows (19,392 usable, 608 masked noul).

## 2. Method and provenance

- Exact-match normalization uses `normalize_state` (NFC, casefold, non-word to space) and the `data/corpus_audit.py` / `research/16` rules: canonical ID, normalized state, semantic label, group, and synthetic template keys. `answerable=false` rows are excluded from training-set indexing.
- Near-duplicate method uses MinHash char 5-grams, 128 permutations, 32 bands x 4 rows/band, seed 42, LSH buckets, threshold estimate >= 0.7 (`research/48` and `corpus_audit`), vectorized numpy comparison. Signatures: `c179df7a6ec2e39ef918cd4f8da9a5514d8992ac0ca34df6c13876834147d4e0`; state keys: `36b5ce4864e2ebcee542ea89229db23ef77ef072c66683e1f37bd3e5be0f2645`. Full gate run uses hash-pinned precomputed signatures and `require_exact_jaccard=false` (estimate rule); the gate default is `require_exact_jaccard=true`.
- JevBench render rule: ID match, normalized state match, or >=3 shared 8-word shingles; JevBench state rendered with `render_jevbench_state`.
- Inputs and outputs remain on persistent shared storage; no raw dataset, canonical, benchmark, or plan file was changed, deleted, copied to the workstation, or pushed.

### Execution record (CPU-only compute host; sanitized paths)

| stage | PID | workers | elapsed | output artifact |
|---|---:|---:|---:|---|
| exact scans (stage1) | 560217 | 40 | 91.0 s | `out/stage1_exact.json` |
| historical reproduction (stage1b) | 585888 | 40 | 86.6 s | `out/stage1b_historical.json` |
| MinHash signatures (stage2b) | 588407 | 40 | 412.8 s | `out/stage2_signatures.npy`, `out/stage2_state_keys.jsonl` |
| near-duplicate queries (stage2c) | 610827 | 40 | 75.3 s | `out/stage2_near.json` |
| formatting audit (stage3) | 601928 | 40 | 62.6 s | `out/stage3_format.json` |
| gate active config | 621590 | 40 | 100.0 s | `out/gate_active_result.json` |
| gate full config (28 source files) | 623571 | 40 | 163.1 s | `out/gate_all_result.json` |

Throughput: signature generation 317,934 unique states in 412.8 s (~770 states/s at completion; 562-1,014 states/s logged), deterministic merge by source/shard, bounded worker pool 40, no all-pairs comparisons.

Commands (paths are placeholders; full paths live in the non-public host artifact note):

```bash
python3 scripts/check_v2_leakage_gate.py --config <gate-config-active.json> --json <out/gate_active_result.json>
python3 scripts/check_v2_leakage_gate.py --config <gate-config-full.json> --json <out/gate_all_result.json>
python3 -m pytest tests/test_v2_leakage_gate.py -q
```

## 3. Exact overlap table

Exact counts come from the full gate run. `id` is canonical ID hit, `ident` identical normalized item + matching label, `conf` same item with a different label, `state` normalized state hit; rate is `state / rows`. Empty cells mean zero.

| eval set | rows | vs plan id | ident | conf | state | rate | vs evalplan train ident | conf | state | rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `jevbench_public_231` | 231 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 0 | 0 | 0.000000 |
| `dev_800` | 828 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 0 | 0 | 0.000000 |
| `authored_holdout_255` | 255 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 0 | 0 | 0.000000 |
| `authored144_144` | 144 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 0 | 0 | 0.000000 |
| `heldout_6400` | 6,424 | 0 | 0 | 0 | 0 | 0.000000 | 0 | 0 | 0 | 0.000000 |
| `abstention_eval_11262` | 11,262 | 1071 | 1128 | 71 | 1899 | 0.168620 | 4082 | 226 | 6544 | 0.581069 |
| `evalplan_val` | 41,232 | 0 | 9 | 6 | 136 | 0.003298 | 26 | 15 | 440 | 0.010671 |
| `evalplan_val_nonsynthetic` | 9,923 | 0 | 2 | 1 | 16 | 0.001612 | 9 | 0 | 45 | 0.004535 |
| `evalplan_external` | 16,688 | 0 | 7 | 4 | 71 | 0.004255 | 21 | 4 | 157 | 0.009408 |
| 28 source test files | 262,468 | 0 | 13 | 2 | 50 | 0.000190 | 31 | 3 | 106 | 0.000404 |

Clean exact sets: JevBench public, dev_800, authored_holdout, authored144, and heldout_6400 have zero ID hits, zero identical items, zero label conflicts, zero state repeats, zero group hits, and zero template hits against both training plans and canonical-v2 training rows. Source aggregate has zero ID hits.

### Exact IDs for active-plan overlap (full lists in JSON)

- `evalplan_val` vs `plan_a20k`: identical (9): `arc-arc-challenge-train-00460`, `arc-arc-easy-train-02026`, `synthetic-medical_triage-0017-neg-noul-sufficiency`, `synthetic-medical_triage-0017-noul-comparison`, `synthetic-medical_triage-0017-noul-counterfactual`, `synthetic-medical_triage-0017-noul-temporal`, `synthetic-medical_triage-0017-para-q-noul-comparison`, `synthetic-medical_triage-0017-para-q-noul-counterfactual`, `synthetic-medical_triage-0017-para-q-noul-temporal`.
  Label conflicts (6): `contractnli-contractnli_b-train-02004`, `synthetic-medical_triage-0017-neg-noul-comparison`, `synthetic-medical_triage-0017-neg-noul-counterfactual`, `synthetic-medical_triage-0017-neg-noul-temporal`, `synthetic-medical_triage-0017-noul-sufficiency`, `synthetic-medical_triage-0017-para-q-noul-sufficiency`.
- `evalplan_val_nonsynthetic` vs `plan_a20k`: identical (2): `arc-arc-challenge-train-00460`, `arc-arc-easy-train-02026`. Label conflict (1): `contractnli-contractnli_b-train-02004`.
- `evalplan_external` vs `plan_a20k`: identical (7): `contractnli-contractnli_a-test-00411`, `contractnli-contractnli_a-test-01604`, `synthetic-adversarial_inference-0061-shuffle-choice-0`, `synthetic-navigation_planning-0018-shuffle-choice-0`, `synthetic-resource_management-0077-shuffle-choice-0`, `synthetic-safety_moderation-0113-para-q-noul-fact_verification`, `synthetic-sequential_action-0081-shuffle-choice-0`. Label conflicts (4): `synthetic-education_assessment-0210-neg-noul-entailment`, `synthetic-medical_triage-0019-cf-noul-classification`, `synthetic-product_categorization-0149-cf-noul-possibility`, `synthetic-resource_management-0079-cf-noul-causal`.
- 28 source test files vs `plan_a20k`: identical (13): `arc-arc-easy-test-00493`, `banking77-test-00976`, `banking77-test-02081`, `contractnli-contractnli_a-test-00344`, `contractnli-contractnli_a-test-00403`, `contractnli-contractnli_a-test-00404`, `contractnli-contractnli_a-test-00411`, `contractnli-contractnli_a-test-01322`, `contractnli-contractnli_a-test-01484`, `contractnli-contractnli_a-test-01604`, `contractnli-contractnli_a-test-01803`, `contractnli-contractnli_a-test-01807`, `contractnli-contractnli_a-validation-00796`. Label conflicts (2): `contractnli-contractnli_a-test-00419`, `stsb-test-01243`. The 50 state-hit IDs are in JSON `source_aggregate_28_files.exact.plan_a20k.state_hit_ids`.
- `abstention_eval_11262` vs `plan_a20k`: 1,071 ID hits, 1,128 identical, 71 label conflicts, 1,899 state hits, 441 template hits; full ID lists are in JSON `eval_sets.abstention_eval_11262.exact.plan_a20k` (this file is a mixed train/test evaluation file; rows share IDs with the training plan because it contains training-derived rows).
- Against `evalplan_train_usable`, the same residual classes remain: `evalplan_val` 26 identical / 15 conflicts / 440 state hits; `evalplan_val_nonsynthetic` 9 / 0 / 45; `evalplan_external` 21 / 4 / 157; source tests 31 / 3 / 106; abstention 4,082 / 226 / 6,544. Full exact IDs are in the JSON `eval_sets` and source table.

## 4. Historical 100 duplicates and current plans

The `research/16` result is reproduced with the same 25-file universe (253,470 raw test rows + 231 JevBench = 253,701): 1,124 state repeats, 100 exact identical items, 15 label conflicts. All 100 `(eval_id, train_id)` pairs are in JSON `historical_research16.identical_trace`. Trace summary: `{'total': 100, 'eval_in_v2': 6, 'eval_in_evalplan_external_usable': 5, 'train_in_v2': 27, 'train_in_plan_a20k_usable': 8, 'train_in_evalplan_train_usable': 23, 'train_removed_by_v2': 1, 'train_in_evalplan_val_usable': 3}`.

- None of the 100 historical eval IDs is in `plan_a20k` or in the evaluation-plan `val` split.
- 8 of the 100 training counterparts are present in usable `plan_a20k`: `arc-arc-easy-test-00493 -> arc-arc-easy-train-02246`, `banking77-test-00976 -> banking77-train-03103`, `contractnli-contractnli_a-validation-00796 -> contractnli-contractnli_a-train-05394`, `contractnli-contractnli_a-test-00403 -> contractnli-contractnli_a-train-01280`, `contractnli-contractnli_a-test-00404 -> contractnli-contractnli_a-train-02941`, `contractnli-contractnli_a-test-00411 -> contractnli-contractnli_a-train-01288`, `contractnli-contractnli_a-test-01322 -> contractnli-contractnli_a-train-04451`, `contractnli-contractnli_a-test-01807 -> contractnli-contractnli_a-train-05716`.
- 23 training counterparts are in `evalplan_train_usable`; 3 are in `evalplan_val_usable`; 1 was removed by canonical v2 (`banking77-test-00554 -> banking77-train-01722`).
- 6 historical eval IDs remain in canonical v2 test split; 5 of them remain in `evalplan_external_usable` (agnews-test-00291, banking77-test-02149, contractnli_a-test-00411, contractnli_a-test-01309, contractnli_a-test-01604). They are residual in v2/eval-plan external; the exact duplicates against current training plans are the 9 `evalplan_val` + 7 `evalplan_external` + 13 source items listed above.
- 2 of the 100 eval IDs are heldout, but no exact eval-vs-plan overlap occurs in the heldout set.

### Historical per-source exact table (`research/16` rule)

| source | train rows | test rows | state repeats | identical | conflicts | file sha256 |
|---|---:|---:|---:|---:|---:|---|
| agnews | 120,000 | 7,600 | 10 | 10 | 0 | `7919b0a2c0bd3e0c67ed1f38002c878fc7a88fe8d21c45cb52ba5bb5bfa3882e` |
| anli | 162,865 | 3,200 | 1 | 0 | 1 | `fadf0bda3553e50b79be69792e34aa870a6c05b62ba4cf9cd78622ae2d35da56` |
| arc | 3,370 | 4,417 | 18 | 2 | 0 | `f69ade2684e7602ed5ec9092dbd5df7ffe9258ceaad48575fd2c90ea993f1819` |
| banking77 | 10,003 | 3,080 | 7 | 7 | 0 | `04910f45c1ddaee278c04d7930f09d87e4e86ec67595b587df7afb006ee5b897` |
| boolq | 9,427 | 3,270 | 0 | 0 | 0 | `b1804a2326effd90ca36547d191cd3a454d538cce4cfded71ffa5ef17f1c26e9` |
| codesearchnet | 9,000 | 46,688 | 626 | 0 | 0 | `f42471f458e7d876246e42025f24479ab95c1970d215785537fa383e6470cb0e` |
| commonsenseqa | 9,741 | 1,221 | 0 | 0 | 0 | `42d77d874d1e1cfdea997c71143cce25d6c9bbabf592c498e2b94407aa20331a` |
| contractnli | 14,010 | 6,097 | 77 | 70 | 7 | `1250b38330a27b063490d191520f7031a7ea0851253d7fac4573da552ed1e12e` |
| fever | 228,277 | 15,935 | 0 | 0 | 0 | `3420581c75e353066a4730850f049697c5127f495ae82d1b690e7a13dbebbb05` |
| hellaswag | 39,905 | 10,042 | 14 | 0 | 0 | `be97d17044b4d8c81b21c02acbc533c9cce2e718a7f0d1ccd437e6c1dca157ac` |
| helpsteer | 25,000 | 5,000 | 0 | 0 | 0 | `d43da48528199c60c31e88b44fefd6016e2411a671863dc13e4f84df818bf8a2` |
| logiqa | 7,376 | 1,302 | 0 | 0 | 0 | `d038454cc166392b3101ecc66f7885692ef48439d2e5a88b79a4ea770f69b94c` |
| mednli | 11,232 | 2,817 | 0 | 0 | 0 | `eff43aa673540371c144291b5e9cc4737efb3aeeb8b375b99d24d99b4783c121` |
| mmlu | 99,842 | 15,573 | 15 | 0 | 0 | `5586656921d80f8f50822376491e60ce4736c765450dd247c2c5ff3024e7752e` |
| mnli | 392,702 | 9,815 | 0 | 0 | 0 | `fe19d1759c7a1493739235739ea0f92578a7067290b3e90e25aa7499cfe169e7` |
| multirc | 27,240 | 4,848 | 0 | 0 | 0 | `90a9ca562464db475be0b2d7b68ae2cc648447612cfb8d6f7aa2d60efa731b5f` |
| piqa | 16,113 | 1,838 | 192 | 1 | 0 | `78f5614c195adee3b972b7e26c9940915d959ab82abfb3b7252d9d929685f1bb` |
| race | 87,866 | 9,821 | 0 | 0 | 0 | `673f95ba0db6ebc7f11e81f0335becaae6c6cda221fffe6969fb81395f777b26` |
| sst2 | 67,349 | 872 | 0 | 0 | 0 | `0532fe3a84fa63d4fb089eb9d943e240636725accc24e72b0c482812bdb1f575` |
| sst5 | 8,544 | 3,311 | 4 | 4 | 0 | `0a9dff821f86f8b2b34baf0083bb55d40c7b07c7dc96be82d326e682041ef6f5` |
| stsb | 5,749 | 2,879 | 13 | 6 | 7 | `a559899673f4a270073a31cb225a34a9dbb637174cedb73ced438973b2065a22` |
| swag | 73,546 | 20,006 | 147 | 0 | 0 | `596c077efba20efc9c6047142e606bf90175e1d0a1f76ed5e8e5ccaf3d087de8` |
| tabfact | 92,283 | 25,571 | 0 | 0 | 0 | `21061ae3ad4feb0c1366aa01e65d6bad351fa7f04a6809b1ba1043c1d62c1392` |
| typed_decisions | 6,000 | 2,000 | 0 | 0 | 0 | `3c1aacaddc1de5f7f313120c384eea9e255e5205cea281aa0d8a0a181b9c1077` |
| ultrafeedback | 24,983 | 1,998 | 0 | 0 | 0 | `d49d67ab9de1bf0ddba2d6b070de83698aaa7f7b17ad87bd03afa071723d9ed9` |
| winogrande | 40,398 | 1,267 | 0 | 0 | 0 | `5a888a7ff5a4ec98c93cde6555fb1740f3b0332c87ca6a46815e86a90dc94ecc` |
| wmt_da | 25,000 | 2,000 | 0 | 0 | 0 | `3294ec50cf56706233d8bb66f0a1d643a076b18c09d3c0b7f31c1b852bd03605` |
| yelp | 20,000 | 50,000 | 0 | 0 | 0 | `aab33c61d929fe7626f08723d7c54b87b0e2978b84f42d3eb0da2c94bb1076f0` |

## 5. Current source-benchmark exact and near overlap

Current source-test comparison against active plans (gate full run):

| source | test rows | vs plan ident | conf | state | vs evalplan train ident | conf | state | near pairs plan (answer exposed) | near pairs evalplan train (answer exposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agnews | 7,600 | 0 | 0 | 0 | 0 | 0 | 0 | 4 (2) | 9 (6) |
| anli | 3,200 | 0 | 0 | 0 | 0 | 0 | 0 | 74 (22) | 221 (86) |
| arc | 4,417 | 1 | 0 | 2 | 1 | 0 | 2 | 1 (0) | 3 (0) |
| banking77 | 3,080 | 2 | 0 | 2 | 5 | 0 | 5 | 22 (19) | 80 (73) |
| boolq | 3,270 | 0 | 0 | 0 | 0 | 0 | 0 | 57 (29) | 183 (111) |
| codesearchnet | 46,688 | 0 | 0 | 22 | 0 | 0 | 27 | 45 (9) | 48 (11) |
| commonsenseqa | 1,221 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 4 (0) |
| contractnli | 6,097 | 10 | 1 | 12 | 24 | 1 | 26 | 243 (113) | 866 (476) |
| fever | 15,935 | 0 | 0 | 0 | 0 | 0 | 0 | 6 (3) | 41 (20) |
| hellaswag | 10,042 | 0 | 0 | 0 | 0 | 0 | 0 | 2 (0) | 12 (1) |
| helpsteer | 5,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| logiqa | 1,302 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 2 (1) |
| mednli | 2,817 | 0 | 0 | 0 | 0 | 0 | 0 | 3 (1) | 9 (6) |
| mmlu | 15,573 | 0 | 0 | 0 | 0 | 0 | 0 | 4 (0) | 7 (0) |
| mnli | 9,815 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| multirc | 4,848 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| piqa | 1,838 | 0 | 0 | 11 | 0 | 0 | 40 | 1 (1) | 2 (1) |
| race | 9,821 | 0 | 0 | 0 | 0 | 0 | 2 | 29 (20) | 70 (46) |
| sst2 | 872 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| sst5 | 3,311 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| stsb | 2,879 | 0 | 1 | 1 | 1 | 2 | 3 | 6 (1) | 42 (11) |
| swag | 20,006 | 0 | 0 | 0 | 0 | 0 | 1 | 18 (0) | 46 (2) |
| tabfact | 25,571 | 0 | 0 | 0 | 0 | 0 | 0 | 15 (7) | 97 (44) |
| typed_decisions | 2,000 | 0 | 0 | 0 | 0 | 0 | 0 | 222 (139) | 260 (218) |
| ultrafeedback | 1,998 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 2 (0) |
| winogrande | 1,267 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| wmt_da | 2,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |
| yelp | 50,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0 (0) |

Source benchmark file hashes and per-source ID lists are in JSON `source_benchmarks_28_files`.

## 6. STS-B sentinel result

- Source `stsb` test split: 2,879 rows; zero labels 1,621 = validation-prefix 242 + test-prefix 1379. The 1,379 `stsb-test-*` zero IDs hash is `183a88881d759b1ca1ead1544cae14522e76d20741833deea267cedd09147783`; the 1,621 zero IDs hash is `90949ac82f4750d657ea9bfdfaaf54bc18bda8ec5e7fff34b5c041743336f3f4`.
- The 1,379 `stsb-test-*` sentinel rows are **fixed** in v2 and active endpoints: present in canonical v2 = 0, in `plan_a20k` usable = 0, in `evalplan_val` usable = 0, in `evalplan_external` usable = 0.
- Residual risk: the legacy source benchmark `stsb.jsonl` test split still contains those 1,379 zero-label rows, so any legacy source-eval script that scores raw source test splits still scores them. Canonical v2 has 1,418 STS-B rows ({'test:validation': 104, 'train:train': 1314}), 175 zero labels ({'train': 159, 'validation': 16}).
- Evaluation-plan `val` has 213 STS-B rows and 31 zero labels, all `stsb-train-*` prefix (IDs listed in JSON `stsb.detail.evalplan_val_stsb_zero_ids`); the primary `val_nonsynthetic` population therefore still carries 31 zero labels (not the removed sentinel set).
- 2 zero-label source test-split IDs (validation-prefix; test-prefix sentinel count in v2 is zero) appear in the heldout ID list; the gate checked heldout separately and found zero training overlap.

## 7. Near-duplicate results (MinHash estimate >= 0.7)

| eval set | train | state pairs | answer-exposed pairs | eval rows exposed | train rows exposed |
|---|---|---:|---:|---:|---:|
| `jevbench_public_231` | `plan_a20k` | 0 | 0 | 0 | 0 |
| `jevbench_public_231` | `evalplan_train_usable` | 0 | 0 | 0 | 0 |
| `dev_800` | `plan_a20k` | 0 | 0 | 0 | 0 |
| `dev_800` | `evalplan_train_usable` | 0 | 0 | 0 | 0 |
| `authored_holdout_255` | `plan_a20k` | 0 | 0 | 0 | 0 |
| `authored_holdout_255` | `evalplan_train_usable` | 0 | 0 | 0 | 0 |
| `authored144_144` | `plan_a20k` | 0 | 0 | 0 | 0 |
| `authored144_144` | `evalplan_train_usable` | 0 | 0 | 0 | 0 |
| `heldout_6400` | `plan_a20k` | 0 | 0 | 0 | 0 |
| `heldout_6400` | `evalplan_train_usable` | 0 | 0 | 0 | 0 |
| `abstention_eval_11262` | `plan_a20k` | 4,418 | 2,172 | 1,737 | 1,580 |
| `abstention_eval_11262` | `evalplan_train_usable` | 16,256 | 8,409 | 2,556 | 5,894 |
| `evalplan_val` | `plan_a20k` | 1,520,501 | 289,546 | 2,230 | 2,979 |
| `evalplan_val` | `evalplan_train_usable` | 3,965,187 | 1,016,794 | 2,794 | 10,465 |
| `evalplan_val_nonsynthetic` | `plan_a20k` | 1,520,401 | 289,474 | 1,095 | 2,843 |
| `evalplan_val_nonsynthetic` | `evalplan_train_usable` | 3,965,013 | 1,016,629 | 1,225 | 9,910 |
| `evalplan_external` | `plan_a20k` | 291 | 144 | 603 | 360 |
| `evalplan_external` | `evalplan_train_usable` | 385 | 245 | 673 | 1,233 |
| 28 source test files | `plan_a20k` | 752 | 366 | 1,052 | 543 |
| 28 source test files | `evalplan_train_usable` | 2,004 | 1,113 | 1,859 | 1,827 |

JevBench, dev_800, authored_holdout, authored144, and heldout_6400 are zero for near-duplicate pairs, exposed rows, and answer-exposed pairs. The active evaluation-plan `val` and `val_nonsynthetic` populations are heavily near-duplicated against both training plans, including synthetic counterfactual/paraphrase families; this is the main residual leakage class.

Limitation: the full gate run uses the `research/48` MinHash estimate (`>=0.7`) with hash-pinned signatures, not exact char-5 Jaccard recomputation for every pair. The gate default requires exact Jaccard confirmation and is covered by regression tests. The estimate counts above are labeled `verified_near_dup_state_pairs` by the gate output but correspond to the estimate rule in this run.

## 8. JevBench shingle gate discrepancy

Exact ID/state/identical/conflict/group/template checks are all zero for JevBench public (231) against both plans. The 8-word shingle rule flags residual contamination:

- vs `plan_a20k`: 1 item(s): `hard-opus-c-long_policy-05`; max shared shingles = 15.
- vs `evalplan_train_usable`: 2 item(s): `hard-opus-a-long_policy-11`, `hard-opus-c-long_policy-05`; max shared shingles = 54.

This contradicts the `research/48` zero-contamination claim and fails the current gate rule; human adjudication is required. Do not treat JevBench as clean under the shingle rule until reviewed.

## 9. Formatting, labels, prompt templates, and existing token audit

- Plan formatting: 20,000 rows, 110,214 prompts, qtypes `{'choice': 9888, 'score': 3570, 'noul': 6542}`; masked 608 (all noul). Multi-option noul rows 251; missing polarity 0; gold mismatch 0; gold missing 0; text-concatenation mismatches 0; option multiset mismatches 0.
- Plan option order changed for 12,873/13,709 option rows (93.9%); gold slots are balanced at slots 0-4 (`{'0': 3168, '1': 3137, '2': 2727, '3': 2596, '4': 1325, '5': 78}`), and noul gold slots (`{'0': 136, '1': 115}`) are balanced.
- Evaluation plan formatting: 130,701 rows, 677,369 prompts, qtypes `{'choice': 63322, 'noul': 47704, 'score': 19675}`; masked 3137 (all noul); option order changed 79,928/84,596 (94.5%); option multiset mismatch 0; text-concat mismatch 0; noul mismatches 0; missing polarity 0.
- Concrete prompt template examples (exact prefixes/suffixes in JSON `formatting.*.template_examples`): choice prefixes begin `State: ...` and suffixes end `Option: ... Does this option correctly answer the question? Answer:` with label 0/1; noul uses an option such as `A human must take over: judgement, authority or empathy is required.` with `polarity` true; score uses `Option: Level 3: Positive` style labels; `answerable=false` rows are single-option noul prompts with prompt label 0 and polarity false, and are excluded from the training plans.
- `typed_decisions` label formatting: raw/canonical labels are strings (`{'train:choice:str': 1800, 'train:noul:str': 1800, 'train:score:str': 2400, 'test:choice:str': 600, 'test:noul:str': 600, 'test:score:str': 800}`; canonical v2 `{'train:choice:str': 1801, 'train:noul:str': 1794, 'test:noul:str': 597, 'train:score:str': 2388, 'test:choice:str': 602, 'test:score:str': 796, 'train:noul:bool': 15, 'test:noul:bool': 2}`); plan prompts normalize labels to ints (`{'choice:int': 1824, 'noul:int': 645, 'score:int': 2079}`) with no noul gold/polarity mismatch. Plan normalization changes representation only, not gold semantics (examples are in JSON `formatting.typed_decisions.examples`).
- Existing token audit (not rerun; tokenizer `Qwen/Qwen3-Reranker-0.6B`, `add_special_tokens=False`): plan usable n=19,392, mean 488.9, p50 251.0, p95 1474.0, p99 2214.0, max 11576; `>4096` skips = 44. Eval usable n=127,564, mean 461.8, p95 1476.0, max 11589; `>4096` skips = 603. Masked rows 608 plan and 3,137 eval are noul.

## 10. Fail-closed gate and verification

New files: `scripts/check_v2_leakage_gate.py` (stdlib, optional numpy), `tests/test_v2_leakage_gate.py` (10 tests).

- Default policy: zero ID overlap, zero identical items, zero label conflicts, zero state-repeat rate, zero JevBench contaminated items, zero near-duplicate pairs unless a non-zero allowance has `evidence_path` + matching `evidence_sha256` + explicit caps; any input/hash/parse error exits 1 (CLI).
- Active-config gate result: **FAIL**, 35 failures, 100.0 s.
- Full-config gate result: **FAIL**, 97 failures, 163.1 s. Full failures include the active 35 plus per-source exact/near failures; exact failure strings are in JSON `gate.full_run.failures`.
- Tests: `10 passed (pytest tests/test_v2_leakage_gate.py)`; full suite `1,953 passed, 63 skipped`; mutation check: disabling answerable-false masking makes `test_answerable_false_plan_row_is_masked` fail (`1 failed`). Script sha256 `a8c9f5f6d35665e0b56244b550b4d02bd0c7aa20c06b5cb5586da65d4691d6b3`; tests sha256 `dbc95ee952041c2c71501e3750e7f8ff544ab461ba5bb38d4611a1865e41117c`.

Representative failure strings:

```text
abstention_eval_11262 vs plan_a20k: id_hits=1071 > 0
abstention_eval_11262 vs plan_a20k: identical_items=1128 > 0
abstention_eval_11262 vs plan_a20k: label_conflicts=71 > 0
abstention_eval_11262 vs plan_a20k: state_repeat_rate=0.168620 > 0.0
abstention_eval_11262 vs evalplan_train_usable: id_hits=3868 > 0
abstention_eval_11262 vs evalplan_train_usable: identical_items=4082 > 0
abstention_eval_11262 vs evalplan_train_usable: label_conflicts=226 > 0
abstention_eval_11262 vs evalplan_train_usable: state_repeat_rate=0.581069 > 0.0
```

## 11. Fixed versus residual summary

| finding | fixed by v2/eval-plan | residual in current active artifacts |
|---|---|---|
| historical 100 exact duplicates | 1 training counterpart removed by v2; 6 eval IDs and 5 eval-plan external IDs are legacy archive/labeled residual, not active-plan duplicates | 8 training counterparts enter `plan_a20k`; 23 enter `evalplan_train`; 3 enter `evalplan_val` |
| STS-B 1,379 fake zero test labels | absent from v2, plan, eval-plan val, eval-plan external | still in raw source benchmark test split and legacy source-eval path |
| STS-B 31 zero labels in val population | not sentinel test-prefix | residual `stsb-train-*` zero labels in `evalplan_val_nonsynthetic` |
| JevBench public exact/near | exact ID/state/identical/conflict/group/template and near-dup all zero | 1 item fails 8-word shingle rule vs plan (2 vs evalplan train), contradicting `research/48` zero claim |
| dev_800, authored_holdout, authored144, heldout exact/near | zero across all checks | none found |
| eval-plan val/external | source sentinel rows fixed; not clean | residual exact + near overlap vs active plans (tables above) |
| source test files | no id hits | 13 identical, 2 conflicts, 50 state hits, near-dup pairs vs plan; more vs evalplan train |
| abstention eval | none | mixed train/test file has 1,071 ID hits etc. vs plan; must be quarantined or re-split before scoring |

## 12. Required remediation (proposed, not applied)

- Quarantine residual scored eval sets (eval-plan val/external, abstention eval) and regenerate reviewer-approved split/plan manifests; do not delete history or mutate frozen benchmarks. Record new provenance hashes.
- Remove or re-split active scored items that overlap active training plans; re-run the gate on all active configs until zero exact/answer overlap passes.
- Resolve the JevBench shingle discrepancy by human review against the `research/48` rule before claiming JevBench clean.
- Remove or fence the legacy raw-source evaluation path for STS-B sentinel rows; document residual 31 zero labels in `evalplan_val_nonsynthetic`.
- Run the gate in CI with `require_exact_jaccard=true` and fail-closed on config/input errors. Do not add allowances without evidence path + SHA-256 and owner review.

## 13. Limits and gaps

- Full gate run confirms overlap counts using the MinHash estimate rule for near duplicates; exact char-5 Jaccard per pair was not recomputed on the host (default gate behavior is exact and covered by unit tests).
- The token/format audit reuses the previously generated token audit; tokenization was not rerun in this session. Prompt formatting checks were run for plan/eval-plan rows; per-source raw template variants beyond the sampled examples are not exhaustively human-reviewed.
- `heldout_6400` manifest has 6,424 IDs (includes 24 extra IDs beyond filename); all are in canonical v2 and none overlap training plans. Exact results for all evaluated sets are computed from active usable rows; masked `answerable=false` rows are intentionally excluded.
- Full failure counts and raw exact lists are preserved in the host artifacts; the committed JSON contains the exact IDs and summaries. No data/benchmark/plan modification or push was performed.

## 14. Committed artifacts

- `scripts/check_v2_leakage_gate.py`
- `tests/test_v2_leakage_gate.py`
- `research/73-canonical-v2-leakage-audit.md` (this note)
- `research/73-canonical-v2-leakage-gate.json` (machine-readable evidence, including exact IDs, per-source tables, hashes, gate verdicts)
- `research/README.md` (catalogue row)

