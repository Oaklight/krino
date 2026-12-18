# 73 — Canonical v2 measured statistics — 2026-12-18

**Status:** `已完成` for the measured identity, composition, provenance,
cleaning-accounting and token-length statistics below. **Verified** on the
read-only CPU host with 36 worker processes over 144 byte-aligned shards.
Canonical bytes, frozen artifacts, benchmarks, manifests and plans were not
modified. No raw corpus was copied off the host. Hostnames, operator paths and
hardware details are omitted from this note.

Machine-readable evidence: `research/73-canonical-v2-stats.json` (sha256
`d717cf7e2aa0366c071a881f023ea68a6d52da2091c2dec893339b8e7c6e0736`) and
`research/73-canonical-v2-supplemental.json` (sha256
`372194ce192a0edf895c466c8b75ddeea5209c86f3b45435cc4c960cd5aa9c45`).

## 1. Identity and measurement method

| item | measured | expected | match |
|---|---|---|---|
| canonical v2 `krino-canonical-234285.jsonl` | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` (520,309,688 bytes) | same | yes |
| canonical v2 rows / distinct ids | 234,285 / 234,285 | 234,285 | yes |
| canonical v2 kept-id hash (sha256 of sorted ids joined by newline, no trailing newline) | `85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2` | manifest same | yes |
| canonical v1 base `krino-canonical-243366.jsonl` | `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6` (577,146,639 bytes) | same | yes |
| v2 manifest | `75cf65539063af384e3b52a0a5ea66a418ca728b9dd28a3e684b69edfebc7005` | same | yes |
| ability sidecar | `18133beb3607cef9a60f42e39e09451c85899de375c2f6d338dd02a688924a9f`; 234,285 ids equal v2 set | same | yes |
| migration map snapshot | `e479f83a56f29c3cf7e29f3257c6f7d483841765727e51be07fcd2d01b424152` | same | yes |
| heldout id metadata | `aeb3c43b6a36ef50c58004b84493782e637fb244c7504e4f22ca037901391221`; 6,424 ids all present in v2 | same | yes |
| archived rejected v2 (`768c4e53…`) | `768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7`; 234,285 rows | same | yes |

Command shape (sanitized): `python3 run_audit.py --v2 <v2.jsonl> --v1 <v1.jsonl>
--manifest <manifest.json> --ability <ability.jsonl> --migration-map <map.json>
--tokenizer-json <tokenizer.json> --outdir <shared-audit-dir> --workers 36 --chunks 144`.
Start `2026-12-18T12:44:37Z`; v2 scan completed `2026-12-18T12:45:02Z`;
v1 comparison completed `2026-12-18T12:45:04Z`; wall 27.4 s. Worker PIDs and
per-chunk throughput are in the host run log (`final.log`); shared output lives
under the sanitized audit path `<shared-volume>/audit/a495b84-20261218T1236Z/`.
Supplemental archived-variant/heldout scan ran `2026-12-18T12:47:36Z` to
`2026-12-18T12:47:49Z` with 36 workers and 144 shards.

**Tokenizer:** `Qwen/Qwen3-Reranker-0.6B`, `tokenizer.json` sha256
`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.
`vocab.json`, `merges.txt` and `tokenizer_config.json` are byte-identical to
`Qwen/Qwen3-Reranker-4B`. Prompt text is the panel-2 shipped template
(`model/evaluation/panel2.py: render_panel2`: `State:`, `Question:`,
`Options:` with `A.`-style codes, `Answer:`), tokenized with
`add_special_tokens=False`; label suffix is excluded. A 25-row cross-check
against `transformers.AutoTokenizer` matched exactly (`25/25`). Lengths below
are **prompt tokens on all 234,285 v2 rows**, not a plan subset.

## 2. Composition by question type (task)

| question type | rows | share | gold | execution | answerable=false | label_kind option/withheld/level/fractional/none | teacher_probs | P50/P90/P95/P99/max | >2048/>4096 |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| noul | 111314 | 47.51% | 107390 | 3924 | 3786 | 0/0/0/0/111314 | 18669 | 200/632/1332/2287/11589 | 1556/287 |
| choice | 93685 | 39.99% | 82343 | 11342 | 1979 | 91706/1979/0/0/0 | 25880 | 244/1392/1465/2075/10411 | 1084/403 |
| score | 29286 | 12.50% | 29286 | 0 | 0 | 0/0/27383/1903/0 | 4732 | 243/613/1032.8/1945/6619 | 171/18 |
| **total** | **234285** | **100.00%** | **219019** | **15266** | **5765** | 91706/1979/27383/1903/111314 | **49281** | 224/1060/1435/2106/11589 | 2811/708 |

- Provenance tiers present are `gold` 219,019 and `execution` 15,266; the
  `teacher` tier is zero. All 5,765 `answerable=false` rows are `execution`
  (`choice` 1,979 with `label_kind=withheld_gold`; `noul` 3,786). All 49,281
  rows with non-empty `teacher_probs` are `gold`; zero `execution` rows carry
  `teacher_probs`.
- `answerable` values are absent (implicitly answerable) on 228,520 rows,
  explicit `false` on 5,765, explicit `true` on 0. Reasons: `insufficient`
  1,990, `none_of_these` 1,979, `out_of_scope` 1,796; no `no_applicable_tool`.
- Every row has `group` present. `label_kind` is absent on noul rows (111,314),
  `option` 91,706, `withheld_gold` 1,979, `level` 27,383, `fractional` 1,903.

## 3. Composition by ability and split

| ability | rows | share | choice/noul/score | P50/P90/P95/P99/max | >2048/>4096 |
|---|---:|---:|---|---|---|
| Classification | 149111 | 63.65% | 68926/80185/0 | 202/609/1257/2047/10411 | 1478/480 |
| Detection | 4642 | 1.98% | 2863/1779/0 | 245/512/581/765.3/6551 | 7/3 |
| Routing | 14396 | 6.14% | 13495/901/0 | 493/1496/1952/2026.0/2576 | 72/0 |
| Scoring | 29286 | 12.50% | 0/0/29286 | 243/613/1032.8/1945/6619 | 171/18 |
| Search | 456 | 0.19% | 456/0/0 | 643/1517.5/1886/2997.6/6324 | 13/1 |
| Structured Data Extraction | 5221 | 2.23% | 5213/8/0 | 1392/1427/1439/1468/1895 | 0/0 |
| Verification | 31173 | 13.31% | 2732/28441/0 | 196/919.8/1735/3538.3/11589 | 1070/206 |

`label_method`: `heuristic` 116,183; `source_rule` 118,102. The three abilities
Retrieval, Ranking and ML Feature Extraction have zero canonical v2 rows.

| split | rows | choice/noul/score | gold/exec | answerable=false | P50/P90/P95/P99/max | >2048/>4096 |
|---|---:|---|---:|---:|---|---|
| train | 216617 | 78714/109713/28190 | 201671/14946 | 5445 | 222/1068.4/1432/2049/11589 | 2176/354 |
| test | 15926 | 13229/1601/1096 | 15606/320 | 320 | 222/520/756/7703/10411 | 459/354 |
| validation | 1742 | 1742/0/0 | 1742/0 | 0 | 1249/2050.8/2132/2297.5/2612 | 176/0 |

Held-out ids are not a separate split value: 6,424 held-out ids are all present
among the 234,285 rows; `234,285 - 6,424 = 227,861` training rows, matching the
manifest.

## 4. Composition by source (37 sources)

| source | rows | choice/noul/score | gold/exec | ans=false | teacher_probs | P50/P90/P95/P99/max | >2048/>4096 | removed v1→v2 |
|---|---:|---|---:|---:|---:|---|---|---|
| 2wiki_long_choice | 345 | 345/0/0 | 345/0 | 0 | 0 | 1091/1326.6/1411.8/1590.6/1787 | 0/0 | 0 |
| agnews | 1113 | 1113/0/0 | 987/126 | 126 | 987 | 95/116/128/173.4/352 | 0/0 | 5 |
| anli | 1223 | 0/1223/0 | 1034/189 | 189 | 1034 | 113/154/177.8/431.7/3112 | 3/0 | 16 |
| apigen_policy_compliance | 138 | 0/138/0 | 0/138 | 0 | 0 | 1335/1366.3/1387.2/1406.3/1426 | 0/0 | 665 |
| apigen_tool_action | 411 | 411/0/0 | 0/411 | 0 | 0 | 1343/1395/1405/1437.8/1474 | 0/0 | 1569 |
| apigen_tool_argument | 5210 | 5210/0/0 | 0/5210 | 0 | 0 | 1393/1427/1439/1468/1895 | 0/0 | 1365 |
| apigen_tool_choice | 412 | 412/0/0 | 0/412 | 0 | 0 | 1910/1954/1967.5/1989.9/2062 | 1/0 | 1525 |
| apigen_tool_next_action | 3330 | 3330/0/0 | 0/3330 | 0 | 0 | 1458/1993/2019/2067.4/2210 | 68/0 | 1456 |
| arc | 1115 | 1115/0/0 | 1034/81 | 81 | 1034 | 68/100/110.3/133/194 | 0/0 | 5 |
| banking77 | 2962 | 2962/0/0 | 2740/222 | 222 | 2740 | 511/524/533/547/577 | 0/0 | 17 |
| boolq | 1374 | 0/1374/0 | 1116/258 | 258 | 1116 | 149/266/325.8/508.2/2686 | 2/0 | 30 |
| codesearchnet | 456 | 456/0/0 | 393/63 | 63 | 393 | 643/1517.5/1886/2997.6/6324 | 13/1 | 23 |
| commonsenseqa | 3386 | 3386/0/0 | 3117/269 | 269 | 3117 | 52/62/66/75/110 | 0/0 | 22 |
| contractnli | 4603 | 0/4603/0 | 3800/803 | 803 | 3800 | 403/2800.6/3917/5653.0/11589 | 993/195 | 186 |
| fever | 1725 | 1725/0/0 | 1586/139 | 139 | 1586 | 106/148/172/226/510 | 0/0 | 25 |
| hellaswag | 2559 | 2559/0/0 | 2377/182 | 182 | 2377 | 230/276/286/303.4/332 | 0/0 | 12 |
| hotpotqa_long_choice | 899 | 899/0/0 | 899/0 | 0 | 0 | 1765/2127.8/2194.6/2362.1/2612 | 176/0 | 0 |
| logiqa | 3960 | 3960/0/0 | 3655/305 | 305 | 3655 | 186/263/284/351/492 | 0/0 | 38 |
| longbench_long_choice | 426 | 426/0/0 | 426/0 | 0 | 0 | 6998.5/9617.5/9970.5/10373/10411 | 422/348 | 0 |
| mednli | 2449 | 0/2449/0 | 2045/404 | 404 | 2045 | 60/100/130.6/452.8/6526 | 6/2 | 103 |
| mmlu | 2180 | 2180/0/0 | 1991/189 | 189 | 1991 | 376/525/582.0/786.6/1029 | 0/0 | 4 |
| mmlu_pro_short_reasoning_choice | 9961 | 9961/0/0 | 9961/0 | 0 | 0 | 220/493/620/900.2/3182 | 3/0 | 4 |
| mnli | 1908 | 0/1908/0 | 1626/282 | 282 | 1626 | 64/96/114/441/2737 | 2/0 | 47 |
| multirc | 5982 | 0/5982/0 | 5021/961 | 961 | 5021 | 372/569/604/693/3183 | 13/0 | 202 |
| openjev_authored144 | 41 | 41/0/0 | 37/4 | 4 | 37 | 78/89/91/94.4/96 | 0/0 | 0 |
| piqa | 1412 | 1412/0/0 | 1412/0 | 0 | 1412 | 64/143/175/281.8/509 | 0/0 | 13 |
| race | 2034 | 2034/0/0 | 1896/138 | 138 | 1896 | 417/538/591.3/736.0/1030 | 0/0 | 14 |
| race_short_passage_choice | 498 | 498/0/0 | 498/0 | 0 | 0 | 471.5/572.3/607.4/803.2/853 | 0/0 | 0 |
| sst2 | 1829 | 0/1829/0 | 1498/331 | 331 | 1498 | 34/57.2/70.6/412.0/3720 | 6/0 | 47 |
| sst5 | 1718 | 0/0/1718 | 1718/0 | 0 | 1718 | 79/95/100/109.8/123 | 0/0 | 23 |
| stsb | 1418 | 0/0/1418 | 1418/0 | 0 | 1418 | 99/127/138/157.8/178 | 0/0 | 12 |
| swag | 1877 | 1877/0/0 | 1734/143 | 143 | 1734 | 78/102/111/125.2/163 | 0/0 | 13 |
| synthetic | 152807 | 43587/87321/21899 | 152546/261 | 261 | 2238 | 221/642/1267/2003/6619 | 1096/162 | 1562 |
| tabfact | 2079 | 0/2079/0 | 1699/380 | 380 | 1699 | 368/899.2/1106.1/1629.3/2833 | 6/0 | 23 |
| typed_decisions | 7995 | 2403/2408/3184 | 7960/35 | 35 | 659 | 308/402/443/541/2493 | 1/0 | 42 |
| winogrande | 1383 | 1383/0/0 | 1383/0 | 0 | 1383 | 47/53/54/58.2/68 | 0/0 | 10 |
| yelp | 1067 | 0/0/1067 | 1067/0 | 0 | 1067 | 211/467.4/574.8/836.5/1283 | 0/0 | 3 |
| **total** | **234285** | 93685/111314/29286 | 219019/15266 | **5765** | **49281** | 224/1060/1435/2106/11589 | 2811/708 | **9081** |

## 5. Teacher probabilities and provenance taxonomy (exact shapes found)

`teacher_probs` is absent on 185,004 rows and a non-empty dict on 49,281 rows
(21.04%); no null or empty dicts occur. The dict shape is not uniform:

| teacher_probs shape | rows | share of v2 | by question type choice/noul/score | by source (top) |
|---|---:|---:|---|---|
| namespaced_only | 47051 | 20.08% | 24623/18031/4397 | `multirc` 5021; `contractnli` 3800; `logiqa` 3655; `commonsenseqa` 3117; `banking77` 2740; `hellaswag` 2377 |
| mixed_flat_and_namespaced | 1595 | 0.68% | 1257/3/335 | `synthetic` 1595 |
| flat_only | 635 | 0.27% | 0/635/0 | `synthetic` 635 |
| absent | 185004 | 78.97% | 67805/92645/24554 | all other sources; synthetic 150,569 |

- `namespaced_only`: `{"jev": {option: prob, ...}}` on 47,051 rows.
- `mixed_flat_and_namespaced`: option-name floats at top level plus a nested
  `jev` dict on 1,595 rows, all `synthetic`.
- `flat_only`: option-name floats with no nested namespace on 635 rows, all
  `synthetic`.
- The only nested namespace key found is `jev`. Among 2,230 rows with flat
  option keys, 1,587 equal the original option-key set and 643 are `other_or_extra`
  (includes subset/extra shapes). For 48,646 rows with one nested dict, 30,612
  nested key sets equal the original option-key set and 18,034 differ.
- `teacher_name`: absent 185,168; `jev` 48,646; `jev_augmented` 347;
  `gpt_5_6_luna_augmented` 124. Count difference between non-empty
  `teacher_probs` (49,281) and present `teacher_name` (49,117) is 164 rows;
  relationship not separately cross-tabulated in this pass.

## 6. Cleaning-stage accounting and migration checks

| stage | rows | measurement / check |
|---|---:|---|
| canonical v1 base (`8eb3b2a4…`) | 243,366 | train 225,643 / test 15,981 / validation 1,742; q_type choice 100,257 / noul 113,594 / score 29,515; answerable=false 6,000 |
| removed by v2 near-duplicate rule | 9,081 | 100% found in v1, 0 extra beyond manifest, 0 present in v2; choice 6,572 / noul 2,280 / score 229; gold 2,266 / execution 6,815; answerable=false 235; split train 9,026 / test 55 |
| canonical v2 kept (`c4c07861…`) | 234,285 | exact v1 ids minus the 9,081 removed ids; 0 missing, 0 record/split mismatches over 234,285 kept rows |
| held-out rows retained in v2 | 6,424 | all 6,424 held-out ids present in v2 |
| training rows | 227,861 | `234,285 - 6,424`; matches manifest |

Removal rule (manifest): exact normalized state equality or MinHash Jaccard
`>= 0.7` to a held-out state, with `ngram=5`, `num_perm=128`, `bands=32`,
confirmation by MinHash estimate. Removed exact-state rows 1,063 (361 inside
cluster, 702 outside); Jaccard-only 8,018; below-threshold cluster mates kept
869. No relabeling: full-record hashes and split fields are identical for all
234,285 v1→v2 kept rows. Removed rows by source: 33 of 37 sources affected;
largest: `apigen_tool_action` 1569; `synthetic` 1562; `apigen_tool_choice` 1525; `apigen_tool_next_action` 1456; `apigen_tool_argument` 1365; `apigen_policy_compliance` 665; `multirc` 202; `contractnli` 186; `mednli` 103; `mnli` 47; `sst2` 47; `typed_decisions` 42. Full source/type/label-kind tables are in the JSON evidence.

Split-migration checks:
- v1 split drift map: 591/591 rows match the published v1 split; 26 of those
  rows were removed by v2 and are absent from v2 (0 mismatches).
- v2 split drift map: 565/565 rows match c4c07861 splits; recomputed transition
  counts `train<-test` 401, `test<-train` 164 match the map. The archived
  rejected variant `768c4e53…` differs on exactly these 565 split fields; all
  565 rows have identical fields excluding `split`, and all other 233,720 rows
  have identical records. No ids differ between c4c07861 and 768c4e53.

## 7. Token-length distribution and truncation counts

Overall (n=234,285): min 25, **P50 224**, **P90 1,060**, **P95 1,435**,
**P99 2,106**, max 11,589, mean 409.6. Rows over a max length (would be
truncated; prompt tokens, special tokens excluded): >1,024 = 23,865 (10.19%);
**>2,048 = 2,811 (1.20%)**; **>4,096 = 708 (0.302%)**; >8,192 = 103 (0.044%);
>16,384 = 0.

Question-type and source truncation totals are in the tables above. By
ability: Classification >2,048/>4,096 = 1,478/480; Verification 1,070/206;
Scoring 171/18; Detection 7/3; Search 13/1; Routing 72/0; Structured Data
Extraction 0/0. Longest rows are concentrated in `longbench_long_choice`
(P50 6,999; 348 of 426 >4,096), `contractnli` (195 of 4,603 >4,096; max
11,589) and `synthetic` (162 of 152,807 >4,096; max 6,619).

## 8. Stale or unverified artifacts (do not reuse these claims blindly)

- The `.sha256` sidecar beside the CPU-host canonical v2 file records
  `768c4e53…`, the rejected rebuilt variant, while the file bytes hash to
  `c4c07861…`. `krino-canonical-234285.ability-coverage.json` also records
  `canonical_sha256 = 768c4e53…`; its sidecar ids and measured counts still
  match c4c07861 exactly, but its declared canonical hash is stale.
- CPU-host `corpus_profile.json` and `v2-heldout-check.json` predate this
  measurement: the former's composition sums to 232,306 rows (train 166,528
  etc.) and the latter records `v2_rows=233,416`; both disagree with the
  measured 234,285-row artifact. They were not used as evidence here.
- `research/55`, `research/66` and `research/67` claims that match the fresh
  measurements were retained (v2 totals, source shares, migration map counts,
  ability totals); all statistics in this note were recomputed from c4c07861.
- Draft `research/72` plan length quantiles (19,392 plan-train rows, P50 251,
  P90 1,403) are for a different, filtered plan population and tokenizer
  prompt path; they are not the all-v2-corpus distribution above.
- Unverified: the rejected rebuilt v1 artifact `63b0f62b…` is absent and could
  not be hashed; the v1 591-row drift was checked against its map rows on
  actual v1, not against that absent file. No GPU training/evaluation was run.

## 9. Evidence location (sanitized)

Persistent audit outputs (script, JSON, log, SHA256SUMS, migration-map and
heldout snapshots) are stored on the shared operator data volume at
`<shared-volume>/audit/a495b84-20261218T1236Z/`. Raw canonical files remain
read-only in their original location; no raw corpus was copied to the
workstation or into the repository.
