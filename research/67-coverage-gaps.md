# Coverage report: why extensive dataset work still has gaps — 2026-12-17

**Status:** 已完成; no data generated and no training launched. **Issues:**
#207, #229, #234, #247, #377. **PRs:** none yet.

Machine-readable copy: `research/67-coverage-gaps.json`. Companion:
`research/54-dataset-inventory.md` (identity/fingerprints) and
`research/55-dataset-lineage-reconstruction.md` (why/use/validation).

## Answer

The gap is not a shortage of text or of generated rows. It is a mismatch on
three axes:

1. **Volume was expanded faster than alignment.** Canonical v2 training rows are
   65.2% synthetic (152,807 of 234,285 kept; 227,861 training), while 1,814,929
   raw rows across 25 converted benchmark sources materialised in the inventory,
   and only 59,807 (3.3%) of those same sources entered canonical v2. The huge
   raw supply is capped, sourced under a different mix, and mostly untested.
2. **Each trainer sees only part of what exists.** Pairwise training drops all
   113,594 noul rows (46.7% of v1); the listwise trainer includes noul since
   #264 (`TRAINED_TYPES` = noul/choice/score, two-option readout) and has
   237,366 answerable eligible rows in v1. Verification has 44 of 231 JevBench
   demand items; its 32,532 corpus records include 29,179 listwise-eligible
   rows (12.3% of v1; 2,615 pairwise-eligible, 2.0%). The corpus is 61.9%
   Classification while the acceptance set is 46.8% Classification.
3. **The benchmark and taxonomy do not close the loop.** Seven of ten abilities
   have canonical records and three have zero; JevBench public provides items
   for five abilities and zero for the other five (Detection, Search, Retrieval,
   Ranking, ML Feature Extraction). JevBench 231 resolves only about 10.8 pp
   overall (15.7 pp on hard 111), Scoring has 18 items, and 24 original items
   are constant-answer. A 2–4 item gain is inside noise.

So the work produced substantial infrastructure and useful negative results,
but built supply for a reading-comprehension corpus, measured it on a smaller
different-demand proxy, and left existing data (external score sources,
generated score rows, K-augmentation, authored holdout, full-plan leg 2,
soft-target arms) untrained or unvalidated. Separately, metadata/identity
bookkeeping lagged, which made real gaps harder to see and verify.

## Dimension A — HF inventory, lock and mirrors

Verified 2026-12-17 against `oaklight/krino-data` @ `c87b59e9…` (280 remote
files) and the host mirrors. Fix applied on this audit branch: `data/hf.lock`
now pins the 4 `teacher_labels/*` files (269 -> 273 entries) after verifying
the 2 LFS sha256/size pairs against HF metadata and the GPU-host mirror files,
and hashing the 2 stats files from the fetched content.

| item | before | after / current |
|---|---:|---|
| remote files | 280 | 280 |
| files pinned in `data/hf.lock` | 269 | **273** |
| remote files outside lock | 11 | 7 (`.gitattributes`, 3 top READMEs, `derived/README.md`, `derived/manifest.json`, legacy root `synthetic.jsonl`) |
| remote LFS files matching lock | 8 of 10 | **10 of 10** |
| `derived/manifest.json` coverage | 26 of 39 derived files | unchanged (13 locked derived files absent) |
| GPU-host mirror (`krino-v3`) lock entries verified | 232 of 269 | **236 of 273**; 35 missing (35 `derived/*` entries; the 4 `noul_repair` union files are present flat), 2 stale synthetic family files |
| GPU-host secondary mirror (`open-decisions`) | not audited | 230 of 273 verified; 43 missing (all 39 `derived/*` + 4 `teacher_labels/*`), 0 stale |
| workstation lock files present | 0 of 269 | 0 of 273; tracked eval files present (4.7 MB, no source corpora) |
| CPU-host mirror (both `$HOME/krino-cpu` and shared ml_lab home copy) | 28 raw benchmark conversions + 230 synthetic files | **271 of 273 verified on both roots**, 0 missing, 2 stale synthetic family files |

Identity/provenance inconsistencies not fixable by a safe local edit:

- Canonical v1: published `8eb3b2a4…` vs rebuilt `63b0f62b…`, 591 abstention
  rows differ in `split` (#377); the rebuilt file was not found on checked
  hosts; the input `abstention_train_30k.jsonl` matches the published split on
  all 591 rows.
- Canonical v2: 234,285 records (227,861 training), identity is kept-id hash
  `85096d0e…`; artifact is not committed and has two host materialisations
  that differ in `split` on 565 rows (GPU `768c4e53…` rebuilt split vs CPU
  `c4c07861…` published split).
- Held-out: 6,424 ids / 928 clusters reproduce (`492ee0af…`), but
  `heldout_6400.json` records the stale `corpus_sha256` `07600293…`.
- Training plans: 7 sha256 values in `research/50-plans.json`; plan files,
  `PROVENANCE.json`, `SUITE_CELLS.json` and reversed passes are off-repo.
- Synthetic count is not reconciled across notes: 154,091 assembled
  (`research/25`) vs 154,369 by-source v1 (`research/48`/`247`).
- Teacher soft-target schema: residual 19,350/20,000 rows have a `jev` key;
  650 noul rows lack it, 5 rows are empty, 488 rows mix top-level option keys
  with `jev`; target 30K has all 30,000 with `jev` (1,128 mixed keys).
- Synthetic augmented label sidecars: 35,789 rows (17,904 + 17,885) carry a
  `-llm` suffix that does not join assembled ids.
- `research/235-corpus-audit.json:file_hashes` predates commit `9d07cac` for
  `education_assessment` and `game_strategy`; both CPU-host roots and the GPU
  `krino-v3` mirror still hold those two old files.

**Verdict (A):** mostly metadata/identity gaps. The only physical data
shortage in the lock was the 4 teacher-label files; that is now fixed. The
remaining gaps are stale manifests, off-repo artifacts and mirror drift.

## Dimension B — target task/capability representation and diversity

### B1. Type totals vs JevBench demand and trainer eligibility

| type | canonical v1 | v1 share | v2 kept | v2 training rows | listwise eligible v1 | pairwise eligible v1 | JevBench demand | demand share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noul | 113,594 | 46.7% | 111,314 | 108,319 | 109,594 | **0** | 74 | 32.0% |
| choice | 100,257 | 41.2% | 93,685 | 91,042 | 98,257 | 98,257 | 139 | 60.2% |
| score | 29,515 | 12.1% | 29,286 | 28,500 | 29,515 | 29,515 | 18 | 7.8% |
| **total** | **243,366** | **100%** | **234,285** | **227,861** | **237,366** | **127,772** | **231** | **100%** |

The listwise trainer (`TRAINED_TYPES` = noul/choice/score since #264) sees 97.5%
of v1 (all but 6,000 answerable=false rows); the pairwise trainer excludes noul
and sees only choice + score (52.5% of v1, 127,772 rows). In v2, answerable
rows number 228,520 including held-out (222,809 training rows after held-out
exclusion) for listwise, and 120,992 including held-out (117,733 training rows)
for pairwise. JevBench is 60.2% choice, 32.0% noul and 7.8% score.

### B2. Ability coverage: canonical v1, v2, listwise-eligible and demand

Counts are from `research/247-ability-coverage.json` (v1) and
`research/48-near-duplicate-remove-manifest.json` (v2 ability totals; v2
includes the 6,424 held-out rows).

| ability | canonical v1 | v1 share | v2 kept | listwise-eligible v1 | eligible share of v1 | pairwise-eligible v1 | JevBench n | demand share | top source / flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Classification | 150,571 | 61.9% | 149,111 | 148,052 | 62.4% | 67,701 | 108 | 46.8% | synthetic 73.2% |
| Detection | 4,650 | 1.9% | 4,642 | 4,633 | 2.0% | 2,864 | **0** | 0% | synthetic 73.9% |
| Scoring | 29,515 | 12.1% | 29,286 | 29,515 | 12.4% | 29,515 | 18 | 7.8% | synthetic 74.8% |
| Routing | 19,033 | 7.8% | 14,396 | 18,989 | 8.0% | 18,087 | 37 | 16.0% | synthetic 41.5% |
| Search | 479 | 0.2% | 456 | 412 | 0.2% | 412 | **0** | 0% | codesearchnet 100%; under_2000, single_source |
| Retrieval | **0** | 0% | 0 | 0 | 0% | 0 | **0** | 0% | unsupported |
| Ranking | **0** | 0% | 0 | 0 | 0% | 0 | **0** | 0% | unsupported |
| Verification | 32,532 | 13.4% | 31,173 | 29,179 | 12.3% | 2,615 | 44 | 19.0% | synthetic 32.9%; 29,770 noul are listwise-eligible, pairwise-ineligible |
| ML Feature Extraction | **0** | 0% | 0 | 0 | 0% | 0 | **0** | 0% | unsupported |
| Structured Data Extraction | 6,586 | 2.7% | 5,221 | 6,586 | 2.7% | 6,578 | 24 | 10.4% | apigen_tool_argument 99.83%; single_source |

Zero-in-canonical vs zero-anywhere:

- **Zero in canonical and zero anywhere in the repo/loaders/training data:**
  Retrieval, Ranking, ML Feature Extraction; continuous-score regression;
  multi-question-per-state/batch-equivalence; hierarchy/taxonomy selection;
  self-consistency targets; training items above K=80.
- **Zero in canonical but present only outside canonical/untested:** none for
  the three zero abilities. Detection (4,650) and Search (479) exist in
  canonical but have **zero JevBench items**, so the benchmark cannot see them.
- **Zero in JevBench demand but nonzero in canonical:** Detection (4,650) and
  Search (479), plus Retrieval/Ranking/MLFE which are also zero in canonical.
  The committed JSON demand table has **five** zero-count abilities; the
  `research/247` prose says "four", omitting Retrieval because cookbooks keep
  retrieval in code.

### B3. Source concentration and diversity

Canonical v1 has 37 sources; one source (`synthetic`) is 154,369 records
(63.4%) and the top five sources are 76.1%. Only one source exceeds 10,000
records and 7 sources are under 1,000. Canonical v2 training is 65.2%
synthetic-source rows (152,807 of 234,285 kept).

Single-source exposures: Search is 100% `codesearchnet` (479; licence
unresolved); Structured Data Extraction is 99.8% `apigen_tool_argument`
(6,575/6,586; licence restrictive). Both are flagged `single_source` and
`licence_single_point`. Classification is 73.2% synthetic by 247's source
attribution; 70% of Classification is heuristic-labelled synthetic free-form.
Routing top source is synthetic 41.5%, with the remaining share dominated by
the five apigen files.

### B4. Schema and diversity limits

| schema dimension | measured state |
|---|---|
| choice K (v1) | K=2: 2,967; K=3–4: 52,104; K=5–8: 29,097; K=9–16: 13,110; **K=17–64: 0**; K=65–255: 2,979 (all apigen K=79/80); median 4, p90 10, max 80; no K>80 |
| score levels (v1) | 3: 146; 4: 9,819; 5: 18,120; 6: 1,430; no continuous score; 1,905 fractional rows (6.5%) make integer accuracy undefined |
| label kinds (v1) | option 98,257; withheld_gold 2,000; level 27,610; fractional 1,905; noul none 113,594; `answerable=false` 6,000 |
| provenance (v1) | gold 221,285 (model-authored synthetic 154,091; upstream 59,157; community 8,037); execution 22,081; teacher 0 |
| teacher soft labels | target 30K: 30,000 with `jev` key; residual 20K: 19,350 with `jev`; synthetic: 152,956 with `jev`, 1,135 missing; augmented sidecars 35,789 rows unjoinable |
| synthetic shape | 23 domains, 4,476 families, 154,091 assembled; `long_document` 2,374 vs ~6,900 for other domains; 51 subquestions dropped at expansion; count differs from 154,369 by-source v1 |
| state length | p10 89, median 648, p90 5,886, p99 10,228, max 54,765 chars |

### B5. Data that exists outside canonical (zero-in-canonical ≠ zero-available)

| source pool | rows available | in canonical v2 | status |
|---|---:|---:|---|
| 25 converted benchmark sources (research/25) | 1,814,929 | 59,807 (3.3%) | capped/sampled; rebuildable via `data.pipeline` |
| examples (raw -> canonical v2) | mnli 402,517 -> 1,908; fever 244,212 -> 1,725; anli 166,065 -> 1,223; agnews 127,600 -> 1,113; tabfact 117,854 -> 2,079; mmlu 115,415 -> 2,180; race 97,687 -> 2,034; yelp 70,000 -> 1,067 | | |
| external ordinal score sources | 83,981 materialised (helpsteer 30,000; wmt_da 27,000; ultrafeedback 26,981); 74,983 at config caps | 0 | wired in score-balanced config; no committed training arm result |
| score-generation pilot + round 2 | 4,000 accepted (2,000 + 2,000) over 33 sources; 696 rejected; 4,704 calls | 0 | never training data; #156 open |
| `corpus_full` | 195,706 | excluded | parent pool, audit/probe only |
| `authored_holdout` | 255 | not canonical | eval only; never scored |
| `dev_800`, openjev authored144/holdout, JevBench 231 | 828 / 144+255 / 231 | not training | eval/dev only by design |
| `abstention_train_30k` | 3,000 | not on HF/lock | host mirror only; `abstention_train_20k` pinned |

## Dimension C — experiment utilization and validated gains

`model/experiments/residual/manifest.jsonl` has 129 rows and 84 distinct
arm/entry names; final-status rows include 11 killed, 7 rejected, 7
inconclusive, 5 not_promoted, 3 promoted, 3 confirmed, 3 registered, 2 done,
23 notes, plus single-status entries. Rows mentioning data: 20
`residual_train_20000` (base), 4 `residual_train_20000_jev`, 6
`label_target_30k_jev`, 1 `band_up0.5`, 3 `abstention_20k`, 25 `canonical`.

### What was validated

| dataset/lever | main runs | validated outcome |
|---|---|---|
| benchmark loaders / multi-task / v3 | Phase A, r2 multitask, `arch_*`, epoch-10 schedule | in-distribution gains (round-2 up to 65.94%; epoch-10 69.24%); trained heads on 26-task corpus 0.325–0.429 raw / 0.045–0.192 cc vs raw base 0.6407 on JevBench; no transfer |
| residual 5K/20K + band | B1/B2, D20K, band20k_u50, marker ablation, v4 legacy arms | B2 promoted within seed band; D20K Δ0.0000; band killed 0.4549; no arm reaches cc 0.50 (best B2 0.4603; seed-43 0.4690) |
| target 30K / noul repair | teacher30k, noul_union_marker/pooled | teacher30k killed 0.4300; union marker rejected (0.3926 vs 0.4318); agree/mix50 variants unrun |
| synthetic corpus | multi-task, residual 20K, canonical, benchmark-only ablation | benchmark-only (no synthetic) 157/231 at 3e-5 and 1e-4, not above frozen 159.0 average; no isolated positive transfer |
| apigen tool-call | canonical, v4 plans, score pilots | coverage built; v2 removes 6,580/16,081 (-41%); Routing -24.4%, SDE -20.7%; no isolated gain |
| long-context / mmlu_pro / race_short | canonical, score pilots, plans | included; v2 removes only 4 mmlu_pro; no hard-tier gain; rubric/level-concentration issues in pilots |
| typed_decisions | multi-task, canonical, v4 val | v4 val accuracy 0.4878 (1,476 rows) below overall 0.6675; label-string defects |
| abstention | `abstention20k` + confirm seeds | **confirmed positive (3 seeds)**: AURC 0.4978/0.4611/0.4948 vs max-prob 0.6315/0.5872/0.6401; instrument baseline only (AURC 0.5447), no trained head |
| canonical v1/v2 + plans | judgement arm, panel-2, full-FT, score-loss | contamination 0; v2 held-out direct exposure 0; judgement full arm 135/231 vs frozen 149 (p=0.0161), 20k 150/231; panel-2/full-FT val 0.5696->0.5822/0.6833 while JevBench averaged 157.0–165.5 vs 159.0; score-loss B null, C RPS-only, trigger not fired |
| full cap-6 plan | `p2_fullft_full_lr1e-5_leg1` | only leg 1 steps 1..543 of 1,086; leg 2 skipped; no epoch result |

**Count of confirmed positive data-trained arms: 1** (abstention20k on AURC).
**Count of data arms with confirmed JevBench accuracy gain over the frozen
readout: 0.** Most other tests are null, rejected, inconclusive, or missing.

### Built but never trained or never validated

- Three external ordinal score sources: 83,981 rows materialised, 74,983 at
  caps, wired into `r2_reranker0.6b_scorebalanced.yaml`; no committed run.
- Score-question generation: 4,000 accepted rows across two runs; explicitly
  "still not training data" (#156 open).
- K-augmentation: flag never applied (`--k-augment-fraction 0` in every
  headline run, `research/17`); score-form conversion has no reported result.
- Soft-target score arms: host directory has `PROVENANCE.json` only; no
  outputs. Gold/teacher `mix50` and `noul_agree` variants have no committed arm.
- `authored_holdout` 255: built (#203) and never scored.
- Unanswerable synthesis: target >=30,000 rows not built (3,000/set + 513
  constructed pairs only); 5,800-pair instrument has baseline only.
- `abstention_train_30k` exists on host mirror but is not on HF/lock.
- Synthetic augmented label sidecars: 35,789 rows exist but do not join ids.

## Taxonomy vs Jev use cases

The 10-ability taxonomy in `data/abilities.py` is the TypeSafe use-case map
from #207, checked against the public cookbooks on 2026-11-06. It matches the
product-level Jev use-case vocabulary, but it is broader than JevBench public:

- Corpus covers 7 abilities; JevBench public has items for 5 of 10. Its
  demand table has **five** zero-count abilities (Detection, Search,
  Retrieval, Ranking, ML Feature Extraction); `research/247` prose says "four"
  by excluding Retrieval because the cookbook keeps retrieval in code.
- **True capability gaps** (cookbook demonstrates them, corpus and benchmark
  have zero): Ranking and ML Feature Extraction; Retrieval is deliberately
  *not* a model-trained gap per cookbook evidence.
- **Coverage hidden from the benchmark**: Detection (4,650 corpus records) and
  Search (479; one unresolved-licence source) have zero JevBench items.
- **Thin or mismatched demand**: Verification is 19.0% of demand and 12.3% of
  listwise-eligible records (2.0% of pairwise-eligible records because noul is
  excluded by pairwise); SDE is 10.4% of demand but 99.8% one restrictive
  source and 2.7% of listwise-eligible records (5.1% pairwise); Scoring is
  12.4% of listwise-eligible records (23.1% pairwise) but only 7.8% of demand
  (18 items, ±~23 pp).
- The JevBench demand labels themselves needed review: all 231 were reviewed
  and 90 changed from Classification (36 Routing, 42 Verification, 12 SDE).

## Gap classification

### 1. True gaps (absent anywhere in the repo, loaders, lock or host mirrors)

- Ranking / reranking pair data (no dedicated pair dataset or retrieval-query
  corpus; `train_pairwise.py` duels options from existing items).
- ML Feature Extraction data.
- Continuous-score regression data (scores are only 3–6 levels).
- Multi-question states sharing one state / batch equivalence.
- Hierarchy / taxonomy selection; self-consistency / multi-sample targets.
- Training items above K=80 (K=17–64 also empty; max 80).
- Vision / image inputs; date and count arithmetic (kept in code by design).
- Unanswerable synthesis target of >=30,000 rows (not built).

### 2. Metadata, identity and provenance gaps (data exists; record is stale/off-repo)

- `derived/manifest.json` covers 26 of 39 derived files; 7 remote files remain
  outside `data/hf.lock` (6 docs/metadata/legacy + `.gitattributes`) after
  this audit pinned the 4 `teacher_labels/*` files.
- Canonical v1 split drift (591 abstention rows; #377); v2 identity is a
  kept-id hash with no committed artifact; held-out metadata records stale
  `corpus_sha256` `07600293…`.
- Plans, `PROVENANCE.json`, `SUITE_CELLS.json`, reversed passes and run payloads
  are off-repo; only 7 plan hashes are committed; the host run->plan mapping
  exists only in the research-lead read-only check.
- GPU-host mirrors: `krino-v3` has 35 derived lock entries missing, 2 stale
  synthetic family files; `open-decisions` has 43 missing (39 derived + 4
  teacher_labels), 0 stale; CPU-host both roots have 2 stale synthetic family
  files; workstation: 0 lock files present. The shared ml_lab mount is not
  present on the GPU host.
- Teacher-probs schema heterogeneity, unjoinable augmented sidecars, synthetic
  count discrepancy (154,091 vs 154,369), stale 235 file hashes for 2 synthetic
  files, implicit `answerable` default, missing licence in six published-head
  provenance blocks (#281).

### 3. Untested existing data (available, but not trained/validated/evaluated)

- 1,755,122 raw benchmark rows outside canonical v2 (raw 1,814,929 vs canonical
  59,807 for the same 25 sources; 3.3% used).
- 83,981 materialised external ordinal score rows (74,983 at caps).
- 4,000 accepted generated score rows (pilot + round 2).
- K-augmentation, score-form conversion, soft-target score arms, `mix50` /
  `noul_agree` variants, `authored_holdout` 255, full cap-6 leg 2.
- Detection 4,650 and Search 479 records not exercised by any JevBench item;
  Verification 29,770 noul records are pairwise-ineligible but listwise-eligible
  since #264 (29,179 v1 listwise-eligible, 2,615 pairwise-eligible); Routing/SDE
  rows removed by v2 near-duplicate policy.
- `abstention_train_30k` on host mirror but unpublished.

### 4. Representation vs utilization mismatch (not a data shortage)

- Corpus share vs demand: Classification 61.9% vs 46.8%; Verification 13.4% vs
  19.0%; Scoring 12.1% vs 7.8%; SDE 2.7% vs 10.4%; Routing 7.8% vs 16.0%.
- Listwise-eligible share vs demand: Classification 62.4% vs 46.8%; Routing
  8.0% vs 16.0%; Scoring 12.4% vs 7.8%; SDE 2.7% vs 10.4%; Verification
  12.3% vs 19.0%. Pairwise-eligible share: Classification 53.0%, Routing 14.2%,
  Scoring 23.1%, SDE 5.1%, Verification 2.0% (9x underweighted because noul is
  pairwise-ineligible).
- 65.2% of canonical v2 training rows are synthetic-derived; 73–75% of
  Classification, Detection and Scoring are synthetic; single-source Search and
  SDE; v2 removed 24.4% of Routing and 20.7% of SDE.

## Fixes applied and checks

- `data/hf.lock`: added 4 verified `teacher_labels/*` files (269 -> 273). No
  other agent files staged; remote repo not modified; no data generated.
- 2026-12-17 storage reconciliation: re-hashed all 273 lock entries on the CPU
  host (both roots: 271 verified, 2 stale) and GPU host (krino-v3: 236 verified,
  35 missing, 2 stale; open-decisions: 230 verified, 43 missing, 0 stale);
  checked HF remote index (273/273 match, 7 outside lock); found two canonical
  v2 materialisations 565 split rows apart; corrected false listwise-excludes-noul
  claims across research/54, 55, 56, 247, 09, 48, 00; regenerated
  `research/247-ability-coverage.json` with the corrected labeler on the CPU host.
- Updated `research/54-dataset-inventory.md/.json` lock/mirror counts and status
  to match the verified lock; `research/55-dataset-lineage-reconstruction.md`
  updated to distinguish post-fix lock state.
- Checks (`已验证`): `python scripts/check_dataset_inventory.py --verify-local`
  -> 0 errors, 0 warnings; `python -m data.hf_sync --list --only
  'teacher_labels/*'` lists all 4 mappings; `python -m pytest
  tests/test_abilities.py tests/test_dataset_inventory.py tests/test_hf_sync.py -q`
  -> 56 passed; `python -m data.hf_sync --check` on the workstation reports
  273 missing / 0 mismatched as expected.

## Reproduce

```bash
python scripts/check_dataset_inventory.py --verify-local
python -m pytest tests/test_dataset_inventory.py -q
python -m data.hf_sync --list --only 'teacher_labels/*'
```

The counts above are read from `research/247-ability-coverage.json`,
`research/48-near-duplicate-remove-manifest.json`, `research/25-corpus-inventory.md`,
`research/50-plans.json`, `model/experiments/residual/manifest.jsonl`,
`data/score_generation_counters.json` and notes 24/49–53; the JSON copy carries
the machine-readable fields.
