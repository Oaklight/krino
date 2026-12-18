# 71 — Benchmark-family provenance denylist and clean canonical v3 — 2026-12-18

**Status:** `已完成` for the denylist module/manifest, audited canonical v2 counts,
clean canonical v3 artifact, Bench1 freeze, nested sample ladder, clean plans,
fail-closed guard integration, and offline tests; `已验证` for the checks listed
in §8 (local pytest, and CPU-host build/guard/hash/plan-builder tests with
torch). **Pending:** ladder rungs S3/S4/full 1M and the 20k train-only plan due
to insufficient clean rows; no contaminated v2 backfill was used.
**Issues:** owner urgent data-policy mandate (2026-12-18). **PRs:** none; local
commit only.

Machine-readable companions: `data/benchmark_family_denylist.json` +
`.sha256`, `data/bench1_freeze.json` + `.sha256`,
`data/canonical_v3_manifest.json` + `.sha256`. Full build/ladder/plan manifests
and artifacts live under the shared `krino-data` root namespace `canonical-v3/`.

## 1. Policy

Future training excludes **entire benchmark families**, not merely rows that are
near-duplicates of a held-out test item:

- every benchmark loader family in `data/pipeline.py` (including MMLU, MMLU-Pro,
  ARC, HellaSwag, PIQA, Winogrande, SWAG, RACE, CommonsenseQA, LogiQA, ANLI,
  BoolQ, MedNLI, ContractNLI, CodeSearchNet, TabFact, FEVER, Quality, HotpotQA,
  MuSiQue, DROP, LongBench, 2WikiMultiHopQA, Banking77, SST-2, SST-5, STS-B,
  MNLI, AG News, Yelp, MultiRC, and the score-supply HelpSteer/WMT-DA/
  UltraFeedback sources);
- repurposed typed-decision datasets (`typed_decisions`, the LocalLLaMA
  community benchmark; APIGen-MT-5k tool-call conversions; project-authored
  `openjev_authored144`; JevBench/authored holdout eval assets);
- constructed abstention rows (`answerable=false`, `-abstain-` ids, abstention
  reasons) because their donor state source was not recorded and may be a
  benchmark or seeded-synthetic row;
- all seeded synthetic descendants (14 domains inherit their `seed_source`
  family from `data/synthetic_templates.py`), and every row with `execution` or
  `teacher` provenance tier.

The only retained canonical v2 rows are the 9 pure-generation synthetic domains
(`seed_source is None` in `data/synthetic_templates.py`): 62,421 rows. They are
kept as `project_synthetic` with the residual LLM-pretraining-provenance risk
explicitly flagged in the manifest.

The guard fails closed: only explicitly listed sources/domains pass; unknown
sources, malformed synthetic ids, unknown domains, unlisted families, and
abstention/execution/teacher rows fail with `UnknownProvenanceError` or
`DeniedFamilyError`. There is no production bypass switch. Canonical v2 bytes,
manifests, and plans are unchanged; v3 is written to a new versioned namespace.

## 2. Audited canonical v2 counts

Input: frozen canonical v2 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`
(520,309,688 B, 234,285 rows, kept-id hash `85096d0e…` recomputed and matched).
The audit scanned the artifact read-only with 4 bounded CPU workers on the CPU
host (the machine had a concurrent 40-worker job, so workers were bounded to 4).

| disposition | rows |
|---|---:|
| allowed (`project_synthetic`, 9 pure domains) | 62,421 |
| denied (benchmark families + descendants + constructed/teacher/execution) | 171,864 |
| unknown (fail-closed) | 0 |
| **total** | **234,285** |

Additional audited categories:

- 5,765 `answerable=false` constructed abstention rows, attributed to
  `constructed_abstention` (denied) before source family.
- 49,281 rows carry `teacher_probs`: 48,376 denied with their benchmark families
  and 905 allowed on pure-generation `project_synthetic` rows. Teacher soft
  labels are counted separately and do not change a row's family attribution.
- Provenance tiers: gold 219,019; execution 15,266 (APIGen 9,501 + abstention
  5,765). No v2 row has teacher tier; teacher probability fields are attached to
  gold rows.
- Family attribution priority: constructed abstention first (donor state source
  unrecorded), then direct source/id-prefix family, then synthetic domain
  `seed_source` inheritance, with pure-generation domains as `project_synthetic`.

### 2.1 Per-family audit

Raw source rows in the fourth column are raw `source` counts (including rows
attributed to `constructed_abstention`); the family total is exclusive and
equals direct non-abstention rows plus seeded synthetic rows. The manifest
`audited_artifact.by_source` and `by_family` hold the exact numbers.

| family | status | audited v2 rows | raw source rows (incl. abstention) | seeded synthetic rows | licence verdict | evidence |
|---|---:|---:|---:|---:|---|---|
| `2wiki` | denied | 345 | 345 | 0 | unresolved: no LICENSE in the official repository; the xanhho/2WikiMultihopQA HF mirror stat | data/pipeline.py; research/30-canonical-source-licences.md |
| `agnews` | denied | 987 | 1,113 | 0 | restrictive: 'any other non-commercial activity' | data/pipeline.py; research/30-canonical-source-licences.md |
| `anli` | denied | 7,920 | 1,223 | 6,886 | restrictive: CC BY-NC 4.0; LICENSE 'cc-4 Attribution-NonCommercial' | data/pipeline.py; research/30-canonical-source-licences.md |
| `apigen` | denied | 9,501 | 9,501 | 0 | restrictive: CC BY-NC 4.0; 'This release is for research purposes only' | data/tool_call_choice.py (APIGen-MT-5k tool-call dataset); research/30-canonical-source-licences.md |
| `arc` | denied | 7,991 | 1,115 | 6,957 | permissive: CC BY-SA 4.0; share-alike | data/pipeline.py:load_arc; research/30-canonical-source-licences.md |
| `authored_holdout` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | scripts/build_authored_holdout.py; research/54-dataset-inventory.md |
| `banking77` | denied | 2,740 | 2,962 | 0 | permissive: CC BY 4.0 | data/pipeline.py; research/30-canonical-source-licences.md |
| `boolq` | denied | 7,810 | 1,374 | 6,694 | permissive: CC BY-SA 3.0; share-alike | data/pipeline.py; research/30-canonical-source-licences.md |
| `codesearchnet` | denied | 7,373 | 456 | 6,980 | unresolved: each example comes from a GitHub repository with its own licence; per-example li | data/pipeline.py; research/30-canonical-source-licences.md |
| `commonsenseqa` | denied | 9,915 | 3,386 | 6,798 | permissive: MIT | data/pipeline.py; research/30-canonical-source-licences.md |
| `constructed_abstention` | denied | 5,765 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | model/scripts/build_abstention_sets.py; research/30-canonical-source-licences.md |
| `contractnli` | denied | 10,031 | 4,603 | 6,231 | restrictive: CC BY-NC-SA 4.0 | data/pipeline.py; research/30-canonical-source-licences.md |
| `drop` | denied | 6,806 | 0 | 6,806 | permissive: CC BY-SA 4.0; share-alike | data/pipeline.py; research/30-canonical-source-licences.md |
| `execution_or_teacher_label` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | data/provenance.py; research/30-canonical-source-licences.md |
| `fever` | denied | 8,555 | 1,725 | 6,969 | permissive: CC BY-SA 3.0; GPL-3.0 (code) | data/pipeline.py; research/30-canonical-source-licences.md |
| `hellaswag` | denied | 2,377 | 2,559 | 0 | unresolved: HF card claims MIT, but the GitHub repository is blocked under a wikiHow DMCA no | data/pipeline.py:load_hellaswag; research/30-canonical-source-licences.md |
| `helpsteer` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | data/pipeline.py; research/30-canonical-source-licences.md |
| `hotpotqa` | denied | 7,101 | 0 | 6,678 | permissive: CC BY-SA 4.0; share-alike | data/pipeline.py; research/30-canonical-source-licences.md |
| `jevbench` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | data/benchmarks/jevbench/*.jsonl; research/13-jevbench-public.md |
| `logiqa` | denied | 10,388 | 3,960 | 6,733 | unresolved: no licence in the HF card or the official lgw863/LogiQA-dataset repository; Logi | data/pipeline.py; research/30-canonical-source-licences.md |
| `longbench` | denied | 426 | 426 | 0 | permissive: MIT | data/pipeline.py; research/30-canonical-source-licences.md |
| `mednli` | denied | 8,564 | 2,449 | 6,519 | restrictive: PhysioNet Credentialed Health Data License 1.5.0; DUA; CITI training | data/pipeline.py; research/30-canonical-source-licences.md |
| `mmlu` | denied | 8,882 | 2,180 | 6,891 | permissive: MIT | data/pipeline.py:load_mmlu; research/30-canonical-source-licences.md |
| `mmlu_pro` | denied | 9,961 | 9,961 | 0 | permissive: MIT | data/long_context_choice.py (mmlu_pro adapter); research/30-canonical-source-licences.md |
| `mnli` | denied | 1,626 | 1,908 | 0 | permissive: MIT | data/pipeline.py; research/30-canonical-source-licences.md |
| `multirc` | denied | 5,021 | 5,982 | 0 | restrictive: SuperGLUE: 'our understanding that these licenses allow for their use and redist | data/pipeline.py; research/30-canonical-source-licences.md |
| `musique` | denied | 476 | 0 | 0 | permissive: CC BY 4.0 | data/pipeline.py; research/30-canonical-source-licences.md |
| `openjev_authored144` | denied | 37 | 41 | 0 | permissive: project-authored; repository MIT; no third-party terms found | data/benchmarks/openjev/authored144.jsonl; research/30-canonical-source-licences.md |
| `piqa` | denied | 1,412 | 1,412 | 0 | permissive: Academic Free License (AFL) v. 3.0 | data/pipeline.py:load_piqa; research/30-canonical-source-licences.md |
| `project_synthetic` | allowed | 62,421 | 0 | 0 | permissive: project-generated pure-generation domains; repository MIT; generation-provider t | data/synthetic_templates.py: seed_source is None for these 9 domains; research/30-canonical-source-licences.md: project row |
| `quality` | denied | 2,374 | 0 | 2,374 | unresolved: no LICENSE file in the repository | data/pipeline.py; research/30-canonical-source-licences.md |
| `race` | denied | 2,394 | 2,532 | 0 | restrictive: 'available for non-commercial research purpose only' | data/pipeline.py; research/30-canonical-source-licences.md |
| `sst2` | denied | 1,498 | 1,829 | 0 | unresolved: HF card states license: unknown; stanfordnlp/sentiment-treebank has no LICENSE f | data/pipeline.py; research/30-canonical-source-licences.md |
| `sst5` | denied | 1,718 | 1,718 | 0 | unresolved: no licence field; derived from the Stanford Sentiment Treebank, whose licence is | data/pipeline.py; research/30-canonical-source-licences.md |
| `stsb` | denied | 1,418 | 1,418 | 0 | unresolved: GLUE refers to the original licences; the STS-B mirror states unknown | data/pipeline.py; research/30-canonical-source-licences.md |
| `swag` | denied | 1,734 | 1,877 | 0 | permissive: MIT; the release repository contains the data/ directory. The HF card still says | data/pipeline.py; research/30-canonical-source-licences.md |
| `tabfact` | denied | 8,308 | 2,079 | 6,609 | permissive: CC BY 4.0 | data/pipeline.py; research/30-canonical-source-licences.md |
| `typed_decisions` | denied | 7,960 | 7,995 | 0 | permissive: Apache-2.0 | data/pipeline.py:load_typed_decisions (LocalLLaMA community benchmark); research/30-canonical-source-licences.md |
| `ultrafeedback` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | data/pipeline.py; research/30-canonical-source-licences.md |
| `winogrande` | denied | 1,383 | 1,383 | 0 | permissive: Apache-2.0 | data/pipeline.py; research/30-canonical-source-licences.md |
| `wmt_da` | denied | 0 | 0 | 0 | not_audited: not in data/licence_manifest.json; excluded by benchmark-family mandate | data/pipeline.py; research/30-canonical-source-licences.md |
| `yelp` | denied | 1,067 | 1,067 | 0 | restrictive: 'intended for educational use'; HF tag other, license_details yelp-licence | data/pipeline.py; research/30-canonical-source-licences.md |

### 2.2 Synthetic domain inheritance

| synthetic domain | seed_source | family | status | audited v2 rows |
|---|---|---|---:|---:|
| `academic_reasoning` | mmlu | `mmlu` | denied | 6,891 |
| `adversarial_inference` | anli | `anli` | denied | 6,886 |
| `code_review` | codesearchnet | `codesearchnet` | denied | 6,980 |
| `commonsense_decision` | commonsenseqa | `commonsenseqa` | denied | 6,798 |
| `content_analysis` | fever | `fever` | denied | 6,969 |
| `education_assessment` | None | `project_synthetic` | allowed | 6,899 |
| `financial_analysis` | tabfact | `tabfact` | denied | 6,609 |
| `game_strategy` | None | `project_synthetic` | allowed | 6,712 |
| `legal_judgment` | contractnli | `contractnli` | denied | 6,231 |
| `logical_inference` | logiqa | `logiqa` | denied | 6,733 |
| `long_document` | quality | `quality` | denied | 2,374 |
| `medical_triage` | mednli | `mednli` | denied | 6,519 |
| `multi_agent_coordination` | None | `project_synthetic` | allowed | 6,957 |
| `multi_hop_reasoning` | hotpotqa | `hotpotqa` | denied | 6,678 |
| `navigation_planning` | None | `project_synthetic` | allowed | 6,972 |
| `numerical_reasoning` | drop | `drop` | denied | 6,806 |
| `passage_decision` | boolq | `boolq` | denied | 6,694 |
| `product_categorization` | None | `project_synthetic` | allowed | 6,985 |
| `resource_management` | None | `project_synthetic` | allowed | 6,979 |
| `safety_moderation` | None | `project_synthetic` | allowed | 6,980 |
| `scientific_reasoning` | arc | `arc` | denied | 6,957 |
| `sequential_action` | None | `project_synthetic` | allowed | 6,978 |
| `spatial_reasoning` | None | `project_synthetic` | allowed | 6,959 |

## 3. Reusable denylist module and manifest

- `data/benchmark_family_denylist.json` (SHA-256
  `e9a9df6bdd395d290def8f72ce1aacc5b12d28e56019f8c5bb5e733b5b6af7d7`),
  pinned by `data/benchmark_family_denylist.json.sha256`.
- `data/family_denylist.py` loads and verifies the manifest pin on every
  production path, exposes `classify_record`, `assert_allowed_record`,
  `filter_allowed_records`, and a CLI (`check-manifest`, `check-corpus`,
  `check-plan`, `classify`).
- `scripts/build_family_denylist.py` regenerates the manifest from the frozen v2
  audit deterministically with chunked workers and asserts the v2 SHA-256,
  bytes, row count, and kept-id hash.
- `scripts/build_clean_canonical_v3.py` builds v3 with atomic shards and
  fail-closed unknown refusal.
- `model/scripts/build_judgement_plan.py` now checks every input row with the
  manifest before building prompts; denied families or unknown provenance abort
  the plan build (`FAIL CLOSED`). No bypass flag exists.

## 4. Clean canonical v3

Built from frozen v2 read-only on the CPU host with 4 workers (1 driver + 4
pool workers bounded while a concurrent classmate job held 40 workers):

| artifact | sha256 | bytes | rows |
|---|---|---:|---:|
| `canonical-v3/corpus/krino-canonical-v3-clean.jsonl` | `a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf` | 120,801,184 | 62,421 |
| v3 ids SHA-256 | `922b97a56a27cabbe5e0e7541a4ad061924656a764af6f93372cf5cea378ecb3` | — | — |
| build manifest `canonical-v3/manifests/canonical_v3_build.json` | — | — | 4 shards verified |

Build checks: input v2 SHA-256/bytes verified; 0 unknown; 62,421 allowed = kept
rows; row count unchanged from v2 audit; all shard and output hashes verified;
`check-corpus` on the output reports 62,421 allowed, 0 denied, 0 unknown, all
family `project_synthetic`. Build throughput 54,245 rows/s (4.32 s).

## 5. Bench1 freeze

No machine-readable Bench1 roster existed in the repository; the freeze defines
two independent sets from committed evaluation assets and labels that definition
explicitly:

- **Public Bench1** (375 unique ids): JevBench easy 48 + hard 111 + original 72
  + openjev authored144 144.
- **Krino Bench1** (6,679 unique ids): dev_800 828 + openjev authored_holdout
  255 + frozen held-out 6,424 ids/928 clusters.
- Public vs Krino overlap: 0 ids, 0 normalized states, 0 groups.

`data/bench1_freeze.json` (SHA-256
`a7e551c35fbe81dc7f511a1b22dfef18894c830e745e6aab42c269afeb8110cd`)
records per-component SHA-256, bytes, rows, unique id/state/group hashes, and
the exclusions file SHA-256. The exclusions file on shared storage carries id,
normalized-state, state-key, and group sets used for sampling exclusion.

## 6. Nested training sample ladder

Built only from clean v3 (SHA-256 verified), with 4 workers; 62,421 eligible
clean rows, 0 denied/unknown rows, 0 rows excluded by Bench1 exact id/state/key/
group or MinHash/LSH near-duplicate (Jaccard >= 0.7, 128 permutations, 32 bands,
character 5-grams). Deterministic seed 42; strict seed ordering
`sha256(seed:row_id)` within each stratum; 185 strata over task family (9
synthetic domains), source, answer-space difficulty, length bucket, and teacher
agreement; exact-rational stride scheduling with deterministic hash phase;
rungs are prefixes of one global order, so `S0 ⊂ S1 ⊂ S2` strictly.

Token proxy: whitespace-separated state tokens (no model tokenizer in this
offline build); the manifest records state-character and token quantiles.
Teacher agreement is the gold-label probability from the preferred teacher
distribution when available; 905/62,421 rows carry it.

Manifest: `canonical-v3/samples/ladder_manifest.json`, SHA-256
`af90d06df46436fa6d791f432b108399eda8884ebe159a9c5c6ca76a3b64e7c1`.

| rung | status | rows | sha256 | teacher rows (rate) | token p50/p90/p99/max |
|---|---|---:|---|---|---|---|
| S0 | produced | 1,024 | `8a86cad15806c5da71d07bb4b92ffc7e2036257f86ab7514d19b38eaba39ee44` | 18 (1.76%) | 187 / 332 / 388 / 444 |
| S1 | produced | 8,192 | `c8ed940634ede31cde6c8eac51b30cfa57ce5ddf819543952b503142d3662d13` | 115 (1.40%) | 184 / 333 / 397 / 468 |
| S2 | produced | 32,768 | `087681d99589a67655ae792614d0b73fbacb199d6f6d7cc93332ba824d6bb4c9` | 471 (1.44%) | 184 / 333 / 394 / 468 |
| S3 | pending | 0 | — | insufficient clean rows (131,072 requested; 62,421 available) | — |
| S4 | pending | 0 | — | insufficient clean rows (524,288 requested) | — |
| full_1m | pending | 0 | — | insufficient clean rows (1,000,000 requested) | — |

S0/S1/S2 nesting and zero Bench1 overlap were re-verified independently from
the written rung files; no v2 backfill was used. (Exact token p90 values in the
table are from the ladder manifest; see the manifest for p25/p75/p95 and
per-domain/type/difficulty distributions.)

## 7. Clean plans

The plan builder was run only after the clean corpus, Bench1 freeze, and ladder
were frozen and checked. Commands (sanitized path placeholders):

```bash
python scripts/build_family_denylist.py --corpus <shared>/objects/sha256/<v2-sha> \
  --out <shared>/canonical-v3/manifests/benchmark_family_denylist.json --workers 4
python scripts/build_clean_canonical_v3.py --corpus <shared>/objects/sha256/<v2-sha> \
  --out <shared>/canonical-v3/corpus/krino-canonical-v3-clean.jsonl \
  --shard-dir <shared>/canonical-v3/shards/clean-v3 \
  --build-manifest <shared>/canonical-v3/manifests/canonical_v3_build.json --workers 4
python scripts/freeze_bench1.py --input-root <shared>/canonical-v3/bench1/inputs \
  --out-manifest <shared>/canonical-v3/bench1/bench1_freeze.json \
  --out-exclusions <shared>/canonical-v3/bench1/bench1_exclusions.json
python scripts/build_training_sample_ladder.py \
  --corpus <shared>/canonical-v3/corpus/krino-canonical-v3-clean.jsonl \
  --expected-corpus-sha256 <v3-sha> --bench1-freeze <shared>/canonical-v3/bench1/bench1_freeze.json \
  --bench1-exclusions <shared>/canonical-v3/bench1/bench1_exclusions.json \
  --out-dir <shared>/canonical-v3/samples --workers 4
python model/scripts/build_judgement_plan.py \
  --corpus <shared>/canonical-v3/corpus/krino-canonical-v3-clean.jsonl \
  --holdout-ids model/experiments/canonical/heldout_6400.json \
  --out <shared>/canonical-v3/plans/judgement_plan_v3clean_cap6.jsonl \
  --internal-split --cap-per-template 6 --permute-options --denylist <denylist-manifest>
```

| plan | rows | prompts | sha256 | guard check |
|---|---:|---:|---|---|
| `judgement_plan_v3clean_cap6.jsonl` (full train/val/external) | 23,264 | 68,624 | `0327252989ca841bcb4fac5a2f1379b076b05d83006ef4d91317c00b44a32bf8` | 68,624 allowed; 0 denied; all `project_synthetic` |
| `judgement_plan_v3clean_cap6_train.jsonl` (train-only) | 10,678 | 37,076 | `e8c755085ced1c6cdaba974d4089b7c9e1fcec97b5e60626db7f952a77f78aaf` | 37,076 allowed; 0 denied; all `project_synthetic` |
| `judgement_plan_v3clean_cap6_a20k.jsonl` | — | — | — | **pending**: capped train rows 10,678 < 20,000; no backfill |

Plans manifest: `canonical-v3/manifests/plans_manifest.json`, SHA-256
`65f1855a3759eef5135050dce322d280ac56485392b3cb9aa3eb63a156084392`. Both
produced plans were checked with `python -m data.family_denylist check-plan`
(exit 0) and independently verified for zero Bench1 id/group overlap.

## 8. Verification and tests

- `python -m pytest tests/test_benchmark_family_denylist.py -q`:
  **10 passed** (manifest pins/counts, family and synthetic exclusion,
  abstention precedence, unknown fail-closed, plan-record guard, `check-plan`
  CLI leak rejection, Bench1 freeze independence and hashes, stride nesting,
  teacher agreement shapes, ladder end-to-end pending rung/zero overlap, v3
  manifest pins).
- `python -m pytest tests/test_judgement_plan_source_split.py -q`: **7 passed,
  3 skipped** on the workstation; the 3 torch-dependent plan-builder tests are
  skipped there because torch is not installed. On the CPU host with torch,
  `python -m pytest tests/test_benchmark_family_denylist.py
  tests/test_judgement_plan_source_split.py -q` reports **20 passed**,
  including the denied-family/seeded-descendant plan-builder guard test.
- Targeted governance suites on the workstation: `tests/test_canonical_freeze.py`,
  `tests/test_benchmark_family_denylist.py`,
  `tests/test_judgement_plan_source_split.py`, `tests/test_dataset_inventory.py`,
  `tests/test_no_home_paths.py` — **49 passed, 3 skipped**.
- CPU-host checks: v2 SHA-256 unchanged; v3 SHA-256 and sidecar verified; 4
  build shards verified; `check-corpus` on v3 passed; `check-plan` on both clean
  plans passed; independent audit verified rung hashes, strict nesting, zero
  Bench1 id overlap, plan hashes, and plan guard output
  (`canonical-v3/audit/verification.json`).
- No raw data file was copied to the workstation.

## 9. Gaps and pending items

1. Bench1 membership was not previously defined in the repository; this note
   freezes a concrete Public/Krino split from committed evaluation assets. The
   owner should confirm the roster if a different Bench1 membership is intended;
   the manifest is versioned and can be re-frozen independently without touching
   v2.
2. Ladder rungs S3 (131,072), S4 (524,288), and full 1M are pending because the
   clean corpus has 62,421 rows; no contaminated v2 rows were used to fill them.
3. The 20k train-only plan is pending for the same reason (10,678 capped train
   rows).
4. Pure-generation synthetic retention is a policy judgment: it has no
   benchmark `seed_source`, but LLM-generation pretraining provenance is
   unverified. If the owner wants all synthetic rows removed, the denied family
   list can be amended and v3 rebuilt without touching historical artifacts.
5. `typed_decisions`, `apigen`, `openjev_authored144`, and the score-supply
   sources were denied as benchmark/repurposed data; if one is later cleared by
   the owner, the manifest must be amended explicitly (never by bypassing the
   fail-closed guard).
