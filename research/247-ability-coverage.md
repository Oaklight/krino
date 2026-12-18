# Ability labels and coverage — 2026-11-06

Issue #247. The taxonomy is fixed in `data/abilities.py`; the labeler is `scripts/label_abilities.py`; the committed coverage report is `247-ability-coverage.json`.

Input: `krino-canonical-243366.jsonl`, SHA-256 `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6`, 243,366 records and 243,366 distinct ids. This is the artifact built after the RACE id correction (#249) and the `label_kind` change (#260). Running the reproduction command below on main's tree, after #260, reproduces that hash: verified on the compute host at main `2ee4ded`. The pre-#260 artifact had SHA-256 `07600293...` and the same records; `label_kind` is the only difference. The labels are published as a sidecar beside the artifact, `krino-canonical-243366.ability.jsonl`, SHA-256 `5933f899a3660d529bdad39d7226a6bad1d7605e0fabfa872db7a8bc1c606670`, one row per record with `id`, `ability`, `label_method`, `ability_rule`. The sidecar hash is the same on both canonical builds, because the ids and questions did not change. The sidecar id set equals the artifact id set; the labeler rejects duplicate ids.

## Taxonomy

The ten names and definitions are the decision shapes from the TypeSafe use-case map, the list #207 is organised around. They are not redefined anywhere else.

| ability | definition |
|---|---|
| Classification | One known category should win. |
| Detection | A probability that one property is present. |
| Scoring | The answer belongs on an ordered rubric. |
| Routing | A category selects the next code path. |
| Search | Find items that match a natural-language query. |
| Retrieval | Fetch the most relevant context or records for a workflow. |
| Ranking | Order items by semantic relevance or quality. |
| Verification | Check an artifact for specific failure modes. |
| ML Feature Extraction | Extract probabilistic signals for a downstream classical model. |
| Structured Data Extraction | Recover known fields from unstructured input. |

`label_method` is one of `source_rule`, `heuristic` or `model`. `ability_rule` names the exact rule that fired and is carried in the sidecar for audit.

## How a record is labelled

The ability is the decision the question asks for, not the dataset. Rules run in this order:

1. A `score` question is Scoring: the answer is an ordered rubric by construction (29,515 records).
2. An exact source table: 27 upstream source names, the five apigen files, and the twenty typed-decisions instruction families. These are `source_rule`.
3. An exact table for the dominant generated template in each synthetic domain. These are `source_rule`.
4. Ordered heuristic patterns for free-form instructions: value extraction, routing, evidence sufficiency, verification, detection. These are `heuristic`.
5. A type default: Classification for a choice or a generic yes/no, Scoring for a score item. These are `heuristic`.

An unmapped source fails the run; the labeler does not default a new source.

The patterns were narrowed after a first pass: bare "retrieve", "threat", "which step" and "is there" were labelling incidental scenario vocabulary, so they were removed or tied to the question's decision. Evidence-sufficiency questions ("is there evidence", "is the information sufficient to determine") are Verification, not Detection.

No record is model-labelled. `model_share` is 0.0: the residue after rules and heuristics is empty, so no ability stands on a model label alone.

## Coverage

Read every percentage in this table as records labelled. The listwise trainer includes noul in `TRAINED_TYPES` since #264 and trains it through the two-option no/yes readout; the pairwise trainer still excludes noul. The Gradient eligibility section below gives the per-ability difference.

| ability | noul | choice | score | total | share | source_rule | heuristic | after exclude_restrictive | after exclude_restrictive_and_unresolved | listwise gradient | pairwise gradient | JevBench acc (n) | flags |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Classification | 81,125 | 69,446 | 0 | 150,571 | 61.9% | 45,007 | 105,564 | 131,700 | 110,675 | 148,052 | 67,701 | 65.7% (108) | |
| Detection | 1,782 | 2,868 | 0 | 4,650 | 1.9% | 3,592 | 1,058 | 4,554 | 3,684 | 4,633 | 2,864 | — (0) | |
| Scoring | 0 | 0 | 29,515 | 29,515 | 12.1% | 29,515 | 0 | 25,563 | 20,059 | 29,515 | 29,515 | 77.8% (18) | |
| Routing | 909 | 18,124 | 0 | 19,033 | 7.8% | 18,130 | 903 | 9,542 | 9,539 | 18,989 | 18,087 | 67.6% (37) | |
| Search | 0 | 479 | 0 | 479 | 0.2% | 479 | 0 | 479 | 0 | 412 | 412 | — (0) | under_2000, single_source, licence_single_point |
| Retrieval | 0 | 0 | 0 | 0 | 0% | 0 | 0 | 0 | 0 | 0 | 0 | — (0) | unsupported |
| Ranking | 0 | 0 | 0 | 0 | 0% | 0 | 0 | 0 | 0 | 0 | 0 | — (0) | unsupported |
| Verification | 29,770 | 2,762 | 0 | 32,532 | 13.4% | 22,617 | 9,915 | 15,730 | 14,871 | 29,179 | 2,615 | 59.1% (44) | |
| ML Feature Extraction | 0 | 0 | 0 | 0 | 0% | 0 | 0 | 0 | 0 | 0 | 0 | — (0) | unsupported |
| Structured Data Extraction | 8 | 6,578 | 0 | 6,586 | 2.7% | 6,575 | 11 | 11 | 9 | 6,586 | 6,578 | 95.8% (24) | single_source, licence_single_point |
| **total** | 113,594 | 100,257 | 29,515 | 243,366 | 100% | 125,915 | 117,451 | 187,579 | 158,837 | 237,366 | 127,772 | 68.8% (231) | |

The two exclusion columns use the builds in `data/licence_manifest.json`; their totals match the licence audit's 243,366 / 187,579 / 158,837.

Record counts by task form: 113,594 noul, 100,257 choice, 29,515 score. 6,000 records are abstention constructions (`answerable = false` with a reason); they carry the ability of their donor question and a nonzero `selective_prediction` count in the JSON.

## What the matrix says

- **The corpus is a reading-comprehension corpus.** Classification is 61.9% of records, and 70% of classification is heuristic-labelled synthetic free-form questions. The next largest abilities are Verification (13.4%), Scoring (12.1%) and Routing (7.8%).
- **Ranking and ML Feature Extraction are real gaps.** Both have zero records, and the public cookbooks demonstrate both as the model's job: Re-ranking and Skill suggestion for Ranking, Autoresearch feature discovery for ML Feature Extraction. These two lines say the corpus cannot teach an ability the product asks for. They are the most important rows in the table.
- **Retrieval is not a gap.** It has zero records, but the cookbooks keep retrieval in code — BM25 shortlists, RAG candidate fetch — and ask Jev only to score or rank the candidates. The use-case map lists the ability, so the row stays; zero corpus coverage is expected rather than missing capability.
- **Search is a single point of failure.** All 479 records are CodeSearchNet, which is one unresolved licence group. One licence decision takes Search to zero, and it is already flagged `under_2000`.
- **Structured Data Extraction is a single point of failure.** 6,575 of 6,586 records are `apigen_tool_argument`, a restrictive group. One licence decision takes the ability to 11 records. The row is not six thousand records of coverage; it is one generator plus one licence position.
- **Detection is thin.** 4,650 records (1.9%), 3,592 of them source-ruled (the synthetic issue/error templates and three typed-decisions families). It clears the 2,000 threshold but not by much.
- **Routing loses half under exclusion.** 18,124 choice rows, mostly apigen tool choice/next action; 9,542 remain after excluding restrictive groups.

Two flags make the single-source cases explicit in the JSON. `single_source` means one source supplies at least 90% of the ability. `licence_single_point` means that source's group is not permissive, so one licence decision can zero the ability.

## Audit of the 231 JevBench labels

The demand table is only as good as the ability assigned to each item, so all 231 were reviewed by question form and option set. 90 labels changed, every one from Classification: 36 to Routing, 12 to Structured Data Extraction, 42 to Verification. 141 kept their label.

| ability | before | after |
|---|---:|---:|
| Classification | 198 | 108 |
| Verification | 2 | 44 |
| Routing | 1 | 37 |
| Structured Data Extraction | 12 | 24 |
| Scoring | 18 | 18 |

The review rule: Routing is a category that selects the next code path, so the options are tools, handlers, people to page, or the action an agent takes next. SDE recovers a field the text states ("which payment method does the customer name"). Verification checks an artifact or claim against requirements ("does the response fully satisfy the request"). Classification keeps outcomes, statuses and intent labels.

The earlier mapping was not wrong about the items it scored; it applied the corpus heuristic to terse JevBench wording and fell back to Classification. `classify_question` now runs a JevBench-only pattern set (`_QUESTION_PATTERNS` in `data/abilities.py`) before the corpus patterns, so the corpus labels are unchanged and the sidecar hash is still `5933f899...`. Every item, its before label, reviewed label and reason, is committed as `247-jevbench-ability-audit.json`.

## Demand side

The acceptance set is the 231 public JevBench items, classified by question form. It is a separate public corpus, not a sample of the canonical corpus: the #235 audit finds no shared record, so the two columns compare ability mixes, not overlapping records.

| ability | JevBench items | JevBench share | corpus share |
|---|---:|---:|---:|
| Classification | 108 | 46.8% | 61.9% |
| Verification | 44 | 19.0% | 13.4% |
| Routing | 37 | 16.0% | 7.8% |
| Structured Data Extraction | 24 | 10.4% | 2.7% |
| Scoring | 18 | 7.8% | 12.1% |
| Detection, Search, Retrieval, Ranking, ML Feature Extraction | 0 | 0% | 1.9% / 0.2% / 0 / 0 / 0 |

Four consequences:

- The acceptance set is 46.8% Classification while the corpus is 61.9%, and it over-weights Verification (19.0% against 13.4%) and Routing (16.0% against 7.8%). It is not a miniature corpus; the mix is its own, so a JevBench total is weighted by this set, not by the corpus composition.
- Scoring has 18 items, 7.8% of the 231. Each item is worth 0.433 points of the total, so a 10-point Scoring gain (1.8 items) moves the total 0.78 points, inside the total's own 95% half-width of 6.0 points at the observed rate. Even a wipeout of all 18 moves the total 7.8 points, barely past that half-width, and a real regression is smaller. The held-out split sees what the total cannot: its score quota is 1,300 items with a 4.5-point minimum detectable effect (`27-matched-heldout-spec.md`), against 18 items at +/-23 points here.
- Four abilities have zero items in the acceptance set. Ranking and ML Feature Extraction also have zero corpus records, so the metric cannot see those gaps by construction. Detection (4,650 records, 1.9% of the corpus) and Search (479, 0.2%) have coverage the set never exercises. The coverage table is the only place these gaps show up.
- Verification is the corpus-side mirror: 13.4% of the corpus and 19.0% of the acceptance set. Of its 32,532 corpus records, 29,179 (89.7%) are listwise-eligible: 29,770 are noul and train through the two-option listwise readout, 2,762 are choice, and 3,353 are answerable=false. Only 2,615 (8.0%) are pairwise-eligible because pairwise excludes noul. The set measures the ability at a size that can carry a rate; the corpus does supply noul gradient through the listwise trainer.

The coverage JSON carries this as `demand`, with the per-ability counts, both share columns, and these four notes.

## Gradient eligibility and trainer type filters

Correction (2026-12-17): an earlier version of this note claimed that both the listwise and pairwise trainers filter with `TRAINED_TYPES = ("choice", "score")` and drop every noul row. That is false for `train_listwise.py`: commit `eaebbbf` (#264, 2026-11-06) changed `model/scripts/train_listwise.py` to `TRAINED_TYPES = ("noul", "choice", "score")`, and `_options` returns `["no", "yes"]` for noul. The pairwise trainer `model/scripts/train_pairwise.py` still has `TRAINED_TYPES = ("choice", "score")` and excludes noul. Both trainers exclude `answerable is False` rows (listwise in `training_set()`; pairwise because a withheld-gold choice label is outside its option keys and `_label_index` returns -1, so the row is skipped). The residual trainer keeps all 243,366 rows in the batch and masks `answerable is False` rows in the loss.

Consequently, the v1 canonical corpus gives the listwise trainer 237,366 eligible rows (all answerable noul+choice+score records: 109,594 noul, 98,257 choice, 29,515 score; 6,000 answerable=false rows excluded), the pairwise trainer 127,772 eligible rows (answerable choice+score: 98,257 + 29,515), and the residual trainer 243,366 batch rows (237,366 unmasked). The JSON reports these as `trainers.listwise.eligible_rows = 237366`, `trainers.pairwise.eligible_rows = 127772`, and `trainers.residual.eligible_rows = 237366` (with `batch_rows = 243366`).

Per-ability listwise and pairwise eligibility in v1 (answerable rows only; share of all records in the ability):

| ability | records | answerable | listwise-eligible | listwise share of records | pairwise-eligible | pairwise share of records |
|---|---:|---:|---:|---:|---:|---:|
| Classification | 150,571 | 148,052 | 148,052 | 98.3% | 67,701 | 45.0% |
| Detection | 4,650 | 4,633 | 4,633 | 99.6% | 2,864 | 61.6% |
| Scoring | 29,515 | 29,515 | 29,515 | 100% | 29,515 | 100% |
| Routing | 19,033 | 18,989 | 18,989 | 99.8% | 18,087 | 95.0% |
| Search | 479 | 412 | 412 | 86.0% | 412 | 86.0% |
| Verification | 32,532 | 29,179 | 29,179 | 89.7% | 2,615 | 8.0% |
| Structured Data Extraction | 6,586 | 6,586 | 6,586 | 100% | 6,578 | 99.9% |
| **total** | **243,366** | **237,366** | **237,366** | **97.5%** | **127,772** | **52.5%** |

`gradient_share` in the JSON is the share of all records in the ability that are listwise-eligible; `gradient_share_of_answerable` is the share of answerable records (1.0 for every non-empty ability because no question in this corpus has fewer than two options); `gradient_share_pairwise` is the pairwise share of all records. The pairwise trainer still takes no gradient from any of the 113,594 noul records (46.7% of v1); the listwise trainer does. The one-option caveat remains for any future head that builds noul options from `criteria`: a question with a single criterion has a one-element softmax, whose log is identically zero.

## Accuracy join

The labeler joins per-item predictions to these labels with `--jevbench-predictions`, which classifies the 231 public JevBench items by question form and groups the predictions by ability. The input is the committed `results/gate/qwen35_raw/paired/p_qwen35_4b_instruct.pred.jsonl`, SHA-256 `b12f5c0d48890337fdda02746aa63e9219af4e3ba0bfb2d4377a4c9795889756`, 231 rows, 0 unmatched. It reproduces the control run item for item; the earlier draft's `control_pred_231.jsonl` has the same predictions and no longer needs to be cited.

| ability | corpus records | JevBench n | accuracy | chance-corrected |
|---|---:|---:|---:|---:|
| Classification | 150,571 | 108 | 65.7% | 0.502 |
| Verification | 32,532 | 44 | 59.1% | 0.182 |
| Routing | 19,033 | 37 | 67.6% | 0.599 |
| Structured Data Extraction | 6,586 | 24 | 95.8% | 0.944 |
| Scoring | 29,515 | 18 | 77.8% | 0.708 |
| Detection | 4,650 | 0 | — | — |
| Search | 479 | 0 | — | — |
| Retrieval, Ranking, ML Feature Extraction | 0 | 0 | — | — |
| **total** | **243,366** | **231** | **68.8%** | — |

The type totals reproduce the control report exactly: choice 139 at 68.3%, noul 74 at 67.6%, score 18 at 77.8%. Classification, Verification, Routing and Structured Data Extraction each have at least 24 items and read as rates; Scoring at 18 and the five empty abilities (Detection, Search, Retrieval, Ranking, ML Feature Extraction) are cells. The weakest measured ability is Verification at 59.1% (chance-corrected 0.182), on the largest non-classification block; Structured Data Extraction is close to saturated at 95.8% (0.944). The table is committed as `eval` in the coverage JSON with `n`, `accuracy`, `chance_corrected` and the chance-corrected count for every cell.

The Scoring comparison is asymmetric and is the finding. On the split, chance-corrected accuracy is 0.3083 at n=474 (raw accuracy 0.4430; 3,999 split items: noul 1,908, choice 1,617, score 474). The raw proportion's standard error is 2.3 points; the chance-corrected quantity's is 2.84 points, computed per item over the rubric sizes. The numbers are committed as `247-split-summary.json`, summarised from the 3,999-row val prediction file whose SHA-256 the artifact records. On JevBench it is 0.708 at n=18; 18 items carry a binomial 95% interval of roughly +/-23 points and are not a measurement of anything. The split says Scoring is the weakest of the three types; JevBench says it is the best. Same model, same head, opposite direction. The asymmetry is not symmetric: trust the split's magnitude, not JevBench's rank. A plausible partial explanation for the split number comes from the pilot: Jev score labels are broad (mean entropy 0.907 of a 1.609 ceiling; 44.9% argmax-versus-expected disagreement), which 18 JevBench items cannot show. This is the third worked example of why standard C needs both instruments.

The split is a different, harder population (the 20K residual training set's val split) and is never mixed into the coverage table. A canonical-id `--predictions` join exists for split diagnostics.

## Hand-check

Stratified sample: 10 records per ability that has any, fixed seed 247. Seven abilities have records, so 70 records; Retrieval, Ranking and ML Feature Extraction have none to sample. The sample is 55 `source_rule` and 15 `heuristic` rows.

Agreement: **69 of 70, 98.6%**. Every ability scored 10/10 except Classification (9/10). The single disagreement is a heuristic row:

- "Does the evidence suggest that Rob Lowe's less prominent film roles directly caused him to transition to high-profile television roles?" — classifier: Classification; hand label: Verification (the question checks a causal claim against evidence).

The filled sample is committed as `247-handcheck-sample.json` and the scored report as `247-handcheck.json`. The sample is small: 10 per ability gives a wide interval around each per-ability rate, so the matrix is a coarse map, not a certified label set. The heuristic share (48.3% of the corpus) is the main uncertainty.

## Reproduction

    python scripts/build_canonical_corpus.py --build full \
        --root data/benchmarks \
        --typed-decisions data/benchmarks/typed_decisions.jsonl \
        --out research/krino-canonical-243366.jsonl \
        --json research/krino-canonical-243366.build.json

    python scripts/label_abilities.py \
        --canonical research/krino-canonical-243366.jsonl \
        --manifest data/licence_manifest.json \
        --out research/canonical_labeled.jsonl \
        --map-out research/krino-canonical-243366.ability.jsonl \
        --coverage research/247-ability-coverage.json \
        --jevbench-predictions \
            results/gate/qwen35_raw/paired/p_qwen35_4b_instruct.pred.jsonl \
        --jevbench-root data/benchmarks/jevbench

    python scripts/label_abilities.py --canonical research/krino-canonical-243366.jsonl \
        --sample-out research/247-handcheck-sample.json --sample-size 10 --seed 247

    python scripts/label_abilities.py --handcheck research/247-handcheck-sample.json \
        --handcheck-out research/247-handcheck.json

Build: about 21 s; label: about 22 s; peak working set 15 MB for the label pass. The labelled corpus (`--out`) is large and stays beside the canonical artifact, not in the repository. The sidecar is the id-to-ability map other work should consume; the coverage JSON is the aggregate.

## Out of scope

The mixture weights and augmentation targets in workstream D are a separate decision and are not proposed here. They still need two inputs: the ability-level accuracy join (once the prediction file is supplied) and a demand-side count of what the acceptance set asks for, ability by ability. This classification does not block either; it is the coverage half of the decision.
