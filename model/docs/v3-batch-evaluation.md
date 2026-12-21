# V3 incremental batch evaluation

Status: framework and tests only. No training was launched, no real data was read, and pinned V2 is untouched. The default thresholds and the example budget are placeholders that the owner must confirm before a real run.

Code: `model/evaluation/v3_batch/`. CLI: `python -m model.scripts.v3_batch_eval`. Example spec: `model/configs/v3_batch_eval.example.json`. Tests: `tests/test_v3_batch_*.py`.

## Rules this framework enforces

1. Benchmark families are evaluation-only. A training batch that lists a denylisted family in `source_families`, or whose `benchmark_family_audit` is missing, unchecked or non-zero, makes the registry manifest invalid. A public train split does not change this. The denylist floor is in `common.BENCHMARK_FAMILY_FLOOR` and covers the registry's `benchmark_exclusion.denylist_families`; a spec can add families and cannot remove any. Matching is by whole tokens, so `mmlu_train` and `squad-v2` hit and `research` does not hit `arc`.
2. Canonical V2 is quarantined (owner hard gate: its leakage gate is FAIL). Nothing derived from it may be a V3 training batch, a development pool or an export. This package does not read, change or interpret the gate's status; it only refuses V2-derived material. The spec must name a V3 development pool with `evaluation.dev_set.{id, sha256, canonical_v2_derived: false}`; the attestation must be an explicit `false`. Every eval row must carry a `corpus`, and a corpus that names V2 (`canonical`, `v2`, `dev_800`, `heldout_6400`, ...) refuses the whole file. Registry batches must attest `quarantine_audit {checked: true, canonical_v2_rows: 0}`. The existing `dev_800` set is carved from the V2 heldout and therefore cannot serve as the V3 selection split.
3. Official heldout and test data are never read. Every ingest path accepts the `eval` development split only and refuses the whole file if one row has another split or an id on the sealed-id list. Batch selection uses development data only; the sealed evaluation of a promoted recipe is outside this package.
4. 20k is a target. `eligible_rows` is the real count, the shortfall is reported in the manifest, and nothing is padded. A shortfall shows up as a repeat factor; an arm that needs more repeats than `max_repeat_factor` is `Investigate`.
5. Synthetic rows keep source lineage. The registry must attest zero rows without lineage and zero synthetic rows without source lineage.
6. Tool/API is a tag (`tool_api`), never a task and never part of the 45/30/25 quota. Tool-tagged eval items are excluded from the task metrics and reported as their own slice.

## Experiment design

Recipe: choice 45%, noul 30%, score 25% of tokens, 20k eligible rows as the pool target.

| Arm | Content |
|---|---|
| B0 | baseline recipe |
| B1 / B2 / B3 | B0 plus a choice / noul / score batch |
| B4 | B0 plus a tool_api batch (rows keep their task type) |
| B5 | B1 to B4 together |

Each batch arm runs in two modes. Batch size is the same in both: `budget_fraction` of the B0 steps, in whole steps.

- `replace`: same optimizer steps and tokens as B0. The batch replaces the same number of B0 tokens of the same task, so the task mix stays at 45/30/25 and only content changes.
- `expand`: B0 plus the batch, so more steps and tokens at the same tokens per step. Its comparator is a matched-compute control, `B0@<steps>`: B0 content repeated to the same step and token count. Comparing an expansion with B0 alone would credit the data for what extra compute bought. The report also gives the total effect against B0 for information.

With the example spec this is 1 baseline, 5 replace arms, 5 expand arms and 5 controls, three seeds each: 48 runs. The decision family is the 10 candidate arms.

## Metrics

All on the development split, canonical option order unless noted. Effects are in pp of chance-corrected accuracy (`cc`, the same per-item correction as `gate.chance_corrected_accuracy`).

- Per task: `cc:choice`, `cc:noul`, `cc:score`; descriptive accuracy, ECE, Brier, BSS, and for score QWK, RPS and MAE come from `gate.summarize`.
- Cross task: `macro_cc` (unweighted mean of the three task means), `ece_macro`, `brier_macro`.
- Tool slice: `cc:tool_api`.
- Candidate permutation robustness: `perm_drop` (canonical `cc` minus mean `cc` over the spec's permutations, per item, on the permuted tasks) and `perm_flip` (share of permutations that change the predicted option).
- Costs: tokens seen, optimizer steps, GPU seconds, peak memory, from run records.

Uncertainty is a paired two-stage bootstrap: seeds are resampled with the same list for arm and comparator, items are resampled within each stratum, and the statistic is recomputed. Per-seed deltas and the sign agreement are reported next to the interval. With three seeds the seed draw is coarse, so the interval is wide by design. The interval level is Bonferroni-adjusted over the candidate arms unless `multiplicity` is `none`; at 10 arms the 95% level becomes 99.5%, and the spec's `bootstrap.n` should then be raised from the default 2000.

## Decisions

Each candidate arm gets named checks in four states: `pass`, `fail` (the evidence supports the opposite), `unresolved` (the interval crosses the threshold or data is absent) and `invalid` (the comparison is not sound).

1. Any `invalid` check gives Investigate.
2. Any `fail` gives Reject.
3. Every check `pass` gives Promote.
4. Anything else gives Investigate.

There is no override path, so Promote needs every check to pass explicitly and missing data cannot pass.

Gate checks: `thresholds_match_manifest`, `registry_bound`, `runs_complete` (all spec seeds, at least `min_seeds`), `budget_matched` (steps exact, tokens within tolerance of plan and comparator, run under this manifest hash), `item_alignment`, `permutations_complete`, `data_sufficiency`.

Evidence checks: `target_gain` (the batch's target metric must gain at least `promote_min_delta_pp`; `fail` when the interval lies below the bar), `seed_consistency`, `guard_macro`, `guard_task:*`, `guard_tool_api`, `calibration_ece`, `permutation_robustness`, `cost`.

Thresholds live in the spec and are hashed into the manifest. A threshold set that differs from the manifest's makes every decision Investigate at best.

## Registry interface (`krino.v3.batch_registry/1`)

The registry emits one JSON document; `registry_contract.py` consumes it and fails closed. Vocabulary matches `data/v3/recipe.py` (`choice`, `noul`, `score`, `tool_api`; splits `eval`, `protected_eval`).

```json
{
  "schema": "krino.v3.batch_registry/1",
  "tokenizer": {"id": "...", "revision": "..."},
  "batches": [
    {
      "batch_id": "B1",
      "role": "choice",
      "content_sha256": "<64 hex>",
      "eligible_rows": 4000,
      "rows": {"choice": 4000, "noul": 0, "score": 0},
      "tokens": {"choice": 1600000, "noul": 0, "score": 0},
      "tool_api_rows": 0,
      "source_families": ["vendor_api_docs"],
      "benchmark_family_audit": {"checked": true, "benchmark_family_rows": 0},
      "quarantine_audit": {"checked": true, "canonical_v2_rows": 0},
      "lineage": {"rows_without_lineage": 0, "synthetic_without_source_lineage": 0},
      "fabricated_rows": 0,
      "overlap": {"eval_rows": 0, "protected_eval_rows": 0, "other_batches": {"B0": 0, "B2": 0}}
    }
  ]
}
```

- `role` is `base` for B0, a task for B1 to B3, and `tool_api` for B4. A `tool_api` batch must have `tool_api_rows == eligible_rows`; its `rows` and `tokens` give the task composition of its tagged rows.
- `tokens` are counted with the tokenizer named in the spec. A different tokenizer is a violation.
- `other_batches` must list every other batch, so an absent comparison cannot read as zero overlap.
- A batch the spec names but the registry lacks, or with another role, is a violation.

## Independent leakage gate

`model/evaluation/v3_batch/leakage_gate.py` re-checks the final rows, whatever produced them, so a producer's own screening is never the only defence. `decide` cannot Promote any arm without a gate report that verifies, says PASS, is bound to this experiment's registry sha256 and dev-set sha256, and whose recomputed per-batch content hashes equal the registry's. Salvaged V2 rows (`v2_migrated_rows > 0`) are covered by the same gate, not exempt from it.

| V2 root cause | Gate check | Seeded regression test (V2 audit id) |
|---|---|---|
| legacy splits, abstention/external drawn from training | `split_disjoint` | abstention row sharing a train id; `synthetic-medical_triage-0017-*` cluster across train and eval |
| identical and label-conflict items across splits | `exact_overlap` | `arc-arc-challenge-train-00460`; `contractnli-contractnli_b-train-02004` |
| templated near-duplicates | `near_duplicate` | one-word variant of a short row (char 5-grams at Jaccard 0.7, the audit's own unit) |
| public benchmark test/validation material | `provenance` | `banking77-test-00976` / `banking77-train-03103` |
| JevBench shingle overlaps never adjudicated | `jevbench_overlap` | normalized match (never adjudicable); 3 shared 8-word shingles need an approved ledger entry with reviewer and evidence hash |
| STS-B `stsb-test-*` zero-label sentinels | `stsb_sentinels` | flagged by id prefix and origin split even when `source_family` is relabelled |
| a gate that protected nothing | `protected_hashes` | an empty list, an empty JevBench reference, or an empty pool fails |
| a gate that can be quietly weakened | `resolve_criteria`, `verify_report` | looser criteria refused; a forged PASS or edited report refused |

Input is `krino.v3.leakage_rows/1` JSONL (`row_id, pool, batch, split, cluster_id, source_id, source_family, origin_split, label, text`, optionally `item_sha256` and `state_sha256`). `state_sha256` is cross-checked against this module's normalization (NFC, casefold, non-word to space, whitespace collapsed) and a disagreement refuses the file. `item_sha256` is the producer's full-item hash, matched against the protected item list and used to recompute each batch's `content_sha256` with the registry's serialization.

```bash
python -m model.scripts.v3_leakage_gate --rows ROWS.jsonl --spec SPEC.json --registry REGISTRY.json \
    --jevbench-reference REF.jsonl --protected-state-hashes S.txt --out LEAKAGE.json   # exit 1 unless PASS
```

## Running it

```bash
python -m model.scripts.v3_batch_eval plan --spec SPEC.json --registry REGISTRY.json --out MANIFEST.json
# train each run in MANIFEST.json["runs"] (outside this package), then:
python -m model.scripts.v3_batch_eval decide --manifest MANIFEST.json --leakage-report LEAKAGE.json \
    --predictions PRED.jsonl --runs RUNS.jsonl [--sealed-ids IDS.txt] --out REPORT.json
```

`plan` is deterministic: same spec, registry and commit give byte-identical output. Prediction rows: `arm_id, seed, item_id, task, split, corpus, perm_id, capability, keys, probs, label`. Run records: `arm_id, seed, tokens_seen, optimizer_steps, gpu_seconds, manifest_sha256, peak_mem_gb?`.

## Limits

- The leakage gate has run on synthetic rows only. It has not been run on the real Canonical V2 corpus or on a migration pilot: the corpus is not on the laptop, and corpus-scale runs belong on the designated CPU host. Any V2-versus-V3 before/after counts must come from that run, with the report sha256 and input hashes, not from these tests.
- The gate re-checks screening; it does not decide which V2 rows are safe to salvage. That is the migration's job, and a salvaged batch is accepted only after this gate passes on it.
- Near-duplicate recall is exact (prefix filtering) but indexes every training row's prefix shingles in memory; hundreds of thousands of rows need the CPU host.

- There is no valid V3 development pool yet. One has to be built from independently screened, non-V2 sources, with its own protected-hash screening, before `plan` can name a real `dev_set`. The example spec carries a `PLACEHOLDER` id and an all-zero hash, and `decide` has nothing real to read until that exists.
- Verified only on synthetic results. How the intervals behave on the real dev set (dev_800, 800 items, clustered) is `未验证`; clustered items make the item bootstrap optimistic, and a cluster-level resample is a follow-up.
- Default thresholds (`+1.0 pp` gain bar, `-1.0` and `-1.5 pp` guards, ECE `+0.01`, permutation `+2 pp`) are not derived from a power analysis. Set them with `model.evaluation.paired_power` against the real discordance before the first run.
- The example budget (300 steps of 65,536 tokens) is a placeholder sized so a 20k-row pool at about 400 tokens per row repeats about 3 times.
- Permutation rows must come from the evaluator; this package does not generate permutations or run any model.
