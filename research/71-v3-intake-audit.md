# V3 external-source intake: audit and pipeline

Status: tooling built; no external data collected. Retained counts against the 20,000-row target are 0 for every task type.

## Owner policy (2026-12-18)

New V3 training data is not sourced from common public benchmarks or their families, including train splits and derivatives. `data/intake/families.py` holds the denylist and a fail-closed gate that runs before the licence and dedup gates. An unknown source, an uncleared `benchmark_screen`, or a benchmark ancestor in `derived_from` fails the gate.

## Inventory (`data/intake/source_inventory.json`)

- 30 sources: 20 benchmark families (`evaluation_only`), 3 evaluation references (`heldout_excluded`), 7 non-benchmark candidates.
- The 7 candidates are public API specs and docs, maintainer-labelled issue triage, and CFPB complaints. Their licences are unverified claims from memory. All 7 have an unset benchmark screen. 0 sources are ingestable.
- An operator must set `licence_status=verified`, a `not_benchmark` screen with evidence, and a label basis before any source unlocks.

## Pipeline (`python -m data.intake {audit,build,report}`)

Reads local files only; it never downloads. `sample` mode caps 200 rows per source, refuses benchmark families, and counts nothing toward targets. `build` mode requires an ingestable source. Stages: normalise, adapt, row-level family screen, structural/PII/exact/label-conflict/near-duplicate screen with clusters, train/eval leakage gate (fails with no reference loaded), deterministic option shuffle with a gold-position gate, task and capability labels (`tool_api` is an orthogonal tag).

Outputs follow the registry contract: `rows.jsonl`, `meta.jsonl`, `quarantine.jsonl`, `manifest.json`, `protected_hashes.txt`, `benchmark_families.json`.

## Verification

`python -m pytest tests/` — 1962 passed, 63 skipped. `tests/test_intake.py` has 19 tests on fixtures. Mutation check: forcing the family gate to pass fails 3 tests.

## Limits

- Near-duplicate Jaccard 0.8 on word 5-shingles misses rewrites of short items.
- The leakage check compares only against reference files the operator supplies. Protected hashes cover those files, not the V2 heldout ids.
- PII detection is regex-based and does not redact.

## Canonical V2 quarantine (owner hard gate, 2026-12-19)

The canonical V2 leakage gate is FAIL and intake does not evaluate, waive, or change it. `canonical_v2` is `split_policy=quarantined`. `pipeline.v2_guard` refuses any source or reference file whose bytes match a sha256 pinned in `data/canonical.freeze.json`, or whose name matches `canonical_v1/v2`. `manifest.json` records `canonical_v2.used=false`, exact exclusion counts (`exclusions.by_reason`, `by_source`, with `input_rows_read == excluded_total + written`) and lineage. Leakage remediation of V2 belongs to the separate leakage-audit worktree; intake only re-evaluates against data that session reports as corrected, under unchanged criteria.

Open question for the owner: `data/benchmarks/dev/dev_800.jsonl` is carved from the V2 heldout. Using it as a protected-hash reference is protective, not training use, but it is V2-derived, so intake does not load it until the owner confirms.

## V2 root-cause fixes in intake (owner approval, 2026-12-19)

Original V2 verdict stays FAIL; `data/canonical.freeze.json` is untouched. Evidence for the root causes is `research/73-canonical-v2-leakage-audit.md` and `research/74-canonical-v2-leakage-remediation-review.md` (leakage worktree). Regression tests: `tests/test_intake_v2_root_causes.py`.

| root cause | intake fix | evidence |
|---|---|---|
| 1 global split, not source split | adapters write `split="unassigned"`; source split kept only as `origin_split`; cross-split twins collapse in exact dedup; the registry assigns splits by cluster | `test_rc1_*`; mutation (split default back to `train`) fails 2 tests |
| 2 benchmark test/val families | row-level family screen on raw ids and groups (`arc-…-test-00493`, `banking77-test-00976`, `contractnli-…-test-00411`, `stsb-test-…`, `agnews-test-…` all quarantined) | `test_rc2_*` |
| 3 JevBench 1-2 shingle overlaps | distinct (not occurrence) word-8-gram count; ≥3 fails, 1-2 fail unless an `approved` ledger entry with evidence and `approved_by` covers them; L19 stays `proposed` | `test_rc3_*`; mutations on the fail threshold and on approval fail tests |
| 4 STS-B test-prefix zero sentinels | hidden-label sentinel rule (modal ≥0.9, n≥20, test/hidden split) plus an explicit stsb test-zero rule | `test_rc4_*`; mutation fails |
| 5 CI gates and manifests | `python -m data.intake verify DIR` recomputes digests, counts, norm hashes, protected list, families and re-screens for duplicates; fails closed on empty protection | `test_rc5_*` |

## V2 -> V3 row-level migration

`python -m data.intake migrate-v2 --v2 <V2.jsonl> --out DIR --reference <eval file> ... --heldout-ids <json> [--sample-stride N]` (`data/intake/migrate_v2.py`). Policy order: malformed, abstention-constructed, teacher label, invalid label, heldout id, legacy non-train split, eval-reference source, benchmark family (including seed-benchmark lineage via the licence group), licence (strict build). Legacy test/validation/heldout rows become protected references. Then sentinel, structural, PII, exact and near duplicates, then exact/near/8-gram leakage against all protected references. `cluster_id` unions near clusters, shared groups and synthetic template roots. The batch directory `batch/` is written only when every gate passes and the input is the pinned V2 file; samples go to `candidate/`. `migration_ledger.jsonl` keeps old/new id, source, split, reason, row sha256 for every V2 row.

Pilot status: not run. The V2 file is not on this machine. Fixture tests only (`tests/test_intake_migrate_v2.py`, 8 tests). The strict 8-gram rule will quarantine templated synthetic rows that share a phrase with any legacy test row; the pilot will measure how many.

## V2 migration pilot result (2026-12-19, full pinned V2, 234,285 rows)

Run on the CPU host with `migrate-v2` at commit `c8fd483`, seed 0, references: JevBench easy/hard/original, dev_800, authored holdout, authored144, the 11,262-row abstention eval, the 58,708 V2 rows in the old eval plan's val/external pools, and the 22,399 legacy non-train/heldout V2 rows (93,827 reference rows, 71,822 protected full hashes). V2 was opened read-only; its sha256 matched the pin. `verify` on the output returns no failures. All five V3 gates pass. Accepted rows: 0.

Disposition of all 234,285 rows: 1,136 staged (choice 296, noul 734, score 106), 61,212 quarantined, 171,937 rejected.

Rejected by policy (choice/noul/score): benchmark_family 47,896 / 67,873 / 18,508 (includes every seeded synthetic domain by seed lineage, MedNLI, 2Wiki, typed_decisions); legacy_eval_split 14,334 / 1,305 / 1,049; heldout_protected 2,473 / 2,452 / 786; abstention_constructed 1,979 / 3,786 / 0; licence_restrictive 9,358 / 138 / 0.

Quarantined by screening: near_duplicate 3,913 / 22,727 / 3,500; leakage_shingle8 (≥3 distinct 8-grams) 6,068 / 9,042 / 4,106; exact_duplicate 5,181 / 11 / 2; leakage_exact_content 1,750 / 2,504 / 1,087; leakage_shingle8_unadjudicated 409 / 655 / 124; label_conflict 16 / 26 / 12; leakage_near_duplicate 11 / 57 / 5; pii 1 / 4 / 1.

Only licence group `project` (the 9 unseeded, LLM-generated domains) survives policy: 62,525 V2 rows, of which 1,136 pass every screen. The group's verdict is `restrictive` on evidence (generator provider output terms bar training competing models; the per-row generator is unrecorded; see `data/intake/v2_licence_verdicts.json`). The rows are therefore in `staged_owner_decision/` with `license_status=restrictive` and count 0 toward the target until the owner includes the group.

Open issues: the 8-gram rule removes about 19,000 templated project rows that share a phrase with a protected V2 eval row; adjudication entries (0 approved) are the only way to release them. Salvaged rows must stay out of any V3 dev/eval pool that attests it is not V2-derived; the registry places rows by global cluster, so that needs an owner decision.

## V2 salvage forensics and tiered outputs (2026-12-20, commit `07d13ca`, full pinned V2, 234,285 rows)

Both profiles ran on the CPU host from a `git archive` of the commit, seed 0, with reference classes `independent` (JevBench easy/hard/original, authored holdout, authored144), `v2_eval_split` (dev_800, legacy V2 test/val/heldout rows, the external val pool) and `v2_derived` (the abstention eval). `verify` passed on both tiers. V2 was not modified.

| Tier | Rows | Notes |
|---|---:|---|
| strict, `staged_owner_decision/` | 1,212 (choice 319, noul 810, score 83) | all `project` group, synthetic, licence `restrictive`, staged for the owner; 0 toward the 20k target; 83 labels repaired by deterministic coercion; 104 rows released from phrase overlap with a V2-derived reference |
| train_only, `train_only_exploratory/` | 7,448 (choice 5,774, noul 1,674) | benchmark-derived, tagged, public train token required; 0 toward the 20k target; never in `batch/`, eval or export |

The two tiers share no v2 id and no normalised content hash.

Train-only rows by source: commonsenseqa 1,861; mmlu 1,170; swag 977; mnli 964; winogrande 901; piqa 865; tabfact 710.

Licence rule fixed at `07d13ca`: a note that says "CC BY-SA" counts as share-alike even without that word. The first train-only run (`dca767c`) had 8,240 rows, including 792 `fever` rows. The corrected run holds 0 rows from fever, boolq, arc, hotpotqa and drop (conditional). Conditional first-match rejections rose from 1,686 to 2,931.

Source-level licence verdicts (rows in V2 / synthetic rows): permissive and usable in train_only only for non-synthetic rows: commonsenseqa, mmlu, mmlu_pro, mnli, piqa, swag, tabfact, winogrande, banking77, longbench, musique. Conditional (share-alike): arc 8,083 / 6,968; boolq 8,083 / 6,709; drop 6,820 / 6,820; hotpotqa 7,113 / 6,690; fever 8,707 / 6,982. Restrictive: anli, apigen, agnews, contractnli, mednli, multirc, race, yelp, typed_decisions, and `project` (62,525 / 62,525, staged for the owner). Unresolved: 2wiki, codesearchnet, hellaswag, logiqa, quality, sst2, sst5, stsb. Synthetic rows from every seeded domain inherit the seed benchmark's group.

Synthetic rows: 0 are admitted in train_only (`generator_terms_unresolved`, 150,462 first-match). V2 stores no per-row generator or teacher evidence for them, so their terms stay unresolved.

Forensic attribution (all-rows pool; strict profile): first-match leaves `benchmark_family` at 134,050, but only 10,323 rows have it as their sole cause. Only 118 rows overlap an independent reference at all and 2 are blocked there. 2,545 rows are blocked only by phrase overlap with the V2-derived abstention eval. Public-split evidence is per row id token, because V2's legacy split is a per-source assignment.

Unverified: the independent leakage gate by the eval session has not run on these tiers (`independent_gate: pending`). Licence status of every row stays "pending owner decision" or "conditional"; no tier is licence-signed-off.

## Research-use licence tiers (`data/intake/research_use_tiers.json`, 2026-12-20)

`research/30-canonical-source-licences.md` (owner decision 2026-11-06) set Krino to research use only and kept every group. Under that policy the original manifest's "restrictive" means commercial use is restricted, not that research training is forbidden. The tier file reclassifies all 35 groups (34 manifest groups plus the `project` verdict override) from the stated terms:

- **a, research training allowed (13 groups):** mnli, mmlu, mmlu_pro, commonsenseqa, tabfact, banking77, musique, longbench, winogrande, piqa, swag, openjev_authored144, typed_decisions. `typed_decisions` stays excluded by the benchmark-family rule, not by licence.
- **b, commercial or redistribution restricted, research training allowed (11):** the five CC BY-SA groups (boolq, fever, arc, hotpotqa, drop: share-alike condition on redistribution, unsettled for weights) and six non-commercial groups (anli, contractnli, apigen, race, agnews, multirc).
- **c, no-training prohibition:** empty. None of the quoted terms bars research training.
- **d, unresolved or conditional access (11):** hellaswag (DMCA-blocked repo), sst2, sst5, logiqa, codesearchnet, quality, 2wiki, stsb, yelp (educational-use wording; full terms not retrievable on 2026-12-20), mednli (PhysioNet Credentialed Health Data License 1.5.0: research use only, no sharing, credential status unrecorded), and `project` (generator-provider terms).

Provider terms fetched 2026-12-20 (quotes verbatim in the JSON): Anthropic Commercial Terms D.4 bars using the Services "to train competing AI models"; OpenAI terms bar using Output "to develop models that compete with OpenAI"; Gemini API terms bar using the Services "to develop models that compete with the Services". Each clause is conditional on competition; the generator actually used per row is not recorded in V2, and the pipeline used a gateway whose terms were not audited. Whether this independent non-commercial project competes is an owner decision.

`migrate-v2 --profile train_only --licence-policy research_use` admits tiers a and b only; tier d stays rejected as `research_tier_not_admitted:<tier>` (the `project` synthetic rows also hit `generator_terms_unresolved` first). Nothing is promoted to permissive. `commercial_safe` remains the default and `research_use` is refused for `strict`. The policy has not been run on the full corpus.
