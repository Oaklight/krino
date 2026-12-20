# V2 source licence and generator-terms evidence (2026-12-19)

Verdict values: permissive admits, restrictive rejects, conditional and unresolved keep rows pending. Seeded synthetic domains whose seed is a denylisted benchmark are rejected earlier as benchmark_family_seed.


Note: migrate_v2.py ALLOWED_LICENSE = {permissive, restrictive}. A `restrictive` verdict lets rows through. Only `unresolved` (or an absent key) keeps them pending.

| source | pending | verdict | licence string | URL |
|---|---:|---|---|---|
| synthetic | 53,102 | unresolved | mixed, see seed table | see below |
| mednli | 923 | restrictive | "PhysioNet Credentialed Health Data License 1.5.0"; "Only credentialed users who sign the DUA can access the files." | https://physionet.org/content/mednli/1.0.0/ |
| 2wiki_long_choice | 170 | unresolved | repo LICENSE "Apache License 2.0" (GitHub licence API, spdx Apache-2.0); HF mirror `license: apache-2.0`; no data-specific terms found; underlying text is Wikipedia/Wikidata | https://github.com/Alab-NII/2wikimultihop/blob/main/LICENSE ; https://huggingface.co/datasets/xanhho/2WikiMultihopQA |
| typed_decisions | 148 | unresolved | HF card `license: apache-2.0`; card says cases are model-rendered and teacher-labelled, tag `synthetic`; generator model not named | https://huggingface.co/datasets/LocalLLaMA/typed-decisions |

## synthetic: seed licences (HF API cardData / tags, fetched today)

The row `source` is `synthetic` for every seeded and pure-generation domain, so one key covers all. Per-domain pending counts are not in the manifest and the V2 corpus is not in this worktree.

| seed (domain) | licence string | URL |
|---|---|---|
| anli | cc-by-nc-4.0 (restrictive) | https://huggingface.co/datasets/facebook/anli |
| contractnli | cc-by-nc-sa-4.0 (restrictive) | https://huggingface.co/datasets/kiddothe2b/contract-nli |
| mednli | PhysioNet credentialed (restrictive) | https://physionet.org/content/mednli/1.0.0/ |
| codesearchnet | `other`; per-repository licences | https://huggingface.co/datasets/code-search-net/code_search_net |
| logiqa | no licence field | https://huggingface.co/datasets/lucasmccabe/logiqa |
| quality | no licence file (GitHub licence API 404) | https://github.com/emozilla/quality |
| tabfact | cc-by-4.0 | https://huggingface.co/datasets/wenhu/tab_fact |
| arc | cc-by-sa-4.0 | https://huggingface.co/datasets/allenai/ai2_arc |
| fever | cc-by-sa-3.0; gpl-3.0 | https://huggingface.co/datasets/copenlu/fever_gold_evidence |
| mmlu | mit | https://huggingface.co/datasets/cais/mmlu |
| commonsenseqa | mit | https://huggingface.co/datasets/tau/commonsense_qa |
| boolq | cc-by-sa-3.0 | https://huggingface.co/datasets/google/boolq |
| hotpotqa | cc-by-sa-4.0 | https://huggingface.co/datasets/hotpotqa/hotpot_qa |
| drop | cc-by-sa-4.0 | https://huggingface.co/datasets/ucinlp/drop |
| 9 pure-generation domains | no third-party seed | n/a |

Generator terms: data/synthetic.py defaults are claude-sonnet-4-20250514, GPT-4.1-mini, gemini-2.0-flash, argo:gpt-4.1-nano. Provider output terms were not audited (research/30 says the same). No primary evidence read.

Reason for unresolved: the pool mixes restrictive seeds (anli, contractnli, mednli) and unresolved seeds with generator terms that are unaudited. A single key cannot split it. Needs a per-row domain/seed field to give per-domain verdicts.

## Conflicts

- 2wiki_long_choice: Apache-2.0 on the official repo and mirror, but the text is built from Wikipedia (CC BY-SA); the repo licence may not cover the data. research/30 also marks unresolved.
- typed_decisions: research/30 and research/54 call it permissive (Apache-2.0); the card also says the text is model-generated with an unnamed teacher.

# Generator output terms

Retrieval date for all URLs: 2026-12-19.

# Generator and teacher terms evidence, Canonical V2 `synthetic` rows


## 1. Who generated or labeled the rows (repo evidence)

Not established from run artifacts: `data/benchmarks/synthetic/` holds only README*.md in this worktree (data is gitignored). No manifest records the model per row. No file in the repo contains "53,102". Everything below is from code defaults and docs, so it shows what the pipeline was configured to use, not what each shipped row used.

| Role | Model | Evidence | Status |
|---|---|---|---|
| Base families (question/state/labels), seeded and pure domains | `claude-sonnet-4-20250514` default; docs also show `argo:claude-sonnet-4.6` | data/synthetic.py:74 (`LLM_GEN_MODEL`), :299 and :319 (used in `generate_seeded_family`, `generate_pure_family`); .env.example:7; data/benchmarks/synthetic/README_en.md:21,86,98 | default confirmed; actual run model unconfirmed |
| Variants (counterfactual, paraphrase, negation, fill) | `GPT-4.1-mini` default; README shows `argo:gpt-4.1` | data/synthetic.py:75, :486, :1004; README_en.md:22,87 | default confirmed; actual unconfirmed |
| Cross-model validation judge | `gemini-2.0-flash` | data/synthetic.py:76, :587; README_en.md:23. The judge filters; it does not author rows | default confirmed |
| Repair | `argo:gpt-4.1-nano` | data/synthetic.py:77, :1027 | default confirmed |
| noul-to-choice augmentation fallback | `argo:gpt-4.1-nano` | data/synthetic_noul_augment.py:19; data/synthetic.py:1053 | default confirmed |
| Teacher soft labels `jev` | TypeSafe AI System One (jev-1.13.0) | data/benchmarks/synthetic/README.md:103 | confirmed (README) |
| Teacher `gpt_5_6_luna` | GPT-5.6 Luna via `argo:gpt-5.6-luna`, reasoning_effort=high | data/synthetic.py:1139-1140; README.md:49,104,160 | confirmed |
| `jev_augmented` | Jev API (augmented noul as choice) | data/scripts/label_augmented_noul.py:40 | confirmed by script |
| `gpt_5_6_luna_augmented` | GPT-5.6 Luna default; script also allows `Qwen/Qwen3.8-27B` via `--model` | data/scripts/label_augmented_noul_llm.py:3,11,38,190 | default confirmed; per-row model unconfirmed |
| `*_llm_confounders.jsonl` sidecars | `argo:gpt-5.6-luna`; `Qwen/Qwen3.8-27B` recorded as legacy confounder model | data/scripts/label_llm_confounders.py:50; data/generator_allowlist.py (LEGACY_CONFOUNDER_MODEL) | sidecars, not joined to loader ids (research/25-corpus-inventory.md:114) |

Gateway: all `argo:*` IDs go through the `LLM_BASE_URL` gateway (data/synthetic.py:72). No Argo/ANL gateway terms are documented in the repo. Unconfirmed.

Row accounting: research/30-canonical-source-licences.md:83 counts the 9 pure-generation domains (62,558 rows) as the `project` group, with "generation-provider terms not audited" (also :139-141). Seeded domains (14) still had the LLM author the questions and labels on top of a seed state (data/synthetic.py:289-301), so the provider terms apply to all synthetic rows, not just the 9 pure domains. research/55-dataset-lineage-reconstruction.md:140-142: V2 keeps 152,807 synthetic-source rows. Which rows are the "53,102 pending" is not in the repo. Unconfirmed. Per-row generator is not recorded (`teacher_name`/`provenance` in data/format.py:51,63 describe the label source: provenance tiers gold/execution/teacher per data/provenance.py, not the question generator).

Gap between providers named by the owner-facing question and the repo: the generation side is Anthropic (base), OpenAI (variants, repair, augment, Luna labels) and Google (judge only). TypeSafe/Jev is a label source (Jev API terms not fetched; no public terms URL in repo beyond docs.typesafe.ai).

## 2. Primary terms

### Anthropic, Commercial Terms of Service
URL: https://www.anthropic.com/legal/commercial-terms (page shows "Effective Jun 17, 2025")
(a) Ownership, section B Customer Content: "As between the parties and to the extent permitted by applicable law, Anthropic agrees that Customer (a) retains all rights to its Inputs, and (b) owns its Outputs. ... Subject to Customer's compliance with these Terms, Anthropic hereby assigns to Customer its right, title and interest (if any) in and to Outputs."
(b) Restriction, D.4 Use Restrictions: "Customer may not and must not attempt to (a) access the Services to build a competing product or service, including to train competing AI models or resell the Services except as expressly approved by Anthropic; (b) reverse engineer or duplicate the Services; ..."
Verdict: unresolved. Ownership is assigned. The bar covers "competing" AI models only. Whether an openly released research model "competes" with Claude is a legal reading. Also unknown: whether the gateway user was a Commercial Terms customer or used Anthropic through a third party (Argo) under different terms.

### OpenAI, Services Agreement (business/API)
URL: https://openai.com/policies/services-agreement/ ("Updated: December 1, 2025", "Effective: January 1, 2026")
(a) Ownership: "Customer: (a) retains all ownership rights in Input; and (b) owns all Output. OpenAI hereby assigns to Customer all OpenAI's right, title, and interest, if any, in and to Output."
(b) Restriction, 3.3(e): "Customer will not ... (e) except for a Permitted Exception, use Output to develop artificial intelligence models that compete with OpenAI's products and services". Permitted Exception: (a) models "primarily intended to categorize, classify, or organize data (e.g., embeddings or classifiers), if these models are not distributed or made commercially available to third parties"; and (b) fine-tuning OpenAI's own models.
Consumer Terms of Use (https://openai.com/policies/terms-of-use/, effective Jan 1, 2026): "own the Output" and "Use Output to develop models that compete with OpenAI."
Verdict: restricted for an openly released model that is not within the Permitted Exception. A decision classifier that is distributed falls outside exception (a) by its "not distributed" condition. Whether it "competes" is still a reading, so mark restricted-with-ambiguity: owner decision needed. The Luna labels (teacher) are OpenAI Output, so the same clause applies to distillation targets.

### Google, Gemini API Additional Terms of Service
URL: https://ai.google.dev/gemini-api/terms (effective March 23, 2026)
(a) Ownership, "Use of Generated Content": "Google won't claim ownership over that content. You acknowledge that Google may generate the same or similar content for others and that we reserve all rights to do so."
(b) Restriction: "You may not use the Services to develop models that compete with the Services (e.g., Gemini API or Google AI Studio)."
Verdict: Gemini judged filter decisions only; it did not author rows. Generated text from Gemini is probably not in the data. If it is, unresolved (same "compete" ambiguity; Google disclaims ownership but does not assign it).

### Argo / ANL gateway
No terms found in the repo. The gateway fronts the providers above, so the upstream provider terms probably still bind. Unconfirmed; owner or the gateway operator must supply the access agreement.

### TypeSafe Jev (label source only)
Not fetched; outside the stated provider list. docs.typesafe.ai is the only reference in the repo. Unconfirmed.

### Qwen/Qwen3.8-27B (local, possible Luna-augmented replacement)
Terms not fetched. Unconfirmed.

## 3. Summary verdicts, axis: may outputs train a research model released openly

| Provider | Role | Verdict | Key clause |
|---|---|---|---|
| Anthropic | base families (default) | unresolved | D.4: no training "competing AI models" |
| OpenAI | variants, repair, augment, Luna labels | restricted (competition ambiguity left to owner) | 3.3(e) and Permitted Exception |
| Google | judge only | unresolved, likely not applicable | "develop models that compete with the Services" |
| Argo gateway | transport | unconfirmed | none documented |
| TypeSafe Jev | labels | unconfirmed | not fetched |

## 4. Open questions for the owner
1. Which models actually produced the shipped rows? The run `.env` and per-row model are not recorded. The operator-local env or gateway logs would settle it.
2. Is a released Krino model a "competing" model for Anthropic/OpenAI/Google (a legal reading)?
3. What account tier and agreement governs access via the Argo gateway?
4. Which rows make up the 53,102 pending licence screening (definition not in the repo)?
5. Retrieved pages were fetched as plain HTML; the copies the vendors serve to logged-in customers or enterprise contracts may differ.

# Migration run 1 with these verdicts (2026-12-19)

Input: pinned V2 corpus (sha256 `c4c07861…`), 234,285 rows, V2 FAIL unchanged. Protected references: the pilot's seven plus the heldout_6400 manifest. Manifest: `results/v3_production/v2_migration_run1_manifest.json` (ledger sha256 `cbe75a6fd778b44bf5b21cad37f4ddff0bccf4aa8ecb46b792dd92d07199fbe1`). The ledger sums to 234,285.

| State | Reason | Rows |
|---|---|---:|
| quarantined | benchmark_family_seed (state copied from a denylisted benchmark) | 61,060 |
| quarantined | benchmark_family | 51,893 |
| quarantined | protected_shingle_hard | 46,242 |
| rejected | invalid_label | 22,744 |
| rejected | near_duplicate | 11,778 |
| quarantined | protected_shingle_needs_adjudication | 9,787 |
| rejected | license_restrictive (medical_triage 4,434; legal_judgment 570; mednli 923) | 5,927 |
| quarantined | protected_near_duplicate | 3,689 |
| rejected | exact_duplicate | 1,757 |
| quarantined | protected_exact_content | 1,394 |
| quarantined | public_eval_split | 816 |
| quarantined | protected_heldout_id_or_cluster | 480 |
| pending | generator terms unresolved (9 pure-generation domains plus typed_decisions) | 8,933 |
| pending | seed licence unresolved: code_review (codesearchnet, per-repository licences) 5,665; long_document 97 | 5,762 |
| pending | conditional (share-alike): numerical_reasoning (DROP, CC BY-SA) 1,853; 2wiki_long_choice 170 | 2,023 |
| admitted | none | 0 |

Result: eligible 0, V3 gate vacuous, no batch written. The 16,718 pending rows are choice 4,778, noul 8,561, score 3,379.

Owner decisions that would change the count, in order of rows:
1. `_generator_terms` (8,933 rows): is a released Krino model "competing" under the Anthropic and OpenAI clauses, and which models wrote the rows? Set `_generator_terms` to `permissive` in the verdict file only after that decision. The code takes the worse of the seed and generator verdicts.
2. code_review (5,665): codesearchnet carries per-repository licences. Per-row repository metadata is not in V2, so this stays pending.
3. Share-alike seeds (2,023): a policy on CC BY-SA derivatives.

# Provisional V2 batch and integrated datasets (2026-12-19)

Generator terms stay `unresolved` in the verdict file. Run 2 re-ran the screen with `--assume-generator-terms permissive` as a what-if. Its output is marked provisional and is not an accepted batch.

| Artifact | Rows | Gate | sha256 |
|---|---:|---|---|
| V2 provisional batch (`rows.provisional.jsonl`): noul 4,223, choice 2,844, score 1,866 | 8,933 | pass | `807b3b4362d8f2e9b5e5a216590cb1b8cc46fcbecd69a85d281af8edb5ba7fac` |
| Integrated, V3 generated only: train 1,048, dev 50 | 1,098 | pass, 0 rejected | train `7d3abbbe9e1d16f83b618a4cdd134b5463389df65e4efe979a3312f19a1d2b00`, dev `d74c2a57ce68cba32d67e0d3c66ca2a26571b35f6ccb5f3202a1e884a5bc3cf6` |
| Integrated, provisional V2 plus V3 generated: train 9,518, dev 513 | 10,031 | pass, 0 rejected | train `767fd603f843323dc256aece179e4987dabcabb4219d50523c1ad59854172937`, dev `cb8f8af7100cf1d373316b1b6c9fda1e03cf001a7555aa052c172f2dd19e0922` |

Still pending after run 2: 7,785 rows (code_review 5,665; long_document 97; share-alike 2,023).

The integration dedups every candidate against all 234,285 V2 rows and each other, applies the global cluster split, and runs the protected-reference gate. The gate is production's own implementation (`data/v3/integrate.py`, `migrate_v2.v3_gate`). The eval owner's independent gate has not yet run on these files, so the manifests keep `accepted: false`.

Teacher labels are separate ledgers keyed by row id. All 1,098 V3 rows have one: choice and score by Jev (`jev-1.16.0`), noul by commercial Drex (`drex-max-v2`), HTTP 200 on every call. Choice rows were also sent in reversed option order. Argmax agreement with the program gold: choice 0.935 (493 rows), score 0.913 (275), noul 0.930 (330).

# Correction: seed variable rebinding in `screen()` (found by the registry session)

Runs 1 and 2 are superseded. In `screen()` the seed-family screen reused the name `seed` as a walrus target, which rebound the function parameter. The near-duplicate representative choice and the global split then used the last scanned row's seed source (the string `None`) instead of the recipe seed `krino-v3-split-0`. The fix renames the target to `seed_src`. The regression test fails with the bug and passes without it. The V3-only integration and its gate are unaffected, because `integrate.py` never calls `screen()`.

Reruns with the fix: `v2_migration_run3_seedfix_manifest.json` (no assumption: eligible 0, pending 16,693) and `v2_migration_run4_seedfix_provisional_manifest.json` (generator terms assumed permissive, provisional: eligible 8,907, pending 7,786; rows sha256 `e47468cedd9878f98b34bcb4e05677d8115a313e4dbdc9b6483d51e9330349a6`, ledger sha256 `0d0858ecd050054bc1f4a6fce7270dc636f45a61397ff165fe47d4f7eec8652e`).

Effect on the provisional batch: 1,926 rows of the old 8,933 are not in the fixed 8,907 (1,900 rows are new), because dedup representatives differ. Of the 7,007 rows common to both, 647 get a different split. The run 1 and run 2 tables and `integrated_provisional_v2plus_v3gen` are void. The registry's 1,136-row subset came from ingest's own screen and is not affected by this bug.
