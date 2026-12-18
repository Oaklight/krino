# Decision-model training data: primary-source audit and distillation guideline

**Status:** 已完成 for the primary-source audit and recommendations. All public
pages listed below were accessed on 2026-12-18 UTC. No API key was used, no
weights were downloaded, no benchmark was rerun, and no corpus scan or model
run was performed.

**Question.** What training-data types, counts, provenance, recipes and licences
do the primary sources report for Drex v1.5, Drex v2.0, Drex Max, Perplexity
Decider, Clef, Vela, Laya and GLiDE, and what should the generation and
multi-teacher pipeline adopt from those disclosures?

**Answer first.** None of the audited decision-model sources discloses the
pre-training corpora of its backbone. They disclose post-training decision
mixtures: state plus typed questions, often with soft teacher distributions,
verified gold labels, or procedurally generated labels. Only Drex
(v1.5/v2.0/Max) and GLiDE publish million-scale, exact or near-exact training
counts. Drex additionally publishes exact per-domain counts for its shared text
mix. Vela and Laya publish substantial recipe and cap information but not a
final realised total for their main mixes. Perplexity Decider and Clef disclose
types and process but no training counts. The practical implication is to copy
the *data contracts* (verified labels, soft targets, task coverage, invariance
tests, decontamination, versioned provenance) rather than any single count.

## Source and notation discipline

| Mark | Meaning |
|---|---|
| **V** | Reported in an accessible primary source; exact wording or value was read there. |
| **C** | Reported as a rounded, estimated, cap, or vendor/author computation; not independently reproduced. |
| **N** | Not disclosed in the audited primary sources. Absence is not zero. |
| **D** | Primary sources disagree on a detail; both values are reported. |

**Search method.** Targeted web search, then direct fetch of primary pages:
arXiv abstract/HTML and PDF, Hugging Face raw model cards, official vendor blogs,
GitHub READMEs, and the Laya preprint DOI landing page. PDF text was extracted
for tables that the HTML conversion dropped. Search snippets were used only to
find primary pages, not as evidence. The repository was consulted only for the
local data contract (`data/format.py`, `data/provenance.py`, `data/labels.py`).

**Scope and identity checks.**

- **Drex** = Nace.AI family: Drex DLM, Drex v1.5, Drex v2.0, Drex Max. The
  request named v1.5, v2.0 and Max; DLM is included only where it clarifies the
  shared family.
- **Perplexity Decider** = Perplexity AI's decision-model family. Primary
  sources cover v1.1, v1.2 and the v1.3/Flash blog. The latest release is not a
  single checkpoint; version differences matter.
- **Clef** = Cloudflare's 1 October 2026 Clef/Clef-flash release. Clef-2 is
  newer, but its card adds no training-data disclosure.
- **Vela** = the `vllm-sr` Vela decision-model family from vLLM Semantic Router
  and KR Labs. This is not the unrelated "Vela" agent app or robot-model
  projects that share the name. Vela 3.0 and the 3.1 update are distinguished
  below.
- **Laya** = Convai Innovations / Embedding Space Laya family. The classic
  encoder checkpoints and the 0.5/Vega engine are different artefacts and are
  not pooled.
- **GLiDE** = Fastino Labs GLiDE family, arXiv:2611.26509.

**Access limits.** The Perplexity model cards are public, while their weight
repositories require authentication; no authentication was used. One linked
`TRAINING.md` for Vela was absent at the fetched raw path; the official Vela
3.0 blog and model cards supplied the training details. No separate technical
paper was found for Perplexity Decider, Clef or Vela in the audited primary
sources; their official model cards/blogs are the primary evidence here.

## Table 1. Reported training data by system

All counts are post-training/decision-model data unless explicitly stated. None
of the audited sources reports the backbone pre-training corpus, so that is
marked **N** for every row and not repeated in each cell.

| System | Data types reported (**V** unless marked) | Counts and sizes | Provenance, mixture and recipe | Undisclosed (**N** unless marked) | Licence |
|---|---|---|---|---|---|
| **Drex v1.5** | Text decision records: state plus typed questions. `choice` (up to K options), `noul` (yes/no), `score` (ordered levels). SFT target is one-hot or a teacher distribution when available; RLAF uses a teacher distribution adjusted by a verified outcome. | **V** Shared text mix: exactly **1,150,460** records in **11** domains. Table 13: Language & reading 210,124; Tools/routing/home 181,004; Knowledge/professions 133,288; Code/math/science 117,196; Retrieval/grounding 112,600; Finance/operations 99,968; Policy/legal/safety 99,900; Commerce/support 61,600; Judgment/uncertainty 58,708; Taste/humor/media 52,672; Games/spatial 23,400. RLAF record count is **N**. | **V** Most records distilled from stronger teachers; remainder from open-source datasets and verifiable procedural generation (executed programs, game-engine outputs). Every label checked against a gold answer, execution result or engine. Decision Index and JevBench evaluation items excluded; training splits of public benchmark datasets included. Visual-question data collected separately and not in this text mix. **V** Backbone: MiMo-V2.6-Distill-Qwen-9B. | Teacher identities for the pointer-model RLAF stage; per-source list behind the 11 domains; RLAF record count; exact train/validation split rule; licence version discrepancy (**D**: paper ref [45] says Open RAIL-M v1.0, card says modified v1.1). | Weights: Nace.AI Open RAIL-M (modified; paper says v1.0, card says v1.1). Code: Apache-2.0. |
| **Drex v2.0** | Same shared text mix as v1.5, plus a task-family **specialization** stage before RLAF. Specialization rows: solver-answered decisions in the target task family, hard examples mined from existing data, and replay examples from earlier stages. | **V** Shared base: the same **1,150,460** text records. **V** No record count is reported for the specialization stage or the v2.0 RLAF stage; the paper reports checkpoint step numbers (3.6k/6.8k/9.0k SFT; 175/250/325 specialization) but not example counts. | **V** Specialization uses low-rank adapters, a held-out split of its own stage data for checkpoint selection (not a benchmark), and replay to avoid forgetting. This stage is used by v2.0 only among the released models. **V** Backbone: Qwen3.6-35B-A3B language tower, vision tower discarded. | Specialization family/task name and record count; solver/gold source; teacher identity and RLAF record count; per-source mix of the shared base. | Weights: Nace.AI Open RAIL-M (modified). Code: Apache-2.0. |
| **Drex Max** | Shared text mix plus image/multimodal records. Three stages: full-parameter SFT, KL-regularised RLAF, and image-encoder SFT. RLAF combines a verified outcome (when available) with a **generative judge distribution**: Qwen3.8-27B at high reasoning effort, i.e. the generative form of Max's own base, not a stronger model. | **V** Table 11: SFT **1.15M records / 2.9M questions**; RLAF **180k records / 420k questions**; vision SFT **95k records / 140k questions**. The text base is the exact **1,150,460**-record mix above. Counts are stage training counts; no separate vision corpus size beyond the 95k/140k stage is stated. | **V** Text provenance as v1.5. Vision question-answering data is collected separately from the text mix. **V** RLAF reward uses verified outcome plus judge log-probabilities (`rho=0.2`, `eta=0.05`, KL `beta=0.1`; judge Qwen3.8-27B high reasoning effort). **V** Image encoder/projector SFT is a distinct third stage. | Exact source composition of the 95k vision records / 140k questions; image provenance and licences; teacher/judge-generated row count; RLAF/vision overlap and filtering; whether the 95k is subset of 1.15M or additional. | Weights: Nace.AI Open RAIL-M (modified). Code: Apache-2.0. |
| **Perplexity Decider** | Typed decision data: `choice`, `noul`, and `score`; later versions add joint multi-question sequences and `locate` span extraction. Text and images. Targets can be gold option labels or teacher probability distributions. v1.1 is built on human-labelled public datasets converted by Nimble converters plus an expanded mix; v1.2 adds public benchmark training splits and more decision data; v1.3 describes hundreds of public datasets and multi-stage SFT/LoRA/vision training. | **N** No training count or token count in v1.1, v1.2 or v1.3 primary sources. **V** v1.3 blog reports an *evaluation* sample of 1,000,000 deduplicated production requests containing 2,318,887 questions; not a training count. **V** v1.2 card reports a 1,497-question development set and a 2,324-question latency sample; those are evaluation/serving figures, not training counts. | **V** v1.1: update of v1 with lifted causal mask and more data, including tasksource; human-labelled public datasets converted into Choice/Noul decisions with Nimble converters (by v1.1, Nimble-converted data is only a small share); Nimble benchmark subsets pinned by record ID and checksum are excluded from training. **V** v1.2: substantially reworked data; includes official training splits of several Decision Index tasks, decontaminated against test sets, plus large additional decision data; checkpoint is a soup of several runs. **V** v1.3: three stages—full fine-tuning on broad public datasets, LoRA on targeted domains/tasks, then vision LoRA; smaller model distilled from the 27B model using KL. v1.3 adds a `locate` span head/adapter trained on NER, PII and extractive QA. | All training counts/tokens and per-source proportions; full dataset manifest; exact teacher identities and teacher outputs; decontamination method and exclusion counts; training-data licences; composition of v1.3 data and locate stage; whether v1.2's benchmark train splits are still in v1.3's generalist stage (v1.3 says the generalist stage excludes benchmark train splits). | Weights and models: Apache-2.0 (v1.1/v1.2 cards; v1.3 blog). Some model repositories are private/gated. |
| **Clef / Clef-flash** | Multimodal text/JSON/image/video inputs with typed schema questions (`choice`, `noul`, `score`); joint decision head. Post-training data described as Cloudflare's own internal synthetic datasets that permute field orders, prompts and schema structures. | **N** No record, question, token, or dataset count in the blog or model cards. **V** Clef is 27B on Qwen3.8-27B; Clef-flash is 9B on Qwen3.5-9B. Those are parameter counts, not data counts. | **V** Frozen Qwen backbone; joint routing/schema head and rank-256 LoRA adapters. Loss: label-smoothed cross-entropy for valid schema outputs plus Brier loss; a secondary RLCD-style objective adds partial credit for adjacent ordinal choices, reward for precise records, and a reference penalty. **V** Training is described as leveraging Cloudflare's own internal synthetic datasets, not released. | All training counts/tokens; source/recipe details and generator prompts; teacher/annotator models; how synthetic data was labelled and filtered; contamination analysis; data licences. Clef-2 card adds no training disclosure. | Weights/code: Apache-2.0 (Clef and Clef-flash cards; Clef-2 also Apache-2.0). |
| **Vela (3.0; 3.1 noted)** | Typed decisions (`choice`, `noul`, `score`) plus router signals and span/entity/relation/evidence questions. vela3-fast is distilled from d3 decision-model answer distributions: soft labels, public train splits written as decisions, synthetic decision tasks, teacher-panel breadth pools. Router/span adapters use supervised public datasets and some teacher-labelled web/document text. | **V (vela3-fast, 3.0):** first stage makes **about two passes over d3's 1.31M-row soft-label decision mixture** (**C** rounded); a programmatic generator pool of **3M unique rows**; one of four averaged students is a run with **1M programmatic rows** (**C**). No single total realised row count is reported for all components. **V:** six models from 0.3B to 27B; vela3-fast is 0.38B backbone / 1.65B package. **V (Vela 3.1):** adds translated decision rows in **14 languages** and the **MASSIVE train split in 13 locales**; no total count reported. | **V** vela3-fast: start from UltraBERT-380M; distill from d3 soft-label mixture; add public train splits written as decisions (WinoGrande, HellaSwag, New Yorker, Habermas, iSarcasmEval, ANLI, ACOS, NLI4CT, Humicroedit, VAST, RAGTruth); synthetic home-appliance, chord, causal, programmatic reasoning/rule-application/select-all/chess tasks; breadth pools labelled by a three-teacher panel (d3 27B, d3-turbo v1.0, d3-flash), keep when at least two agree with gold, mixed gold/teacher target, drop confident disagreement; uniform soup of four students. Router adapters trained on public safety/domain/feedback/modality/intent datasets (e.g. AEGIS 2.0, PolyGuardMix, Nemotron-Safety-Guard v3, Global-MMLU, WildFeedback, DiffusionDB, MASSIVE). No Decision Index test item or test split is trained on; some router-suite test rows overlap public training and are disclosed. | Per-source realised row counts and token counts; exact teacher revisions/checkpoints for all components; adapter training set sizes; filtering/overlap counts for all adapters; licences per source; v3.1 realised totals. Some router-suite overlap remains and is reported by authors. | Weights: Apache-2.0 for vela3-fast and the d3-derived sizes; vela3-fast-vision is MIT (with Apache-2.0 components). Training data retain their own licences; some source data are CC-BY-SA share-alike. |
| **Laya** | Classic Laya: text/JSON state and typed `choice`/`noul`/`score` questions, trained from public human-labelled datasets converted into typed decisions, plus a code-generated "jaggedness" drill source. Fine-tuned `laya-typed-decisions` uses a community benchmark's published training split with soft labels produced by its maintainers. Laya 0.5's new Vega engine is a separate deterministic engine on top of a frozen reader; its card/paper adds multimodal inputs and multi-reader training. | **V (caps, not realised counts):** 21-source cap table in the preprint, under a global 6 GB budget: MNLI 120,000; SNLI 60,000; ANLI 60,000; VitaminC 80,000; civil_comments 80,000; AG News 40,000; Amazon reviews 60,000; GoEmotions 43,410; MS MARCO 80,000; bitext intents 24,000; Natural Instructions 150,000; CLINC150 15,250; HelpSteer2 20,324; BoolQ 9,427; jailbreak prompts 3,200; sales outcome episodes 25,000; jaggedness drills 40,000; Enron spam 31,000; phishing emails 17,000; phishing URLs 40,000; support tickets 26,000. **V:** actual realised total is **not reported**; caps must not be summed as if they were rows. **V:** typed-decisions fine-tune = **1,200 cases / 6,000 decisions**, about 4 epochs; test = 400 cases / 2,000 decisions. **V (separate Vega engine, not classic Laya):** 4B engine snapshot used **1,201,065** training items, 45,368 calibration items, 49,394 evaluation items; long-context Vega-U uses **708,657** items matched by uid. | **V** Classic mix: NLI/fact verification, reading comprehension, intent, toxicity, jailbreak prompts, topic, reviews/emotions, search relevance, multi-attribute rubrics (HelpSteer2 soft targets), 227 Natural Instructions tasks, sales conversations, email/phishing/support data, and code-generated jaggedness drills. SST-5, DAIR emotion and deepset prompt-injection are held out for zero-shot evaluation. Decontamination: MD5 of first 2,000 serialized characters; evaluation hashes recorded first. 2% calibration split capped at 1,500 records per source; 15% of Natural Instructions tasks held out by name hash. Fine-tune uses RLCD plus supervised soft cross-entropy; its soft labels come from the community benchmark maintainers. | Realised per-source rows; total rows/tokens; teacher/annotator details for classic Laya; per-source licences; exact size of the 6 GB budget in rows/tokens; vision/audio/video data for the 0.5 Vega engine; whether cap values were fully used. | Weights and package: Apache-2.0. Dataset/source licences not enumerated in the card. |
| **GLiDE (V1.2)** | Typed `choice`/`noul`/`score` decision examples with text/JSON and images (27B card); mix of existing datasets, procedural generation and LLM-generated decision examples across classification, extraction, knowledge, reasoning, tool use and safety. Multimodal/vision is in the 27B family; 0.4B card is text/JSON only. | **V:** final post-training stage **374,720 examples**; overall training pipeline **>1.6M distinct questions** from **>500 task families** and **~2.3B training tokens** (**C** rounded); **267 screened domains**. **V:** data-quality screening removed **3,222 of 377,942** candidate rows. **V:** Stage 1 reasoning teacher: about **6,400** reasoning-trace examples in the first LoRA round, then about **135K additional questions** for post-thinking distributions (**C** approx). Stage 3 has five short rounds; Stage 4 uses the 374,720-example rebuilt mixture. Stage 2 count not separately reported. | **V:** four stages: (1) LoRA reasoning teacher on Qwen3.8-27B, collecting post-thinking distributions; (2) single-pass conversion with non-causal full attention and dedicated option readout; (3) five short training rounds with recursive checkpoint averaging to make V1.1; (4) final post-training on a rebuilt diverse mixture to make V1.2. **V:** multi-teacher supervision pools existing single-pass decision models, an earlier checkpoint and an annotator via task-specific log-linear weights fitted on a held-out 5% slice with two-fold cross-fitting; gold anchoring and abstention handling. **V:** exact/near-duplicate screening used question, passage and option matching, shared 8-word sequences and MinHash. | Per-source dataset names/counts and licences; exact identities of the "existing single-pass decision models" and the annotator; Stage 2/3 example counts; whether generated examples use teacher traces beyond Stage 1; per-domain mix; exact evaluation-set list used for screening. | Weights: Fastino Community License (model cards; not Apache). Code/third-party components retain their own licences; NOTICE referenced by card. |

**Family-level observation.** The audited sources describe *post-training* data,
not backbone pre-training data. Their backbones are third-party or proprietary
foundation models; a release of decision-model weights does not make the
backbone's pre-training corpus disclosed. Any Krino claim about pretraining data
would be **unverified** from these sources alone.

## Table 2. Exact versus undisclosed counts (quick view)

| System | Strongest verified number | What it counts | Do not confuse with |
|---|---|---|---|
| Drex v1.5 | 1,150,460 records | Shared text decision mix across 11 domains | Does not count RLAF rows or vision data. |
| Drex v2.0 | 1,150,460 records | Same shared text mix | Specialization and RLAF row counts are **N**. |
| Drex Max | 1.15M records / 2.9M questions; 180k / 420k; 95k / 140k | SFT, RLAF and vision-SFT stage inputs | The first row is rounded; the base text mix is exactly 1,150,460. |
| Perplexity Decider | None for training | — | 1M production requests / 2,318,887 questions in v1.3 are **evaluation**, not training. |
| Clef | None for training | — | 27B and 9B are parameter counts. |
| Vela 3.0 | 1.31M-row d3 soft-label mixture; 3M-row synthetic pool; 1M-row student run | Separate components of the vela3-fast recipe | They are not an additive total; "about two passes" and 1M are approximate. |
| Laya | 1,200 cases / 6,000 decisions | Fine-tuned `laya-typed-decisions` train split | Source caps (e.g. 150,000) are caps, not realised counts. |
| GLiDE | >1.6M questions; ~2.3B tokens; 374,720 final-stage examples | Whole pipeline, whole pipeline, final stage | The 374,720 is a final-stage figure, not the whole training set. |

## Findings that change data-pipeline choices

1. **Verified labels and executable checks are the anchor, not teacher output.**
   Drex checks every label against a gold answer, execution result, or engine.
   Vela keeps a row only when at least two of its three teachers agree with the
   gold label, drops confident teacher/gold conflicts, and mixes half gold /
   half teacher where gold exists. GLiDE screens candidate rows for duplicates,
   uses gold anchoring, and derives abstention targets from the student's own
   confidence rather than imitating teacher uncertainty. A pipeline that treats
   teacher consensus as gold will inherit exactly the failure these systems
   guard against.
2. **Soft targets carry useful uncertainty only when calibrated and anchored.**
   Drex's RLAF and GLiDE's multi-teacher distillation preserve full distributions
   rather than top-1 labels; GLiDE uses a reasoning teacher for uncertain items
   (`q_direct` confidence threshold 0.8 in its target rule) and trains on both
   direct and post-thinking distributions. Drex Max explicitly warns that its
   judge is its own generative base and may transmit bias or over-confidence.
   Multi-teacher data should therefore be represented as namespaced
   distributions, with teacher role and version attached, not as a single
   discarded or averaged scalar.
3. **Task-family-specific weighting beats one global teacher average.**
   GLiDE fits per-task-family log-linear weights on a held-out 5% gold slice;
   Vela uses a task-specific teacher panel and gold rule; Drex v2.0 adds a
   task-family specialization stage with solver data, mined hard examples and
   replay. The lesson for the pipeline is to store task-family IDs and fit
   teacher weights/abstention thresholds by family, not to pool all domains.
4. **Benchmark-adjacent data is common; "benchmark-free" must be an explicit
   tag and filter.** Drex includes public benchmark training splits while
   excluding Decision Index/JevBench evaluation items; Perplexity v1.2 includes
   official training splits of several Decision Index tasks; Vela 3.0 includes
   public train splits and synthetic tasks written in Decision Index task
   framings; Laya uses a community benchmark's train split for its specialist
   fine-tune. None of this is necessarily improper, but a benchmark-free track
   cannot be produced by merely removing test rows or exact matches.
5. **Counts are not comparable across families.** The reported scales mix
   records, questions, examples, caps, passes and generated pools. Drex's
   1,150,460 records become 2.9M questions in Max SFT; GLiDE's 374,720 final
   examples sit inside >1.6M questions; Laya's 150,000 is a cap. Use consistent
   units and report realised counts before comparing recipes.
6. **Calibration and order robustness are data-design properties.**
   Drex trains with permutation and state-shuffle consistency terms; Laya
   randomizes JSON/prose surfaces, paraphrases instructions, shuffles option
   order and inserts distractor questions; Clef permutes field orders, prompts
   and schema structures; Vela trains adapters without touching decision
   outputs. Temperatures are fitted on held-out data (Laya's card honestly
   reports an earlier leakage bug and corrects the notebook). The dataset
   contract should retain grouping and variant metadata so calibration and
   invariance checks cannot leak across splits.

## Actionable guideline for the generation and multi-teacher pipeline

The recommendations below are design choices, not findings attributed to the
vendors. They fit the existing local contract: `TypedQuestion` already has
`teacher_probs`, `teacher_name`, `source`, `split`, `group`, `answerable`,
`reason`, `provenance` and `label_kind`; provenance tiers are `gold`, `execution`
and `teacher` (`data/format.py`, `data/provenance.py`, `data/labels.py`).

### 1. Build a benchmark-free core and label it separately

- Make a distinct `benchmark_free` track of novel states/questions. Generate
  them from executable or inspectable processes: programs and interpreters,
  simulators, game engines, structural causal models, tabular/JSON operations,
  rule systems and synthetic control tasks. Do not simply rename Decision Index
  or JevBench task templates; Vela's own disclosure shows how easily suite-like
  synthetic tasks enter a mix.
- Keep a separate `public_train_split` track for breadth if desired, and do not
  merge its counts or contamination status with the benchmark-free track. A
  combined dataset manifest must show both counts separately.
- For each generated task family, record a stable `family_id`, generator commit,
  seed, template ID/hash, and whether it is novel or adapted from a public
  source.
- Use verifiable labels (`gold` or `execution`) wherever possible. Drex's
  executed-program/game-engine provenance and Vela's programmatic tasks are the
  closest published precedents.

### 2. Spec the record schema before generating at scale

- Keep the three decision primitives: `choice` (1–255 options), `noul`
  (P(true)), and `score` (ordered levels). Store option descriptions, not only
  keys. Preserve option order as data, and generate a canonical option ID map so
  probability vectors stay aligned after permutation.
- Embed invariance variants as one group: original, option permutations,
  field/sentence-order shuffles, JSON-vs-prose renderings, paraphrased
  instructions, renamed option keys, and a distractor/task-irrelevant question
  where applicable. One family/group belongs in one split; variants must not
  inflate independent counts.
- Add abstention and unanswerable rows through explicit constructions: withheld
  gold, `answerable=False` with a known `ABSTENTION_REASONS` value, an inserted
  NONE option, or a verifiable distractor. Do not label abstention by copying a
  teacher's low confidence without adjudication.
- Store label kind explicitly (`option`/`withheld_gold` for choice;
  `level`/`fractional` for score). The local `data/labels.py` contract already
  requires this; preserve it when teacher rows are merged.

### 3. Run a teacher panel with explicit roles and distributions

- Use at least two independent teacher families plus, where affordable, one
  reasoning-style or high-effort judge for hard/uncertain rows. Record each
  teacher's model ID, checkpoint revision, inference host/version, decoding or
  reasoning setting, temperature, and prompt template hash.
- Store full per-teacher distributions under namespaced keys, e.g.
  `{"teacher_a@rev": {...}, "teacher_b@rev": {...}}`; retain raw logits or
  calibrated probabilities separately. Do not collapse to a single `teacher`
  probability before disagreement analysis.
- Train teacher roles explicitly: direct single-pass teachers for breadth,
  reasoning/judge models only where verified gold is missing or the direct
  teacher is uncertain (GLiDE uses its reasoning teacher selectively at 0.8
  confidence); solver/program teachers where the answer is computable.
- Never use a teacher's output as a hard gold label. Keep `provenance=teacher`
  for soft-target supervision only; do not feed these rows to a hard-label CE
  path. Existing `data/provenance.py` already encodes this rule.

### 4. Disagreement mining, gold anchoring and adjudication

- Compute per-question teacher disagreement before deciding a training target:
  Jensen–Shannon divergence or symmetric KL, top-1 mismatch, entropy, and
  top-two margin. Store these columns on every multi-teacher row.
- Route rows to a gold/adjudication queue by a pre-registered rule: high
  disagreement, low teacher confidence, teacher-vs-gold conflict, and
  ambiguity in option descriptions. Do not assume disagreement equals ambiguity;
  it is a prioritisation signal.
- For rows with verified gold, anchor the target to gold. GLiDE's `0.3 gold +
  0.7 teacher` form and Vela's "half gold / half teacher" breadth rule are
  concrete precedents; choose and freeze the mixing rule per task family on a
  held-out gold slice.
- Fit per-task-family teacher weights (for example log-linear pooling) on a
  held-out gold slice, with two-fold cross-fitting as in GLiDE. Drop or send to
  adjudication any row where a confident teacher contradicts gold; Vela drops
  such rows.
- Adjudicated gold should have an independent evidence field and adjudicator
  ID. For programmatic rows, store the program/version and execution result;
  for human rows, store the adjudication decision and rationale. Record
  disagreement after adjudication as metadata, not as a training label unless
  the product decision is to train an abstention target.

### 5. Split, calibrate and decontaminate as one operation

- Reserve, before generation: (a) a gold slice for fitting teacher weights and
  target-mixing coefficients (GLiDE used 5%); (b) a calibration slice (Laya's
  card documents a 2% split capped at 1,500 records per source); (c) a held-out
  final test set. Fit temperatures per question type and option-count bucket on
  calibration data only; never fit on test or on benchmark feedback.
- Run exact-match, 8-word n-gram, 13-gram, and MinHash near-duplicate checks
  against all evaluation sets and all task-family templates. Drex uses exact
  state matches and >2 shared 8-word sequences; GLiDE uses question/passage/
  option matching, 8-word runs and MinHash; Laya hashes the first 2,000
  serialized characters. Record the number removed at each filter, as GLiDE
  reports removing 3,222 of 377,942 rows.
- Keep `group` and `family_id` values disjoint across train/calibration/test.
  Generate all variants from a row before splitting, or split by group.
- Report counts at every funnel stage: generated, schema valid, deduplicated,
  decontaminated, teacher-labelled, gold/execution, teacher-only, adjudicated,
  and final. This prevents the Laya-style pitfall of reading caps as realised
  rows.

### 6. Provenance and versioning manifest

For every dataset release, write an immutable manifest that records at least:

- source URL, source licence, source split, source record ID, retrieval date,
  and content hash;
- generator repository commit, seed, template hash, and synthetic/benchmark-free
  flag;
- teacher model ID, checkpoint revision hash, provider/terms snapshot, prompt
  template hash, decoding settings, temperature, and full distribution or logit
  payload reference;
- gold/execution evidence (program/version/result or adjudicator record);
- dedup/decontamination hashes and the exclusion list version;
- split, `group`, `family_id`, and variant relation;
- row counts by type (`choice`/`noul`/`score`), modality, provenance tier and
  provenance origin.

Version the manifest, not just the JSONL. Pin evaluation-set versions because
the Decision Index and JevBench change over time; a contamination audit against
an old edition is not evidence about a new edition.

### 7. Licensing and redistribution gates

- Maintain a per-source licence allowlist with fields for commercial use,
  derivative/model-training use, redistribution, attribution, share-alike and
  terms URL/hash/date. Do not infer that open weights or a permissive code
  licence make the training data reusable.
- Treat teacher outputs as a separate licensing surface: record the teacher
  provider's terms, whether outputs may train derivatives, and whether the
  outputs may be redistributed. Keep teacher-only rows isolated so they can be
  dropped without rebuilding gold rows.
- Isolate share-alike data. Vela states that some training data are CC-BY-SA
  share-alike; Laya, GLiDE and Perplexity do not enumerate per-source licences.
  A public release should ship a licence manifest and, where required, exclude
  or quarantine share-alike sources.
- Keep code, data and weights licences separate. Among the audited families:
  Drex code is Apache-2.0 while weights are Open RAIL-M modified (DLM is
  CC-BY-NC-4.0); Perplexity, Clef and Laya weights are Apache-2.0; Vela is
  Apache-2.0 except vela3-fast-vision's MIT base/components; GLiDE is under the
  Fastino Community License, not Apache.
- Resolve the Drex licence-version discrepancy (**D**) by checking the actual
  LICENSE file at the model revision before redistribution; do not quote the
  paper version as the current licence.

### 8. Scale and evaluation discipline

- Published recipes sit in the million-record / billion-token regime for Drex
  and GLiDE, around a 1.31M-row teacher mixture for Vela, and behind a 6 GB
  per-source-capped budget for Laya. Use these as reference regimes, not as
  automatic targets: all train mixes differ, and none of the sources reports a
  controlled scaling law for novel benchmark-free tasks.
- Stage generation in pilots (for example, 10k–100k rows) and measure coverage
  per task family, teacher agreement, adjudication yield, and calibration on
  held-out gold before committing a large generation run. Do not extrapolate an
  accuracy gain from another family's count.
- Evaluate the data pipeline on: accuracy by type/family, ECE and Brier by type
  and option count, option-order flip rate, abstention coverage/risk, and
  subgroup performance. Drex, Laya, GLiDE and Perplexity all publish failures or
  caveats alongside gains; copy their measurement discipline, not only their
  headline numbers.
- Keep final test items and evaluation-set details out of prompts, teacher
  selection, dedup tuning and calibration. Pre-register the split and threshold
  rules before looking at the held-out score.

## Source register

All URLs accessed 2026-12-18 UTC. Raw README fetches resolve to the same pages
as the model-card URLs shown.

| ID | Source | Version / date | Sections, tables or fields used |
|---|---|---|---|
| [1] | **Towards Foundation Decision Models: Drex** — https://arxiv.org/abs/2611.07854 and https://arxiv.org/html/2611.07854v3 (PDF: https://arxiv.org/pdf/2611.07854) | arXiv:2611.07854v3 [cs.CL]; submitted 2026-11-05, revised 2026-11-20; title and authors verified on abstract page | §1, §6.1–6.5, §8.7, Appendix D–F; Tables 11, 12, 13; Figure 4; limitations. Used for Drex counts, shared mix, specialization, RLAF judge and licence discussion. |
| [2] | Nace.AI Drex repository — https://github.com/nace-ai/drex-decision-models | README fetched 2026-12-18 | Model/licence table; System One API; runtime. No training-data counts. |
| [3] | Drex v1.5 model card — https://huggingface.co/nace-ai/drex-v1.5 | Fetched 2026-12-18 | Backbone, API, licence, evaluation; no training-data counts. |
| [4] | Drex v2.0 model card — https://huggingface.co/nace-ai/drex-v2.0 | Fetched 2026-12-18 | Backbone, API, licence, evaluation; no training-data counts. |
| [5] | Drex Max model card — https://huggingface.co/nace-ai/drex-max-v1 | Fetched 2026-12-18 | Backbone, readout, licence; no training-data counts. |
| [6] | Drex DLM model card — https://huggingface.co/nace-ai/drex-dlm | Fetched 2026-12-18 | Backbone and CC-BY-NC licence context; no training-data counts. |
| [7] | Perplexity `pplx-decider-v1.1-27b` card — https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b | Fetched 2026-12-18; weights repository requires authentication | Training data section, tasksource/Nimble provenance, benchmark exclusion, Apache-2.0 metadata. |
| [8] | Perplexity `pplx-decider-v1.2` card — https://huggingface.co/perplexity-ai/pplx-decider-v1.2 | Fetched 2026-12-18; weights repository requires authentication | Training data rework, public training splits, decontamination, model soup; evaluation sizes labelled as evaluation. |
| [9] | Perplexity blog, **Perplexity Decider v1.3: Training, eval, and use cases** — https://www.perplexity.ai/hub/blog/perplexity-decider | Citation date 2026-11-12; fetched 2026-12-18 | Training recipe, hundreds of public datasets, three-stage training, distillation, locate stage, evaluation sample reported separately. |
| [10] | Cloudflare blog, **Introducing Clef: our open-source decision models, and new RL fine-tuning platform** — https://blog.cloudflare.com/clef-decision-models/ | Metadata `datePublished` 2026-10-01; fetched 2026-12-18 | "How we trained Clef": Qwen backbones, routing head, rank-256 LoRA, label-smoothed CE/Brier, RLCD, internal synthetic data. |
| [11] | Clef model card — https://huggingface.co/Cloudflare/clef | Fetched 2026-12-18 | Architecture, inputs, evaluation, Apache-2.0; no training counts. |
| [12] | Clef-flash model card — https://huggingface.co/Cloudflare/clef-flash | Fetched 2026-12-18 | Architecture, inputs, evaluation, Apache-2.0; no training counts. |
| [13] | Clef-2 model card — https://huggingface.co/Cloudflare/clef-2 | Fetched 2026-12-18 | Newer checkpoint; architecture and Apache-2.0 only; no training counts. |
| [14] | vLLM Semantic Router blog, **Vela 3.0: name it, Vela finds it** — https://vllm-sr.ai/blog/vela-3-0-name-it-vela-finds-it/ | Fetched 2026-12-18 | "How we trained it": 1.31M-row d3 mixture, ~two passes, 3M-row synthetic pool, 1M-row student, two-of-three teacher rule, gold mixing, dropout, soups, router/span adapters, disclosed overlap. |
| [15] | `vllm-sr/vela3-fast` model card — https://huggingface.co/vllm-sr/vela3-fast | Fetched 2026-12-18 | Parameters, license, training summary and decision/span results. |
| [16] | `vllm-sr/vela3.1-fast` model card — https://huggingface.co/vllm-sr/vela3.1-fast | Fetched 2026-12-18; card revision history mentions 2026-11-07 first release | 3.1 multilingual update, translated rows, MASSIVE train split, training data paragraph, licence. |
| [17] | Convai Laya model card — https://huggingface.co/convaiinnovations/laya | Fetched 2026-12-18 | Family, classic encoder, 0.5/Vega distinction, continuous-learning counts, Apache-2.0. |
| [18] | `convaiinnovations/laya-typed-decisions` card — https://huggingface.co/convaiinnovations/laya-typed-decisions | Fetched 2026-12-18 | Fine-tune: 1,200 cases / 6,000 decisions, test 400/2,000, RLCD + soft CE, Apache-2.0. |
| [19] | `convaiinnovations/laya-multilingual` card — https://huggingface.co/convaiinnovations/laya-multilingual | Fetched 2026-12-18 | Architecture, training updates, limits, Apache-2.0. |
| [20] | **From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities** — https://doi.org/10.20944/preprints202611.0781.v1 | Preprint version 1; submitted 2026-11-05, posted 2026-11-09; not peer-reviewed; authors Nandakishor M and Anjali M | §6 (training data), Table 2 (21 source caps), §6.1 (Vega counts), §7 (Laya checkpoint/fine-tune counts and release errors). |
| [21] | **GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning Teachers** — https://arxiv.org/abs/2611.26509 and https://arxiv.org/html/2611.26509 (PDF: https://arxiv.org/pdf/2611.26509) | arXiv:2611.26509v2 [cs.AI]; submitted 2026-11-19, revised 2026-11-21; title and authors verified on abstract page | §3.1–3.4, Table 2, Appendix E.2 (screening counts), multi-teacher §3.3. |
| [22] | Fastino `GLiDE-27B` card — https://huggingface.co/fastino/GLiDE-27B | Fetched 2026-12-18 | Family scope, image/text inputs, Fastino Community License; no training counts. |
| [23] | Fastino `GLiDE-0.4B` card — https://huggingface.co/fastino/GLiDE-0.4B | Fetched 2026-12-18 | Text/JSON-only member, licence; no training counts. |

## Verification status of the main claims

| Claim | Status | Evidence |
|---|---|---|
| Drex v1.5 shared text mix is 1,150,460 records over 11 domains | **已验证** (source-read) | [1] §6.1, Table 13, Figure 4; domain sums checked to 1,150,460. |
| Drex v2.0 uses the same base mix plus specialization data; its stage count is not reported | **已验证** (source-read; missing count **N**) | [1] §6.1, §6.4, §8.7; [4]; no count found in paper/card. |
| Drex Max stage inputs are 1.15M/2.9M SFT, 180k/420k RLAF, 95k/140k vision SFT | **已验证** (source-read) | [1] Table 11. The 1.15M is rounded there; exact base is Table 13. |
| Perplexity Decider has no public training-count disclosure in the sources read | **已验证** (absence in read sources; not proof of absence elsewhere) | [7], [8], [9]; only evaluation sizes are reported. |
| Clef data are internal synthetic datasets; no counts disclosed | **已验证** (source-read) | [10] "How we trained Clef"; [11], [12]. |
| Vela 3.0 reports a 1.31M-row d3 mixture, 3M-row pool and 1M-row student run | **已验证** (source-read; approximate/rounded where marked **C**) | [14]. No single realised total is published. |
| Laya publishes source caps and a 1,200-case/6,000-decision fine-tune, not a realised base total | **已验证** (source-read) | [20] §6 and Table 2; [18]. |
| GLiDE reports >1.6M questions, ~2.3B tokens, 374,720 final-stage examples, 3,222/377,942 removed | **已验证** (source-read) | [21] §3.2, Table 2, Appendix E.2. |
| Backbone pre-training corpora are disclosed | **未验证 / 未披露** | None of the audited primary sources states the backbone pre-training corpus. |
| Vendor benchmark scores or independent reproduction | **未验证** | Not rerun here; only training-data disclosures were audited. |
