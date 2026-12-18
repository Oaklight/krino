# Decision-model training datasets — public vs undisclosed, sizes, provenance and recipes

**Status:** 已完成 for recovery and the table synthesis below; the facts marked
"not stated" or "undisclosed" remain 未确认 (listed in §6). No live web fetch, API
call, weight download, training run or benchmark rerun was performed in this
pass. **Issues:** none. **PRs:** none.

**Source date.** Facts and vendor claims are recorded as of 2026-12-17 UTC in
`research/64-decision-model-landscape-2026-12.md`; the survey entries are as of
2026-09-19 UTC. Dates, sizes and URLs are copied from those sources. No external
page was re-fetched for this table.

## 1. Recovery record and disclosure legend

**Recovered content.** No deleted content was found.

- `research/64-decision-model-landscape-2026-12.md` exists at HEAD (1215 lines,
  added in `c0ee7bd`, citation update `32ffec8`). The older branch
  `research/59-decision-model-landscape-2026-12` holds the same report; the only
  differences are two updated local citations (`research/00`–`research/56` to
  `00`–`research/67`, and `research/56-coverage-gaps.md` to
  `research/67-coverage-gaps.md`).
- `research/survey/` exists at HEAD with `README.md`, `reproductions.md`,
  `decision-models.md` and `community.md` (commits `89f2e35`, `6cfb5ae`,
  `d2039a7`). Git history shows no earlier or deleted survey files.
- **New in this note:** the consolidated training-dataset table below. The
  existing survey files are unchanged except for an index link in
  `research/survey/README.md`.

**Disclosure legend.** Each row states the training *data* status separately
from model-weight access.

| label | meaning |
|---|---|
| **Public released** | A named dataset is published at a public artifact (Hugging Face or repository) as stated in the cited source. |
| **Public sources, not released** | Provenance names public or benchmark sources, but the assembled training corpus is not published. |
| **Internal synthetic** | Vendor-internal synthetic data is disclosed, but neither the data nor its full recipe/size is public. |
| **Internal private** | Internal or proprietary data is disclosed in general terms; composition, size and access are not public. |
| **Undisclosed** | The cited primary source does not state the training data or its construction. |
| **No training** | Zero-shot, frozen-backbone, inference-time or gateway-only system; no training data was created for it. |
| **not stated** | The cited source is silent on this field. Different from "undisclosed", where a source explicitly withholds it. |

**Source discipline.** R-numbers match the reference list in
`research/64-decision-model-landscape-2026-12.md`. S-numbers are survey sources
from `research/survey/`. "Vendor claim" means the figure is reported by the
model owner and has not been independently rerun for this table. This note adds
no new experiments and no new measurements.

## 2. Core decision models

| System (release / version date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **TypeSafe Jev** (1.13, 1.14 2026-10-14, 1.16 2026-12-16) | Undisclosed | not stated | No training corpus, contamination status or RLCD reward published; no customer-data training per docs | RLCD post-training; no architecture, objective detail, stages or calibration procedure published | Closed hosted API `POST /v1/systemone`; no weights | [R1][R2][R3][R5][R7][R9] |
| **OpenAI GPT-6 Luna Decisions** (`gpt-6-luna`; preview 2026-09-29, beta Oct, GA Oct 2026) | Undisclosed | not stated | No data, loss or stage detail for the Decisions path; "built with GPT-6 Luna" | Based on GPT-6 Luna; whether it reuses weights, fine-tunes or adds a head is not stated | Closed hosted API `POST /v1/decisions` | [R10][R11][R12] |
| **Google Gemini Decision 1 / 2** (2026-11-11; 2026-12-15) | Undisclosed | not stated | No objective, data, stages or calibration fitting published; single-pass native multimodal architecture claimed | No training objective, stages or calibration method disclosed | Closed Gemini API / AI Studio / Cloud Preview | [R13][R14][R15][R16] |
| **Cloudflare Clef** (27B, 2026-10-01) | Internal synthetic | not stated | Internal synthetic datasets that permute field orders, prompts and schema structures; exact composition not public | Frozen Qwen3.8-27B backbone + vision encoder; rank-256 LoRA + joint schema head; label-smoothed CE for valid schemas + Brier loss; RLCD secondary objective with adjacent-option partial credit | Open weights on HF, Apache-2.0; Workers AI hosted | [R17][R19] |
| **Cloudflare Clef-flash** (9B, 2026-10-01) | Internal synthetic | not stated | Same published recipe family as Clef; exact synthetic composition not public; weights trained for 256k context, hosted at 24k | Frozen Qwen3.5-9B backbone + joint schema head; disclosed Clef recipe family (LoRA, label-smoothed CE + Brier, RLCD secondary) | Open weights on HF, Apache-2.0; hosted | [R17][R19] |
| **Cloudflare Clef-omni** (2026-10-09) | Internal synthetic | not stated | Same internal synthetic recipe family as Clef, with audio/video modalities added; exact data composition not public | Frozen Qwen3-Omni-30B-A3B-Instruct MoE backbone (speech-output components discarded); same freeze + LoRA + label-smoothed CE + Brier approach | Open weights on HF per cited post; Workers AI hosted | [R18] |
| **Cloudflare Clef-2** (HF card Dec 2026) | Undisclosed | not stated | Training details not published; no corresponding primary Cloudflare blog was found on 2026-12-17 | Not disclosed; card names Qwen4-35B-A3B BF16 backbone with vision encoder | Weights on HF; launch and training details partly secondary | [R20] |
| **Perplexity Decider v1.2** (27B) | Public sources, not released | not stated (hundreds of public datasets) | Official benchmark training splits (decontaminated against test sets), with tasksource a major source; exact mix and counts not disclosed | Joint request format with a marker token per question and a 255-row decision head; fitted temperature 1.382; exact loss/stages not stated on card | Hosted API / OpenRouter; v1.2 HF card requires auth/private per fetched page | [R22][R21] |
| **Perplexity Decider v1.3** (27B, 2026-11-12) | Public sources, not released | not stated (hundreds of public datasets) | Hundreds of public datasets covering sentiment, NLI, intent, entity matching, moderation, fact-checking and ratings, plus curated additions; overlapping samples removed; generalist stage excludes benchmark training splits | Three stages: generalist full fine-tuning with CE; domain-targeted LoRA; vision-specific LoRA; two text stages use 3-seed weight averaging; `locate` uses a separate marker token, span head, InfoNCE-style loss and unmerged LoRA adapters | Apache-2.0 weights per v1.3 post; hosted / OpenRouter | [R21] |
| **Perplexity Decider Flash v1.2 / v1.3** (4B) | Public sources, not released | not stated (hundreds of public datasets as teacher data) | 4B student distilled from the 27B Decider teacher on training requests; same v1.2/v1.3 data policy as the 27B line | Qwen3.5-4B backbone; KL divergence to the 27B teacher's full probability distribution; v1.2 fitted temperature 1.554 | Hosted / OpenRouter; v1.3 weights Apache-2.0 per post | [R21][R22][R23] |
| **Liquid AI d1-3B** (2026-10-07) | Undisclosed composition | not stated | Built from LFM2.5-VL-3B (3.12B; SigLIP2 400M vision encoder); started by averaging LFM2.5-2.6B and the LFM2.5-VL-3B text backbone, then fine-tuned checkpoints with different seeds and data mixtures and merged them | Long-input training, answer-option shuffling and shortcut fixes reported as more useful than advanced techniques; loss, data mixture and RL details not disclosed | Open weights on HF; blog says open-weight without restrictions, exact licence identifier not shown; hosted family on OpenRouter | [R24][R25] |
| **Liquid AI d1-omni-600M** (2026-10-07) | Undisclosed composition | not stated | 587M from bidirectional LFM2.5-Encoder-350M with 94M vision and 112M audio encoders; audio trained on English speaker-assistant requests and clips cut at 30 s (card warning) | First fine-tuned on decision tasks; staged addition of FastConformer audio encoder + adapter and SigLIP2 vision encoder + adapter + LoRA on backbone (vision encoder frozen); then full fine-tuning, LoRA merge and weight averaging; loss/data not disclosed | Open weights on HF per release; exact licence identifier not shown | [R24][R26] |
| **Convai Innovations Laya classic** (421M English / 322M multilingual; Sept 2026) | Undisclosed composition | not stated | Card cites 14 decision templates / 31 questions for the continuous-learning demo, explicitly not the main training corpus; full corpus not disclosed | Bidirectional encoder (ModernBERT-large 421M fully fine-tuned or mmBERT-base 322M) + decision head trained from scratch (2 transformer layers, option-marker scorer, act/escalate head); RLCD via REINFORCE with group-mean baseline, reward = log + spherical (+ ranked probability score for ordinal), multi-turn TD(lambda=1.0); preprint reports a supervised baseline matches RL on single-step questions | Apache-2.0 weights and `laya` package; self-hosted; card caveats include high-K collapse at 77 options and high raw ECE until temperature fitting | [R27][R28] |
| **Convai Laya 0.5 engine / Vega** (announced later; preprint 2026-11-09) | Undisclosed composition | not stated | Freezes an LLM reader (0.8B–27B) and trains a 14–31M dynamical decision engine on hidden states; adds image/audio/video, 73k context, abstain / prediction-set / unbound reporting; corpus not disclosed | Trains only the dynamical decision engine on frozen-reader hidden states; exact loss/data/stages not stated in cited pages | Licence details for 0.5/Vega assets not verified; preprint not peer-reviewed | [R27][R28] |
| **Fastino GLiDE hosted / thinking** (2026-09-30) | Undisclosed | not stated | First produces a fast distribution, then allocates additional reasoning on uncertain cases; 40k context; thinking tokens reported as output tokens | No data, loss or stage detail on fetched pages; thinking-decision variant | Hosted API `api.fastino.ai/v1/systemone` | [R29] |
| **Fastino GLiDE open family** (0.4B, 0.8B, 2B, 9B, 27B; 2026-11-05; v1.3 Dec 2026) | Undisclosed | not stated | v1.2 distilled reasoning teachers' answer distributions into a model that writes nothing; data composition not disclosed | 27B and 9B use recurrent depth (a middle layer band runs twice with shared weights); distillation from reasoning teachers; exact loss and stages not disclosed | Open weights on HF per family post; exact licence identifier not on fetched pages; hosted API | [R30] |
| **Microsoft Decision-1 / 1.1** (preview 2026-10-09; 1.1 GA later, secondary) | Undisclosed | not stated | No objective, data or stage detail beyond "post-trained Qwen3.5-9B"; vendor says its 36-benchmark comparison was kept blind from training, not that data is public | Post-trained Qwen3.5-9B for single-pass decision scoring; head/readout and calibration method not disclosed | Hosted Foundry / OpenRouter / Vercel; no open weights stated | [R31] |
| **vLLM Semantic Router d3** (2026-10-10/11) | Undisclosed | not stated | Training objective, data and stages not published; HF card names a Qwen-backbone inconsistent with the Qwen3.5-family description in the source (discrepancy recorded in 64) | ~26.09B total including 0.46B vision encoder; hybrid decoder + small FP32 readout over options at last prompt token; bidirectional one forward per question; trained on AMD MI325X | Apache-2.0 weights; `POST /v1/systemone` in vLLM/vLLM-SR | [R43] |
| **vLLM Semantic Router Vela 3.0** (2026-10-26) | Public sources, not released | 1.31M-row soft-label decision mixture (d3 teacher) plus public train splits, synthetic tasks and teacher-panel pools | UltraBERT/distilled family 0.3B–27B; distilled from d3's 1.31M-row decision mixture and additional public/synthetic pools; seed soup and per-task LoRA | Distillation; per-task LoRA; seed weight averaging; exact objective and stage hyperparameters not stated | Weights open (Vela vision MIT per source; other licence details not verified) | [R43] |

### 2.1 Open-source Jev reproductions and alternative decision models

| Project (survey date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **NanoJev** (`TianyuCodings/NanoJev`, 2026-09-19 survey) | Public released dataset named | not stated in survey | Procedurally generated mazes and Snake games with atomic local questions; dataset `C-Tianyu/NanoJev-Data` on HF | Qwen3-0.6B full fine-tuning; custom heads (set attention for Choice 2–255 candidates, sigmoid for Boolean/Noul, level evaluator for Score); CE on gold distributions + experimental RLCD-inspired proper-reward policy gradient | Model `C-Tianyu/NanoJev` and dataset on HF; licence not stated in survey; vendor claim 75% vs Jev 76.5% on fixed-route diagnostic | [S1] |
| **Bespoke Labs Nimble** (2026-09-19 survey) | Public sources, not released | 2,676 curated contrastive examples across 10 categories | Curated contrastive examples; no distillation from Jev; dataset release not stated in survey | LoRA fine-tuning of Qwen3.5-9B; exact objective not stated in survey; report 90.12% reference match vs Jev 93.21% (untuned 9B 66.36%) | Model published on HF; licence not stated in survey | [S2] |
| **CUA-S1** (`trycua/cua`, merged 2026-09-18) | Internal synthetic; release not stated | 10K episodes with hard confusers | Byte-level synthetic form-filling data; adapted from jevlike (MIT) lineage | 706,048-param model: 2-layer Transformer width 128, 4 heads; option queries context -> attention head -> softmax; CE, 6 epochs; Choice only, no Noul/Score; pure CE, not RLCD | Model `cua-ai/cua-s1-forms` on HF; repo in `trycua/cua`; licence of data not stated; vendor claim 99.7% vs Jev 83.6% on form-filling (asymmetric) | [S3] |
| **vinnylarouge/jevlike** | not stated | not stated | Supervised on labeled option sets; lineage cited as MIT by CUA-S1 | Trained scorer head (Route A): byte encoder or frozen HF backbone + ranking loss; reported ~98% synthetic menus and 26% Wikispeedia next-click (frozen Qwen 0.5B + head) | Licence not stated in survey; repo on GitHub | [S4] |
| **olanotolu/jevbetter** | not stated | not stated | Hashed n-gram encoder, gated 2-layer MLP, temperature scaling, near-miss negatives; exact dataset not stated | Trained head with rival-aware attention; +4.3 pp top-1 over jevlike (91.6% vs 87.3%) and 2x better ECE (0.018 vs 0.037) per survey | Licence not stated in survey | [S5] |
| **novvoo/nanojev** | not stated | not stated | 210-intent unified task; data construction/release not stated | Small bidirectional transformer from scratch (~100K–5M params); CE + GaussianNLL + ECE + REINFORCE policy gradient; RLCD ablation ECE 0.140 -> 0.118; reported 73.2% accuracy, ECE 0.172 | Licence not stated in survey | [S6] |
| **TheoLeeCJ/openjev** | No training | not applicable | Zero-shot logit scoring (Route B) with prefix reuse | Frozen Qwen3.5-4B; reported 0.845 agreement with Jev on a 102-row subset (Jev 0.883) and 5.2x faster than autoregressive JSON | Licence not stated in survey | [S7] |
| **daseinlabs/open-jev** | No training | not applicable | Zero-shot logit scoring with MLX on Apple Silicon; Gemma 3 4B | Inference only; full `/v1/systemone` contract with all three primitives | Licence not stated in survey | [S8] |
| **razorback16/openjev** | Not stated (backbone as-is) | not stated | Discrete diffusion canvas read; DiffusionGemma 26B-A4B (NVFP4); images supported; Jev-compatible API | No training recipe stated in survey; non-autoregressive; free hosted on Codiv per survey | Licence not stated in survey | [S9] |
| **ikermoel/open-alternative-jev** | No training stated | not applicable | Qwen3.6-27B packed scoring with temperature scaling; RACE-H 92.9%, MMLU 84.2% | Inference-time packing and temperature scaling (ECE 5.4% -> 2.1%); packing changed 6–9% of individual answers vs 2.7% kernel noise per survey | Licence not stated in survey | [S10] |
| **zhengxuyu/litjev** | No training | not applicable | Zero-training logit readout from any Qwen model; includes Doom + chess benchmarks and MMLU-Pro scoring | Inference only | Licence not stated in survey | [S11] |
| **harshatheg/Qwen-2.5-1B-RLCD** | No training (inference trick; name is misleading) | not applicable | Unmodified Qwen2.5-1.5B-Instruct-4bit; single KV-cache prefill -> sub-vocabulary logit slicing -> calibrated softmax -> JSON assembly | Inference-time parallel constrained decoding only; reported 5.6–7x speedup, 100% schema validity, uncalibrated logits (nDCG@10 0.255–0.471) | Model card on HF; hosted/weights; licence not stated in survey | [S12] |

**Reading.** Two public training datasets are named in the recovered sources:
`C-Tianyu/NanoJev-Data` and `LocalLLaMA/typed-decisions` (the latter is an
evaluation set, not a model corpus). Only CUA-S1 and Cloudflare disclose a
synthetic-data recipe in any structural detail; neither discloses size beyond
CUA-S1's 10K episodes. All hosted frontier vendors (TypeSafe, OpenAI, Google,
Microsoft) disclose no training corpus, size or objective.

**Gateway and unverified long-tail systems.** OpenRouter's Decisions API is a
transport gateway across providers (it names TypeSafe Jev, Cloudflare Clef,
Inception Mercury Decide and Liquid D1); it has no training data of its own and
leaves probabilities, calibration and question semantics provider-specific
[R32]. System One Bench and Benchmark Heaven JevBench also list further hosted
or open-weight systems that were not verified in depth in `research/64`:
Upstage Solar Decide, Inception Mercury Decide, Together Tev1 4B, Nace Drex
v2/Max, Respan Span-02, Baseten Mammoth/Elephant/Joey, ScaleDown Classify-1,
Celeris-1, meraGPT Decider 1, vLLM Semantic Router d3 edge/lite/nano, Jared
Palmer Kev, Fastino GLiDE, plus community rebuilds (OpenJev variants, SemIf,
djev, SmallJev, Certo, Naluri and others) [R33][R34]. Their training datasets
were not inspected and are not filled with guessed values here.

## 3. Adjacent systems: routing, reranking, reward/scoring, guardrails

### 3.1 Routers and model selectors

| System (owner; date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **RouteLLM** (LMSYS/UC Berkeley + Anyscale; 2024-06-26, v4 2025-02-23) | Public sources, not released as one corpus | 80k Chatbot Arena battles clustered into 10 model tiers (5k validation); ~1.5k MMLU validation labels; Nectar augmentation | Human preference battles from Chatbot Arena; GPT-4-judge preference augmentation from Nectar; MMLU validation labels | Predicts human preference / strong-model win rate; four router types (matrix factorisation, similarity-weighted Elo, BERT classifier, causal-LLM classifier) | Repo Apache-2.0; HF router weight licence not checked | [R38] |
| **Arch-Router-1.5B** (Katanemo Labs; 2025-05-30 / 2025-06-19) | Not stated (source policies named) | 43k route samples (90/10 split) | Policies from Morningstar/MMLU/API docs; conversations synthesised and LLM-validated; augmentation injects irrelevance, modifies policies and mixes scenarios | SFT cross-entropy; Qwen2.5-1.5B-Instruct; full-parameter bf16 on one A100, <=4 epochs; generative JSON route identifier | Open weights under custom `katanemo-research` licence (not OSI) | [R39] |
| **NotDiamond** (commercial; docs 2026-05/06) | Internal private | Custom: 15 samples minimum, 10k maximum | Pre-trained router on unnamed cross-domain data; custom router uses user-supplied inputs + candidate responses + numeric scores | Objective, stages and architecture not disclosed; meta-model / Pareto optimisation described | Proprietary hosted API | [R40] |
| **Martian** (commercial; docs 2026-12-17) | Undisclosed | not stated | Current docs list Gateway, ARES and K-Steering; no automatic router documented on current primary pages | Not documented | Proprietary; ARES/K-Steering open source, licence not verified | [R41] |
| **OpenRouter Auto Router / Jev Router** (OpenRouter; docs 2026-12-17) | Undisclosed | not stated | A fast decision model rates eleven request aspects in one call; Jev Router uses Jev for task/difficulty/benefit; identity of Auto Router's decision model not disclosed | Decision-model identity, data, objective and training not disclosed | Proprietary service; no extra router fee beyond selected model | [R42][R32] |
| **NVIDIA NeMo Switchyard** (pre-1.0; PyPI 0.4.0) | Not applicable / own eval data | not stated | No single model; stage routing requires no training; prefill routing trains a classifier on own eval data; prompt routing uses a prompted judge; can call decision models as judges | No fixed training recipe; composite of deterministic routing, optional classifier and decision-model judge | Apache-2.0 | [R44] |
| **Microsoft Foundry model router** (GA version 2025-11-18; docs 2026-12-03) | Internal private | "billions of interactions" (no exact count) | Trained on interactions across QA, code, math, summarization, conversation and agentic workflows; purpose-built ML model, not an LLM | Architectures/stages/objective undisclosed; ranks eligible models by prompt difficulty/complexity, reasoning need and task type | Proprietary; routing fee plus selected-model usage | [R45] |
| **Academic routers: RouterDC, GraphRouter, EmbedLLM** (2024-09-30, 2024-10-04, 2024-10-03) | Not fully stated in 64 | not stated in 64 | RouterDC: query-answer pairs, encoder + LLM embeddings; GraphRouter: task-query-LLM graph; EmbedLLM: compact LLM embeddings | RouterDC dual contrastive loss; GraphRouter inductive graph edge prediction; EmbedLLM encoder-decoder representation learning | Code open; weights/licences not verified in 64 | [R46] |

### 3.2 Rerankers

| System (owner; date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **Qwen3-Reranker 0.6B / 4B / 8B** (Qwen/Alibaba; 2025-06) | Public sources, not released; counts reported in paper | ~150M weak-supervision pairs overall and ~12M high-quality pairs for embedding SFT; reranker-specific count not clearly exposed | Synthetic query–document pairs from Qwen3-32B; yes/no relevance labels; count above is overall, not isolated to reranker | Decoder-only dense Qwen3; pointwise pair in chat template; SFT `-log p(label / prompt)` with yes/no labels; slerp model merge; reranker skips embedding first stage | Apache-2.0 weights; 32K open context (hosted 4K/item); API $0.10/M international, $0.069/M Beijing | [R59] |
| **Cohere Rerank 5 Pro / Fast** (2026-10-21; Rerank 4 2025-12-11; 3.5 2024-12-02) | Undisclosed | not stated | Objective, stages and data undisclosed; no Self Learning mention on Rerank 5 pages | Cross-encoder jointly processes query/candidates; calibration described, no data recipe | Proprietary API only; $0.05/M Pro, $0.02/M Fast | [R60] |
| **Jina Reranker v3.5** (Jina AI / Elastic; 2026-07-27 / 2026-08-03) | Public sources, not released | not stated | Legal, financial, medical, multilingual and structured-retrieval mixture; hard negatives from BM25, Jina, BGE, GTE, E5, ColBERT + synthetic constraint pairs and LLM-judge filtering | 0.6B (596.8M) Qwen3-0.6B base; three-stage self-distillation from same-size full-attention teacher: listwise KL + MSE score + MSE hidden + cosine embedding + regularizers; hybrid local/global attention, MLP projector, cosine similarity | CC-BY-NC-4.0; commercial via Elastic; hosted rate not on fetched page | [R61] |
| **Voyage rerank-3 / rerank-3-lite** (Voyage AI/MongoDB; 2026-09-30) | Undisclosed | not stated | Objective/stages/data undisclosed; rerank-3 "updated backbone and improved mixture"; rerank-2.5 described as distillations from larger in-house instruction-following models | Cross-encoder query+document -> relevance score; backbone/params/readout undisclosed; rerank-3 scores calibrated to rerank-2.5 distribution | Proprietary API only; $0.05/M, lite $0.02/M | [R62] |
| **BAAI bge-reranker-v2-m3** (2024-03-18) | Undisclosed | not stated | Trained based on bge-m3 for multilingual use; exact objective/stages/data not disclosed | Cross-encoder, XLM-RoBERTa-Large (567.8M) initialised from bge-m3, single relevance logit + sigmoid; examples truncate 512/1024 tokens | Apache-2.0; self-host only | [R63] |
| **Mixedbread mxbai-rerank-v2** (base 0.5B, large 1.5B; repos 2025-03-03; paper 2025-06-02) | Undisclosed composition | not stated | Data composition not disclosed | Qwen2/Qwen2.5 decoder; three-step recipe: GRPO RL teaching 1/0 relevance output, contrastive learning for fine-grained relations, preference learning for ranking; exact readout token not documented | Apache-2.0; API $7.50/1K queries | [R64] |
| **ZeroEntropy zerank-2 / zerank-1 / 1-small** (zerank-1 paper 2025-09; acquired by Notion 2026-07-24; hosted API shut 2026-09-04) | zerank-1 paper describes public/retrieved data; zerank-2 recipe not separately documented | 112k public queries, >100M docs, >5M query-zELO pairs, <10k H100-hours (zerank-1) | zELO: first-stage retrieval top-100 -> sparse pairwise preferences from 3 frontier LLMs + distilled pairwise SLM -> Thurstone/Elo absolute scores; zerank-2 recipe not documented | Pointwise MSE SFT -> RLHF-style hard-negative mining (zerank-1); zerank-2 is Qwen3-4B (4.02B) yes/no readout with `(scores/5).sigmoid()` conversion | Apache-2.0 per source; hosted API/pricing no longer live | [R65] |
| **Alibaba GTE rerankers** (`gte-multilingual-reranker-base` 306M, `gte-reranker-modernbert-base` 149M; 2024-07-20 / 2025-01-20) | Undisclosed | not stated | Previous GTE training scheme with ModernBERT base; exact objective/stages/data not disclosed | Encoder-only cross-encoders (GTE / ModernBERT) with sequence-classification relevance logit | Apache-2.0; Model Studio `gte-rerank-v2` $0.115/M, `qwen3-rerank` $0.10/M | [R66] |
| **Contextual AI Reranker v2** (1B, 2B, 6B; 2025-08-27; v1 2025-03-11) | Undisclosed; v2 released three open evaluation datasets | Three instruction-following evaluation datasets released; training size not stated | Objective/stages/training data undisclosed; v2 release included open evaluation datasets for recency, source and multi-source reproduction | Decoder instruction-following cross-encoder; 1B/2B Qwen3, 6B Mistral (6.79B); raw bf16 logit at final position | Weights CC-BY-NC-SA-4.0; v1 API-only; API $0.05/M full, $0.02/M mini | [R67] |

### 3.3 Reward and scoring models

| System (owner; date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **Skywork-Reward-V2** (Skywork AI / 2050 Research; 2025-07-02) | Public sources, not released as one corpus | SynPref-40M: 40M pairs curated to 26M; 40M variant adds 14M order-flipped pairs | Two-stage human-gold + LLM-silver curation with iterative weak-sample mining and consistency filtering | Decoder LLM (0.6B–8B Qwen3/Llama) + scalar sequence-classification head; Bradley-Terry preference objective | Qwen3 variants Apache-2.0; Llama variants Llama Community License; local only | [R48] |
| **Skywork-Reward-Llama-3.1-8B / v0.2** (2024-10-24) | Named public sources, not released | 80k preference pairs | HelpSteer2, OffsetBias, WildGuard and Magpie suites; v0.2 removes 4,957 contaminated Magpie-Ultra pairs | Standard reward modelling; decoder + scalar head | Skywork Community License; local only | [R48] |
| **NVIDIA Nemotron-4-340B-Reward** (2024) | Public source released (HelpSteer2) | 10k English pairs, 2 epochs | HelpSteer2 (CC-BY-4.0) | Multi-attribute regression on HelpSteer2; Nemotron-4-340B + linear head on final token; five attributes; no multi-stage curriculum on card | NVIDIA Open Model License; hosted free inference | [R49] |
| **NVIDIA Llama-3.1-Nemotron-70B-Reward** (2024-10-01) | Public sources released (HelpSteer2, HelpSteer2-Preference) | HelpSteer2 and HelpSteer2-Preference sizes not re-extracted here | HelpSteer2 and HelpSteer2-Preference (CC-BY-4.0) | Hybrid Bradley-Terry preference + SteerLM regression; Llama-3.1-70B-Instruct + custom reward readout | NVIDIA Open Model License + Llama 3.1 Community License | [R49] |
| **Prometheus 2** (KAIST/LG/CMU/MIT/AI2/UIC; 2024-05-02, EMNLP 2024) | Public datasets named and released per paper | Feedback Collection 100k direct-assessment; Preference Collection 200k pairwise (1k rubrics / 20k instructions / 20k references) | Feedback Collection and Preference Collection | Generative 7B / 8x7B Mistral/Mixtral; SFT on each collection, then weight merge; no RL; outputs feedback + `[RESULT]` or A/B | Apache-2.0 weights; data subject to OpenAI terms | [R50] |
| **RM-R1** (UIUC/UCSD/TAMU; 2025-05-05, ICLR 2026) | Named public sources, not released | Reasoning distillation SFT ~8.7K examples; RLVR ~64K preference pairs | Skywork Reward Preference 80K v0.2, Code-Preference-Pairs, Math-DPO-10K and listed sources | Two stages: reasoning distillation SFT, then RLVR with GRPO on A/B correctness; 32B variants; generates rubric/reasoning then A/B | Open weights; licence not stated on fetched card | [R51] |
| **DeepSeek-GRM-27B** (DeepSeek-AI + Tsinghua; 2025-04-03, v3 2025-09-25) | Named public sources + internal mix, not released | Cold start 1,070K general instructions + 186K rejective samples; 237K RL samples | Mix includes internal data plus MATH, UltraFeedback, OffsetBias, Skywork, HelpSteer2-Preference | SPCT: rejective fine-tuning cold start, then rule-based online RL with GRPO; decoder LM generates principles, critique, 1–10 scores | Open weights on HF/ModelScope; licence not stated | [R52] |
| **CompassJudger-2** (Shanghai AI Lab / OpenCompass; 2025-07-12) | Internal curation; exact count not extracted | not stated | Task-driven judge/reward data curation; judgment-oriented chain-of-thought; rejection sampling | Generative 7B/32B Qwen2.5-Instruct judges; policy-gradient training with margin policy gradient loss and verifiable ground-truth reward | Apache-2.0 | [R53] |

### 3.4 Closed-choice yes/no safety and guardrail models

| System (owner; date) | Training data status | Disclosed size | Provenance / construction | Training recipe | Licence / access | Sources |
|---|---|---|---|---|---|---|
| **Llama Guard 4** (Meta; 2025-04-05) | Internal private | not stated | Llama Guard 3-8B and 3-11B-vision data plus multi-image/multilingual data (~3:1 text:multimodal) | Dense early-fusion transformer pruned from Llama 4 Scout; post-trained; loss not stated; generative "safe"/"unsafe" + hazard categories S1–S14 | Open weights under Llama 4 Community License; hosted Llama Moderations API | [R54] |
| **ShieldGemma 2** (Google; 2025-04-01) | Internal synthetic + public/real WebLI | ~10k synthetic images per policy across Imagen styles, ~120k real WebLI images, plus BADG adversarial set | Labels generated by Gemini 2 Flash with ICL/ToT; synthetic Imagen-style images plus WebLI | Gemma 3 4B IT; SFT with dual objective: 50% binary Yes/No classification, 50% rationale-enhanced JSON | Gemma Terms | [R55] |
| **IBM Granite Guardian 3.3 8B** (IBM Research; 2025-08-01) | Internal private | not stated | Human annotations + synthetic data from internal red-teaming; English only | Generative 8B LLM constrained to `<score>yes</score>` / `<score>no</score>`; optional `thinking` reasoning; exact loss/stages not stated | Apache-2.0 | [R56] |
| **Qwen3Guard-Gen / Stream** (Alibaba Qwen; blog 2025-09-23, report 2025-10-16) | Named internal human/synthetic samples | >1.19M human/synthetic prompt-response samples (26.64% Chinese, 21.9% English; 41.2% prompt-only, 58.8% prompt+response) | Self-Instruct synthesis and two-stage validation | Gen: Qwen3 decoder SFT only (0.6B/4B/8B); Stream: adds token-level classification head with token annotations derived from sample labels | Apache-2.0 | [R57] |
| **OpenAI omni-moderation** (2024-09-26) | Undisclosed | not stated | No training data, objective or stages on fetched pages | GPT-4o-based classifiers over hidden representations/outputs; proprietary | Proprietary hosted API | [R58] |

## 4. Benchmark and public dataset provenance

| Dataset / benchmark (date) | Release / access | Size | Provenance / construction | Scoring / use | Licence | Sources |
|---|---|---|---|---|---|---|
| **Benchmark Heaven JevBench** (initial publication 2026-10-06; published v1.6.1) | Public GitHub README + live leaderboard | v1.2: 534 decisions per system (easy/standard/hard/judge), including 109 held-out hard items; v1.4/v1.5 added sealed items and changed weights | Public half plus private held-out/sealed items; versions 1.0–1.6.1 documented; one-person hobby project with disclosed measurement limits | Equal-weight axes: chance-corrected Intelligence, Calibration, Speed, Cost; v1.4 blends 20% fresh 308 decisions with 80% v1.3 Intelligence | Licence not stated in 64 | [R33] |
| **System One Bench** (`alilibx/system-one-bench`; 13+ rounds through Nov 2026) | Public GitHub README + per-model pages | 16 labelled text datasets, 3,250 cases / 4,850 decisions in English, French and Arabic; vision track 6 image datasets / 1,200 cases | Open labelled datasets; adapters/mappings per provider; models run via OpenRouter Decisions API or local open weights | System One Index = mean accuracy across 16 datasets; macro-F1, calibration, failures, best-constant and random baselines; flags unusually high scores | Licence not stated in 64 | [R34] |
| **Hugging Face Decision Index** (community Space `multimodalart/jev-decision-index`; versions 0.2.1, 0.3, 0.4.1 cited by vendors) | Public Space; not fetched directly in 64 | not stated in 64 | Community Space; full score reported to combine public/private tests and tasks; vendor-quoted scores are vendor claims | Versioned Full scores; leaderboard snapshots cited; submission pause/change noted | Not stated in 64 | [R36] |
| **Artificial Analysis Decision Index v2.1** | Public evaluation page | 6 evaluations: AA-Paperclip (1,500 docs, 15 answers each), EvalSafe-O*NET-AA (6,582 judgments over 150 workplace docs, based on TypeSafe's O*NET benchmark), When2Call, AA-Omniscience-Decision v1.1, HLE-MultiChoice v1.1 (509 HLE MCQs), AA-Symmetry v1.1 (120 questions x 460 invariant forms); 35 models | Independent evaluation vendor; private datasets and methodology evolve | Weights: 30% document decisions/extraction, 15% workplace judgment, 15% knowledge/hallucination, 15% reasoning, 15% invariance, 10% tool calling; Decision Score = accuracy less Brier of chosen answer | Not stated in 64 | [R35] |
| **RewardBench / RewardBench 2** (AI2, UW, Cohere; 2024-03-20; 2025-06-02) | Public benchmark + leaderboard | v1: 2,985 samples from 23 sources (chat, chat-hard, safety, reasoning); v2: 1,865 prompts with one correct and three rejected, six domains, best-of-4 (25% random), mostly fresh WildChat human prompts (~70%) | Benchmark for reward models, not a model | Evaluates pairwise or best-of-4 ranking accuracy | Not stated in 64 | [R47] |
| **Deußer et al. Jev evaluation** (arXiv:2609.37647 v1 2026-09-29, v2 2026-10-29) | Public arXiv paper; datasets are existing public benchmarks | 37 datasets; 346,009 requests; 217.9M input tokens; 630 tokens/request; US$9.15 total; jev-1.13.0 zero-shot | Classification, routing, NLI, reading comprehension, commonsense, moderation, legal clause analysis and rubric scoring; one frozen template per dataset; full evaluation splits | Primary metric per dataset; choice ECE 15 bins; selective prediction; cost; Qwen3.8-27B and Gemma-4-E4B controls | Paper/data terms not stated in 64; benchmark contamination cannot be excluded for Jev | [R9] |
| **Krino local 231-item proxy** | Local repo instrument (not external landscape benchmark) | 231 items: easy 48, hard 111, original 72; 195 distinct questions; dev 812; benchmark validation 9,923; full validation 42,667 in some arms | Local public proxy; original has 36 paraphrase pairs; 24 of 72 original items constant-answer across prior checkpoints; 5% labels corrected | Accuracy, chance-corrected accuracy, paired exact McNemar, order averages, ECE definitions, cost/latency; veto instrument per `research/37` | Local research data | [K4][K7][K11][K17] |
| **`C-Tianyu/NanoJev-Data`** (HF) | Public HF dataset named in survey | not stated in survey | Procedurally generated mazes and Snake games with atomic local questions | Training data for NanoJev reproduction | Licence not stated in survey | [S1] |
| **`LocalLLaMA/typed-decisions`** (HF; created by codelion) | Public HF dataset named in survey | 2,000 decisions across 4 domains (Agent Trace, Customer Service, Invoice Processing, Security) | Community-created decisions dataset; teacher self-agreement ceiling 0.735; Jev scored 0.727, Laya 0.766 per survey | Evaluation/benchmark decisions, not a released model-training corpus in the cited sources | Licence not stated in survey | [S14] |
| **`HelpSteer2`** (CC-BY-4.0) | Public named dataset | 10k English pairs (Nemotron-4-340B-Reward) | Human preference pairs; also HelpSteer2-Preference for Llama-3.1-Nemotron-70B-Reward | Reward-model training | CC-BY-4.0 per cited cards | [R49] |
| **`SynPref-40M`** | Named in Skywork paper; release status not re-extracted | 40M pairs curated to 26M; 40M variant adds 14M order-flipped pairs | Two-stage human gold + LLM silver curation; weak-sample mining; consistency filtering | Reward-model preference training | Not stated in 64 | [R48] |
| **Prometheus Feedback Collection and Preference Collection** | Named in paper; release per paper | 100k direct-assessment; 200k pairwise (1k rubrics / 20k instructions / 20k references) | Human/LLM feedback and preference data | Evaluator SFT | Weights Apache-2.0; data subject to OpenAI terms per cited card/paper | [R50] |
| **RM-R1 sources: Skywork Reward Preference 80K v0.2, Code-Preference-Pairs, Math-DPO-10K** | Named public sources | not stated in 64 beyond source names | Preference / code / math data for RLVR and distillation | Reasoning reward-model training | Not stated in 64 | [R51] |
| **Chatbot Arena battles / Nectar / MMLU** (RouteLLM) | Public sources used for training; assembled corpus not released | 80k Arena battles clustered into 10 model tiers (5k validation); ~1.5k MMLU validation labels; Nectar GPT-4-judge augmentation | Human preference battles + LLM-judge preference augmentation + MMLU validation labels | Router preference/win-rate prediction | Not stated in 64 | [R38] |

## 5. Licensing and comparability caveats

- **Model weights are not training data.** Apache-2.0, CC-BY-NC-4.0,
  CC-BY-NC-SA-4.0, custom research licences and community licences in this table
  govern the published weights or code where stated; they do not publish or
  licence the training corpus, and several licences prohibit commercial use.
- **Benchmark training splits are used differently across versions.** Perplexity
  v1.2 included official benchmark training splits (decontaminated against test
  sets) and named tasksource as a major source; v1.3 says its generalist stage
  excludes benchmark training splits and removes samples that could overlap
  evaluations. Both statements are recorded because the recipe changed.
- **Vendor-run comparisons dominate the headline numbers.** Clef, Decider, d1,
  Laya, GLiDE, Microsoft Decision-1 and Jev benchmark tables are vendor-run or
  vendor-quoted; System One Bench and Artificial Analysis rows likewise include
  many self-reported or gateway-run rows. Independent evidence is concentrated
  in the 2026-09-29/10-29 academic 37-dataset evaluation of Jev 1.13.
- **Benchmark names collide.** Benchmark Heaven JevBench, System One Bench, the
  Hugging Face community Decision Index, Artificial Analysis Decision Index and
  Krino's local 231-item proxy use different tasks, versions, weights and
  scoring; they are not interchangeable.
- **Unverified licences.** Exact licence identifiers were not found on the cited
  pages for Liquid d1, Fastino GLiDE, Convai Laya 0.5/Vega, several open-source
  Jev reproductions, zerank-2 recipe, or several reward-model datasets. These
  are marked "not stated in source" or left unresolved in §6.

## 6. Gap list: facts unavailable or unconfirmed

1. **TypeSafe Jev:** training corpus, corpus size, data provenance, RLCD loss,
   reward construction, calibration fitting, contamination status, parameter
   count and architecture are undisclosed. Only the API contract, pricing,
   primitives, some confidence formulas and the independent 37-dataset
   evaluation are public.
2. **OpenAI GPT-6 Luna Decisions, Google Gemini Decision 1/2, Microsoft
   Decision-1/1.1:** no training data, size, objective, head/readout or stage
   detail is disclosed; Microsoft's base is stated as Qwen3.5-9B post-training
   but the decision-specific delta is not.
3. **Cloudflare:** exact synthetic data composition, row counts, full RLCD
   reward, Clef-2 training details and whether a primary Clef-2 blog exists were
   not found; Clef-2 card details are partly secondary. Clef-2 licence is not
   independently restated in the fetched primary pages.
4. **Perplexity Decider:** exact dataset list, counts, mixture weights, full
   hyperparameters, checkpoint access/gating for v1.2 vs v1.3, task-source
   licence status and hosted pricing are not stated in the cited pages.
5. **Liquid AI d1:** exact loss, data mixture, hidden composition of the
   weight-averaged checkpoints, licence identifier and hosted pricing/versions
   are not stated.
6. **Convai Laya:** full classic training corpus, corpus size, Vega/0.5 licence
   details, peer-review status of the preprint and independence of vendor
   diagnostics are unconfirmed.
7. **Fastino GLiDE:** licence identifier, training data, loss and full recipe
   are not on the fetched pages; v1.3 details are partly press/vendor claims.
8. **vLLM Semantic Router d3:** training objective, data and stages are
   unpublished; the Qwen3.5-family vs Qwen3.8-27B naming discrepancy is
   unresolved. Vela's 1.31M-row mixture is disclosed as a count but its exact
   composition and licence beyond the vision MIT note are not fully stated.
9. **Open-source GitHub reproductions:** corpus sizes, licences and dataset
   release status are not stated in the survey for NanoJev-Data size, Nimble,
   jevlike, jevbetter, novvoo/nanojev, CUA-S1 synthetic data release, openjev
   variants and litjev; some are inference-only and have no training data.
10. **Adjacent systems:** Cohere, Voyage, BGE, Mixedbread, GTE and Contextual
    training data are undisclosed; Qwen3-Reranker's reranker-specific data count
    is not isolated from overall embedding counts; zerank-2 recipe is separate
    from the zerank-1 zELO paper; several reward/guardrail dataset counts and
    licences are not stated.
11. **Benchmarks:** Hugging Face Decision Index was not fetched directly in 64;
    AA Decision Index versions/methodology evolve; System One Bench and JevBench
    are living benchmarks with changing rounds and sealed splits; no licence
    text was captured for several benchmark repositories.
12. **No new verification in this pass:** no live search, fetch, API call,
    download, training run or rerun was performed. All "verified" facts here are
    as verified in the recovered sources on their stated dates; they must be
    rechecked before a procurement, training or publication decision.

## 7. Sources

### 7.1 Primary decision-model, benchmark and adjacent references

Code-block-free list; each entry gives the URL(s), date and reference ID as
recorded in `research/64-decision-model-landscape-2026-12.md`.

- [R1] TypeSafe AI, "Introducing System One Models & Jev", 2026-09-15. https://typesafe.ai/blog/introducing-system-one-models-and-jev
- [R2] TypeSafe docs, "Models". https://docs.typesafe.ai/models
- [R3] TypeSafe docs, "Model changelog". https://docs.typesafe.ai/changelog
- [R4] TypeSafe docs, "Introduction" and "System One". https://docs.typesafe.ai/introduction ; https://docs.typesafe.ai/concepts/system-one
- [R5] TypeSafe docs, "AI primer". https://docs.typesafe.ai/introduction/machine-learning-primer
- [R6] TypeSafe docs, "Model jaggedness". https://docs.typesafe.ai/model-jaggedness
- [R7] TypeSafe docs, "Choice" and "Confidence". https://docs.typesafe.ai/primitives/choice ; https://docs.typesafe.ai/confidence
- [R9] T. Deußer, R. Ramamurthy, L. Sparrenberg, R. Sifa, "Evaluating and Benchmarking the System One Model Jev", arXiv:2609.37647 v1 2026-09-29, v2 2026-10-29. https://arxiv.org/abs/2609.37647
- [R10] OpenAI, "Build more responsive apps with the Decisions API" (page undated on fetch). https://openai.com/index/decisions-api/
- [R11] OpenAI API docs, "Decisions". https://developers.openai.com/api/docs/guides/decisions
- [R12] OpenAI, "Introducing GPT-6 Sol and Luna", 2026-09-29. https://openai.com/index/introducing-gpt-6-sol-and-luna/
- [R13] Google, "Gemini Decisions API: Fast, calibrated multimodal decisions", 2026-11-11. https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/
- [R14] Google, "Gemini Decision 2: A frontier decision model", 2026-12-15. https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-decision-2/
- [R15] Google AI Studio docs, "Gemini Decision 2". https://aistudio.google.com/docs/models/gemini-decision-2
- [R16] Google Cloud docs, "Decisions API overview". https://docs.cloud.google.com/gemini/platform/models/capabilities/decisions
- [R17] Cloudflare, "Introducing Clef: our open-source decision models, and new RL fine-tuning platform", 2026-10-01. https://blog.cloudflare.com/clef-decision-models/
- [R18] Cloudflare, "Introducing Clef-omni with full multimodality, plus a faster Clef and a cheaper Clef-flash", 2026-10-09. https://blog.cloudflare.com/clef-faster-cheaper-multimodal/
- [R19] Cloudflare, Hugging Face model card `Cloudflare/clef`. https://huggingface.co/Cloudflare/clef
- [R20] Cloudflare, Hugging Face model card `Cloudflare/clef-2`. https://huggingface.co/Cloudflare/clef-2
- [R21] Perplexity, "Perplexity Decider v1.3: Training, eval, and use cases", 2026-11-12. https://www.perplexity.ai/hub/blog/perplexity-decider
- [R22] Perplexity, Hugging Face model card `perplexity-ai/pplx-decider-v1.2`. https://huggingface.co/perplexity-ai/pplx-decider-v1.2
- [R23] Perplexity, Hugging Face model card `perplexity-ai/pplx-decider-flash-v1.2`. https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2
- [R24] Liquid AI, "Open d1: Edge decision models for text, vision, and audio", 2026-10-07. https://www.liquid.ai/blog/open-d1
- [R25] Liquid AI, Hugging Face model card `LiquidAI/d1-3B`. https://huggingface.co/LiquidAI/d1-3B
- [R26] Liquid AI, Hugging Face model card `LiquidAI/d1-omni-600M`. https://huggingface.co/LiquidAI/d1-omni-600M
- [R27] Convai Innovations, Hugging Face model card `convaiinnovations/laya`. https://huggingface.co/convaiinnovations/laya
- [R28] N. M and A. M, "From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities", Preprints 2026110781, submitted 2026-11-05, posted 2026-11-09 (not peer-reviewed). https://www.preprints.org/manuscript/202611.0781/v1 ; https://doi.org/10.20944/preprints202611.0781.v1
- [R29] Fastino Labs, "Introducing GLiDE: The First Thinking Decision Model", 2026-09-30. https://fastino.ai/blog/introducing-glide-the-first-thinking-decision-model
- [R30] Fastino Labs, "The GLiDE Family: Decision Models from 0.4B to 27B", 2026-11-05 (Dec 2026 update). https://fastino.ai/blog/glide-decision-model-family
- [R31] Microsoft, "Microsoft-Decision-1: Our model for fast decision-making", 2026-10-09. https://commandline.microsoft.com/microsoft-decision-1-model-foundry/
- [R32] OpenRouter docs, "Decisions API". https://openrouter.ai/docs/guides/features/decisions
- [R33] Benchmark Heaven, `fstandhartinger/jevbench` GitHub README. https://github.com/fstandhartinger/jevbench
- [R34] System One Bench, `alilibx/system-one-bench` GitHub README. https://github.com/alilibx/system-one-bench
- [R35] Artificial Analysis, "Artificial Analysis Decision Index v2.1". https://artificialanalysis.ai/evaluations/artificial-analysis-decision-index
- [R36] Hugging Face Space, `multimodalart/jev-decision-index`. https://huggingface.co/spaces/multimodalart/jev-decision-index
- [R38] LMSYS, "RouteLLM" paper arXiv:2406.18665 (2024-06-26, v4 2025-02-23) and repo. https://arxiv.org/abs/2406.18665 ; https://github.com/lm-sys/RouteLLM
- [R39] Katanemo Labs, `Arch-Router-1.5B` HF card (2025-05-30) and arXiv:2506.16655 (2025-06-19). https://huggingface.co/katanemo/Arch-Router-1.5B ; https://arxiv.org/abs/2506.16655
- [R40] Not Diamond docs, "What is model routing?" and custom-router training. https://docs.notdiamond.ai/docs/what-is-model-routing ; https://docs.notdiamond.ai/docs/router-training-quickstart
- [R41] Martian docs. https://docs.withmartian.com/ ; https://docs.withmartian.com/gateway
- [R42] OpenRouter docs, "Auto Router" and "Jev Router". https://openrouter.ai/docs/guides/routing/routers/auto-router ; https://openrouter.ai/docs/guides/routing/routers/jev-router
- [R43] vLLM Semantic Router d3 model card, Vela 3.0 blog and repo. https://huggingface.co/vllm-sr/d3 ; https://vllm-sr.ai/blog/vela-3-0-name-it-vela-finds-it/ ; https://github.com/vllm-project/semantic-router
- [R44] NVIDIA NeMo Switchyard repo and benchmark docs. https://github.com/NVIDIA-NeMo/Switchyard
- [R45] Microsoft Learn, "What is model router in Microsoft Foundry?" https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router
- [R46] RouterDC arXiv:2409.19886; GraphRouter arXiv:2410.03834; EmbedLLM arXiv:2410.02223. https://arxiv.org/abs/2409.19886 ; https://arxiv.org/abs/2410.03834 ; https://arxiv.org/abs/2410.02223
- [R47] RewardBench arXiv:2403.13787 (2024-03-20); RewardBench 2 arXiv:2506.01937 (2025-06-02). https://arxiv.org/abs/2403.13787 ; https://arxiv.org/abs/2506.01937
- [R48] Skywork-Reward-V2 arXiv:2507.01352 and HF card; Skywork-Reward-Llama-3.1-8B v0.2 card and arXiv:2410.18451. https://arxiv.org/abs/2507.01352 ; https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B ; https://huggingface.co/Skywork/Skywork-Reward-Llama-3.1-8B-v0.2 ; https://arxiv.org/abs/2410.18451
- [R49] NVIDIA Nemotron-4-340B-Reward card; Llama-3.1-Nemotron-70B-Reward card; HelpSteer2-Preference arXiv:2410.01257. https://huggingface.co/nvidia/Nemotron-4-340B-Reward ; https://huggingface.co/nvidia/Llama-3.1-Nemotron-70B-Reward ; https://arxiv.org/abs/2410.01257
- [R50] Prometheus 2 arXiv:2405.01535 and 7B card. https://arxiv.org/abs/2405.01535 ; https://huggingface.co/prometheus-eval/prometheus-7b-v2.0
- [R51] RM-R1 arXiv:2505.02387 and 32B card. https://arxiv.org/abs/2505.02387 ; https://huggingface.co/gaotang/RM-R1-DeepSeek-Distilled-Qwen-32B
- [R52] DeepSeek-GRM arXiv:2504.02495 and 27B card. https://arxiv.org/abs/2504.02495 ; https://huggingface.co/BBQGOD/DeepSeek-GRM-27B
- [R53] CompassJudger-2 arXiv:2507.09104; repo; CompassJudger-1 arXiv:2410.16256. https://arxiv.org/abs/2507.09104 ; https://github.com/open-compass/CompassJudger ; https://arxiv.org/abs/2410.16256
- [R54] Meta `Llama-Guard-4-12B` model card (2025-04-05). https://huggingface.co/meta-llama/Llama-Guard-4-12B
- [R55] Google ShieldGemma 2 arXiv:2504.01081 (2025-04-01) and HF card. https://arxiv.org/abs/2504.01081 ; https://huggingface.co/google/shieldgemma-2-4b-it
- [R56] IBM Granite Guardian 3.3 8B card and repo. https://huggingface.co/ibm-granite/granite-guardian-3.3-8b ; https://github.com/ibm-granite/granite-guardian
- [R57] Qwen3Guard technical report arXiv:2510.14276, HF card, and blog (2025-09-23). https://arxiv.org/abs/2510.14276 ; https://huggingface.co/Qwen/Qwen3Guard-Gen-8B ; https://qwenlm.github.io/blog/qwen3guard/
- [R58] OpenAI omni-moderation model page and guide; launch post 2024-09-26. https://developers.openai.com/api/docs/models/omni-moderation-latest ; https://developers.openai.com/api/docs/guides/moderation ; https://openai.com/index/upgrading-the-moderation-api-with-our-new-multimodal-moderation-model/
- [R59] Qwen3-Reranker HF card, API metadata, technical report arXiv:2506.05176. https://huggingface.co/Qwen/Qwen3-Reranker-4B ; https://arxiv.org/html/2506.05176v2 ; https://www.alibabacloud.com/help/en/model-studio/text-rerank-api ; https://www.alibabacloud.com/help/en/model-studio/model-pricing
- [R60] Cohere Rerank 5 launch blog 2026-10-21; docs overview; Rerank 4 changelog 2025-12-11. https://cohere.com/blog/rerank-5 ; https://docs.cohere.com/v2/changelog/rerank-v5 ; https://docs.cohere.com/docs/rerank-overview ; https://docs.cohere.com/changelog/rerank-v4.0 ; https://cohere.com/blog/rerank-4
- [R61] Jina AI, `jina-reranker-v3.5` model page/blog (2026-07-27/08-03), HF card (CC-BY-NC-4.0). https://jina.ai/models/jina-reranker-v3.5/ ; https://jina.ai/en-US/news/jina-reranker-v3-5-faster-listwise-reranking-hybrid-attention-self-distillation/ ; https://huggingface.co/jinaai/jina-reranker-v3.5
- [R62] Voyage AI, rerank-3 blog 2026-09-30; reranker docs; rerank-2.5 blog 2025-08-11. https://blog.voyageai.com/2026/09/30/rerank-3/ ; https://docs.voyageai.com/docs/reranker ; https://blog.voyageai.com/2025/08/11/rerank-2-5/
- [R63] BAAI `bge-reranker-v2-m3` HF card; FlagEmbedding repo. https://huggingface.co/BAAI/bge-reranker-v2-m3 ; https://github.com/FlagOpen/FlagEmbedding
- [R64] Mixedbread `mxbai-rerank-large-v2` HF card, launch blog, ProRank paper arXiv:2506.03487, pricing. https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2 ; https://www.mixedbread.com/blog/mxbai-rerank-v2 ; https://arxiv.org/abs/2506.03487 ; https://www.mixedbread.com/pricing
- [R65] ZeroEntropy `zerank-2-reranker` and `zerank-1-reranker` HF cards, zELO report arXiv:2509.12541, Notion acquisition announcement (2026-07-24). https://huggingface.co/zeroentropy/zerank-2-reranker ; https://huggingface.co/zeroentropy/zerank-1-reranker ; https://arxiv.org/html/2509.12541v1
- [R66] Alibaba `gte-reranker-modernbert-base` and `gte-multilingual-reranker-base` HF cards, Model Studio text-rerank API and pricing. https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base ; https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base ; https://www.alibabacloud.com/help/en/model-studio/text-rerank-api ; https://www.alibabacloud.com/help/en/model-studio/model-pricing
- [R67] Contextual AI Reranker v2 blog 2025-08-27, v1 blog 2025-03-11, `ctxl-rerank-v2-instruct-multilingual-6b` HF card, quickstart and pricing. https://contextual.ai/blog/rerank-v2 ; https://contextual.ai/blog/introducing-instruction-following-reranker ; https://huggingface.co/ContextualAI/ctxl-rerank-v2-instruct-multilingual-6b ; https://docs.contextual.ai/quickstarts/rerank ; https://contextual.ai/pricing

### 7.2 Survey GitHub / Hugging Face sources (2026-09-19 survey)

- [S1] NanoJev: https://github.com/TianyuCodings/NanoJev ; https://huggingface.co/C-Tianyu/NanoJev ; https://huggingface.co/datasets/C-Tianyu/NanoJev-Data
- [S2] Bespoke Labs / Nimble: https://github.com/bespokelabsai/nimble
- [S3] CUA-S1: https://github.com/trycua/cua (`libs/cua-s1/`); https://huggingface.co/cua-ai/cua-s1-forms
- [S4] jevlike: https://github.com/vinnylarouge/jevlike
- [S5] jevbetter: https://github.com/olanotolu/jevbetter
- [S6] novvoo/nanojev: https://github.com/novvoo/nanojev
- [S7] TheoLeeCJ/openjev: https://github.com/TheoLeeCJ/openjev
- [S8] daseinlabs/open-jev: https://github.com/daseinlabs/open-jev
- [S9] razorback16/openjev: https://github.com/razorback16/openjev
- [S10] ikermoel/open-alternative-jev: https://github.com/ikermoel/open-alternative-jev
- [S11] zhengxuyu/litjev: https://github.com/zhengxuyu/litjev
- [S12] harshatheg/Qwen-2.5-1B-RLCD: https://huggingface.co/harshatheg/Qwen-2.5-1B-RLCD
- [S13] Community tracker: https://huggingface.co/spaces/multimodalart/jev-reproductions-tracker
- [S14] LocalLLaMA/typed-decisions: https://huggingface.co/datasets/LocalLLaMA/typed-decisions
- [S15] Awesome lists: https://github.com/AbdelStark/awesome-typesafe ; https://github.com/cobanov/awesome-jev ; https://github.com/thevibeworks/awesome-typesafe-jev

### 7.3 Local Krino notes used for the local-proxy row

- [K4] `research/13-jevbench-public.md`
- [K7] `research/35-jevbench-readout-matrix.md`
- [K11] `research/50-panel2-readout.md`
- [K17] `research/37-gate-policy.md`
- Recovered report: `research/64-decision-model-landscape-2026-12.md`
- Recovered survey: `research/survey/README.md`, `research/survey/reproductions.md`, `research/survey/decision-models.md`, `research/survey/community.md`
