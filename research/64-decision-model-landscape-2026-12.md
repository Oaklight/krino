# Decision-model landscape, December 2026 — fast typed decision models, adjacent systems, and Krino's position

**Status:** 已完成 for the research and report below; no code changed, no GPU job
launched, no model evaluated. **Live web:** available; all URLs below were fetched
on 2026-12-17 UTC unless marked secondary. **Issues:** none. **PRs:** none.

**Scope.** The commercial and open-source landscape for Jev-like fast specialised
decision models and adjacent routing, classification, ranking/reranking,
reward/scoring, and closed-choice yes/no systems, as of 2026-12-17. Vendor claims
are labelled as vendor claims. Disclosed facts, inferred hypotheses, and
undisclosed details are kept apart. Local Krino evidence comes from the committed
and working-tree notes `research/00`–`research/67`; this report does not add new
experiments.

## Answer first

Jev is no longer a category of one. Between 15 September and 17 December 2026,
"decision model" became a distinct API and model family: TypeSafe Jev, OpenAI
GPT-6 Luna Decisions, Google Gemini Decision 1/2, Cloudflare Clef/Clef-2,
Perplexity Decider, Liquid AI d1, Convai Laya, Fastino GLiDE, Microsoft
Decision-1, and a long tail of OpenRouter-hosted and open-weight systems. The
shared contract is not "a small LLM": it is *state plus typed closed questions,
returning a probability distribution over allowed answers in one pass, with no
free-form output token*. That contract makes calibration, option-order
robustness, high-cardinality choice, and cost-per-decision the first-order
metrics.

Three findings matter for Krino.

1. **The public architecture question shifted from "is it a causal LLM?" to
   "how is the closed option set read out?".** Open-weight systems now disclose
   the recipe: decoder or encoder backbone plus an option-scoring head, with
   prefill-only / single-pass authoring, bidirectional or isolated attention,
   label-smoothed cross-entropy plus Brier loss, RLCD or KL distillation, and
   temperature scaling. Jev's own backbone, readout and training data remain
   undisclosed. Krino's probes still identify only behaviour, not internals.
2. **Krino's strongest measured asset is the readout result, not the corpus.**
   On the local 231-item proxy, frozen panel-2 scores 162/231 and averages
   159.0/231 over natural and reversed order, while the same Qwen3-Reranker-4B
   under the judgement readout scores 149–150/231 and under continuation 0.481.
   No trained arm has yet produced a confirmed JevBench accuracy gain over that
   frozen readout, and the 2026-12-17 dataset audit finds supply volume is not
   the binding constraint: demand/supply/eligibility alignment and benchmark
   power are.
3. **The open-weight ecosystem now supplies cheap comparators and serving
   recipes.** Clef, Decider, Laya, d1 and GLiDE publish weights, readouts and
   parts of the training objective under permissive or open-weight terms. None
   is a drop-in proof that Jev works the way they do, but they make "what should
   a 4B decision model look like?" a literature question rather than a guess.

The five low-cost lessons at the end require no new training run and no GPU job:
fix the measurement instrument before spending compute; calibrate and threshold
on labelled development data; measure option-order and high-K behaviour as a
first-class property; audit demand/supply/trainer eligibility before generating
more data; and use open-weight decision models and standardised endpoints as
comparators instead of only generic LLM or reranker baselines.

---

## 1. Method and source discipline

Live web search and page fetch were available. The primary sources were vendor
documentation and launch posts, Hugging Face model cards, arXiv/preprint papers,
GitHub READMEs, and independent benchmark pages. Trade articles and search
snippets were used only where a primary page did not state a date or fact, and
are marked secondary. Every numeric claim below carries its source. Where this
report says "vendor claim", the number is the vendor's own measurement and has
not been independently rerun here. Where it says "undisclosed", the primary
source does not state it.

No API key was used against TypeSafe, OpenAI, Google, Cloudflare, Perplexity,
Liquid AI, Fastino or Microsoft. No weights were downloaded. No benchmark was
rerun. The "Krino" numbers are quoted from local research notes and are not new
measurements.

Two naming collisions must be kept straight:

- **Krino's local "JevBench 231"** (`easy` 48, `hard` 111, `original` 72) is a
  local public proxy used throughout the Krino notes. **Benchmark Heaven's
  JevBench** is an independent, versioned benchmark with its own task set,
  scoring, and leaderboard. They are different instruments.
- **The Hugging Face Decision Index** (a community Space) and the **Artificial
  Analysis Decision Index** are different benchmarks with different versions and
  scoring. Vendors quote both. Do not pool or compare their scores.

## 2. What counts as a decision model

A decision model, in the 2026 usage, takes a *state* (text, JSON, image, or
multimodal payload) and a set of *typed questions* whose answer space is closed
in advance — yes/no probability (`noul`/`predicate`), one-of-K choice, ordered
rubric score, and in newer systems a bounding box or extracted span — and
returns typed answers with probability distributions. It does not generate
explanatory prose. The category is defined by the interface, the constrained
answer space, and the training/deployment target, not by a single architecture.

| family | what it returns | typical interface | is it a decision model here? |
|---|---|---|---|
| Typed decision model | probabilities / choice / score over a request-time schema | `state` + named questions | Yes — Jev, Decisions, Gemini Decision, Clef, Decider, d1, Laya, GLiDE, Decision-1 |
| Generic LLM | free-form text, tool calls, structured JSON | chat / responses | No — it can be prompted or wrapped to emit decisions, but still decodes tokens and is billed for output |
| Reranker / ranker | relevance score or ordering over candidate documents | query + candidate list | Adjacent — per-candidate scoring overlaps yes/no decision models, but the schema is narrow and usually query–document |
| Reward / preference model | scalar reward or preference over responses | prompt + response(s) | Adjacent — trained to score quality for RL/eval, usually not an arbitrary question schema |
| Router | model/tool/route selection | request + candidate routes | Adjacent — may be a decision model, a classifier, or a heuristic; output can be a choice distribution |
| Task-specific / guardrail classifier | fixed label or yes/no safety flag | text + fixed taxonomy | Adjacent — closed-choice yes/no, usually trained for one policy and often with a classification head |

The boundary is porous. OpenAI explicitly recommends the Decisions API for
typed bounded answers and Structured Outputs/function calling for open JSON
schemas [R10][R11]. Perplexity describes Decider as sitting "between LLMs and
task-specific classifiers" [R21]. Microsoft calls Decision-1 a "decision-scoring
model" [R31]. TypeSafe owns the "System One" name; other vendors use "decision
model" or "Decisions API" without claiming the System One trademark, while
several implement Jev-compatible `/v1/systemone` bodies.

## 3. Market map (representative systems)

Prices and latencies are as published on 2026-12-17; vendor-run benchmarks are
marked (v). "Open" means weights are downloadable; licence is stated only when
the fetched primary page states it.

| provider / model (latest at date) | public release | delivery / licence | questions / inputs | disclosed architecture and readout | training objective and data (disclosed) | published cost / latency | main unknowns |
|---|---|---|---|---|---|---|---|
| **TypeSafe Jev 1.16** (`jev-1.16.0`; 1.13, 1.14 still served) | launch 2026-09-15; 1.14 2026-10-14; 1.16 2026-12-16 [R1][R2][R3] | hosted API `POST /v1/systemone`; closed | noul, choice (≤255), score (2–10 levels), box 1.14+; text, images; 64k/32k default, 262k opt-in | new architecture + "parallel sampler" claimed; backbone, attention, readout, parameter count undisclosed [R1][R5] | RLCD; no training data or RL details disclosed; no customer-data training [R2][R5] | $0.042/M input standard ($0.021 promo through 2026-12-31), output free; vendor claims 70–500 ms and 40–200× [R1][R2] | architecture, data, RLCD loss/reward, true parameter count, independence of vendor evals |
| **OpenAI GPT-6 Luna Decisions** (`gpt-6-luna`) | announced at DevDay 2026-09-29 (limited preview); public beta October 2026; GA October 2026 (trade dates; primary page undated) [R10] | hosted `POST /v1/decisions`; closed | predicate/probability, choice, score (2–10 levels); text, images, JSON, conversation/tool history; 1–400 questions | "built with GPT-6 Luna"; no decision-specific architecture or readout disclosed [R10][R11] | based on GPT-6 Luna; no data, loss or stage detail for the Decisions path [R10][R12] | $0.10/M input, cached $0.01/M, output free; vendor claims up to 10× faster than Responses GPT-6 Luna [R10][R11] | architecture, training objective/data, exact model delta from base GPT-6 Luna, independence of vendor latency claims |
| **Google Gemini Decision 1 / 2** (`gemini-decision-1/2`) | Decision 1 2026-11-11; Decision 2 2026-12-15 [R13][R14] | Gemini API / AI Studio; Cloud "Gemini platform" preview; closed | noul, choice (2–255), score (2–255); text, image, audio, video, PDF; 1,000 questions; 256k/262,144 context | "native multimodal architecture"; single prefill/forward pass, zero output tokens; no layer/head disclosure [R13][R14][R15] | no objective, data or training stages disclosed | $0.10/M input, output $0, AI Studio free tier; vendor: Decision 1 150–250 ms end-to-end, Decision 2 120–170 ms; 30B decisions since launch (v) [R13][R14][R15] | architecture, training data/objective, calibration procedure, independence of "frontier on AA Decision Index" claim |
| **Cloudflare Clef / Clef-flash / Clef-omni / Clef-2** | Clef and flash 2026-10-01; omni 2026-10-09; Clef-2 HF upload Dec 2026 [R17][R18][R20] | Workers AI hosted; weights on HF, Apache-2.0 | noul, choice, score; text/JSON/images (+ video); omni adds audio/video; Clef 64k, flash 24k hosted (256k weights), 16k default local | Clef: Qwen3.8-27B + vision; flash: Qwen3.5-9B; omni: Qwen3-Omni-30B-A3B-Instruct MoE; Clef-2: Qwen4-35B-A3B BF16; joint schema head; prefill-only, non-autoregressive two-stage attention routing + lexical prior [R17][R18][R19][R20] | frozen backbone + LoRA (rank 256); label-smoothed CE + Brier; RLCD secondary; internal synthetic data with permuted fields/prompts/schemas; omni same recipe [R17][R18] | Clef-flash $0.038/M, Clef $0.24/M, omni $0.15/M input; vendor median 38.8 ms flash / 209.3 ms Clef / ~130 ms omni text [R17][R18][R19] | Clef-2 training details (no primary blog found), synthetic data recipe, full RLCD objective, independence of HF benchmark table |
| **Perplexity Decider v1.3 / Flash v1.3** (also v1–v1.2, Flash v1.2) | v1 family from 2026-10; v1.3 2026-11-12 [R21] | Perplexity Decisions API, OpenRouter; weights on HF under Apache per v1.3 post (v1.2 HF page requires auth) [R21][R22] | noul/yes-no, choice (1–255), score (2–255), v1.3 `locate` spans; text + images (≤1.6 MP); 262k max, trained ~32k | Qwen3.8-27B (27B) and Qwen3.5-4B; marker token per question + 255-row decision head initialised from vocabulary rows; bidirectional isolated-question attention in v1.3 [R21][R22][R23] | hundreds of public datasets + curated additions; CE generalist full FT → LoRA domain stage → vision LoRA; 3-seed weight averaging; Flash KL distill from 27B; benchmark splits excluded in v1.3 generalist stage [R21] | API/OpenRouter price not in fetched primary post; v1.2 fast path 96 ms median, 19.8 req/s on GB200; card temperature 1.382 / 1.554 [R21][R22][R23] | exact data mix and counts, licensing/access state of every checkpoint, independence of vendor comparisons to Jev/Qwen |
| **Liquid AI d1-3B / d1-omni-600M** (hosted d1/d1-x) | Open d1 2026-10-07 [R24] | open weights on HF; hosted via OpenRouter/API; exact licence not printed on fetched blog/card | noul, choice, score; d1-3B text+images; omni text+images or 30 s audio; 32,768 / 16,384 context | d1-3B from LFM2.5-VL-3B (3.12B, SigLIP2 400M); omni 587M from LFM2.5-Encoder-350M bidirectional + vision/audio encoders; single forward pass, no output tokens [R24][R25][R26] | d1-3B weight-averaged base + seed/data-mixture fine-tunes, long inputs/option shuffling; omni staged text → audio → vision adapters; no full loss/data recipe [R24] | no hosted price on blog; local: 8 ms RTX 4090, 30 ms M5 Pro, 16 ms Jetson AGX Thor (d1-3B) [R24][R25] | licence text, training data and objective details, hosted model versions/pricing, calibration details beyond per-type temperatures |
| **Convai Innovations Laya** (classic 421M/322M; 0.5 engine/Vega) | classic checkpoints Sept 2026; 0.5/Vega announced later; preprint 2026-11-09 [R27][R28] | open weights + `laya` package Apache-2.0; Jev-compatible `laya-serve`; closed/continuous learning not in package | noul, choice, score; text/JSON; 0.5 adds image/audio/video and 73k context; classic 512/1024 tokens | ModernBERT-large 421M or mmBERT-base 322M bidirectional + decision head (2 layers, option-marker scorer, act/escalate head); each option scored at `[MASK]`; 0.5 uses frozen reader + 14–31M dynamical decision engine [R27][R28] | RLCD: REINFORCE with group-mean baseline, reward = log + spherical (and RPS for ordinal); multi-turn TD(λ); paper reports supervised baseline matches RL on single-step questions [R27][R28] | self-hosted; vendor 39.5 ms / 32.8 ms one question on T4; Apache-2.0 weights/package [R27] | data composition and sizes per checkpoint, licence details of 0.5/Vega line, independence of vendor benchmark table |
| **Fastino GLiDE** (0.4B/0.8B/2B/9B/27B; GLiDE v1.3) | 2026-09-30; open family 2026-11-05; v1.3 Dec 2026 [R29][R30] | Fastino API; open weights on HF per family post; exact licence not on fetched pages | noul, choice, score; text/JSON; images in recurrent-looped variants; 40k context; thinking tokens on uncertain cases | one forward pass per question; "adaptive thinking" allocates reasoning when uncertain; 27B/9B loop middle layer bands twice with shared weights; distilled reasoning-teacher distributions [R29][R30] | distillation from reasoning teachers (v1.2); recurrent depth; data composition not disclosed [R30] | hosted; v1.3 cost $142 per 1M tasks vs $780 v1.2 (vendor); local median 7–112 ms across family on RTX PRO 6000 [R30] | exact licence, full training data/recipe, independence of Decision Index claims, thinking-token cost accounting |
| **Microsoft Decision-1 / 1.1** | preview 2026-10-09; 1.1 GA later (search secondary) [R31] | Microsoft Foundry, OpenRouter, Vercel; closed hosted | yes/no, multiple choice, rating, rubric; text; fixed answer set | post-trained Qwen3.5-9B for single-pass decision scoring; no head/readout details [R31] | no objective, data or stage detail beyond "post-trained" [R31] | $0.042/M input, output free; vendor claims 2.5× faster than H2O-Lightning-4B v1.1 and 35× faster than GPT-6 Sol [R31] | architecture/readout, data, calibration method, independence of 36-benchmark comparison |

### Other systems seen in the public record (not verified in depth here)

The System One Bench repository lists, as of its latest rounds, an additional
set of hosted or open-weight systems: Perplexity Decider v1.2/Flash v1.2, Liquid
d1/d1-ultra/d1.1, Cloudflare Clef family, Upstage Solar Decide, Inception
Mercury Decide, Together Tev1 4B, Nace Drex v2/Max, Respan Span-02, Baseten
Mammoth/Elephant/Joey, ScaleDown Classify-1, Celeris-1, meraGPT Decider 1,
vLLM Semantic Router d3 edge/lite/nano, Jared Palmer Kev, Fastino GLiDE, plus
open community rebuilds (Laya, OpenJev variants, SemIf, djev, SmallJev, Certo,
Naluri, etc.) [R34]. Benchmark Heaven's JevBench similarly lists 90+ ranked
systems and a reranker class including Zerank-2, Qwen3-Reranker-4B, BGE
reranker-v2-m3, Mixedbread and GTE [R33]. These lists are evidence that the
category has many entrants; names and versions there are not independently
verified here, and a benchmark row is not a primary model card.

---
## 4. Representative systems in detail

### 4.1 TypeSafe Jev (Jev 1.13 / 1.14 / 1.16)

**Verified public facts.** TypeSafe AI released Jev in early access on
2026-09-15 as the first "System One Model", describing a typed decision model
whose outputs are defined in advance, with calibrated probabilities and parallel
sampling rather than sequential text generation [R1]. The docs list three
current model IDs — `jev-1.13.0`, `jev-1.14.0`, `jev-1.16.0` — with `jev-latest`
pointing to `jev-1.14.0` and `jev-preview` to `jev-1.16.0` on 2026-12-17;
`jev-1.16.0` launched 2026-12-16 as the first LTSafe model with a 24-month
lifespan (through at least 2026-12-16, 2028) and 12 months' retirement notice
[R2][R3]. All three use 64k per-request / 32k per-question context by default
and accept text, images and JSON state; an opt-in `TypeSafe-Danger-Zone-Long-Context`
header raises both limits to 262k [R2]. Jev 1.14 added the `Box` question type
and better multilingual support; 1.16 improves image and long-context handling
but keeps the question types [R2][R3].

The API is `POST /v1/systemone` with a `state` and a map of questions. `noul`
returns a yes probability only (no confidence field); `choice` returns the
selected option, the full normalized probability map, and confidence, with up to
255 options; `score` returns a probability-weighted level, per-level
probabilities, legend and confidence over 2–10 ordered levels; `box` returns
bounding edges for images [R2][R7]. TypeSafe publishes the exact confidence
formulas: `(p_max - 1/n)/(1 - 1/n)` for choice, and a spread-based formula for
score; noul has no separate confidence and the docs suggest `|2p - 1|` if a
common scale is needed [R7]. Questions in one request are evaluated in parallel
and independently; adding questions "barely changes" response time, though each
question still costs tokens [R4][R7].

Pricing is $0.042 per million input tokens with output tokens free; `jev-1.16.0`
has a 50% introductory rate of $0.021/M through 2026-12-31, and US-only
processing costs 1.1× [R2]. The launch post claims 70–500 ms end-to-end
response time, 40×–200× faster than frontier LLMs on System One-shaped queries,
and a workflow-eval comparison where Jev sits on the Pareto frontier in cost and
speed [R1]. TypeSafe itself notes that the public workflow evals use the average
of two frontier models (Astra and Fable) as reference, that the workloads were
written by its own capabilities team, and that the 193.6×/444.6× headline comes
from the most favourable of its published workflows [R1]. These are vendor
claims.

**Training and disclosure.** TypeSafe says Jev is trained with *Reinforcement
Learning for Calibrated Decisions* (RLCD), a post-training method that optimises
calibrated probabilities rather than human preference (RLHF) or verifiable
answers (RLVR) [R1][R5]. It says "new model architecture", "parallel sampler",
and "starts from a pretrained language model", but publishes no architecture
paper, parameter count, attention mask, readout design, training corpus, reward
construction, or calibration procedure [R1][R2][R5]. The docs state that Jev is
not fine-tuned or LoRA-adapted per customer; all accounts use the same weights
and domain adaptation happens through state, instructions and criteria [R2]. The
jaggedness page lists concrete known weaknesses: literal reading, unreliable
counting/math/date comparisons, indirection, large irrelevant states ("context
rot"), adversarial content, contradictory instructions, choice option-order
bias leaning to the first option, and generation [R6].

**Independent and third-party evidence.** The most substantial public evaluation
is Deußer et al., arXiv:2609.37647 v2 (submitted 2026-09-29, revised
2026-10-29), which evaluates `jev-1.13.0` zero-shot on 37 datasets spanning
classification, routing, NLI, reading comprehension, commonsense, moderation,
legal clause analysis and rubric scoring, with one frozen template per dataset
and full evaluation splits [R9]. It sent 346,009 requests (217.9M input tokens,
630 tokens/request) for US$9.15 total, mean client-side latency 0.36 s per
request at 32 concurrency [R9]. Headline results: Jev reaches 95–99% on IMDB,
SST-2, HellaSwag and ARC; beats Qwen3.8-27B on 27 of 37 datasets (none of Qwen's
nine leads outside bootstrap intervals) and Gemma-4-E4B on all 37; pooled choice
ECE 0.028 (per-dataset median 0.028, unweighted mean 0.061) [R9]. Noul
probabilities rank well but are slightly under-confident and poorly placed at a
fixed 0.5 threshold (ECE 0.052; positives often below 0.5); tuning thresholds on
training data raised UNFAIR-ToS micro-F1 from 0.50 to 0.75 [R9]. Jev scored
higher on calculation-heavy MMLU questions than other MMLU questions, which the
authors flag as an unexplained anomaly consistent with possible training
exposure; they cannot rule out memorized question-answer pairs [R9]. Option
rotation left accuracy unchanged and withholding the question dropped it to
near chance [R9]. Sequential-decision experiments showed Jev completed 35% of
ALFWorld unseen tasks, 42% of 90 TextWorld games and 21% of BabyAI-Text
missions, below Qwen on ALFWorld/TextWorld (54.5%/51.1%) but similar on the
others [R9].

**Unknowns.** Backbone and parameter count; architecture and readout; whether
all question types share one head; the RLCD loss, reward and exploration
procedure; training data and contamination status; calibration fitting;
production service topology (the Krino high-K probe notes that a 0.1 s endpoint
is faster than one reasonable 4B forward, so endpoint latency may include a
smaller/distilled model and server-side caching or retrieval; the probe cannot
prove the internal architecture) [K5].

---

### 4.2 OpenAI GPT-6 Luna Decisions (`gpt-6-luna`)

**Verified public facts.** OpenAI announced the Decisions API at DevDay 2026 on
2026-09-29 as a limited preview, moved to public beta in early October, and
announced general availability in an OpenAI post whose fetched page carries no
date; secondary coverage dates GA to 2026-10-22 [R10][R12]. The endpoint is
`POST /v1/decisions` and `gpt-6-luna` is the only supported model [R11]. It
accepts text, images (base64/data URL or HTTP/HTTPS URL), native JSON via an
`input_json` content part, and ordered conversation/tool history; files, audio
and item references are not supported [R11]. Questions are `predicate` (a
probability that a condition is true), `choice` (one of supplied values with
probabilities and confidence), or `score` (2–10 ordered levels; probability-
weighted average of 0-based indices, plus probabilities and confidence) [R11].
A request supports 1–400 questions, shared input is billed once, and
question-specific images are allowed in instructions [R10][R11]. Responses can
include a `refusal` answer type [R11].

Pricing is $0.10 per million uncached input tokens, $0.01 per million cached
input tokens, with no output-token charge; prompt caching requires a 1,024-token
reusable prefix, can be explicit or implicit, and cached/write counts appear in
usage [R10][R11]. OpenAI positions the API as "up to 10× faster than GPT-6 Luna
through the Responses API" [R10]. It supports Zero Data Retention and HIPAA for
eligible customers and US/EU regional processing; the API also integrates with
GPT-Live for voice-triggered decisions [R10][R11]. OpenAI cites customer
anecdotes (Box ~5× faster route selection on 30 cases; Datadog 40× faster p95
than available frontier models; Ramp 4× faster/30% cheaper than GPT-6 Luna;
Sierra under 280 ms p95, ~3× faster and 90% lower cost) [R10]. These are
vendor/customer claims, not independently verified.

**Architecture, readout and training.** OpenAI says the Decisions API is "built
with GPT-6 Luna" and focuses Luna's intelligence on questions with bounded
answers [R10]. GPT-6 Luna is described in OpenAI's model announcement as an
efficient GPT-6 tier trained with similar methods to GPT-6 Astra [R12]. No
decision-specific architecture, head, attention mask, training objective, data
composition or post-training stage is disclosed for the Decisions path
[R10][R11][R12]. In particular, whether it reuses the GPT-6 Luna model with a
different inference head, a fine-tuned copy, or a separate decision model is not
publicly stated. This is a key difference from the open-weight systems below.

**Benchmarks.** System One Bench includes GPT-6 Luna Decisions on OpenRouter's
Decisions API [R34]; Artificial Analysis includes it in its Decision Index v2.1
population [R35]. A search-result snippet from an Artificial Analysis model page
reports a score of 60 (accessed 2026-12-17), but the page was not fetched
directly and is treated here as secondary/unverified.

**Unknowns.** Model delta from GPT-6 Luna, architecture/readout, training
objective/data, calibration method, latency distribution, and independence of
customer claims.

---

### 4.3 Google Gemini Decision 1 and Gemini Decision 2

**Verified public facts.** Google introduced the Gemini Decisions API on
2026-11-11 with `gemini-decision-1`, then released `gemini-decision-2` on
2026-12-15 [R13][R14]. Both are closed, hosted models accessed through the
Gemini API / AI Studio and, in Preview, the Gemini platform on Google Cloud
[R13][R15][R16]. The API evaluates 1–1,000 typed questions over shared input in
one prefill pass and returns calibrated probabilities with zero output tokens
[R13][R16]. Question types are noul (yes/no probability plus confidence),
choice (2–255 options, winner + normalized probabilities + confidence), and
score (2–255 ordered rubric levels, expected level + per-level probabilities +
spread-aware confidence) [R13][R15][R16]. Gemini Decision 1 supported up to 256K
tokens and text/image/audio/video/PDF input; Decision 2 raises the input limit
to 262,144 tokens, extends noul to the full 0–1 range, and uses spread-aware
confidence for score [R13][R14][R15]. Decision 2's model card lists text,
image, video, audio and PDF input, 1,000 questions/request, and no text
generation, thinking, tools, caching, batch API, code execution, structured
outputs, or grounding [R15].

Pricing is $0.10 per million input tokens with $0 output tokens; Google AI
Studio has a no-cost prototyping tier and shared input is billed once per
request [R13][R14][R15]. Google's launch post reports 150–250 ms end-to-end
latency and 50–100 ms model compute for Decision 1, nearly flat from 1 to 100
questions and up to 16K context, and about 5× cheaper than Gemini 3.5 Flash-Lite
on its shared suite [R13]. The Decision 2 post says latency falls to 120–170 ms,
that 30 billion decisions have been scored through the API since launch, and
that Decision 2 "ties for the top spot" on the Artificial Analysis Decision
Index with a score of 79 [R14]. Those are vendor claims. Google also gives
production use examples (YouTube content quality, Shopping offer selection,
Gemini Notebook routing, Stitch, CC emoji selection, Google Search MCP tool
safety) [R13][R14].

**Architecture, readout and training.** Google describes Decisions as a
single-pass, prefill-only endpoint on Gemini's native multimodal architecture;
it scores candidate options without decoding tokens [R13][R14]. It does not
publish the backbone, parameter count, head design, training objective, data
composition, training stages, or calibration fitting procedure. The Cloud
overview adds operational facts: choice option keys are sorted in UTF-8
alphabetical order before evaluation; noul is unclipped in `(0,1)` except for
floating-point saturation; confidence conventions differ by model and question
type; inputs are treated as untrusted; and the Preview has no single-region
endpoints, data residency commitment, CMEK, ITAR/IL5, context caching, batch,
or Provisioned Throughput [R16]. In Preview, derived image/audio tokens may be
cached in memory for up to 24 hours and processed multimodal copies on the `eu`
and `global` endpoints before 2026-12-16 could be cached on disk up to 28 days;
Google says to achieve zero data retention do not use multimodal inputs [R16].

**Benchmarks and unknowns.** Google reports Decision 2's advantages on
multi-step reasoning, 256K long context, rubric scoring, multilingual and
multimodal tasks, and ties to AA Decision Index score 79 [R14]; these are
vendor-run. System One Bench lists Gemini Decision 1 as run through a translated
request body on Google's API and Gemini Decision 2 on OpenRouter [R34]. The
undisclosed core remains architecture headings, training recipe/data, and
independent reproduction.

---

### 4.4 Cloudflare Clef, Clef-flash, Clef-omni and Clef-2

**Verified public facts.** Cloudflare released Clef and Clef-flash on
2026-10-01 and published open weights on Hugging Face under Apache-2.0; it
hosts them on Workers AI and exposes a Jev/SystemOne-compatible API [R17][R19].
On 2026-10-09 it added Clef-omni with audio and video input, reduced
Clef-flash pricing, and sped up Clef serving [R18]. A `Cloudflare/clef-2` model
card appeared with weights updated in December 2026; no corresponding Cloudflare
blog post was found in the primary blog search on 2026-12-17, so Clef-2 training
details and launch date are partly secondary [R20].

Clef is a 27B model built on `Qwen/Qwen3.8-27B` with its vision encoder;
Clef-flash is built on `Qwen/Qwen3.5-9B`; Clef-omni is built on
`Qwen3-Omni-30B-A3B-Instruct` MoE and discards the speech-output components;
Clef-2's card names `Qwen/Qwen4-35B-A3B` in BF16 including its vision encoder
[R17][R18][R19][R20]. All use a joint schema head that reads backbone hidden
states, routes evidence from state to each question, and scores all allowed
options; inference is prefill-only/non-autoregressive, with a softmax per
question [R17][R18][R19][R20]. Clef supports text, JSON, images and video
frames; Clef-omni adds audio and video; HTTP API accepts Jev/SystemOne bodies
[R17][R18][R19].

Cloudflare discloses more training detail than the other vendors: it froze the
Qwen backbone and trained rank-256 LoRA adapters plus the routing head; post-
training used label-smoothed cross-entropy for valid schema outputs plus a
Brier loss for calibration; it used internal synthetic datasets that permute
field orders, prompts and schema structures; RLCD is a secondary objective with
partial credit for adjacent ordinal choices, full credit for exact records and a
reference penalty against distribution shift [R17]. Clef-omni used the same
freeze-backbone + LoRA + label-smoothed CE + Brier approach [R18]. Clef-flash's
weights were trained for 256k context, but the hosted version was reduced to 24k
to offer $0.038/M input tokens; Clef is $0.24/M and Clef-omni $0.15/M
[R17][R18]. Hosted latencies claimed by Cloudflare were median 209.3 ms for
Clef, 38.8 ms for Clef-flash, ~130 ms for Clef-omni text, ~150 ms for images,
and ~1.5 s for a 21-second audio/video clip; after serving optimization, Clef
was 152 ms at ~800 tokens and 1,635 ms at ~16k tokens [R17][R18]. Cloudflare
also reports model-vs-model benchmark tables from the Decision Index 0.2.1 and
TypeSafe workflow evals, where Clef-family rows are its own internal runs, not
independent reruns [R17][R19].

**Benchmarks and unknowns.** The Clef HF card publishes a 39-row Decision Index
0.2.1 table comparing Clef, Clef-flash, Jev, DiffusionGemma Jev, Kev-9B and Laya
[R19]. Clef-2's card publishes an internal Decision Index table and workflow
evals [R20]. These are useful but are vendor-run or HF-card tables; the
benchmark version and implementation matter. Unknowns: exact synthetic data
composition and size, full RLCD reward, Clef-2 training recipe and blog status,
independence of tables, and whether Clef-2 is a hosted product or only a weight
release at this date.

---

### 4.5 Perplexity Decider v1.x and Decider Flash

**Verified public facts.** Perplexity released the Decider family inspired by
Jev; its 2026-11-12 post covers Decider v1.3 and Decider Flash v1.3 as
successors to v1, v1.1, v1.2 and Flash v1.2 [R21]. Both v1.3 models are on
Hugging Face under Apache license, through OpenRouter and the Perplexity
Decisions API [R21]. The earlier `pplx-decider-v1.2` card is a 27B model on
Qwen3.8-27B; the model card says the repository is private/requires an HF token,
whereas the v1.3 blog says the v1.3 weights are available under Apache [R21]
[R22]. The v1.2 and Flash v1.2 cards describe a joint request format that puts
the state and every question in one sequence with a `<|fim_suffix|>` marker per
question, a separate readout head (`[255, 5120]` for 27B; `[255, 2560]` for
Flash), non-causal full attention in full-attention layers, native linear-
attention layers staying causal, 1–255 options, 2–255 score levels (v1.2), and
fitted temperatures of 1.382 (27B) and 1.554 (Flash) [R22][R23]. Images up to
1.6 MP are supported; max sequence is 262,144 tokens but training used up to
about 32k [R22][R23]. The v1.3 post changes attention to *isolated questions*
(state attends to all questions; each question attends only to state and itself)
and adds `locate`, a span-extraction path with a separate `<|locate|>` token,
span head, InfoNCE-style loss and unmerged LoRA adapters [R21].

Training in v1.3 proceeds in three stages for both sizes: generalist
full-fine-tuning with cross-entropy on large public corpora (excluding benchmark
training splits), a fine-grained LoRA stage for targeted domains, and a
vision-specific LoRA stage merged with controlled weight; two text stages use
weight averaging across three seeds [R21]. The larger 27B model is a Qwen3.8-27B
backbone; the 4B Flash model is distilled from the 27B teacher by KL divergence
on training requests (the card says the student learns the teacher's full
probability distribution) [R21][R23]. The v1.3 post says data come from hundreds
of public datasets spanning sentiment, NLI, intent, entity matching, moderation,
fact-checking, ratings and other tasks, plus curated additions; training samples
that could overlap evaluations are removed, and bias audits/removals are run
[R21]. The v1.2 card explicitly included official benchmark training splits
(decontaminated against test sets) to make Decision Index comparisons fair, and
notes tasksource as a major data source [R22]; the v1.3 post says the
generalist stage excludes benchmark training splits [R21]. Both statements are
recorded because the recipe changed between versions.

**Benchmarks and claims.** The v1.2 card reports Decision Index 0.3 public
scores: 68.09 overall for joint requests (67.75 one-question-per-request), and
58.88 / 60.05 for Flash v1.2; vision 77.43 and 72.53 [R22][R23]. The v1.3 post
reports an internal 200+ task suite, a 63-task query-classification suite where
v1.3 reached 91.6% mean accuracy, a 72-task retrieval suite where v1.3 reached
83.99 mean nDCG@10 (vendor compares +1.81 over Qwen3-Reranker-8B and +2.24 over
Jev 1.14), multilingual 88.16% over eight languages (Jev 1.14 85.41%), label-
sensitivity flip rate 0.27% vs 2.69–4.84% for Jev 1.14 under option reorder /
label reassignment, and a real-traffic sample of 1M deduplicated requests /
2.3M questions where v1.3 agreed with frontier LLM judges at 93.98% vs 93.35%
for Jev 1.14 [R21]. These are Perplexity-run comparisons, not independent
replications. Perplexity also reports internal production uses (security-rule
mining, RL-rollout monitoring, page-quality filtering) [R21].

The v1.2 card notes two important operational facts: grouping questions changes
scores (sometimes helps multi-label facets, sometimes hurts independent candidate
reranking by up to 15 points in the Flash model), and probabilities are
over-confident on held-out decision datasets (ECE about 0.05) despite
temperature fitting [R22][R23]. This is directly relevant to Krino's
calibration and grouped-vs-independent question design.

**Unknowns.** Exact data mixture and counts; full training hyperparameters;
whether every v1.3 checkpoint is publicly downloadable without gating; hosted
pricing; independence of comparisons; data and licence status of tasksource and
other public datasets.

---

### 4.6 Liquid AI d1 (open d1-3B, d1-omni-600M, hosted d1 family)

**Verified public facts.** Liquid AI released `d1-3B` and `d1-omni-600M` on
2026-10-07 as open-weight models in its d1 decision family [R24]. `d1-3B` is a
3.12B model built from `LFM2.5-VL-3B` (decoder-only VLM, 3.1B, SigLIP2 400M
vision encoder, 32,768 context, 128k vocab), accepting text and images;
`d1-omni-600M` is a 587M model built from the bidirectional
`LFM2.5-Encoder-350M` with a 94M vision encoder and 112M audio encoder,
accepting text+image or text+audio, with 16,384 context [R24][R25][R26]. Both
return typed answers in a single forward pass with zero output tokens; question
types follow the Decision Index schema (`noul`, `choice`, `score`), with
per-type temperatures stored in config for text answers on d1-omni [R25][R26].

Training disclosure: d1-3B started by averaging weights of LFM2.5-2.6B and the
text backbone of LFM2.5-VL-3B, then fine-tuned checkpoints with different seeds
and data mixtures and merged them; training on long inputs, shuffling answer
options, and fixing shortcuts in data mattered more than advanced techniques
[R24]. d1-omni-600M was first fine-tuned on decision tasks, then had audio and
vision added in stages (FastConformer audio encoder + adapter; SigLIP2 vision
encoder + adapter + LoRA on backbone, frozen vision encoder), followed by full
fine-tuning, LoRA merge and weight averaging [R24]. No loss function, full data
composition, or RL detail is disclosed on the fetched pages. The blog says
"open-weight — download, fine-tune, and deploy without restrictions", but the
exact licence text is not shown on the fetched blog or model cards [R24][R25].
Unknown: licence identifier.

**Benchmarks, latency and cost.** The models report Decision Index 0.2.1 public
scores 48.57 (d1-3B) and 15.95 (d1-omni-600M), and seven text-benchmark means
82.9 and 78.4; vision mean 74.1 vs base LFM2.5-VL-3B 73.9 on 11 public image
benchmarks [R24][R25][R26]. Latency: d1-3B 8 ms on RTX 4090, 9 ms on MI325X,
16 ms on Jetson AGX Thor, 26 ms on Jetson AGX Orin, 30 ms on Apple M5 Pro for
one question; 64 packed states run at 475/s on RTX 4090 and 1,106/s on MI325X
[R24][R25]. Hosted d1/d1-ultra/d1.1 are listed on OpenRouter's Decisions API
gateway; their hosted pricing and latest version details were not fetched in
this pass [R32][R34]. The model card warns that audio capabilities were trained
on English speaker–assistant requests and clips are cut at 30 s [R26].

**Unknowns.** Exact licence, training data and objective, hosted pricing and
current versions, calibration details, and whether d1-3B's "Decision Index
0.2.1" score is directly comparable to other vendors' public-split runs.

---

### 4.7 Convai Innovations Laya (classic checkpoints and 0.5/Vega)

**Verified public facts.** Laya is an open family of decision models from Convai
Innovations, released as Apache-2.0 weights and Python package; the classic
family ships ModernBERT-large 421M (English), mmBERT-base 322M (multilingual),
and a typed-decisions fine-tune [R27]. The model card and the preprint "From
Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated
Probabilities" (submitted 2026-11-05, posted 2026-11-09; not peer-reviewed)
describe the architecture and training [R27][R28]. Classic Laya is a
bidirectional encoder (ModernBERT-large fully fine-tuned) plus a decision head
trained from scratch: 2 transformer layers, an option-marker scorer, and an
act/escalate head; total 421M. Each option is scored at its own `[MASK]` token
and softmaxed over the question's options; all questions in a call are answered
in one forward pass; context 512 tokens (head_max_len 192) for English, 1024
(256) for multilingual [R27]. The 0.5 engine ("Vega") instead freezes an LLM
reader (0.8B–27B) and trains a 14–31M dynamical decision engine on hidden
states; it reads images, audio and video, takes 73k tokens, and adds abstain /
prediction-set / unbound reporting [R27][R28].

**Training objective and data.** Laya's training is the most explicit RLCD
recipe in the public record: the policy outputs a distribution over options;
exploration adds zero-mean Gaussian noise to logits; the reward is a strictly
proper scoring rule (log + spherical, plus ranked probability score for ordinal
questions); expected reward is maximised only by reporting honest probabilities;
updates use REINFORCE with a group-mean baseline (GRPO-style); multi-turn uses
TD(λ=1.0) over prefix slices [R27]. The author's preprint reports an ablation
where a supervised baseline matches the RL objective on single-step questions,
which is important: RLCD is not automatically superior to supervised training on
single-turn decisions [R28]. Data composition for the classic checkpoints is not
fully disclosed on the card; the card cites 14 decision templates / 31 questions
for the continuous-learning demo, not the main training corpus [R27]. The
preprint is a preprint, not peer-reviewed.

**Benchmarks and known limits.** The card reports T4 latency 39.5 ms/32.8 ms
for one question and 103–332 questions/s batched on one T4; it reports
third-party published Jev latency of 236–276 ms p50 and says Laya answers about
6–8× faster, but explicitly says its Jev figures are third-party published and
never measured by Laya [R27]. The card's own caveats are unusually useful:
base checkpoints are near chance on typed-decisions zero-shot (0.362 vs 0.461
majority-class), fine-tuning is what reaches 0.766; high-cardinality choice
collapses at 77 options because the fixed `head_max_len` leaves ~3–4 tokens per
label (Banking77 0.425 vs Jev 0.870); score is the weakest primitive (SST-5
0.372); noul can follow its option labels rather than the state; `action.
act_probability` is not yet usable (AUROC 0.30); raw ECE is high (0.466) until
temperature fitted per (question type, option count) to 0.081; English-only on
the root checkpoint [R27]. These are vendor-reported diagnostics, but they
match the general pattern in the rest of the landscape.

**Unknowns.** Full pretraining/fine-tuning corpus, licence details for 0.5/Vega
assets, peer review, and independence of vendor benchmark numbers.

---

### 4.8 Fastino GLiDE and the thinking-decision variant

**Verified public facts.** Fastino launched GLiDE ("Generalized Lightweight
Decision Engine") on 2026-09-30 as a hosted "thinking decision model" with a
System One-compatible API [R29]. It first produces a fast probability
distribution, then allocates additional reasoning when the leading result is
uncertain and incorporates that reasoning into final probabilities; thinking
tokens share a 40k context and are reported as output tokens [R29]. It supports
choice, noul and score questions; oversized requests are rejected rather than
truncated; the hosted endpoint is `api.fastino.ai/v1/systemone` [R29]. On
2026-11-05 Fastino released five open-weight GLiDE sizes (0.4B, 0.8B, 2B, 9B,
27B) sharing the System One schema; 27B and 9B use recurrent depth (a band of
middle layers runs twice with shared weights), and v1.2 distilled reasoning
teachers' answer distributions into a model that writes nothing [R30]. The
December 2026 update says GLiDE v1.3 ranks #1 of 31 on Artificial Analysis
Decision Index v2.1 with score 79 and cost $142 per 1M tasks vs $780 for v1.2
(vendor claim) [R30].

**Benchmarks and unknowns.** At launch Fastino claimed Decision Index 0.2.1
64.81 vs Jev's published 57.91, and said it had not been added to the public
leaderboard (submissions to 0.2.1 paused) [R29]. The family post reports
official Hugging Face Decision Index 0.4.1 Full scores from 33.84 (0.4B) to
73.37 (27B), with median latency 7–112 ms and memory 0.8–52 GB on one RTX PRO
6000 [R30]. Those are vendor-run/published snapshots. Data composition, exact
loss, licence identifier for the weights, and independence of index scores are
undisclosed on the fetched pages.

---

### 4.9 Microsoft Decision-1 / Decision-1.1

**Verified public facts.** Microsoft introduced `Microsoft-Decision-1` on
2026-10-09 in Microsoft Foundry and OpenRouter; an editor's note says
Decision-1.1 is now generally available in Foundry, OpenRouter and Vercel
[R31]. It is built by post-training `Qwen3.5-9B` for fast single-pass decision
scoring, and supports yes/no, multiple choice, rating, and rubric-based grading
of responses/agent actions [R31]. It returns a calibrated probability for each
option; pricing is $0.042/M input with free output tokens [R31]. Microsoft
claims it achieved the highest accuracy in its 36-benchmark, ~150k-question
comparison (kept blind from training), was 2.5× faster than H2O-Lightning-4B
v1.1 and 35× faster than GPT-6 Sol, changed decisions on 1.3% of eight
perturbation types (zero flips for paraphrased descriptions and reversed/shuffled
options), and passed safety tests on 5,250 requests across 11 benchmarks [R31].
These are vendor claims; the appendix's benchmarked-model list includes
Quyet-1.0-Large, Surogate Rune 26B-A4B, GPT-6 Luna Decisions, deck-31B,
H2O-Lightning-4B and Strands-Decider 2B [R31].

**Unknowns.** Training objective/data, head/readout, calibration method,
parameter count beyond the base model, release licence (hosted only; no open
weights stated), and independence of the 36-benchmark comparison.

---

### 4.10 OpenRouter Decisions API as a gateway

OpenRouter documents `POST /api/v1/decisions` as a gateway for specialised
System One decision models (it names TypeSafe Jev, Cloudflare Clef, Inception
Mercury Decide and Liquid D1) [R32]. The request carries state and typed
questions; the docs list `noul`/`predicate`, `choice`, `score`, `box`, and
extracted-value questions (`extract_*`, `multi_extract_*`), with model discovery
through `output_modalities=decisions` and `input_modalities=image` [R32].
Billing depends on the provider: many endpoints bill mostly for input tokens
with zero/minimal output, some use per-request or standard token pricing, and
the response reports exact credits charged [R32]. This gateway matters for the
landscape because it standardises transport across vendors while leaving
probabilities, calibration, and question semantics provider-specific. A model
listed on the gateway is not thereby verified to implement the same readout or
calibration as another provider's row.

---
## 5. Adjacent categories: routing, reranking, reward/scoring, and yes/no guardrails

These are not all "decision models" in the 2026 System One sense, but they
compete for the same jobs and supply design lessons. Each entry states the
disclosed architecture/readout, training objective, data and stages, benchmark,
cost/licence and unknowns where the primary source provides them.

### 5.1 Routing and model-selector systems

| system / owner / date | API and task | architecture / readout | training objective, data, stages | benchmark / cost / licence | unknowns |
|---|---|---|---|---|---|
| **RouteLLM** — LMSYS / UC Berkeley + Anyscale; arXiv 2024-06-26 (v4 2025-02-23) [R38] | OpenAI-compatible server/client; model field `router-<name>-<threshold>`; routes a prompt strong vs weak | four router types: matrix factorisation (`mf`), similarity-weighted Elo (`sw_ranking`), BERT classifier, causal-LLM classifier; output is strong-model win-rate score; `mf`/`sw_ranking` need OpenAI embeddings | predicts human preference/win rate; 80k Chatbot Arena battles clustered into 10 model tiers (5k validation), plus GPT-4-judge preference augmentation from Nectar and ~1.5k MMLU validation labels; single training stage | MT Bench CPT(50%) 8.8 = 95% of GPT-4's 9.3; MMLU 75 = 92% of 81; GSM8K 75 = 87% of 86; paper claims >2× cost reduction, GitHub up to 85%; repo Apache-2.0; HF router weight licence not checked | latency overhead values; HF weight licences; current maintenance |
| **Arch-Router-1.5B** — Katanemo Labs; HF 2025-05-30, arXiv 2025-06-19 [R39] | prompt carries `<routes>` JSON and `<conversation>`; model generates `{"route": ...}`; works on Qwen2.5-1.5B-Instruct | 1.5B causal LM; generative JSON route identifier, not a classifier head | SFT cross-entropy on 43k route samples (90/10 split); policies from Morningstar/MMLU/API docs, conversations synthesised and LLM-validated; augmentation injects irrelevance, modifies policies and mixes scenarios; full-parameter bf16 on one A100, ≤4 epochs | Turn 93.17%, Span 94.98%, Conversation 88.48%; paper claims +7.71% average over proprietary comparison models and >28× faster than closest competitor; open weights under custom `katanemo-research` licence (not OSI) | exact latency/cost table; full licence terms |
| **NotDiamond** — commercial; docs updated 2026-05/06 [R40] | `POST /v2/modelRouter/modelSelect` with messages, provider list, `tradeoff` (cost/latency), `cost_quality_tradeoff` 0–10, metric, session; custom router training endpoint; returns provider choice, not response | not disclosed; described as a meta-model / Pareto optimisation over quality, cost, latency | pre-trained router trained on unnamed cross-domain data; custom router trained from user-supplied inputs + candidate responses + numeric scores (15 samples min, 10k max); stages undisclosed | no primary public benchmark table; homepage claims 5%+ accuracy, 50%+ cost savings; proprietary hosted API | architecture, objective, data, versioning, benchmark methodology, pricing |
| **Martian** — commercial; docs fetched 2026-12-17 [R41] | current docs list Gateway (200+ models; caller explicitly names model), ARES (agent eval/RL), K-Steering (activation steering); no automatic router documented in current primary pages | Gateway is a model catalog pass-through, not an automatic router; router internals not documented | not documented | no router benchmarks on fetched docs; ARES and K-Steering are open source, licence not verified | historical router claims are unverified; whether a partner-only router exists |
| **OpenRouter Auto Router / Jev Router** — OpenRouter; docs fetched 2026-12-17 [R42][R32] | `model: openrouter/auto` (also auto-code, auto-beta); plugins `allowed_models`/`excluded_models`/`cost_tier`; returns serving model; separate `typesafe/jev-router` | Auto Router narrows by guardrails/capabilities, then "a fast decision model rates eleven aspects of the request in one call", then a policy weighs rating, live prices, cache status and benchmarks to choose model and reasoning effort; session stickiness; Jev Router uses Jev for task/difficulty/benefit | decision-model identity, data, objective and training not disclosed | no extra router fee beyond selected model; pricing/billing varies for Decisions API; proprietary service; no values fetched from routing benchmark page | which decision model; latency overhead; benchmark values; how much usage/market data informs policy |
| **vLLM Semantic Router d3 / Vela 3.0** — vLLM Semantic Router / Semantic Router Labs; d3 2026-10-10/11, Vela 2026-10-26, router v0.5 2026-12-02 [R43] | open `POST /v1/systemone` in vLLM/vLLM-SR and `model.system_one(...)`; choice/noul/score, d3-turbo/ultra add box/track; text, images, videos; Jev-compatible | d3: ~26.09B total incl. 0.46B vision encoder; Qwen3.5-family hybrid decoder (HF card says Qwen3.8-27B — discrepancy) + small FP32 readout over options at last prompt token; bidirectional, one forward per question; Vela: UltraBERT/distilled family 0.3B–27B | d3 training objective/data/stages not published; Vela distilled from d3's 1.31M-row soft-label decision mixture plus public train splits, synthetic tasks and teacher-panel breadth pools, seed soup and per-task LoRA; d3 trained on AMD MI325X | d3 Jev Decision Index 0.3.2 text 66.3 (#1 of 149) and vision 71.3 (#1 of 33), vendor/internal; 54.4 ms median text on one MI325X; Apache-2.0 weights (Vela vision MIT) | d3 recipe/data; Qwen3.5 vs Qwen3.8 naming; independence of index ranks |
| **NVIDIA NeMo Switchyard** — NVIDIA; pre-1.0, PyPI 0.4.0 [R44] | Agent Router / LiteLLM / NeMo Relay / OpenRouter; stage, execution, task, composite, plan/execute, escalation, advisor and prefill routing; can call decision models as judges | hybrid deterministic stage router + optional LLM classifier or decision-model judge; `Step::CallDecision` returns typed probabilities | no single fixed model; stage routing requires no training; prompt routing uses prompted judge; prefill routing trains a classifier on own eval data; composite combines | Apache-2.0; Terminal-Bench 2.1 (vendor docs): Stage 79.03% at $109.81, LLM classifier 79.40% at $109.04, Jev replay 82.02% at ≈$92.12, Opus 4.8 only 77.15% at $148.83; docs drift between versions | per-request overhead; classifier sizes; pre-1.0 readiness |
| **Microsoft Foundry model router** — Microsoft; GA version `2025-11-18`, docs updated 2026-12-03 [R45] | Responses/Chat Completions/Messages APIs; modes Balanced, Quality, Cost; pool of 45 models, 32 regions; session affinity/failover | purpose-built ML model, explicitly "not a large language model"; ranks eligible models by prompt difficulty/complexity, reasoning need, task type; text-only for routing (images ignored) | trained on billions of interactions across QA, code, math, summarization, conversation and agentic workflows; objective/stages undisclosed | no benchmark values published; routing fee per 1M input tokens plus selected model usage; proprietary | model size/architecture, objective, quality-band estimation, fee amount |
| **Academic routers** — RouterDC (2024-09-30), GraphRouter (2024-10-04, ICLR 2025), EmbedLLM (2024-10-03) [R46] | research routers selecting among off-the-shelf LLMs; no hosted API | RouterDC: encoder + LLM embeddings with dual contrastive loss; GraphRouter: heterogeneous task-query-LLM graph with edge prediction for effect/cost; EmbedLLM: compact LLM embeddings | RouterDC single training run on query-answer pairs; GraphRouter inductive graph; EmbedLLM encoder-decoder representation learning; code open, weights not verified | RouterDC +2.76% in-distribution/+1.90% OOD; GraphRouter ≥12.3% over existing routers; EmbedLLM reports accuracy/latency gains without numeric values in abstract; code open, licences not checked | full data lists, latency, weight releases |

**Reading.** Routers and decision models overlap but are not identical. A router
typically consumes one request and returns a *model or tool choice*, often
trained on preference or outcome labels; a decision model returns a *probability
distribution over a request-time schema*. The 2026 trend is convergence:
OpenRouter's Auto Router and Jev Router explicitly call a decision model as the
scoring stage, NVIDIA Switchyard can call Jev or Mercury Decide as a judge, and
vLLM-SR ships a full decision-model family (d3/Vela) inside a router project.

---

### 5.2 Reranking and ranking models

Rerankers are the closest adjacent family to yes/no decision models: they take a
query and candidate documents and return relevance scores/orderings. Several
use an explicit yes/no readout or a decoder backbone that a decision-model
builder would recognise, but their schema is narrow (query–document) and most
are not trained for arbitrary question types or calibrated choice sets.

| model / owner / release | API and task | architecture / readout | objective, data, stages | benchmark / cost / licence | unknowns |
|---|---|---|---|---|---|
| **Qwen3-Reranker 0.6B/4B/8B** — Qwen (Alibaba Tongyi); Jun 2025 [R59] | open weights; Transformers/SentenceTransformers/vLLM; Model Studio `qwen3-rerank`: 500 docs/request, 4K tokens/item, 120K/request; 100+ languages | decoder-only dense Qwen3 (4B = 4.02B params); pointwise query–document pair in chat template; score = normalized `P("yes")` vs `P("no")`; instruction-aware prompt | SFT `-log p(label|prompt)` with yes/no labels; synthetic pairs from Qwen3-32B; paper reports ~150M weak-supervision pairs overall and ~12M high-quality pairs for embedding SFT (reranker-specific count not clearly exposed); slerp model merge; reranker skips embedding first stage | vendor (top-100 from Qwen3-Embedding-0.6B): 4B MTEB-R 69.76, CMTEB-R 75.94, MMTEB-R 72.74, MLDR 69.97, MTEB-Code 81.20, FollowIR 14.84; 8B 69.02/77.45/72.94/70.19/81.22/8.05; 0.6B 65.80/71.31/66.36/67.28/73.42/5.41; API $0.10/M intl, $0.069/M Beijing; Apache-2.0; 32K open context (hosted 4K/item) | exact reranker SFT data/compute; whether hosted model is exact 4B/8B; latency |
| **Cohere Rerank 5 Pro/Fast** — Cohere; 2026-10-21 (Rerank 4.0 2025-12-11; 3.5 2024-12-02) [R60] | `POST /v2/rerank`; query + documents (text or YAML/JSON strings), `top_n`, optional `relevant_spans` (Context Focus); 32K context, 100+ languages | cross-encoder jointly processes query/candidates (Rerank 4 description); Rerank 5 architecture/params/readout not restated; returns calibrated `relevance_score` interpreted as probability document is useful (0.50 Pro / 0.45 Fast is "more likely useful than not") | objective, stages, data undisclosed; Rerank 4 mentioned "Self Learning" customization without more annotations; Rerank 5 pages do not mention Self Learning | vendor RCP-nDCG@10: BRIGHT Pro 82.2 (+5.8 vs Voyage Rerank 3, +12.4 vs Rerank 4 Pro); claims leads on 39/46 composite datasets; calibration ECE 0.058 Pro/Fast vs 0.384 Rerank 4 Pro, 0.234 Voyage 3; $0.05/M Pro, $0.02/M Fast; Fast ~187 1k-token docs/s on one A100, 2.9× Pro; proprietary API only | params, architecture/readout, training/data, exact headline values beyond BRIGHT, Self Learning status, latency |
| **Jina Reranker v3.5** — Jina AI / Elastic; model page 2026-07-27, blog 2026-08-03 (v3 2025-10-03; m0 multimodal 2025-04-08) [R61] | `POST /v1/rerank` listwise; query + documents share one context, top-100 typical; 131K context; no instruction parameter documented; also Elastic Inference Service/on-prem | 0.6B (596.8M), Qwen3-0.6B base, 28 layers; "last-but-not-late" listwise readout from last token of each document; hybrid 3L2G attention (17 local/11 global, terminal global); MLP projector 1024→512→512; cosine similarity; 512-dim | three-stage self-distillation from same-size full-attention teacher: v3 -> v3.5 mixture teacher, sparse-attention adaptation (projections then full), listwise KL + MSE score + MSE hidden + cosine embedding + regularizers; data: legal/financial/medical/multilingual/structured retrieval mixture, hard negatives from BM25/Jina/BGE/GTE/E5/ColBERT + synthetic constraint pairs and LLM-judge filtering | vendor top-100: BEIR 63.20, MIRACL 74.11, RTEB 70.95, Struct-IR 48.3 (v3 62.10/72.20/68.01/38.7; Qwen3-Reranker-4B 62.28/76.56/77.68/55.6); A100 top-100 short 371→305 ms, long 16.1→10.3 s; CC-BY-NC-4.0 (commercial via Elastic); hosted rate not on fetched page (~$0.05/M third-party) | dataset sizes/compute; whether v3.5 report peer-reviewed; listwise candidate limits; official numeric pricing |
| **Voyage rerank-3 / rerank-3-lite** — Voyage AI (MongoDB); 2026-09-30 (rerank-2.5 2025-08-11) [R62] | `POST /v1/rerank` / SDK; query ≤8k tokens, ≤1,000 docs, query+doc ≤32k, total ≤600K; instruction-following by appending/prepending text to query (since 2.5) | cross-encoder joint query+document; returns relevance score; backbone/params/readout undisclosed; rerank-3 scores calibrated to rerank-2.5 distribution | objective/stages/data undisclosed; rerank-3 "updated backbone and improved mixture"; rerank-2.5 described as distillations from larger in-house instruction-following models | vendor relative NDCG@10 on 95 datasets × 4 retrievers: rerank-3 +2.72% vs Cohere 4 Pro, +3.02% vs Qwen3-Reranker-8B, +0.96% vs rerank-2.5; LongEmbed +3.35% vs 2.5 and +13.84% vs Cohere 4 Pro; code +2.17/+2.11% vs 2.5; vs Jev 1.13 on 26 datasets leads 1.77 code / 5.69 law / 5.87 finance; $0.05/M, lite $0.02/M; proprietary API only | backbone/params, data/objective, absolute NDCG, latency |
| **BAAI bge-reranker-v2-m3** — BAAI FlagEmbedding; 2024-03-18 [R63] | open weights via FlagEmbedding/Transformers/SentenceTransformers/TEI; `[query, passage]` -> raw logit/sigmoid | cross-encoder; XLM-RoBERTa-Large 567.8M initialized from bge-m3; sequence-classification head single relevance logit; sigmoid for 0–1; inherited 8K base context but examples truncate 512/1024 | trained based on bge-m3 for multilingual; exact objective/stages/data not disclosed; v1 reranker family older | BAAI tutorial FiQA nDCG@10 0.44828 vs bge-reranker-large 0.40991; third-party BEIR 53.94, Mr.TyDi 30.99, Chinese 81.83, Code 24.86, NFCorpus latency 3.05 s A100; Apache-2.0; self-host only | training data/objective, exact max training length, official benchmark table, first-party API |
| **Mixedbread mxbai-rerank-v2 (base 0.5B, large 1.5B)** — Mixedbread; repos 2025-03-03, paper arXiv:2506.03487 (ACL 2026 Findings) [R64] | Python `mxbai-rerank`, SentenceTransformers, TEI, Mixedbread API; pointwise query–document scoring; 8K context (32K compatible) per card; 100+ languages/code/JSON/tools | decoder Qwen2/Qwen2.5 family (large-v2 1.54B); prompt asks binary relevance 0/1; exact readout token/normalization not documented (repo includes `1_LogitScore`) | three-step: GRPO RL teaching 1/0 relevance output; contrastive learning for fine-grained relations; preference learning for ranking; paper calls it RL prompt warmup + fine-grained score learning; data composition not disclosed | vendor BEIR avg: large-v2 57.49, base-v2 55.57 vs Cohere 3.5 55.39, BGE v2-m3 53.94, large-v1 49.32; Mr.TyDi 29.79/28.56; Chinese 84.16/83.70; code 32.05/31.73; NFCorpus latency 0.89/0.67 s A100 vs BGE v2-m3 3.05 s; Mixedbread search+rerank $7.50/1K queries (no standalone token rate shown); Apache-2.0 | data mixture, exact readout, standalone token price, independent runs |
| **ZeroEntropy zerank-2 / zerank-1 / 1-small** — ZeroEntropy (acquired by Notion 2026-07-24; hosted API shut down 2026-09-04) [R65] | open weights HF via SentenceTransformers; pointwise query–document -> relevance score; 32K context; legacy hosted endpoint no longer live | cross-encoder Qwen3-4B base (4.02B for zerank-2); yes/no token readout; zerank-2 card notes May 2026 change: `predict()` returns raw "Yes" logits, apply `(scores/5).sigmoid()` for 0–1; old model required trust_remote_code, zerank-2 does not | zELO (arXiv:2509.12541) for zerank-1: first-stage retrieval top-100 -> sparse pairwise preferences from 3 frontier LLMs + distilled pairwise SLM -> Thurstone/Elo absolute scores -> pointwise MSE SFT -> RLHF-style hard-negative mining; 112k public queries, >100M docs, >5M query-zELO pairs, <10k H100-hours; zerank-2 recipe not separately documented | vendor NDCG@10 avg across web/conversational/STEM/code/legal/biomedical/finance: zerank-2 0.6714 vs zerank-1 0.6456, Gemini 2.5 Flash listwise 0.5999, Cohere rerank-3.5 0.5847; Apache-2.0; hosted API/pricing no longer live | zerank-2 recipe, language metadata conflict (blog claims multilingual, card lists en), no live hosted service |
| **Alibaba GTE reranker (gte-multilingual-reranker-base 306M; gte-reranker-modernbert-base 149M)** — Tongyi Lab; 2024-07-20 / 2025-01-20 [R66] | open weights; Model Studio API `gte-rerank-v2` (500 docs, 4K/item, 30K/request, 0–1 score) and `qwen3-rerank`; API doc carries `gte-rerank` discontinuation notice for 2026-05-30 (ambiguity for v2) | encoder-only cross-encoders (GTE / ModernBERT) with sequence-classification relevance logit; gte-multilingual explicitly contrasts with decoder-only LLM rerankers and claims ~10× inference speed vs decoder-based GTE | previous GTE training scheme with ModernBERT base; exact objective/stages/data not disclosed; card warns commercial API models are not entirely identical to open weights | modernbert card: BEIR avg 56.73 (summary row says 56.19 — internal inconsistency), LoCo 90.68, CoIR 79.99; multilingual card plots only; third-party MTEB-R 59.51, CMTEB-R 74.08, MMTEB-R 59.44; Model Studio `gte-rerank-v2` $0.115/M, `qwen3-rerank` $0.10/M; Apache-2.0 | training data/objective, official multilingual numbers, commercial API availability/identity |
| **Contextual AI Reranker v2 (1B, 2B, 6B)** — Contextual AI; 2025-08-27 (v1 2025-03-11) [R67] | `POST /v1/rerank` with query, optional instruction, documents; also SDK, Google Model Garden, open weights; 100+ languages, up to 32K context (examples use 8K) | decoder instruction-following cross-encoder; 1B/2B Qwen3, 6B Mistral (6.79B); readout = raw bf16 logit at token id 0 at final position (not normalized yes/no probability); prompt "Check whether a given document contains information helpful to answer the query..." | training objective/stages/data undisclosed; v2 release included three open instruction-following evaluation datasets (recency, source, multi-source) for reproduction | vendor v1 BEIR 61.2; v2 blog reports charts (BEIR, MMTEB, MIRACL, TREC 2025 Product Search, instruction suites) not numeric tables; price $0.05/M full, $0.02/M mini, first $50/1B tokens free; weights CC-BY-NC-SA-4.0; v1 API-only | training data/objective, exact base checkpoints for 6B, v2 numeric results, `-mini` mapping, latency |

**Reading.** Rerankers share the *per-candidate scoring* shape with decision
models, and Qwen3-Reranker's `P(yes)/(P(yes)+P(no))` readout is literally a
closed-choice yes/no head; BGE/GTE/Contextual use a single scalar logit, Jina
uses listwise cosine embeddings, and Cohere/Voyage return calibrated relevance
scores without disclosing readout. But rerankers fix the question to
query–document relevance and rarely expose arbitrary `noul`/`choice`/`score`
schemas or per-option distributions. Krino's Qwen3-Reranker-4B backbone is
therefore a legitimate *backbone* and a useful *readout comparator* (native,
continuation, judgement), not itself a general decision model; its published
MTEB-R/CMTEB-R/MMTEB-R cells quantify retrieval relevance, not decision accuracy
on JevBench-like closed questions.

---

### 5.3 Reward and scoring models

| model / project / date | type and API | architecture / readout | objective, data, stages | benchmark / cost / licence | unknowns |
|---|---|---|---|---|---|
| **RewardBench / RewardBench 2** — AI2, UW, Cohere; v1 2024-03-20, v2 2025-06-02 [R47] | benchmark + leaderboard, not a model | evaluates pairwise or best-of-4 ranking accuracy | RewardBench v1: 2,985 samples from 23 sources, chat/chat-hard/safety/reasoning; RewardBench 2: 1,865 prompts, one correct + three rejected, six domains, best-of-4 (25% random), mostly fresh WildChat human prompts (~70%) | not applicable | dynamic leaderboard top score not extracted; no model license |
| **Skywork-Reward-V2** — Skywork AI / 2050 Research; arXiv 2025-07-02 [R48] | open scalar reward model family 0.6B–8B on Qwen3/Llama; HF/SGLang; prompt+response -> scalar | decoder LLM + sequence-classification scalar head (`num_labels=1`); no generative text | Bradley-Terry preference objective; SynPref-40M (40M pairs curated to 26M) via two-stage human gold + LLM silver curation with iterative weak-sample mining and consistency filtering; 40M variant adds 14M order-flipped pairs | 8B card: RewardBench 96.4, RewardBench v2 84.1, RM-Bench 92.8, JudgeBench 80.0, average 85.8; Qwen3 variants Apache-2.0, Llama variants Llama Community License; local only | latency/price; exact 40M mixture; no calibration readout |
| **Skywork-Reward-Llama-3.1-8B / v0.2** — 2024-10-24 [R48] | earlier open scalar RM | decoder + scalar head | standard reward modelling; 80k preference pairs from HelpSteer2, OffsetBias, WildGuard, Magpie suites; v0.2 removes 4,957 contaminated Magpie-Ultra pairs | RewardBench v1 93.1; Skywork Community License | no calibration; latency |
| **Nemotron-4-340B-Reward** — NVIDIA; 2024 legacy [R49] | open multi-attribute RM; hosted free inference on build.nvidia.com; text only, 4,096 tokens | Nemotron-4-340B base + linear head on end-of-response token; five HelpSteer2 attributes (helpfulness, correctness, coherence, complexity, verbosity); nine floats returned, first four unused | multi-attribute regression on HelpSteer2 (10k English pairs, CC-BY-4.0), 2 epochs; no multi-stage curriculum on card | RewardBench 92.0 (chat 95.8, chat-hard 87.1, safety 91.5, reasoning 93.7); NVIDIA Open Model License; 16× H100/A100 80GB BF16; no latency | data beyond HelpSteer2; loss details; production API price |
| **Llama-3.1-Nemotron-70B-Reward** — NVIDIA; 2024-10-01 [R49] | open scalar RM for RLHF/RLAIF/judging; 4,096 tokens; hosted free calls | Llama-3.1-70B-Instruct + custom reward readout; one float | hybrid Bradley-Terry preference + SteerLM regression on HelpSteer2 and HelpSteer2-Preference (CC-BY-4.0) | RewardBench 94.1 (chat 97.5, chat-hard 85.7, safety 95.1, reasoning 98.1) as of 2024-10-01 claim; NVIDIA Open Model License + Llama 3.1 Community License; 8-GPU node | no latency; production API price |
| **Prometheus 2** — KAIST/LG/CMU/MIT/AI2/UIC; 2024-05-02, EMNLP 2024 [R50] | open generative evaluator LM (7B, 8x7B); direct assessment 1–5 + feedback or pairwise A/B | generative Mistral/Mixtral; text `Feedback:` + `[RESULT]` integer or A/B; not a scalar head | supervised fine-tuning on Feedback Collection (100k direct-assessment) and Preference Collection (200k pairwise, 1k rubrics/20k instructions/20k references), then weight merge of the two fine-tunes; no RL | paper reports best open evaluator on four direct and four pairwise benchmarks; FLASK correlation 0.555 (8x7B) vs GPT-4 0.679; Apache-2.0 weights (data subject to OpenAI terms); local | full table values; latency |
| **RM-R1** — UIUC/UCSD/TAMU; 2025-05-05, ICLR 2026 [R51] | open generative reasoning RM (32B variants); pairwise A/B with chain-of-rubrics | decoder LM; generates rubric/reasoning then `<answer>[[A]]</answer>` or B; categorical not continuous | two stages: reasoning distillation SFT (~8.7K examples), then RLVR with GRPO on A/B correctness (~64K preference pairs); DeepSeek-distilled variants skip distillation; data from Skywork Reward Preference 80K v0.2, Code-Preference-Pairs, Math-DPO-10K and listed sources | RM-R1-Qwen-Instruct-32B: RewardBench 91.4, RM-Bench 79.1, RMB 73.0; DeepSeek-distilled 90.9/83.9/69.8; open weights but licence not stated on fetched card | licence; token/latency cost of reasoning traces; independence |
| **DeepSeek-GRM-27B** — DeepSeek-AI + Tsinghua; 2025-04-03 (v3 2025-09-25) [R52] | open generative pointwise RM (16B/27B, plus 671B configuration); query + responses -> principles, critique, 1–10 scores; optional multi-sample vote + Meta RM | decoder LM; text principles/critique and discrete 1–10 scores; not a calibrated probability head | SPCT: rejective fine-tuning cold start (1,070K general instructions + 186K rejective samples) then rule-based online RL with GRPO (237K RL samples); data mix internal + MATH/UltraFeedback/OffsetBias/Skywork/HelpSteer2-Preference | 27B greedy RewardBench 86.0, overall 69.9; vote@32 + MetaRM 90.4 / 72.8; open weights on HF/ModelScope, licence not stated; local 27B | licence; calibration; latency/cost of inference-time scaling |
| **CompassJudger-2** — Shanghai AI Lab / OpenCompass; 2025-07-12 [R53] | open generative judge (7B, 32B on Qwen2.5-Instruct); unitary score, pairwise choice, critique | decoder LM; text/JSON judgment, no scalar or yes/no head | task-driven judge/reward data curation; judgment-oriented CoT generation; rejection sampling; policy-gradient training with margin policy gradient loss and verifiable ground-truth reward; no explicit total sample count extracted | 7B/32B: RewardBench 90.96/92.62, JudgerBenchV2 60.52/62.21, RM-Bench 73.90/72.98; Apache-2.0; local | exact data count; latency |

**Reading.** Scalar reward models (Skywork, Nemotron) are *not* decision models:
they output one preference score and are trained to rank chosen over rejected
responses, not to answer an arbitrary closed question with calibrated
probabilities. Generative reward/judge models (Prometheus 2, RM-R1,
DeepSeek-GRM, CompassJudger-2) do accept task prompts and output discrete
judgments, but they emit text/reasoning, which adds cost and parsing. A
decision model's edge is the typed schema plus a probability readout and input-
only billing; its weakness is that the answer space must be declared and its
calibration is only as good as its training/thresholding.

---

### 5.4 Closed-choice yes/no safety and guardrail models

| model / owner / date | API, task and licence | architecture / readout | objective, data, stages | benchmark | unknowns |
|---|---|---|---|---|---|
| **Llama Guard 4** — Meta; 2025-04-05 [R54] | 12B natively multimodal safety classifier; text + multiple images; open weights + Llama Moderations API; Llama 4 Community License | dense early-fusion transformer pruned from Llama 4 Scout (routed experts/router removed, shared dense expert kept, no extra pretraining); generative text "safe"/"unsafe" + hazard categories S1–S14; not a yes/no token head | post-trained on Llama Guard 3-8B and 3-11B-vision data plus multi-image/multilingual data (~3:1 text:multimodal); loss not stated | card internal output filtering over S1–S13: English recall 69%/FPR 11%/F1 61%; multilingual 43%/3%/51%; single-image 41%/9%/38%; multi-image 61%/9%/52% | per-category tables; latency; API price; adversarial robustness |
| **ShieldGemma 2** — Google; paper 2025-04-01 [R55] | 4B image content moderation on Gemma 3 4B IT; image + user policy -> probability of Yes vs No; open weights under Gemma Terms | generative Gemma 3 VLM used in scoring mode: calibrated probability from log-likelihoods of Yes/No tokens, with temperature/uncertainty parameters; adds optional rationale in training | SFT with dual objective: 50% binary Yes/No classification, 50% rationale-enhanced JSON; labels generated by Gemini 2 Flash with ICL/ToT; data ~10k synthetic images per policy across Imagen styles, ~120k real WebLI images, plus BADG adversarial set | internal precision/recall/F1: sexual 87.6/89.7/88.6; dangerous 95.6/91.9/93.7; violence 80.3/90.4/85.0; UnsafeBench relabeled results also vendor | no public latency; three policies only; single image only |
| **IBM Granite Guardian 3.3 8B** — IBM Research; 2025-08-01 [R56] | 8B text judge for harm, bias, jailbreak, violence, profanity, sexual content, unethical behavior, evasiveness, groundedness/relevance, function-call hallucination, custom criteria; open weights Apache-2.0 | generative LLM constrained to `<score>yes</score>`/`<score>no</score>`; optional `<think>` reasoning; supports log-prob yes/no readout but not a dedicated classifier | human annotations + synthetic data from internal red-teaming; exact loss/training stages not stated; English only | card: harm aggregate F1 0.81 non-thinking / 0.79 thinking; LM-AggreFact balanced accuracy 0.761/0.765; TRUE 0.777/0.773; FC Reward Bench 0.74/0.71 | loss/stages; latency; English-only |
| **Qwen3Guard-Gen / Stream** — Alibaba Qwen; blog 2025-09-23, report 2025-10-16 [R57] | multilingual safety guard 0.6B/4B/8B, 119 languages; Gen generative tri-class safe/controversial/unsafe + categories; Stream adds token-level head for live generation; open weights Apache-2.0 | Gen is Qwen3 decoder SFT; Stream adds an auxiliary token-level classification head emitting labels as tokens are generated (the only true token-classifier head in this table) | Gen: supervised fine-tuning only; Stream: token-level annotations derived from sample-level labels; >1.19M human/synthetic prompt-response samples (26.64% Chinese, 21.9% English; 41.2% prompt-only, 58.8% prompt+response; Self-Instruct synthesis and two-stage validation) | report English prompt average: Qwen3Guard-8B-Gen 90.0, 4B 89.3, 0.6B 88.1 (best-mode average per benchmark), vs Llama Guard 3 79.4, Llama Guard 4 75.9, WildGuard 85.8; response average 83.9/84.0/83.7; Stream detects unsafe in first 128 tokens in ~66.8% of cases (report) | Stream head/loss; wall-clock latency; 90.0 is a per-benchmark-optimal-mode average, not one fixed threshold |
| **OpenAI omni-moderation** — OpenAI; 2024-09-26 [R58] | hosted `v1/moderations`; text, image, text+image; returns `flagged`, category flags, 13 category scores 0–1, input-type applicability; proprietary | GPT-4o-based classifiers over hidden model representations/outputs; no open weights; architecture/head undisclosed | objective, data, stages undisclosed on fetched pages | launch claims 42% improvement on internal multilingual eval over prior model and 70% on low-resource languages; not independently verified | architecture, data, calibration, latency |

**Reading.** "Yes/no model" spans three readout families: (a) true probability
over Yes/No tokens (ShieldGemma 2), (b) constrained yes/no text scoring with
optional reasoning (Granite Guardian 3.3), and (c) generative text labels
(Llama Guard 4, Qwen3Guard-Gen) or a dedicated token head (Qwen3Guard-Stream,
which is closer to an online classifier). None accepts an arbitrary request-time
question schema the way Jev/Decider/Clef do; they are fixed-policy or
custom-criteria judges. They are useful *inside* a decision system (as
guardrails or cascades) but are not substitutes for a general typed decision
model.

---

## 6. Benchmarks and evaluation: what the numbers do and do not mean

The 2026 decision-model ecosystem has at least four overlapping public
benchmarks, plus vendor internal suites and the older academic 37-dataset
evaluation. They are not interchangeable.

| instrument | scope and version | scoring / key features | key caveats |
|---|---|---|---|
| **Benchmark Heaven JevBench** [R33] | GitHub release page states published v1.6.1, initial publication 2026-10-06; README also documents v1.0–v1.5. v1.2 had 534 decisions per system (easy/standard/hard/judge) including 109 held-out hard items; v1.4/v1.5 added sealed items and changed weights. | v1.2: equal-weight 25% axes — chance-corrected Intelligence (hard 30%, easy 14%, standard 28%, judge 28%), Calibration (hard tier ECE + gold-distribution fidelity), Speed (p50/p95, log scale), Cost ($/1,000 decisions, log scale); v1.4 blends 20% sealed/fresh 308 decisions with 80% v1.3 Intelligence; hover/other views. | Versions are not comparable; public half can be trained on or selected against; held-out private part must evolve; some rows were run on author servers or held-out proxies; latency adjustment ×2 + 0.15 s is an assumption for non-production endpoints; a one-person hobby project with disclosed budget/measurement limits. |
| **System One Bench** [R34] | 16 labelled text datasets, 3,250 cases / 4,850 decisions in English, French and Arabic; vision track 6 image datasets / 1,200 cases; 13+ rounds through Nov 2026; models run through OpenRouter Decisions API or local open weights. | System One Index = mean accuracy across 16 datasets, equal weight per dataset; English and Arabic sub-indexes; Vision Index over 5 image datasets; macro-F1, calibration, failures, in-domain tags, best-constant and random baselines; flags scores ≥10 points and 3.5 spreads above a median-polish prediction as "unusually high"; per-model and pair pages. | Living benchmark with model additions over time; adapters/mappings exist for each provider (e.g., GLiNER2 label scores -> distribution); OpenRouter gateway rows share transport; some systems reject cases; timings for local models not comparable; still growing. |
| **Hugging Face Decision Index** (community Space `multimodalart/jev-decision-index`) [R36] | versions 0.2.1, 0.3, 0.4.1 referenced by vendors; full score combines public/private tests and tasks (vendor descriptions); leaderboard snapshots e.g. 2026-11-06. | Vendor-cited scores use versioned Full scores; Fastino reports 0.4.1 and d3 cites 0.3.2. | We did not fetch the Space directly; vendor-quoted scores and version semantics are vendor claims. Submissions can be paused/changed. |
| **Artificial Analysis Decision Index v2.1** [R35] | 6 evaluations: AA-Paperclip (1,500 documents, 15 answers each), EvalSafe-O*NET-AA (6,582 judgments over 150 workplace docs, based on TypeSafe's O*NET benchmark), When2Call (tool standard), AA-Omniscience-Decision v1.1 (private knowledge/hallucination), HLE-MultiChoice v1.1 (509 HLE text MCQs), AA-Symmetry v1.1 (120 questions × 460 invariant forms); 35 models. | weights: 30% document decisions/extraction, 15% workplace judgment, 15% knowledge/hallucination, 15% reasoning, 15% invariance, 10% tool calling; Decision Score = accuracy less Brier of chosen answer, 0–100; calibration reported separately; cost per 1M tasks; symmetry score measures answer flips under reorder/reword/negation. | Independent (Artificial Analysis says evaluations are independent), but private datasets and methodology evolve; vendor posts quote different versions/scores; not all models run every evaluation. |
| **Academic 37-dataset Jev evaluation** [R9] | `jev-1.13.0`, 37 datasets, full eval splits, 346,009 requests; one frozen template per dataset; zero-shot. | primary metric per dataset (accuracy/macro-F1/balanced accuracy/Spearman); ECE 15 bins; selective prediction; cost; Qwen3.8-27B and Gemma-4-E4B controls on identical requests. | One template per dataset; reference LLMs not tuned for these prompts and not allowed thinking; no proprietary generative models; training data of Jev not public so contamination cannot be excluded; MMLU arithmetic anomaly unexplained. |
| **Krino local proxy** [K4][K7][K11] | 231 public items (easy 48, hard 111, original 72; 195 distinct questions, since original has 36 paraphrase pairs); dev 812 rows; 9,923-row benchmark validation and 42,667-row full validation in some arms. | accuracy, chance-corrected accuracy (chance 0.318 overall), paired exact McNemar, order averages, ECE definitions, cost/latency; gate policy in research/37. | 231 items has ~9.3 pp detectable at 80% power for paired comparisons and ~±23 pp for 18-item score; original has 36 unique questions; 24 of 72 original items are constant-answer across prior checkpoints; 5% labels were corrected; local proxy ≠ official JevBench. |

**Comparability rules.** Benchmarks differ in task mix, option counts, whether
the model sees hidden/held-out items, whether training on public splits is
allowed or disclosed, whether timing includes network and queueing, whether cost
is token/list-price or amortised GPU cost, and how calibration is defined (ECE
bins/definition, Brier vs NLL, confidence formula, whether renormalised). Several
vendors explicitly note that public leaderboard tasks can be gamed by repeated
submission and tuning [R21][R32]. Treat a vendor's "we beat X" as a claim on
that vendor's suite unless a third party reports the cell.

## 7. Krino's Jev probes and baselines in this landscape

### 7.1 What the local Jev probes establish

The Krino probes (`research/00`–`02`, `14`, `34`, `35`) are behavioural
measurements against `jev-1.13.0`, not architecture disclosures.

- **Interface and token accounting.** The three primitives behave as documented
  across noul/choice/score and mixed requests [K2]. Input tokens are nearly
  linear in questions (~12.6 tokens per added noul; ~271-token template
  overhead); output usage is additive (`4 + 15×N_questions + tokenized id
  length`), with question-type-dependent output counts (noul 20, score 17,
  choice 38+, scaling ~7 tokens/option) [K3]. These are API billing/token
  counters, not proof of internal compute.
- **Probability resolution.** Across 1,450 values, all returned probabilities
  were quantized to an exact 0.01 grid; noul values stayed in 0.01–0.99 while
  choice/score could hit 0.00/1.00 [K3]. The cause (model intrinsic vs API
  rounding/renormalisation) is not identifiable from the API.
- **Option-order and context effects.** Controlled ambiguous cases show
  position bias; the Jev docs themselves acknowledge choice option-order bias
  toward the first option [K3][R6]. The 37-dataset academic evaluation found
  option rotation left Jev accuracy unchanged overall [R9], while Perplexity
  reports Jev 1.14 changed answers on 2.69–4.84% of label-sensitivity probes
  [R21]; these are different items and metrics, not a contradiction to ignore
  but a warning that order robustness is task-dependent.
- **High-K latency and accuracy.** On Banking77 (80 intents), median wall-clock
  latency stayed 0.09–0.10 s from K=2 to K=80 while chance-corrected accuracy
  fell from 0.40 to 0.22 (raw 23.3% at K=80 vs 1.25% random) [K5]. This is
  compatible with a single-pass option-set readout, but the 0.1 s endpoint is
  faster than a reasonable 4B forward, so the probe cannot separate a compact
  model from server-side retrieval/caching; it only shows end-to-end latency is
  flat in K [K5].
- **Architecture non-identifiability.** Tokenizer similarity, masking, word
  order, cloze, code-definition and ordering probes do not uniquely determine
  backbone, attention mask, readout or RLCD mechanics. Earlier claims of causal
  Qwen or ruled-out diffusion/encoder alternatives were withdrawn in the note
  [K3]. The most that can be said is that observations are compatible with a
  causal model plus RLCD debiasing, among other architectures; the public
  interface does not settle it.

### 7.2 Qwen baselines and Krino trained readouts

Krino's main backbone is `Qwen/Qwen3-Reranker-4B` (with 0.6B and 8B in the
size ladder), compared with `Qwen/Qwen3.5-4B-Base`; the relevant measurements on
the local 231-item proxy are:

| model / readout | overall | easy | hard | original | source |
|---|---:|---:|---:|---:|---|
| raw Qwen3-Reranker-4B, native yes/no per option | 148/231 = 0.6407 (older 0.628 rerun) | 48/48 | 51/111 | 49/72 | [K7] |
| raw Qwen3-Reranker-4B, option-text continuation | 111/231 = 0.4805 | 42/48 | 36/111 | 33/72 | [K7] |
| raw Qwen3-Reranker-4B, judgement wording per option | 150/231 = 0.6494 | 48/48 | 50/111 | 52/72 | [K7] |
| Qwen3-Reranker-4B, 0.6B, 8B judgement | 0.416 / 0.649 / 0.645 | — | — | — | [K8] |
| Krino trained 4B heads (`arch_4b_loraAll_weighted`) | 0.463 | 0.708 | 0.351 | 0.472 | [K4] |
| Krino 0.6B (`arch_06b_loraAll_last_s123`) | 0.433 | 0.688 | 0.360 | 0.375 | [K4] |
| Krino HF 4B heads | 0.429 | 0.667 | 0.360 | 0.375 | [K4] |
| Krino Qwen3.5-4B heads (HF) | 0.346 | 0.312 | 0.342 | 0.375 | [K4] |
| Qwen3-4B-Base, judgement | 0.5368 | — | — | — | [K7] |
| Qwen3-4B (post-trained), judgement | 0.6190 | — | — | — | [K7] |
| Phi-4-mini-instruct, judgement | 0.6494 | — | — | — | [K7] |
| chance | 0.318 | 0.284 | 0.336 | 0.311 | [K4] |

The readout matrix [K7] is decisive: the same Qwen3-Reranker-4B weights vary
16.5 points across continuation (0.4805), reranker prompt/native (0.6407) and
judgement (0.6494); the same Qwen3-4B base vs post-trained weights vary 11–16
points depending on readout. Later work moved the mainline readout to
**panel-2**: one forward over declared single-token code logits, rather than
one-plus-K forwards per option. On the corrected local 231 items, frozen
panel-2 scored **162/231** (chance-corrected 0.5623) against frozen judgement
149/231 (or 150 in-process); natural/reversed order cells were 162 and 156,
average 159.0/231 [K11]. That means Krino's frozen zero-shot panel-2 readout is
already stronger on this proxy than the raw reranker judgment/native cells, and
far above the older trained heads. The remaining gap is not "the model cannot
read the task"; it is what training adds or destroys.

Training results in the notes:

- The LoRA judgement arm over the full corpus **regressed** the 231-item proxy
  from 149/231 to 135/231 (p = 0.0161); a 20k subset arm was 15 items better but
  confounded with data volume and steps [K10].
- Panel-2 LoRA at 2k rows / 3e-5 moved benchmark validation from 0.5696 to
  0.5822 (p = 5e-7) while the 231 proxy was 161 natural / 157.0 averaged, inside
  the veto allowance against the frozen 162/159.0; other learning rates were
  worse (152 at 1e-4 and 3e-4; collapse at 1e-3) [K11].
- Full-parameter Qwen3-Reranker-4B at 1e-5 reached 0.6833 benchmark validation
  and 163.0 averaged on the 231 proxy (165 natural / 161 reversed), the first
  arm to clear all admission gates; 2e-5 gave 0.6845 val and 161.0 averaged,
  while 5e-5 collapsed to 0.5536 val and 129.5 averaged [K12]. The score-loss
  arms found a rank-probability-score gain with flat exact accuracy and worse
  quadratic kappa (C), and a null B arm [K13].
- The dataset audit (2026-12-17) records **0 confirmed data-trained JevBench
  accuracy gains over the frozen readout** and 1 confirmed positive arm
  (abstention 20K on AURC), with most arms null, rejected, killed or
  unvalidated [K16].

**What this means against the landscape.** The open decision models that
disclose their readout (Perplexity, Clef, Laya, d3) all score options at a
marker/option-specific position in one pass, often with bidirectional or
isolated attention and a small dedicated output head. Krino's panel-2
single-forward code readout is structurally in that family; its remaining
weaknesses match the landscape's documented failure axes: option order,
high-cardinality choice, calibration, and transfer from public training data to
the local proxy. The local benchmark also cannot resolve <10 pp differences;
the 812-row dev set and 9,923-row validation are the higher-power instruments,
while the 231 proxy is a veto [K8][K11][K17].

### 7.3 Dataset coverage audit: implications for a decision-model program

The 2026-12-17 audit [K14][K15][K16] changes how the market comparison should be
read:

- **Identity and reproducibility.** `krino-canonical-243366.jsonl` (243,366
  records) has published sha256 `8eb3b2a4…` but a rebuild hashes `63b0f62b…`
  because 591 abstention rows differ in `split` (#377). Canonical v2 keeps
  234,285 records / 227,861 training rows; its identity is the kept-id hash
  `85096d0e…`, with no committed artifact. The HF lock now pins 273 files
  including the 4 teacher-label files; 7 remote files remain outside the lock;
  host mirrors have 35 missing derived lock entries and 2 stale synthetic
  families; the workstation has 0 lock files. Held-out 6,424 ids / 928 clusters
  reproduce, but `heldout_6400.json` records a stale `corpus_sha256`
  (`07600293…`).
- **Volume is not the issue.** 1,814,929 raw rows across 25 converted benchmark
  sources exist, but only 59,807 (3.3%) entered canonical v2; canonical v2
  training rows are 65.2% synthetic (152,807 of 234,285 kept). 83,981 external
  ordinal score rows and 4,000 accepted generated score rows exist outside
  canonical; 3 score sources are unvalidated; K-augmentation was never applied;
  soft-target score arms have no outputs; `authored_holdout` 255 is unscored.
- **Demand/supply/trainer mismatch.** Canonical v1 is 61.9% Classification and
  46.7% noul, while JevBench demand is 46.8% Classification, 32.0% noul, 7.8%
  score and 19.0% Verification; listwise/pairwise training drops all 113,594
  noul rows (46.7% of v1), so Verification has only 2,762 listwise-eligible
  records (2.1%) against 19.0% of demand. Ranking, Retrieval and ML Feature
  Extraction have 0 records and 0 benchmark items; Detection (4,650) and Search
  (479) have records but 0 benchmark items. SDE is 99.8% one restrictive
  `apigen_tool_argument` source and v2 removed 41% of apigen rows; Routing lost
  24.4% in v2.
- **Label quality and noise.** Teacher labels are noisy soft targets: Jev
  agreement is 74.4% on target-30K (score 54.2% exact, 93.7% within one level)
  and 83.6% on residual-20K; 650 residual noul rows lack a `jev` key; STS-B has
  a withheld sentinel leaving 1,379 eval rows labelled 0.0; typed-decisions has
  string-bool and numeric-string defects; 1,905 fractional score rows make
  integer accuracy undefined; 24 of 72 original JevBench items are a constant
  answer for every checkpoint tested; 231 items resolve ~10.8 pp overall (15.7
  pp hard), and 18 score items are ±~23 pp.
- **Benchmark/coverage loop.** The local deploy gate is 231 items; a 2–4 item
  gain is inside noise. The audit's conclusion — "volume was expanded faster
  than alignment", "each trainer sees only part of what exists", "the benchmark
  and taxonomy do not close the loop" — is the same lesson the 2026 commercial
  landscape teaches from the other direction: vendors that report progress
  either publish a named held-out/sealed split, disclose training-split use, or
  evaluate a broad domain suite with calibration and invariance, not a single
  small proxy.

---

## 8. Trends since 2025

1. **Category formation around typed, no-generation decision APIs.** In 2024
   the adjacent work was reward models, rerankers and preference routers. In
   2026, TypeSafe Jev (Sept 15), Cloudflare Clef (Oct 1), Liquid d1 (Oct 7),
   OpenAI Decisions GA (Oct), Perplexity Decider (Oct–Nov), Google Gemini
   Decisions (Nov 11), Fastino GLiDE (Sept 30), Microsoft Decision-1 (Oct 9) and
   dozens of OpenRouter endpoints converged on the same primitives: state +
   closed questions -> probabilities, no output text. The interface now has
   de facto names (`noul`/`predicate`/`choice`/`score`/`box`) and a gateway
   (OpenRouter Decisions API) [R1][R17][R21][R10][R13][R29][R31][R32][R34].

2. **Open-weight disclosure moved the architecture question forward.** Jev
   remains closed, and OpenAI/Google/Microsoft disclose almost nothing. But
   Cloudflare, Perplexity, Liquid AI, Convai and vLLM-SR publish enough to show
   a common recipe: a strong pretrained decoder/encoder backbone plus a small
   option-scoring head, single-pass/prefill-only inference, bidirectional or
   isolated-question attention, and output heads initialised from vocabulary
   rows or trained from scratch [R17][R21][R22][R24][R27][R43]. Whether Jev uses
   this recipe is still unverified; the probes cannot identify it [K3].

3. **Calibration became an explicit training objective and product feature.**
   RLCD with strictly proper scoring rules appears in TypeSafe's description
   and in Laya's concrete REINFORCE/GRPO implementation; Cloudflare uses Brier
   loss plus label-smoothed CE and RLCD secondary; Perplexity fits held-out
   temperatures and ships the value; Google exposes confidence formulas and
   warns thresholds are model-specific [R1][R17][R21][R27][R15][R16]. The
   academic Jev evaluation shows the practical caveat: choice calibration can
   be good while noul probabilities are under-confident and need tuned
   thresholds; Laya's raw ECE is high until temperature fitting [R9][R27].
   Calibration is a measured property of a specific arm, not a generic property
   of "decision models".

4. **Question-batching and cost-per-decision replaced tokens as the billing
   unit.** All major APIs bill input tokens once per shared state, charge zero
   for output, and advertise cost per 1,000 decisions or per 1M tasks. JevBench
   v1.2 defines its Cost axis in dollars per 1,000 decisions and says a
   "decision" is a whole question with state, rubric and options [R33]. Google,
   OpenAI and TypeSafe all support many independent questions per request (up to
   1,000 or 400) with near-flat latency [R13][R11][R7]. The economics reward
   decomposing workflows into many atomic questions and penalise long
   generations or repeated state.

5. **Multimodality and long context are now table stakes; high-K choice
   remains uneven.** Jev 1.13+ accepts images and 1.14 adds boxes; Gemini
   Decision 1/2 accept image/audio/video/PDF with 256k context; Clef-omni adds
   audio/video; d1-3B and omni add vision/audio; Perplexity adds images and
   `locate` spans; OpenAI accepts images/JSON/conversation history [R2][R13]
   [R17][R24][R21][R11]. But high-cardinality choice still separates systems:
   Laya collapses at 77 labels because of a fixed option-token budget [R27],
   while Jev supports 255 options and the Krino probe finds flat latency to
   K=80 [R5][K5]. Option order and paraphrase invariance are explicit in
   Microsoft's and Perplexity's robustness reports and in AA-Symmetry [R31]
   [R21][R35].

6. **Distillation and small models became a first-class product line.**
   Perplexity distils Decider v1.3 (27B) to a 4B Flash model with KL divergence;
   Laya fine-tunes a 421M ModernBERT; Liquid d1-3B runs on Jetson and phones;
   Fastino ships 0.4B–27B; Clef-flash is 9B. The 2026 benchmark tables report
   per-size frontiers with cost/latency, and vendors explicitly recommend
   testing two adjacent sizes on one's own traffic [R21][R23][R27][R24][R30]
   [R17].

7. **Benchmark and leaderboard fragmentation grew faster than comparability.**
   Benchmark Heaven JevBench, System One Bench, Hugging Face Decision Index and
   Artificial Analysis Decision Index use different task sets, versions,
   weighting, sealed/private splits and adapters. Vendors quote their own runs
   of these indexes; some note baseline runs are self-reported; public split
   training is discussed openly (Perplexity v1.2 included benchmark training
   splits; v1.3 excludes them from the generalist stage) [R21][R22][R33][R34]
   [R35][R29]. The practical result is that no cross-vendor leaderboard cell is
   a substitute for a task-specific evaluation with calibration and invariance.

8. **The boundary between decision models and other layers is blurring into
   pipelines.** Router products (OpenRouter Auto/Jev Router, NVIDIA Switchyard,
   Microsoft Foundry model router) call decision models or decision-like
   classifiers to choose models/tools; vLLM-SR ships its own decision model
   family; guardrail systems (Granite Guardian, ShieldGemma, Llama Guard,
   Qwen3Guard) provide yes/no or tri-class judgments; reward models provide
   scalar preference scores [R42][R44][R45][R43][R56][R55][R54][R57][R48]. A
   production system will combine these layers, not pick one "best model".

9. **Distrust of self-reported claims is rising.** TypeSafe's own launch post
   lists bias caveats; Laya says it never measured Jev; Perplexity warns
   leaderboards can be gamed; System One Bench flags unusually high scores and
   uses held-out data; Microsoft says its benchmarks were kept blind from
   training; the academic Jev paper flags a suspicious MMLU anomaly [R1][R27]
   [R21][R34][R31][R9]. That norm is useful: the correct response is to state
   the instrument, the population, and what is undisclosed, not to choose the
   vendor with the largest number.

## 9. Five low-cost, evidence-grounded lessons (no new experiments)

These use existing outputs, documentation and already-collected data; none
requires a training run or GPU job.

1. **Fix the readout and instrument before spending compute on data.** The same
   Qwen3-Reranker-4B weights score 0.4805 (continuation), 0.6407 (native
   reranker prompt) and 0.6494 (judgement) on the same 231 items; frozen panel-2
   reaches 162/231 with one forward, above those cells, and the trained LoRA
   judgement arm regressed to 135/231 [K7][K11][K10]. Every open vendor that
   discloses a readout uses one-pass option/marker scoring [R17][R21][R27].
   Lesson: before any new data-generation or training budget, compare the
   existing frozen readouts on the same items with paired tests and order
   averaging; report the readout in every result row.

2. **Treat calibration and thresholds as a per-task fit, not a model property.**
   The academic Jev evaluation finds choice ECE 0.028 but noul ECE 0.052 and
   single yes/no recall deficits; tuning thresholds raised UNFAIR-ToS micro-F1
   from 0.50 to 0.75 [R9]. Laya's raw ECE is 0.466 until per-(type,K)
   temperature fitting reaches 0.081; Perplexity reports held-out ECE ~0.05
   even after temperature, and fits 1.382/1.554; Gemini docs warn calibration
   thresholds are model-specific and spread-aware [R27][R21][R22][R15][R16].
   Krino's score-loss arms show ECE moves in opposite directions under two
   definitions and that K-restriction renormalisation inflates reported
   probabilities [K13]. Lesson: reuse existing prediction files to report both
   ECE definitions, fit temperature/bias on held-out rows per type/option
   count, and threshold on labelled development data—do not read a scalar
   confidence as a calibrated probability.

3. **Measure option order and high-K as first-class behaviors.** Jev's docs
   warn it leans toward the first option; Krino's controlled probes find
   position effects; the JevBench README records an open-alternative-jev row
   that scored 21% vs 72% when yes/no options were reversed; Laya collapses at
   77 options because of a fixed option budget; Jev's K=2→80 latency is flat but
   chance-corrected accuracy falls 0.40→0.22 [R6][K3][R33][R27][K5]. Perplexity
   and Microsoft include order/description perturbations in robustness
   reporting [R21][R31]. Lesson: from existing eval files, compute accuracy and
   flip rate for natural vs reversed order and for K buckets; use order
   averaging, option-permutation training (as Perplexity/Liquid do), or
   hierarchical/two-stage choice for K above the model's comfortable budget.
   This is analysis, not a new experiment.

4. **Audit demand, supply and trainer eligibility before generating more
   data.** The 2026-12-17 audit shows 65.2% synthetic training rows, only 3.3%
   of 1.8M raw benchmark rows used, 0 listwise-eligible noul rows despite
   46.7% noul share, 0 records/items for Ranking/Retrieval/MLFE, Verification
   2.1% eligible vs 19.0% demand, and no confirmed JevBench accuracy gain from
   any data arm [K14][K15][K16]. Vendor recipes that do work on benchmarks
   explicitly curate data against the evaluation and report per-domain/ability
   coverage; Perplexity excludes benchmark splits in v1.3 and removes
   overlapping samples; Clef uses synthetic schema/field permutation [R21]
   [R17]. Lesson: before adding rows, publish a demand/supply/eligibility table
   (type, ability, K, source, licence, trainer that consumes it) and drop or
   fix the mismatch; use the 812-row dev and 9,923-row validation as the
   primary instruments, keeping the 231 proxy as a veto [K11][K17].

5. **Use open-weight decision models and standard endpoints as cheap
   comparators, not generic LLMs only.** Apache-2.0 or open-weight decision
   models now expose readout, calibration, temperature and serving recipes
   (Clef, Decider v1.3, Laya, d1, d3/Vela); Gemma/ShieldGemma/Granite/Qwen3Guard
   give closed-choice yes/no comparators; RewardBench/2 and artificial analysis
   provide evaluation methodology [R17][R19][R21][R24][R27][R43][R55][R56][R57]
   [R47][R35]. Krino's baselines are mostly Qwen rerankers and Qwen3.5-4B;
   adding an open decision model or two as frozen references (without training)
   would test whether the local panel-2/head gap is a readout gap or a general
   decision-model gap. This is inference from published model cards and a
   low-cost evaluation design, not a launched experiment.

## 10. Verified public facts, inferred hypotheses, undisclosed details

| layer | verified from fetched primary sources | inferred / hypothesis (not established) | undisclosed |
|---|---|---|---|
| TypeSafe Jev | API contract, primitives, limits, prices, aliases, dates, confidence formulas, jaggedness list; launch claims; independent 37-dataset evaluation of 1.13 [R1]–[R9] | single-pass option-set readout; compact/distilled model and/or server cache behind 0.1 s endpoint; causal backbone + RLCD debiasing compatible with probes [K3][K5] | backbone, parameter count, attention/readout, RLCD loss/reward, training data, calibration fitting |
| OpenAI Decisions | endpoint, fields, 400 questions, prices, caching, regional/ZDR/HIPAA, GPT-Live, customer anecdotes; GPT-6 Luna tier context [R10]–[R12] | probably a different inference/readout path over GPT-6 Luna; may reuse the same model weights | architecture, head/readout, training objective/data, calibration, whether weights differ |
| Google Gemini Decision | API, 1,000 questions, modalities, context, prices, confidence formulas, Cloud Preview limits, latency/scale claims [R13]–[R16] | single-pass native multimodal scoring; calibration thresholds model-specific | architecture, parameters, training objective/data/stages, calibration method |
| Cloudflare Clef | Qwen backbones, joint schema head, prefill-only, LoRA/CE+Brier/RLCD, synthetic schema permutations, prices, context, latency, Apache-2.0 [R17]–[R20] | Clef-2 uses same joint-head family on Qwen4-35B-A3B; 39-row table likely internal runs | exact synthetic data, full RLCD reward, Clef-2 training/launch details, table independence |
| Perplexity Decider | Qwen3.8-27B / Qwen3.5-4B, marker readout/255-row head, bidirectional isolated attention, 3-stage training, KL distillation, locate, temperatures, Apache v1.3, benchmark claims [R21]–[R23] | v1.2/v1.3 scores are vendor-run; public-split training effects explain some index gains | exact dataset list/counts, full hyperparameters, checkpoint access/gating, independence |
| Liquid AI d1 | LFM2.5 backbones, sizes/encoders, single pass, staged omni training, weight averaging, latency, Decision Index scores [R24]–[R26] | exact loss/objective likely supervised decision CE with calibration; licence intended permissive | licence identifier, full data/loss, hosted pricing/versions |
| Laya | ModernBERT/mmBERT + decision head, option-marker scoring, RLCD REINFORCE/GRPO + proper scoring, Vega engine, Apache-2.0, caveats [R27]–[R28] | supervised baseline parity on single-step may mean RLCD matters mainly for calibration/multi-turn; preprint not peer-reviewed | full training corpus, licence terms for Vega assets, independence |
| Fastino GLiDE | thinking tokens, 40k context, family sizes, recurrent depth, teacher distillation, benchmark claims, hosted API [R29]–[R30] | v1.3 gains depend on reasoning/distillation; licence intended open | exact licence, data recipe, loss, independence |
| Microsoft Decision-1 | Qwen3.5-9B base, single-pass scoring, question types, price, vendor benchmarks/robustness/safety [R31] | post-trained with supervised decision objective plus calibration | architecture/head, data, objective, calibration, licence |
| OpenRouter Decisions | gateway schema, models, mixed judgment/extraction, billing varies [R32] | transportation standard may reduce switching cost and increase benchmark comparability only if adapters standardise | per-model exact probability semantics, router decision-model identity |
| Routing adjacent | RouteLLM/Arch-Router/NotDiamond/Martian/OpenRouter/vLLM/NVIDIA/Microsoft methods and reports [R38]–[R46] | decision models will absorb router scoring stages; router quality depends on preference/outcome distribution | several commercial router internals/data/benchmarks; exact latency |
| Reranking adjacent | Qwen3-Reranker yes/no logprob readout and SFT; Jina listwise distillation; BGE/GTE/Contextual scalar or cosine readouts; Cohere/Voyage calibrated relevance scores; prices/metrics/licences [R59]–[R67] | reranker yes/no readout overlaps decision models but lacks arbitrary schema; per-query first-stage retrieval limit | several vendors' training data/objective, parameters, readout, latency |
| Reward/guard adjacent | scalar vs generative readouts, objectives, data, benchmarks, licences [R47]–[R58] | calibrated yes/no decision models can replace fixed guardrails where schema flexibility matters; reward models remain better for scalar preference | several licences, latency, calibration; reward datasets |

## 11. Limits of this report and next low-cost checks

- **Snapshot.** The 2026 decision-model market changed weekly (Jev 1.16 on
  2026-12-16; Gemini Decision 2 on 2026-12-15; Clef-2 upload Dec 2026). Prices,
  versions, aliases and licences must be rechecked before use.
- **Primary-source access.** A few pages were dynamic or truncated. The
  OpenAI GA page and some vendor docs did not carry visible dates, so trade dates
  are marked secondary. The Hugging Face Decision Index Space was not fetched
  directly; vendor-quoted scores are vendor claims. The reranker section is
  based on the agent dossier listed in references; individual pages were not
  all independently re-fetched by this author.
- **No new verification.** No API call, GPU job, weight download or benchmark
  rerun was performed. Any statement about Krino runtime behaviour refers to
  previous notes and is marked with the note that produced it.
- **Low-cost next checks (not launched here):** (a) enumerate the already
  published open-weight decision models and run a frozen, no-training comparison
  on the local 231 proxy plus dev 812; (b) recompute existing prediction files
  with natural/reversed order and K-bucket breakdowns; (c) fit temperature and
  report both ECE definitions on existing score outputs; (d) add a
  demand/supply/trainer eligibility table to the dataset audit; (e) recheck
  vendor prices/aliases/licences before any procurement decision.

---

## References

Primary sources fetched 2026-12-17 (unless a publication date is given).

**Decision models and benchmarks**

- [R1] TypeSafe AI, "Introducing System One Models & Jev", 2026-09-15. https://typesafe.ai/blog/introducing-system-one-models-and-jev
- [R2] TypeSafe docs, "Models". https://docs.typesafe.ai/models
- [R3] TypeSafe docs, "Model changelog". https://docs.typesafe.ai/changelog
- [R4] TypeSafe docs, "Introduction" and "System One". https://docs.typesafe.ai/introduction ; https://docs.typesafe.ai/concepts/system-one
- [R5] TypeSafe docs, "AI primer". https://docs.typesafe.ai/introduction/machine-learning-primer
- [R6] TypeSafe docs, "Model jaggedness". https://docs.typesafe.ai/model-jaggedness
- [R7] TypeSafe docs, "Choice" and "Confidence". https://docs.typesafe.ai/primitives/choice ; https://docs.typesafe.ai/confidence
- [R8] TypeSafe docs index. https://docs.typesafe.ai/llms.txt
- [R9] T. Deußer, R. Ramamurthy, L. Sparrenberg, R. Sifa, "Evaluating and Benchmarking the System One Model Jev", arXiv:2609.37647 v1 2026-09-29, v2 2026-10-29. https://arxiv.org/abs/2609.37647 ; https://arxiv.org/html/2609.37647v1
- [R10] OpenAI, "Build more responsive apps with the Decisions API" (GA; page undated on fetch). https://openai.com/index/decisions-api/
- [R11] OpenAI API docs, "Decisions". https://developers.openai.com/api/docs/guides/decisions
- [R12] OpenAI, "Introducing GPT-6 Sol and Luna" (2026-09-29 model update). https://openai.com/index/introducing-gpt-6-sol-and-luna/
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
- [R36] Hugging Face Space, `multimodalart/jev-decision-index` (Decision Index). https://huggingface.co/spaces/multimodalart/jev-decision-index

**Routing and adjacent systems**

- [R38] LMSYS, "RouteLLM" paper arXiv:2406.18665 (v1 2024-06-26, v4 2025-02-23) and repo. https://arxiv.org/abs/2406.18665 ; https://github.com/lm-sys/RouteLLM
- [R39] Katanemo Labs, `Arch-Router-1.5B` HF card (2025-05-30) and arXiv:2506.16655 (2025-06-19). https://huggingface.co/katanemo/Arch-Router-1.5B ; https://arxiv.org/abs/2506.16655
- [R40] Not Diamond docs, "What is model routing?" and custom-router training. https://docs.notdiamond.ai/docs/what-is-model-routing ; https://docs.notdiamond.ai/docs/router-training-quickstart
- [R41] Martian docs. https://docs.withmartian.com/ ; https://docs.withmartian.com/gateway
- [R42] OpenRouter docs, "Auto Router" and "Jev Router". https://openrouter.ai/docs/guides/routing/routers/auto-router ; https://openrouter.ai/docs/guides/routing/routers/jev-router
- [R43] vLLM Semantic Router d3 model card, Vela 3.0 blog and repo. https://huggingface.co/vllm-sr/d3 ; https://vllm-sr.ai/blog/vela-3-0-name-it-vela-finds-it/ ; https://github.com/vllm-project/semantic-router
- [R44] NVIDIA NeMo Switchyard repo and benchmark docs. https://github.com/NVIDIA-NeMo/Switchyard
- [R45] Microsoft Learn, "What is model router in Microsoft Foundry?" https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router
- [R46] RouterDC arXiv:2409.19886; GraphRouter arXiv:2410.03834; EmbedLLM arXiv:2410.02223. https://arxiv.org/abs/2409.19886 ; https://arxiv.org/abs/2410.03834 ; https://arxiv.org/abs/2410.02223

**Reward, scoring, and guardrail models**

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
- [R59] Qwen3-Reranker HF card, API metadata, technical report arXiv:2506.05176; Alibaba Model Studio rerank API and pricing. https://huggingface.co/Qwen/Qwen3-Reranker-4B ; https://arxiv.org/html/2506.05176v2 ; https://www.alibabacloud.com/help/en/model-studio/text-rerank-api ; https://www.alibabacloud.com/help/en/model-studio/model-pricing
- [R60] Cohere, Rerank 5 launch blog 2026-10-21; docs overview; Rerank 4 changelog 2025-12-11; Rerank 4 blog; Rerank 3.5 changelog. https://cohere.com/blog/rerank-5 ; https://docs.cohere.com/v2/changelog/rerank-v5 ; https://docs.cohere.com/docs/rerank-overview ; https://docs.cohere.com/changelog/rerank-v4.0 ; https://cohere.com/blog/rerank-4 ; https://docs.cohere.com/changelog/rerank-v3.5
- [R61] Jina AI, `jina-reranker-v3.5` model page/blog (2026-07-27/08-03), HF card (CC-BY-NC-4.0), API/reranker page; v3 card. https://jina.ai/models/jina-reranker-v3.5/ ; https://jina.ai/en-US/news/jina-reranker-v3-5-faster-listwise-reranking-hybrid-attention-self-distillation/ ; https://huggingface.co/jinaai/jina-reranker-v3.5 ; https://huggingface.co/jinaai/jina-reranker-v3 ; https://jina.ai/reranker/
- [R62] Voyage AI, rerank-3 blog 2026-09-30; reranker docs; rerank-2.5 blog 2025-08-11. https://blog.voyageai.com/2026/09/30/rerank-3/ ; https://docs.voyageai.com/docs/reranker ; https://blog.voyageai.com/2025/08/11/rerank-2-5/
- [R63] BAAI `bge-reranker-v2-m3` HF card; FlagEmbedding repo; BGE tutorials. https://huggingface.co/BAAI/bge-reranker-v2-m3 ; https://github.com/FlagOpen/FlagEmbedding ; https://bge-model.com/tutorial/5_Reranking/5.2.html ; https://bge-model.com/tutorial/5_Reranking/5.3.html
- [R64] Mixedbread `mxbai-rerank-large-v2` HF card/API metadata, launch blog, ProRank paper arXiv:2506.03487, pricing. https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2 ; https://www.mixedbread.com/blog/mxbai-rerank-v2 ; https://arxiv.org/abs/2506.03487 ; https://www.mixedbread.com/pricing
- [R65] ZeroEntropy `zerank-2-reranker` and `zerank-1-reranker` HF cards, zELO report arXiv:2509.12541, Notion acquisition announcement (2026-07-24). https://huggingface.co/zeroentropy/zerank-2-reranker ; https://huggingface.co/zeroentropy/zerank-1-reranker ; https://arxiv.org/html/2509.12541v1 ; https://x.com/ZeroEntropy_AI/status/2080702285131522414
- [R66] Alibaba `gte-reranker-modernbert-base` and `gte-multilingual-reranker-base` HF cards, Model Studio text-rerank API and pricing. https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base ; https://huggingface.co/Alibaba-NLP/gte-multilingual-reranker-base ; https://www.alibabacloud.com/help/en/model-studio/text-rerank-api ; https://www.alibabacloud.com/help/en/model-studio/model-pricing
- [R67] Contextual AI Reranker v2 blog 2025-08-27, v1 blog 2025-03-11, `ctxl-rerank-v2-instruct-multilingual-6b` HF card, quickstart and pricing. https://contextual.ai/blog/rerank-v2 ; https://contextual.ai/blog/introducing-instruction-following-reranker ; https://huggingface.co/ContextualAI/ctxl-rerank-v2-instruct-multilingual-6b ; https://docs.contextual.ai/quickstarts/rerank ; https://contextual.ai/pricing

**Krino local research notes (repository-relative; no new measurements)**

- [K1] `research/00-overview.md` — initial Jev/TypeSafe overview, 2026-09-18.
- [K2] `research/01-api-testing.md` — live API primitive tests, 2026-09-18.
- [K3] `research/02-architecture-analysis.md` — probing results and non-identifiability correction, 2026-09-18/19.
- [K4] `research/13-jevbench-public.md` — local 231-item proxy results and head/readout gap, 2026-10-29.
- [K5] `research/14-jev-highk-probe.md` — K=2/5/20/80 latency and accuracy probe, 2026-11-04.
- [K6] `research/34-jevbench-zero-shot-logit.md` — continuation readout baselines, 2026-11-07.
- [K7] `research/35-jevbench-readout-matrix.md` — four checkpoints × three readouts; 0.641 rerun, 2026-11-08.
- [K8] `research/36-reranker-size-ladder.md` — Qwen3-Reranker 0.6B/4B/8B ladder, 2026-11-08.
- [K9] `research/38-judgement-architecture.md` — readout shape, direction and trained head, 2026-11-09.
- [K10] `research/49-judgement-readout-arm.md` — LoRA judgement arm regression, 2026-11-15.
- [K11] `research/50-panel2-readout.md` — panel-2 readout, order average, admission rule, 2026-11-16.
- [K12] `research/51-fullft-admission-score.md` — full-parameter admission suite and score ceiling, 2026-11-16.
- [K13] `research/53-score-loss-arms.md` — score-loss arms and ECE/renormalisation caveats, 2026-11-16.
- [K14] `research/54-dataset-inventory.md` — dataset inventory, lock, lineage and risks, 2026-12-17.
- [K15] `research/55-dataset-lineage-reconstruction.md` — lineage and validation status, 2026-12-17.
- [K16] `research/67-coverage-gaps.md` — demand/supply/eligibility coverage report, 2026-12-17.
- [K17] `research/37-gate-policy.md` — which instrument may conclude what, 2026-11-08.
