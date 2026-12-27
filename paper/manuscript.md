# Krino: Architectural and Learning Trade-offs in Neural Decision Models

**Status:** Draft v0.3 (2026-12-22) — architecture, learning strategy and next-phase synthesis. New results are exploratory unless explicitly stated otherwise; hypotheses and registered experiments are not results.
**Evidence:** `paper/evidence-ledger.md`, `paper/evidence-index.md` and the report/commit references below. Historical claims retain their original scope. The December 22 architecture and learning synthesis supersedes the old RQ numbering; latency is an RQ2 resource metric, not a stand-alone RQ.

## Abstract
Krino investigates non-generative typed decision models inspired by TypeSafe AI's Jev interface. A decision service must assign probabilities to Boolean assertions, candidate sets and ordinal levels, rather than generate answer strings. We compare token-code, shared candidate-state, sequential and candidate-isolated readouts and their learning strategies. Exploratory paired candidate-set experiments reveal a strong trade-off between accuracy, order robustness and high-K cost: Panel-2 deteriorates as the candidate set grows, Marker sustains accuracy better, and candidate-isolated Tree most consistently reduces order dependence. Multi-seed training suggests that the learning strategy interacts with the readout, and that increasing training steps alone does not necessarily improve probability quality or robustness. The present results identify mechanisms and motivate candidate-isolated representations with optional equivariant interaction; independent clean-data validation and calibration remain future results, not established claims.

## RQs
- **RQ1 — Typed decision capability:** How accurately and reliably can open models implement Choice, Noul and ordinal Score, and how do their probabilities calibrate on independent data?
- **RQ2 — Architecture and candidate-set scaling (primary):** How do readout structure, candidate representation and interaction affect accuracy, permutation robustness and computational cost as K grows?
- **RQ3 — Architecture × learning strategy:** How do frozen probes, joint head/backbone adaptation, LoRA and targeted training interventions affect the RQ2 trade-offs?
Latency and memory are measured as architecture resource costs under RQ2; no 100 ms deployment threshold or separate RQ4 is imposed.

## 1 Introduction
Conversational LLMs generate text, whereas software-consumed decisions require typed, interpretable probability outputs. Jev motivates the API shape (research/00-overview.md). Krino asks what modeling and learning choices make such decisions accurate and robust as the candidate set changes. The scientific goal is not an arbitrary latency threshold or a claim of identical proprietary behavior.

## 2 Background: Jev API
Three primitives per call: `noul` (Boolean probability), `choice` (categorical probability over offered candidates), `score` (distribution over fixed ordered levels). See `research/00-overview.md`, `research/01-api-testing.md`. Krino's experiment contract is explicit: Noul questions are separate Bernoulli events; Choice normalizes over its provided candidate set; Score normalizes over levels of each rubric, never over separate scored items. Expected ordinal value is comparable across items only under an agreed rubric/scale; the API does not imply a universal cross-question scale. Use task-specific likelihood, Brier/reliability and ordinal RPS/MAE, with calibration fit on a separate split. An independent abstention question is distinct from uncertainty in a choice distribution. Contract implementation: `c8c2253:model/evaluation/output_semantics.py` and `c8c2253:research/323-rq2-marker-panel2-learning-strategy.md` §8.

## 3 Data
### 3.1 Canonical v1
243,366 records (noul 113,594 / choice 100,257 / score 29,515) from 26 loaders + synthetic + derived. Evidence: `research/54-dataset-inventory.md` + `research/54-dataset-inventory.json`. Published sha256 `8eb3b2a4…`; rebuild `63b0f62b…` (591 abstention split rows differ, issue #377). Held-out 6,424 ids (`model/experiments/canonical/heldout_6400.json`, ids sha `492ee0af…`).

### 3.2 Leakage forensics and v2 (strict vs exploratory)
Source: `research/73-canonical-v2-leakage-audit.md` (in `krino-wt-leakage`), `research/48-near-duplicate-remove-manifest.json`.

| Variant | Rule | Removed | Kept | Training rows |
|---|---|---:|---:|---:|
| v1 | — | — | 243,366 | — |
| v2 strict (chosen, per-row, Jaccard≥0.7) | exact state or MinHash≥0.7 vs held-out | 9,081 | 234,285 | 227,861 |
| v2 exploratory: cluster quarantine (A) | any row in cluster touching held-out | 9,950 | 233,416 | 226,992 |
| v2 exploratory: keep cluster-touching (B) | only exact-state | 702 | 242,664 | 236,240 |

Research-only exploratory stage: chosen rule char 5-grams, 128 perms, 32 bands, seed 42. The V2 leakage verdict remains FAIL; two materialisations differ in split (GPU `768c4e53…` vs CPU `c4c07861…`). The subsequent V3 workflow uses eligible screened data, separate roles and independent audits; V2-derived exploratory runs are retained for mechanism development, not claimed as formal benchmark results. See the evidence index and `9a997c3` for the two residual state-field near-duplicates in plan_indep. No data admission or licensing claim follows from a mechanism experiment.

### 3.3 Synthetic & provenance
HF `oaklight/krino-data@c87b59e…` (280 files, 10 LFS). Lock `data/hf.lock` 273 files. Gaps/host reconciliation in `research/54-dataset-inventory.md` §1/§4.

## 4 Model
Compare four readouts sharing a backbone: Panel-2 extracts option-code logits at a shared prediction location; Marker reads a candidate-local hidden state through a shared scoring rule; Chain makes candidate slots causally dependent on previous candidates; candidate-wise Tree isolates each candidate and its scoring slot while sharing the context and resetting candidate-local positions. The latter is the trained `list_score_cand_tree` layout, not the earlier slot-only tree. These alternatives trade contextual interaction against order dependence and attention cost. Frozen-head, joint and native-logit LoRA comparisons isolate *learning strategy relative to each readout*, not full fine-tuning versus LoRA. More details: notes 321/322/328, `3f48234:research/326-rq2-diagnostics-and-study-pilot-probes.md`, `d58c551:research/334-rq3-learning-strategy-full-study.md`.

## 5 Evaluation
JevBench (research/13-jevbench-public.md, 23-public-tier-power.md), abstention (research/30, 237), position-bias probes (research/46-position-probes.md / research/16-corpus-leakage-audit.md lineage), latency (research/13-throughput-levers.md, research/14-efficiency.md).

## 6 Results

### 6.1 Typed decision capability (RQ1)
Zero-shot reference results are closed out in `research/324-zero-shot-closeout-2026-12-21.md`; public JevBench and 19-benchmark results remain baseline evidence, not a clean trained-model comparison. See RQ3 for exploratory per-task metrics. Formal calibration requires distinct training, model selection, calibration and final evaluation data. Noul/Choice can proceed independently of Score; Score requires sufficient matched rubric scales without near-duplicate leakage. Abstention and cross-rubric comparability remain unresolved. P2 is an archived preflight/smoke, not a formal result (`research/325-p2-evidence-closeout-2026-12-21.md`).

### 6.2 Position bias — 4 probes x K ladder (peer: krino-wt-position-bias)
Source: `research/46-position-probes.md` lineage (#357). K=52 natural cells reproduce: Banking77 72/200, CLINC150 146/200 (hashes `9b4fb0…`, `5e8ed1…`).

| Dataset | Natural spread (0–20%→80–100%) | Display spread | Dominant |
|---|---|---|---|
| Banking77 | 64.6→0.0% (64.6 pp) | 43.6→27.3% (20.2 pp) | class rank (6×) |
| CLINC150 | 82.6→59.1% (13.8 pp) | 86.2→52.0% (34.2 pp) | display (2.5×) |

K ladder: Banking77 dead tail from K=14 natural, never permuted; CLINC150 display gradient only at K=52. Caveat: probes fix K=52 draw and permutation; generalisation to other K draws untested. Trained four-readout experiments are reported below; this older natural/display probe uses a different instrument and must not be pooled with the matched high-K battery.

### 6.3 Teacher distillation — 2-seed independent3000 (CE/KL vs gold)
Source: `krino-wt-teacher-pilot/results/teacher_arms/eval_s42.json` (sha `2a3fcaf7…`), `eval_s43.json` (sha `91c4cf00…`), `hashes_and_jobs.txt`; common val 2519 rows. Research-only exploratory; not a clean-data replication claim.

| seed | arm | overall acc | choice acc | noul acc | ECE |
|---|---|---:|---:|---:|---:|
| s42 | gold | 0.285 | 0.343 | 0.264 | 0.065 |
| s42 | teacher | 0.459 | 0.471 | 0.720 | 0.135 |
| s42 | hybrid | 0.467 | 0.476 | 0.716 | 0.117 |
| s43 | gold | 0.360 | 0.428 | 0.260 | 0.070 |
| s43 | teacher | 0.475 | 0.463 | 0.732 | 0.072 |
| s43 | hybrid | 0.463 | 0.476 | 0.720 | 0.132 |

Gold vs teacher/hybrid deltas and significance pending full extraction; see peer worktree for per-arm breakdown. Treat as exploratory due to V2 lineage.

Peer worktrees `krino-wt-teacher-pilot` / `krino-wt-v3-production` contain no CE/KL independent3000 artifact at audit time (find returned empty under paper-writing checkout). Owner to publish artifact path + sha. Ledger marks unconfirmed until artifact lands.

### 6.4 Latency
Source: `research/13-throughput-levers.md`. D20K Qwen3-Reranker-4B+marker head: 6.6 items/s → option_batch=16 gives 15.43 items/s (2.44×), 17 GiB, bit-identical JevBench (cc 0.4603174603, acc 0.6450). Batch>1, shared-prefix, compile levers surveyed but not measured end-to-end; full latency matrix [PROVISIONAL].

### 6.5 Candidate-set scalability and mechanism (RQ2)
Note 322: 100 fixed Choice rows, 24-order battery, V3 Choice-trained adapters, two seeds; means of battery accuracies (%) at matched K. Exploratory evaluation, not formal held-out evidence; no pooled Noul/Score high-K claim.

| Readout | K=8 | K=32 | K=64 | K=128 | K=256 |
|---|---:|---:|---:|---:|---:|
| Panel-2 | 34.85 | 28.15 | 19.25 | 11.45 | 8.80 |
| Marker | 32.60 | 29.80 | 26.85 | 27.10 | 27.40 |
| Chain | 24.30 | 24.10 | 23.00 | 21.30 | 19.65 |
| Candidate-wise Tree | 20.85 | 20.45 | 22.55 | 23.15 | 24.75 |

The K=512 extension (note 328 §9, four seeds, 100 matched items per seed, 24 orders) reports mean accuracy/flip: Tree 22.9%/24.6%, Marker 21.7%/59.1%, Chain 18.3%/76.9%. Tree–Marker accuracy CIs include zero in all four seeds; Tree's lower flip is consistent with paired CIs excluding zero. Panel-2 refuses K=512 in the space-prefixed code form used here because that form has 304 single-token codes, so there is no Panel-2 K=512 score; the 9,901 bare-form codes were not tested, so this is not a tokenizer-wide capacity claim. At K=304, ordinary-length seed 44/45 probes maintain the accuracy/robustness pattern (note 328 §13; eight complete cells); the fourfold-length pool was insufficient, not a model failure. Round 4 adds 12/12 rc=0 K=304 order-seed-1 (8 cells) and Panel-2 code-shuffle (4 cells K=256/K=304) probes. Re-collection from the raw per-item files (not the old 94/80 collector count) gives 98 cells with 84 unique ok cells; the 8 repeated K=304 names were byte-identical aliases and are removed. K=304 order seed-1 paired deltas are small and mixed (no gate rescue); Panel-2 code shuffling lowers accuracy (K=304 0.031/0.032 vs 0.080/0.084) and increases flip, so it is not a mitigation. All 84 unique ok cells fail the prespecified position gate; low relative flip does not mean acceptable absolute robustness. The K extension uses a manifest with leakage UNVERIFIED; no generalization claim.

Mechanism diagnostics, note 326 at commit `3f48234`: Panel-2 collapse persists in fp32; shuffling code-to-slot bindings decreases accuracy while shifting concentration away from displayed positions towards code identity. This supports a learned symbol/slot shortcut, not proof that a global representation bottleneck alone causes collapse. Tree fp32 flip is zero in the tested K=32/64/128/256 cells, while bf16 causes near-tie flips; this isolates numerics in that specific setup, not a promise of exact end-to-end invariance in all runs. Older Tree latency in 322 is the wrong layout. Correct candidate-wise Tree 0.6B timing (note 326, context 1024, 64 tokens/candidate, K=256) is p50 1,099.9/1,119.9 ms, peak 5.15 GiB, versus slot-only Tree 643.7/650.2 ms. Latency and memory belong beside quality metrics; they are not pass/fail criteria.

### 6.6 Architecture × learning strategy (RQ3)
Note 334 at `d58c551`: 36 checkpoints across 2 readouts × 3 strategies × 3 seeds × 2 budgets, 2,400 training rows and 3,000 validation rows (alternate 1,500-item evaluation). V2-derived, exploratory, uncalibrated; do not interpret pooled top-1 as an operational metric across the three tasks. Means ± sample SD for pooled diagnostic accuracy:

| Readout | Strategy | 900 steps | 1,800 steps |
|---|---|---:|---:|
| Marker | frozen head | 32.1 ± 0.4% | 32.5 ± 0.4% |
| Marker | joint | 37.0 ± 0.8% | 38.2 ± 0.3% |
| Marker | LoRA | 35.6 ± 0.2% | 37.3 ± 1.1% |
| Panel-2 | frozen head | 31.9 ± 1.0% | 32.0 ± 0.7% |
| Panel-2 | joint | 34.6 ± 1.0% | 36.6 ± 0.6% |
| Panel-2 | LoRA | 37.5 ± 0.4% | 38.1 ± 0.8% |

At 900 steps, order-averaged accuracy change and order TV change for LoRA versus frozen: Marker +1.98 pp / -0.073; Panel-2 +6.34 pp / -0.295; joint versus frozen: Marker +4.36 pp / -0.056, Panel-2 +2.28 pp / -0.182. Panel-2's frozen head fails the loss-drop check for some seeds; poor optimization is a competing explanation, not proof of information absence. LoRA particularly helps the token-code readout, whereas learned shared-state Marker with joint adaptation is competitive. These results replace the 60-step, single-seed pilot as the current exploratory evidence. At 1,800 steps, best arms gain little and Marker order TV increases (+0.070 joint, +0.068 LoRA) alongside worse Choice ECE; Panel-2 joint improves on some metrics but remains behind LoRA. More gradient updates alone do not resolve RQ2. Cross-K subset TV also remains nonzero (0.08–0.14 even for best arms). This does not imply independence of irrelevant alternatives is always required; it is a measured stress test where removing irrelevant distractors should not change relative odds.

All 36 checkpoints have four-order and subset evaluation (2,999 primary rows after one duplicate-option row, cross-K n=1,426/1,426/764). Reported per-task RPS, MAE, Noul accuracy and likelihood/reliability must accompany pooled diagnosis; no post-SFT calibrated values yet. Source: note 334 and its hashed raw-artifact summaries. The targeted P0-B permutation-augmentation exploration (seed 45 matched 900 updates, n_perm=2 vs 6; seed 46 equal 14,400 forwards with 900 vs 300 updates) is negative: no consistent order/cross-K/accuracy benefit at either comparison, and the equal-forward arm is flat or worse on order-averaged accuracy for all four arms (three CIs exclude 0). Independent raw recomputation matches all 52 paired contrasts per seed exactly (experiments/rq3_p0b_independent_audit_2026-12-22.json). These are exploratory V2-derived results, not formal evidence; forward exposure and optimizer updates are confounded in different directions by design, so neither is a compute-matched claim. The paired JSON's 'flip' metric covers all 3,000 q_type rows; the 'choice flip' wording in note 334 is a metric-label discrepancy, not a re-estimation. Separately, P0-C (candidate-isolated states × scalar/set head) is INVALIDATED for the registered 2x2 contrast. The original fits selected epochs by test NLL (preserved, invalid for inference), and the val-only correction (7cffd56, note 414) verified selection and evaluator arithmetic. A later representation audit (research/417) found that the causal heads were trained on Panel-2 option-end states but evaluated on tree slot states, so the original 2x2 identified no causal-vs-isolated main effect or scalar-vs-set interaction. The owner fixed the shared extractor and re-ran the matched factorial (46632a2f): native causal scalar 54/59 and causal set 64/62 correct out of 139 versus isolated scalar 40/40 and isolated set 41/42, with exact per-item/paired recomputation and isolated-arm predictions unchanged. The preregistered stop rule fires: isolated set does not beat isolated scalar, and isolated scalar does not beat the repaired causal baseline. Candidate isolation improves order agreement (0.62-0.71 vs 0.50-0.53) but not native-K accuracy; K=32/256 accuracy is low (0 to 0.0935, not uniformly at chance). The original 413/414 and valselect causal baselines are invalid; only the repaired cells may be cited. This is an exploratory V2-derived result, not formal evidence.

## 7 Discussion: toward candidate-centric decision models
**Representation before normalization.** The key distinction is whether decisions emerge from a shared final state and code-token vocabulary, or from a representation attached to each candidate. Panel-2's symbol geometry, positional dependence and finite code capacity motivate candidate-wise readouts; global compression, content/identity coupling and pretraining geometry are hypotheses to ablate, not conclusions. A shared scorer supports variable K without assigning a separate vocabulary token to each candidate.

**Equivariance must hold end-to-end.** For context x, unordered candidate collection C, and permutation P, aligned choice logits should obey f(x, PC)=P f(x,C). Our historical set-head study (note 41, #340) already trained an equivariant Set Transformer on frozen causal option states: despite dev +5.67 pp versus Panel-2, JevBench -10.39 pp and reversal flip 35.6% vs 28.3% (dev) / 43.7% vs 22.5% (JevBench). The negative result separates head symmetry from representation symmetry: an equivariant head cannot undo a change in the candidate states caused by order. Existing candidate-wise Tree mask and local position reset provide a concrete candidate-isolation baseline, so a new proposal must compare against that implementation and the historical set head, not claim either is new. Pair a shared candidate encoder/readout with optional permutation-equivariant set interaction (pooled summary or lightweight attention); candidate-local baseline tests independence, set interaction tests learned comparative reasoning. Dense Tree's measured cost motivates a separate efficiency test using equivalent shared-prefix/local encodings. Test aligned logits/probabilities in fp32 and bf16, stable identities, tie margins, candidate duplicate handling, and resource use. These are proposed experiments, not evidence of a better architecture. Notes 90-92 now provide a matched implementation test on the R5 exploratory split: native shared-prefix training and evaluation use one forward path, shared-prefix order scores are exactly equal, dense matched controls give same-budget accuracy/NLL and resource comparisons, and the small-K profile locates the cost in the serial batch-1 prefix pass plus suffix groups rather than cache bookkeeping. This remains exploratory and does not establish a better architecture. Note 93 adds batched item-prefix and cross-item candidate-row execution: tests preserve isolation, local positions and prefix gradients in fp32; the matched frozen benchmark at K=256 is 5.02x faster than per-item shared and 3.62x faster than batched dense, while batched bf16 logits differ from per-item logits by up to 0.125; the larger 512-step matched runs return all rc 0 with exact shared order equality, mixed accuracy and mixed training wall time, and higher shared full/LoRA peak memory. This remains exploratory and does not establish an accuracy or efficiency win for either representation.

**Learning must target the failure mode.** The short-budget frozen Marker result and multi-seed differences imply useful pretrained decision information may be accessible with a candidate-centric readout, but learning dynamics and representation capacity confound this. Test well-matched order augmentation and cross-K curriculum; record item-order forwards, optimizer updates and wall time, avoiding the equation of more permutations with equal training compute. Improvement must survive independent seeds and a frozen evaluation, not repeated tuning on the 100-item diagnostic set.

**Typed probabilities need typed calibration.** Architecture can share representations across tasks, not a universal normalization or interchangeable loss semantics. Choice, Noul and Score require their contracted distributions and separate reliability analysis. Do not widen Noul or ordinal Score into a synthetic high-K Choice problem for capability claims (historical distractor-grown results were bias stress tests only). SFT, model selection and post-SFT probability calibration are separate stages.

A staged next-phase plan with owners, resource rules, stop conditions and exact comparisons is recorded in `paper/next-phase-experiments.md`.

## 8 Limitations & Threats
V2 leakage FAIL and exploratory V3 lineage, small repeated probe samples, synthetic distractors, training strategy/recipe confounding, near ties and precision, and evaluation sensitivity to prompt/position layout limit generalization. Formal calibration and clean typed evaluation remain separate; no repeated diagnostic set is used for confirmatory model selection. V3 plan hashes and raw checkpoints/predictions are preserved off-repository through evidence indexes. Historical abstention evidence remains partial.

## References
Only files in this repo + TypeSafe docs in research/00-overview.md. No external papers invented.
