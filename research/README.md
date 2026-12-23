# Research notes — index

`research/` is the working record: one note per question, written before or
immediately after the run, with the result, the scope and what it does not
show. It is not the published site; that is `docs_en/`. It is not the report;
that lives outside this repository.

Read it in one of two ways:

- **By question.** The catalogue below groups every note by the phase that
  produced it and states what the note settles.
- **By work item.** `00-work-history.md` lists every issue and pull request in
  creation order, with its parent, close and stacking links.

## Phases

Phases are dated bursts of activity, not milestones. The repository has no
milestones.

| phase | dates | what changed | notes |
|---|---|---|---|
| P0 | 2026-09-18 .. 09-21 | black-box probing, then the first replication | 00–03, then 04 |
| P1 | 2026-09-22 .. 09-30 | multi-task training, Qwen3.5, web, JevBench | 05–07 |
| P2 | 2026-10-01 .. 10-26 | pause: Clef, data fixes, labels | — |
| P3 | 2026-10-27 .. 10-31 | round 2: LoRA, score, evaluation, calibration, leakage | 08–19 |
| P4 | 2026-11-01 .. 11-05 | v3 lands, v4 starts | 09, 10, 11, 12, 13, 14, 23, 24 |
| P5 | 2026-11-06 .. 11-08 | canonical corpus, v4 infrastructure, zero-shot, readout matrix | 25–37, 235, 247, 314 |
| P6 | 2026-11-09 .. 11-10 | judgement, panel 2, code space, blocking, position | 38–46 |
| P7 | 2026-11-11 .. 11-15 | consolidation, corpus v2, readout training | 47, 48, 49 |

## Catalogue

Status is `current` unless marked. `superseded` means a later note replaces
its conclusion; the older note stays for the record.

### P0 — probing and the first replication

| note | date | what it settles | status |
|---|---|---|---|
| `00-overview.md` | 2026-09-18 | what Jev is, its three primitives, and the project's starting context | historical |
| `01-api-testing.md` | 2026-09-18 | the three primitives behave as documented against the live API | historical |
| `02-architecture-analysis.md` | 2026-09-18 | what the black-box probes do **not** identify: backbone, mask and readout stay open (correction of 2026-09-18) | historical |
| `03-open-source-ecosystem.md` | 2026-09-18 | the open-source projects around TypeSafe | historical |
| `04-model-replication.md` | 2026-09-20 | the first replication results and the model comparison table | superseded by the v3/v4 arms |

### P1 — multi-task training and the web surface

| note | date | what it settles | status |
|---|---|---|---|
| `05-mlp-lr-targeted-runs.md` | 2026-09-26 | MLP plus per-component LR on a frozen backbone (#93) | historical |
| `06-head-size-sweep.md` | 2026-09-26 | head width and rank across seeds (#76, #93) | historical |
| `07-mtl-optimization.md` | 2026-09-26 | per-type LR, gradient balancing and adaptive weighting (#95) | historical |

### P2 — pause

No research notes were opened in this window; the work is data fixes and the
Clef analysis, later written up as `08-clef-analysis.md`.

### P3 — round 2

| note | date | what it settles | status |
|---|---|---|---|
| `08-clef-analysis.md` | 2026-10-28 | Cloudflare's Clef as a comparison recipe | historical |
| `08-rl-training-design.md` | 2026-10-27 | the RL training design for the decision model | design |
| `09-score-data-sources.md` | 2026-10-28 | where ordinal data can come from, and what converts to a 3–5 level question | current |
| `10-architecture-sweep-r2.md` | 2026-10-28 | round-2 sweep: readout, LoRA scope, backbone scale | superseded by `10-v3-redesign` |
| `11-ordinal-head-loss-arms.md` | 2026-10-28 | ordinal head x loss: the plain softmax baseline wins on accuracy | current |
| `12-score-calibration-ceiling.md` | 2026-10-28 | score calibration is a property of the arm, not of the primitive | current |
| `13-jevbench-public.md` | 2026-10-29 | the trained heads lose 14–21 points to our own readout on JevBench | superseded by `35` and `37` for the interpretation |
| `14-efficiency.md` | 2026-10-29 | the 0.6B meets the latency bar only when compiled; no configuration meets both halves | current |
| `15-option-order-and-count.md` | 2026-10-28 | option-order flip rate and option-count robustness (goal clause 3) | current |
| `16-corpus-leakage-audit.md` | 2026-10-29 | 100 of 253,701 eval items duplicate a training item; the STS-B sentinel | current, extended by `235` |
| `17-schedule-and-readout.md` | 2026-10-29 | more epochs buy in-distribution accuracy; the readout buys JevBench | current |
| `19-native-head-blend.md` | 2026-10-29 | native score plus trained head beats either on short lists | current |

### P4 — v3 lands, v4 starts

| note | date | what it settles | status |
|---|---|---|---|
| `09-architecture-exploration.md` | 2026-11-02 | readout layer, layer fusion, multi-backbone and head width | historical input to v3 |
| `10-v3-redesign.md` | 2026-11-02 | the v3 plan; supersedes the 19/73/106 roadmaps | superseded by v4 |
| `11-4b-primary-arm.md` | 2026-11-03 | the 4B primary arm: B1 is killed; no arm meets the gate | current |
| `12-marker-readout-result.md` | 2026-11-03 | the 150M encoder's failure was mostly the pooled readout | current |
| `13-throughput-levers.md` | 2026-11-17 | throughput levers, plus the shape-driven step cost and the bucketing plan | current |
| `14-jev-highk-probe.md` | 2026-11-04 | Jev's latency is flat in K and 80-way accuracy is far above chance | current |
| `23-public-tier-power.md` | 2026-11-03 | the public tier can see a deficit but not a gain | current |
| `24-v3-closeout.md` | 2026-11-04 | v3 misses the acceptance proxy; what the residual line taught | current |

### P5 — canonical corpus, v4 infrastructure, measurement instruments

| note | date | what it settles | status |
|---|---|---|---|
| `09-answerable-head-integration.md` | 2026-11-06 | how the answerable head joins the loss and what the ablation reports (#237) | design |
| `25-corpus-inventory.md` | 2026-11-06 | every candidate training file, counted on both machines (#234) | current |
| `235-corpus-audit.md` | 2026-11-06 | exact-duplicate and JevBench-contamination audit of the canonical corpus (#235) | current |
| `247-ability-coverage.md` | 2026-11-06 | ability labels and the coverage map (#247) | current |
| `26-adapter-folding.md` | 2026-11-06 | folding the adapter keeps the shared-prefix inference path (#245) | current |
| `26-decision-index-recon.md` | 2026-11-06 | which Decision Index can be run, and which cannot (#236) | current |
| `27-matched-heldout-spec.md` | 2026-11-06 | size, quotas, group key and freeze procedure for the matched held-out set | spec |
| `28-decision-index-suite-licences.md` | 2026-11-06 | licence position per upstream source of the Decision Index kit | current |
| `29-corpus-data-card.md` | 2026-11-06 | the one-page data card for the training arm | current |
| `29-lora-throughput-244.md` | 2026-11-06 | corrected LoRA throughput, superseding the earlier figures (#244) | current |
| `30-abstention-eval-instrument.md` | 2026-11-06 | the abstention evaluation instrument and its committed selection (#237) | instrument |
| `30-canonical-source-licences.md` | 2026-11-06 | licence verdict per source group; 35 groups, policy recorded | current |
| `31-score-question-pilot.md` | 2026-11-06 | the first score-question pilot: yield and label quality (#156) | pilot |
| `31-suite-freeze-reproducibility.md` | 2026-11-06 | why a pinned suite stopped reproducing, and what a freeze record needs | current |
| `32-score-pilot-round2.md` | 2026-11-06 | round two of score generation with state-carried rubrics | pilot |
| `33-zero-shot-logit-baselines.md` | 2026-11-07 | three checkpoints on the 19-benchmark set, zero-shot (#277) | current |
| `34-jevbench-zero-shot-logit.md` | 2026-11-07 | the same checkpoints on JevBench-public, zero-shot (#278) | current |
| `314-head-generations.md` | 2026-11-08 | what produced each trained head, by generation (#314) | current |
| `35-jevbench-readout-matrix.md` | 2026-11-08 | four checkpoints x three readouts; the 0.628 anchor reproduces at 0.641 | current |
| `36-reranker-size-ladder.md` | 2026-11-08 | 0.6B / 4B / 8B on the judgement readout (#307) | current |
| `37-gate-policy.md` | 2026-11-08 | which instrument may conclude what; owner-adopted | current |

### P6 — readout science

| note | date | what it settles | status |
|---|---|---|---|
| `38-judgement-architecture.md` | 2026-11-09 | readout shape, reading direction and a trained yes/no head (#324) | current |
| `39-panel2-calibration.md` | 2026-11-09 | per-type temperature and bias for the vocabulary-code readout (#338) | current |
| `40-panel2-order-arms.md` | 2026-11-09 | positional codes and the order arms, including content addressing (#339) | current |
| `41-set-head-option-states.md` | 2026-11-09 | a set-function head over frozen option states (#340) | current |
| `42-cascade-close-calls.md` | 2026-11-09 | panel 2, then a judgement re-read of the top two (#342) | current |
| `43-code-tiers.md` | 2026-11-09 | no tested tier extends the 52-letter alphabet (#354) | current |
| `44-code-lexical.md` | 2026-11-09 | code lexical content is not the discriminator; the alphabet stays at 52 | current |
| `45-blocking-frontier.md` | 2026-11-09 | blocking at K=150: B is best at every block size | current |
| `46-position-probes.md` | 2026-11-10 | the long-list tail: class rank on Banking77, display position on CLINC150 | current |

### P7 — consolidation

| note | date | what it settles | status |
|---|---|---|---|
| `47-h2o-lightning.md` | 2026-11-15 | H2O-Lightning-4B scored on our instruments (#327) | current |
| `48-near-duplicate-remediation.md` | 2026-11-15 | the per-row near-duplicate policy and canonical corpus v2 (#235 follow-up) | current |
| `49-judgement-readout-arm.md` | 2026-11-15 | the judgement-objective LoRA arm: a significant JevBench regression, calibration excluded | current |
| `50-panel2-readout.md` | 2026-11-16 | the panel-2 readout replaces judgement: frozen +13 items, low-lr val gain, the 2x2 and the admission rule | current |
| `51-fullft-admission-score.md` | 2026-11-16 | full-parameter arms clear the admission suite at 1e-5; the measured noise band; the score ceiling is high and flat, not untouched | current |
| `52-leg1-half-epoch.md` | 2026-11-16 | leg 1 of the full-parameter epoch: 543 steps, 31.18% of tokens, admission passed at the exit, a transient agreement dip | current |
| `53-score-loss-arms.md` | 2026-11-16 | three score-loss arms: B null, C real but different, with the ECE definition split and the K-restriction caveat | current |
| `54-dataset-inventory.md` | 2026-12-17 | source-of-truth dataset inventory, lineage matrix, lock gaps, mirror status and data-side benchmark risks | current |
| `55-dataset-lineage-reconstruction.md` | 2026-12-17 | why each dataset was created, which question/run used it, what was validated (owner-control labels; no new data) | current |
| `67-coverage-gaps.md` | 2026-12-17 | multidimensional coverage report: HF/lock/mirror, task representation/diversity, experiment utilization; true vs metadata vs untested gaps | current |
| `61-lora-retrospective-audit.md` | 2026-12-17 | LoRA retrospective forensic audit: run matrix, bug exposure by code path, data provenance, statistical reading, verdict buckets and minimal follow-ups | current |
| `63-storage-reconciliation.md` | 2026-12-17 | host/path/hash inventory, canonical v1/v2 split discrepancy, storage plan and correction that listwise includes noul since #264 | current |
| `64-decision-model-landscape-2026-12.md` | 2026-12-17 | commercial and open-source decision-model landscape at 2026-12-17; adjacent routing/reranking/reward/guardrail compare; Krino probes, baselines and coverage audit | current |
| `66-canonical-freeze-and-data-governance.md` | 2026-12-18 | P0 canonical freeze (v1 8eb3b2a4, v2 c4c07861), split-drift migration map, heldout hash update, authoritative store and verified mirror | current |
| `66-data-storage-runbook.md` | 2026-12-18 | operations runbook for the content-addressed two-way data store, conflict quarantine, verification and metadata publication | current |

### Training operations

| note | date | what it settles | status |
|---|---|---|---|
| `65-multigpu-training-plan.md` | 2026-12-17 | read-only audit of current single/multi-GPU training paths and a gated plan for 1/2/4/8-GPU scaling on the 8-GPU host; no GPU benchmark run | current |
| `68-0p6b-matched-controlled-rerun.md` | 2026-12-18 | first-stage matched 0.6B LoRA vs frozen vs full-FT design, gate and tests; training blocked on budget approval and pre-launch gates | current |
| `70-0p6b-stage1-preflight-and-smoke.md` | 2026-12-18 | 0.6B LoRA host validation, full-FT memory preflight and bounded 4-GPU smoke; measured budget amendment before the registered full arm | current |
| `71-generator-bakeoff.md` | 2026-12-19 | free-generator bake-off for V3 data: five models on 96 shared prompts with program-computed gold; allowlist and confounder default; `inkling` unavailable (HTTP 521) | current |
| `316-0p6b-lm-head-readout-pilot.md` | 2026-12-18 | 0.6B reranker through an LM head: prior-art distinctions, base-head swap, matched frozen pilot (A-F arms, templates, orders), K up to 512 limits, gated LoRA proposal | current |
| `317-position-bias-hard-gate.md` | 2026-12-19 | Position bias as a hard STOP/GO gate: permutation battery, metrics, pre-registered thresholds, train-time controls; offline order-sensitivity of the 0.6B pilot arms | current |
| `315-qwen3-0p6b-base-zeroshot.md` | 2026-12-18 | Qwen3-0.6B-Base zero-shot JevBench baseline, continuation and judgement readouts paired; not separable | current |
| `317a-trained-arm-evidence-reconciliation.md` | 2026-12-20 | Trained 4-arm x 2-seed position-bias gates: all 32/32 cells FAIL; row/split counts reconciled | current |
| `317b-hard-distractor-long-candidate-gates.md` | 2026-12-20 | Hard-distractor and long-candidate gates: 24/24 cells STOP/FAIL | current |
| `320-v2-exploratory-per-row-readout.md` | 2026-12-20 | V2-derived exploratory per-row readout for Tree/Chain/Panel2/Marker at K=32/256 | exploratory |
| `321-rq2-architecture-scaling.md` | 2026-12-20 | RQ2 architecture scaling: 48 cells, 72 paired contrasts on V2-derived exploratory rows; three latency/memory paths | exploratory (V2 gate FAIL recorded) |
| `322-rq2-k-sweep-8-64-128.md` | 2026-12-20 | RQ2 K=8/64/128 sweep: 72 new probe cells, 12 latency/VRAM jobs; panel-2 degrades fastest, tree most stable | exploratory |
| `329-rq2-p0a-natural-vs-variable-k-2026-12-22.md` | 2026-12-22 | RQ2 P0-A natural-K vs variable-K curriculum, train-only distractors, held-apart val/test K32/256, exact token exposure and token-matched natural-long control; seed 42 64 cells, seed 43 40 cells; token-matched natural-long; fresh 39-row tail confirms marker both K and panel2 K32, small panel2 K256 gain; canonical raw manifests 52 files/171,648 item rows map 104/104 cells with 0 mismatch; Python 3.10 raw recompute 100/100 paired contrasts exact; EXPLORATORY | exploratory |
| `328-rq2-highk-repeat-order-2026-12-21.md` | 2026-12-21 | RQ2 high-K K=512, repeat seeds 44/45 and battery/order robustness; full-100 tree K=512 completed seeds 42-45, panel-2 K=512 capacity-refused, K=256 repeat 8/8 completed; K=64/K=256 lf4 length, order-seed, and K=304 completed (8 lf1 ok all gate FAIL, 8 lf4 refused); round-4 completed 12/12 rc=0 (no mitigation); raw re-collection 98 cells/84 unique ok/150 paired contrasts exact; canonical raw manifest 98 files/205,512 item rows, 0 mismatch; 18 missing repeat specs not measured; 28/28 high-K/P0-A adapter hashes verified; EXPLORATORY | exploratory |
| `325-p2-evidence-closeout-2026-12-21.md` | 2026-12-21 | P2 preregistered 0.6B LoRA: preflight/smoke evidence, 82 GPU-h budget, unresolved launch gates; no formal arm run | closeout |
| `324-zero-shot-closeout-2026-12-21.md` | 2026-12-21 | Zero-shot closeout: notes 33/34/35/315 audited; revisions, readouts, denominators, contamination, provenance, limits and redacted hashes | closeout |
| `81-consolidation-and-experiment-index-2026-12-20.md` | 2026-12-20 | V3 integration, project-wide experiment index and branch disposition | current |

## Numbering collisions

Several number prefixes are reused because notes were written in parallel
sessions. Renaming would break references in issues, PRs and later notes, so
the files stay. This table is the authority for what each number means.

| prefix | notes | how to read it |
|---|---|---|
| 08 | `08-clef-analysis`, `08-rl-training-design` | 08-clef is the Clef comparison; 08-rl is the RL design |
| 09 | `09-score-data-sources`, `09-architecture-exploration`, `09-answerable-head-integration` | score supply; architecture exploration; answerable head contract |
| 10 | `10-architecture-sweep-r2`, `10-v3-redesign` | the round-2 sweep; the v3 plan |
| 11 | `11-ordinal-head-loss-arms`, `11-4b-primary-arm` | ordinal head x loss; the 4B primary arm |
| 12 | `12-score-calibration-ceiling`, `12-marker-readout-result` | score calibration; the marker readout on the 150M encoder |
| 13 | `13-jevbench-public`, `13-throughput-levers` | JevBench results; the throughput survey |
| 14 | `14-efficiency`, `14-jev-highk-probe` | our latency; Jev's high-K behavior |
| 29 | `29-corpus-data-card`, `29-lora-throughput-244` | the data card; LoRA throughput |
| 30 | `30-canonical-source-licences`, `30-abstention-eval-instrument` | licences; abstention evaluation |
| 31 | `31-score-question-pilot`, `31-suite-freeze-reproducibility` | the pilot; the freeze retrospective |

Issue-numbered notes (`235-`, `247-`, `314-`) are unambiguous: the number is
the issue they answer.

## Conventions for new notes

1. File name `NN-topic.md`. If the note answers an issue, use the issue number
   as `NN` (for example `235-corpus-audit.md`); otherwise take the next free
   number in the current phase and record it here.
2. Open with `# Title — YYYY-MM-DD`, then `**Status:**`, `**Issues:**`,
   `**PRs:**`.
3. State in one paragraph what the note settles. Put the result after it, then
   scope and limits. Do not leave the conclusion to the end.
4. Link every reported number to the committed JSON when one exists. Never
   retype a hash; paste it.
5. Add the note to this catalogue in the same PR. A note that is not in the
   index is not part of the record.

### Corrected matched scale grids

| note | date | what it settles | status |
|---|---|---|---|
| `421-corrected-matched-scale-grids.md` | 2026-12-23 | four final 0.6B/4B random/hard grids, raw hashes and PIDs, 42 unique comparisons, exact runner/cache/head lineage and CPU regeneration, candidate-overlap disclosure and non-mutating verification | final grids verified; exploratory 448-row pool with unresolved admission/source-label lineage; no clean-V3/calibration/formal claim |

## Related

- `00-work-history.md` — every issue and PR in creation order, with dependencies.
- `figures/` — the standalone figures and their build files.
- `docs_en/` — the published MkDocs site, a curated subset.
- The arXiv-style report is maintained outside this repository.

### RQ1 formal calibration next stage

| note | date | what it settles | status |
|---|---|---|---|
| `356-rq1-formal-calibration-preflight-and-next-plan.md` | 2026-12-22 | exact R5 v3 full and NC task-scoped artifacts re-verified without rerunning gates; R5 score coverage and role disjointness; operator key absent; minimal fit/apply/eval plan; clean-V3 V2-subset lineage and independent eval path | preflight verified; fit/apply blocked on operator key + real predictions |
| `357-rq1-r5-raw-eval-predictions.md` | 2026-12-23 | inference-only zero-shot R5 v3 raw predictions on the exact eval plan; per-task raw metrics, bootstrap uncertainty and independent recompute 8.88e-16; no calibration/model-selection/training claim | raw eval complete; calibration blocked on operator key + cal-role predictions |
