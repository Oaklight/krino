# Paper-facing outline and claim-to-evidence table — 2026-12-18

**Status:** draft outline, `已完成` as a plan. No paper text is written and no manuscript is edited here. The repository holds no paper source: `research/README.md` says the arXiv-style report is maintained outside the repository, and the only published surfaces here are `docs_en/` (MkDocs), `web/` and the READMEs. This note does not edit any of them and does not claim a publication update. Anyone who owns the external report must reconcile it with `handoff-evidence-ledger.md` by hand.

Rules for every sentence in a paper built from this outline:

1. A claim uses a row of the table in section 3 or it is not made.
2. Findings and hypotheses sit in separate sections (2 and 4) and are never mixed in one paragraph.
3. Nothing marked DO NOT QUOTE in the ledger appears, in text, figure or table.
4. Results from models trained on canonical v1/v2 are labelled in-family. No sentence calls them independent-benchmark results.
5. Nothing from an unfinished lane is quoted.

## 1. Outline

1. **Introduction.** Typed decisions (noul, choice, score) from one pass; what is replicated; the instrument and its resolving power.
2. **Instruments and data.** JevBench-public 231 proxy; dev 812; held-out 6,254 or 6,424; canonical v1/v2 freeze and hashes; item-level audits; the family-contamination finding and the V3 policy. Governance defects as a subsection (label bug, split drift, noul exclusion).
3. **Findings (measured).**
   3.1 Frozen readouts and size: 0.6B, 4B, 8B; what JevBench can and cannot separate.
   3.2 Readout geometry: pooled vs marker at 150M; judgement vs vocabulary-code at 4B as a bundle.
   3.3 Trained heads and adapters: nulls and regressions, with learning-rate dependence.
   3.4 In-family gains and the held-out gain.
   3.5 Score: ceiling and loss arms.
   3.6 Order dependence by architecture, including the shuffle control.
4. **Hypotheses and open questions (not findings).** Section 4 of this note.
5. **Teacher and data supply.** Jev vs Drex pilot as a pilot; gold-only design; V3 policy. Results sections stay empty until lanes finish.
6. **Threats to validity.** One seed per cell, 231-item instrument, in-family training data, host-only artifacts, post-hoc test families, retracted numbers and why.
7. **Corrections appendix.** The ledger, condensed.

## 2. Findings that may be stated (with scope)

See the table. "Cite as" is the exact scope sentence to carry.

## 3. Claim-to-evidence table

| id | claim (paper wording) | evidence | scope sentence to carry | ledger | state |
|---|---|---|---|---|---|
| C1 | On a 231-item proxy the frozen Qwen3-Reranker 4B and 8B are not separable (150 vs 149 correct, p=1.0), and the instrument could not detect a gap below 7.6 pp at 80% power | `36` | JevBench-public proxy, judgement readout, 231 items | L02 | finding |
| C2 | The 0.6B reranker is 53 to 54 items below 4B and 8B on the judgement readout, frozen | `36` | frozen, zero-shot; says nothing about adaptation | L03 | finding |
| C3 | The development set orders 8B above 4B by 6.0 pp | `36` | post-hoc nine-test family; ordering instrument, not capability | L02 | finding, weak |
| C4 | At 150M, the marker readout raised raw accuracy from 0.3117 to 0.4848 over pooled and removed the K collapse on synthetic distractors | `12-marker-readout-result` | one seed, separate models, 231 items | L01 | finding |
| C5 | A calibrated two-logit head on the frozen 4B is at parity with the vocabulary readout within noise (138 vs 150, p=0.058; dev 500 vs 478, p=0.121) | `38` | one seed; selected on the head eval split | L05 | finding |
| C6 | The panel-2 vocabulary-code readout scored 162 vs 149 for judgement on the frozen 4B (p=0.0725) | `50` | readout and objective differ; n.s. overall | L07 | finding, bundle |
| C7 | Per-option BCE LoRA at 1e-3 on full canonical v1 regresses by 14 items (135 vs 149, p=0.0161) | `49` (corrected labels) | one seed, one epoch; mechanism untested | L08 | finding |
| C8 | Panel-2 LoRA response to learning rate is non-monotone: 3e-5 within 1 item, 1e-4 loses 10, 3e-4 and 1e-3 collapse | `50` | one seed; 20,000-row plan | L13, L14 | finding |
| C9 | In-family validation rises with training: LoRA +1.3 pp, full fine-tuning +11.4 pp over 9,923 rows | `50`, `51`, `61` | in-family; LoRA and full-FT not swept at matched lr | L13 | finding, in-family |
| C10 | Canonical v3 `fullarm` raises held-out chance-corrected accuracy by 1.09 to 1.41 pp (three seeds) | `61` section 5 | held-out is in-family; JevBench unchanged | L12 | finding, in-family |
| C11 | Order sensitivity: legacy set-attention head 0 of 1,500 flips; frozen panel-2 22.9% of choices change under reversal; joint 0.6B 47 to 76% after shuffled training | `15`, `40`, `decision-v1-r1r3` (branch) | architecture-specific; joint figures exploratory, two seeds | L17, L18 | finding |
| C12 | Fixed candidate order in training adds a positional shortcut of 2 to 6 pp | `decision-v1-r1r3` | one pool, two seeds, 600 steps | L18 | finding, exploratory |
| C13 | Teacher KL does not beat gold CE in the joint 0.6B model (-1.3, -4.0 pp; -0.6, -1.5 shuffled) | `decision-v1-r1r3` | teacher-present subpool of 7,841 rows | L18, L23 | finding, exploratory |
| C14 | Score loss: pure RPS lowers RPS by 0.0062 (CI [0.0006, 0.0119]), accuracy flat, kappa lower | `53` | 4B full-FT, one seed | L15 | finding |
| C15 | Saved Jev beats Drex v2.0 Q4_K_M on noul gold accuracy by 11.3 pp (CI [2.5, 21]); choice and score show no detectable difference | note 76 (branch) | pilot, n=240, one row per cluster, quantised model | L26 | pilot finding |
| C16 | 171,864 of 234,285 canonical v2 rows belong to benchmark families, descendants, or constructed or execution tiers | note 71 (branch `integration/p1-audit-20261218`) | audit of frozen v2; unmerged note | L21 | finding, pending merge |

C16 cannot enter a paper until its note is merged or reviewed by the owner.

## 4. Hypotheses (not findings)

| id | hypothesis | why not a finding | what would test it |
|---|---|---|---|
| H1 | The marker readout beats pooled at 4B | no 4B run | matched pooled vs marker at 4B |
| H2 | Capacity beyond 4B helps | JevBench cannot resolve; dev gap is post hoc | a pre-registered instrument with power for a 6 pp gap |
| H3 | A matched-recipe 0.6B closes the gap to 4B | no adapted 0.6B result | `68`/`70` full arm (not started) |
| H4 | Per-option BCE rewards margin magnitude without ranking (`49` mechanism) | not an intervention | loss swap at fixed data and steps |
| H5 | The readout, not the objective, drives the panel-2 gain | confounded (L07) | judgement readout with listwise loss, or the reverse |
| H6 | A joint single-pass model can be made order-invariant by longer shuffled training, permutation averaging or a bidirectional block | untested remedies | R1-R3 follow-ups |
| H7 | K>=256 option sets are workable on a 0.6B one-forward LM-head readout | the unreviewed pilot (note 316, local branch) reports near-chance one-forward arms from K=32 with gold position randomised, on a 20-item synthetic sweep; not a finding until reviewed | independent review, then a larger sweep |
| H8 | Drex can serve as a teacher for choice and score | pilot is underpowered | the 1,000-row confirmation proposed in note 76 |
| H9 | Family-disjoint V3 data trains a model that transfers to benchmarks | no V3 rows exist | V3 batch evaluation after ingestion |
| H10 | Unified score reuses the choice scorer at no cost | design only | first trained score result |

## 5. Benchmark-training separation

- JevBench, `authored_holdout`, `authored144` and `dev_800` content is never in a training pool. The guards live in the family denylist and Bench1 freeze (note 71, branch), the V3 registry gate and the gold-only protected populations (note 77, branch).
- Any paper statement about transfer needs a training set that passes the family denylist. Models trained on v1/v2 are reported as in-family.
- Teacher labels (Jev, Drex) are stored under separate namespaces and never replace gold (note 76 section 6, `CLAUDE.md`).
- Evaluation sets are chosen before a run, and a JevBench number is not used to select among arms (`38` follows this; the exploratory R1-R3 matrix follows it too).

## 6. Blocked or pending items that gate the paper

| item | blocker |
|---|---|
| 0.6B LM-head results | complete but unreviewed, local branch only |
| V3 feasibility | no work committed |
| 0.6B matched full arm | budget amendment merge, 8-GPU idle window |
| committed reversed-order pass for panel-2 admission | not committed |
| official JevBench Intelligence score | not computed anywhere in the repository |
| external report reconciliation | owner of the external report |
