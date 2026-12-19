# Canonical research status and result provenance — 2026-12-18

**Status:** `已完成` as a reading of `main` `5673004` and local branches. It is the entry point for what Krino has and has not shown. Corrections are in `handoff-evidence-ledger.md` (ids `L01`..`L37`); this note cites those ids and does not repeat retired numbers. Historical notes stay unedited.

## 1. Question and instrument

Krino replicates a typed decision model (noul, choice, score) that returns probabilities from one forward pass. The acceptance instrument is the local 231-item JevBench-public proxy (easy 48, hard 111, original 72; 74 noul, 139 choice, 18 score). It is not the official score. It resolves about 9 to 11 pp between two arms (`23`, `37`, `61`), and the 812-row dev set resolves about 4.9 pp but is validated only as a checkpoint-ordering instrument (`36`).

## 2. What is established

Each line gives scope and source. Anything not listed here is `hypothesis`, `pending` or `unverified` in the ledger.

1. **Frozen post-trained readouts set the JevBench level.** Reranker-4B judgement readout 149 or 150 of 231 (re-score and in-process passes, one item apart); panel-2 vocabulary-code readout 162 of 231, a bundle of readout and objective, not significant overall (L07). `35`, `36`, `50`.
2. **JevBench does not rank 4B against 8B** (L02). The dev set orders 8B above 4B by 6.0 pp under a post-hoc test family. 0.6B frozen is 53 to 54 items below both on judgement.
3. **A marker readout beats a pooled readout at 150M** by 17.3 pp raw, one seed (L01). No 4B counterpart was run.
4. **Trained heads and adapters have not beaten the frozen readout on JevBench** at 4B, in the cells tested: per-option BCE LoRA regressed by 14 items (L08), a valid two-logit head is at parity (L05), panel-2 LoRA at 3e-5 is within 1 item and lr at or above 1e-4 loses or collapses (`50`). This is a statement about those recipes, one seed each, not about LoRA (L09).
5. **In-family validation rises with training** (L13): LoRA 3e-5 +1.3 pp, full fine-tuning 1e-5 +11.4 pp on the 9,923-row split. The held-out gain of the canonical v3 `fullarm` on 6,254 rows is +1.09 to +1.41 pp chance-corrected over three seeds (L12). These are in-family numbers.
6. **Order dependence is architecture-specific** (L17, L18). The legacy set-attention head has zero flips by construction. Single-pass readouts do not. The joint model at 0.6B flips 47 to 76% of items under reversal after shuffled training.
7. **Score is hard for panel-2 at any capacity tried.** Score validation accuracy sits at 0.466 to 0.498 on 1,111 rows across LoRA and full fine-tuning; pure RPS lowers RPS by 0.0062 and costs kappa (`51`, `53`; L15).
8. **Engineering is validated, not science.** Accumulation, skip-only and rank-normalisation fixes (`59`, `60`, `62`), FSDP2 prototype (`69`), the 0.6B memory preflight and 4-GPU smoke (`70`).

## 3. Corrected readings of earlier conclusions

| earlier reading | now |
|---|---|
| capacity plateaus at 4B (`36` branch) | withdrawn; the instrument cannot separate 4B and 8B (L02) |
| pooled readout caused the 150M failure | supported at 150M, one seed; untested at 4B (L01) |
| the head is the bottleneck (`13`) | the first head recipes were; a calibrated trained projection is at parity (L04, L05) |
| panel-2 beats judgement because of the readout | readout plus objective plus one forward (L07) |
| LoRA does not generalise / does not work | not shown either way; the instrument and in-family validation cannot decide (L09, L13) |
| order bias is zero | only for the legacy head (L17) |
| noul accuracy figures from the first judgement pass | retracted label bug (L19) |
| v1/v2 are clean | item-level clean only; v2 is benchmark-family contaminated (L21) |
| a global head helps the joint model | fixed-order shortcut; gone under shuffling (L18) |

## 4. Data state

| item | value | source |
|---|---|---|
| canonical v1 | `krino-canonical-243366.jsonl`, sha256 `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6` | `66` |
| canonical v2 | 234,285 rows, sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`; 6,424 held-out ids; 219,019 gold, 15,266 execution | `66`, `73-canonical-v2-supplemental.json` (branch) |
| archived v2 variant | `768c4e53…`, 565 split-only differences | `66` |
| family audit of v2 | 62,421 allowed rows (9 pure-generation synthetic domains), 171,864 denied | note 71 on `integration/p1-audit-20261218` (unmerged) |
| owner policy 2026-12-18 | new V3 data excludes benchmark families, including their train splits and derivatives | V3 registry and ingest notes (unmerged) |
| V3 rows acquired | 0 | ingest note, registry README |

Training the evaluated models used v1/v2 under the pre-policy rules. Future training under V3 must not use any benchmark family; the guard fails closed (V3 registry, `data/v3/README.md` on `feat/v3-batch-registry`). Hashes in this table were pasted from the source notes, not retyped.

## 5. Lane status

| lane | status | provenance |
|---|---|---|
| 0.6B matched LoRA vs frozen vs full-FT (`68`) | preregistered; full arm `未开始`; blocked on amended budget merge and an 8-GPU idle window | `70` on `main` |
| 0.6B LM head, K>=256 | runs complete, note 316 committed locally, unreviewed; frozen only, no arm beat native yes/no | L30 |
| P0 unified score | implemented, no trained result | L16, L29 |
| Jev vs Drex teacher | pilot done, n=240; only noul separates | L26 |
| gold-only baseline | counts and design only | L28 |
| joint R1-R3 | exploratory two-seed result; shuffled control done | L18, L23 |
| V3 registry / ingest / eval | tooling, no rows, no results | L32 to L34 |
| V3 feasibility | pending, no commit | L35 |
| Track A / A2 | engineering regression and a preregistration; no scientific claim | L36 |

## 6. Provenance rules for new numbers

A number enters a paper-facing document only with an artifact path or a commit that reproduces it. Two cells in the existing record fail this: the order-averaged admission pass (`50`) and the 19-entry aggregate cells (L14, L25). Run directories on hosts are not artifacts for this purpose until committed or hashed in a manifest. Any run launched from a `git archive` records `git.commit = unresolved` (`70` section 5); registered runs need a clean checkout at a merged commit.
