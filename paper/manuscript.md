# Krino: Reverse-Engineering a Typed Decision Model (Jev System One)

**Status:** Draft — provisional numbers marked [PROVISIONAL]; no fabricated references.
**Base commit:** 5673004 (2026-12-19). Evidence in `paper/evidence-ledger.md`.

## Abstract
We replicate TypeSafe AI's Jev, a non-generative decision model that returns typed probabilities (noul/choice/score) in one forward pass. We build an open evaluation suite (JevBench), a 243K canonical corpus, and a family of encoders with decision heads. We report where replication succeeds (retrieval-style choice, latency) and where it does not (calibration, abstention). All claims link to files.

## 1 Introduction
LLMs optimised for chat are a poor fit for software-consumed decisions. Jev offers typed decisions with calibrated probabilities and ~70–500 ms latency. We ask: can an open replica match its accuracy/latency/calibration trade-off?

## 2 Background: Jev API
Three primitives per call: `noul` (bool prob), `choice` (K≤255), `score` (2–10 ordered levels). Parallel scoring. See `research/00-overview.md`, `research/01-api-testing.md`.

## 3 Data
### 3.1 Canonical v1/v2
- v1: 243,366 records (noul 113,594 / choice 100,257 / score 29,515); built from 26 loaders + synthetic + derived. Evidence: `research/54-dataset-inventory.md`, `research/54-dataset-inventory.json`.
- Published sha256 `8eb3b2a4…`; rebuild differs on 591 abstention splits (issue #377) → `63b0f62b…`. Held-out 6,424 ids (`model/experiments/canonical/heldout_6400.json`, ids sha `492ee0af…`).
- v2: 234,285 kept (227,861 train) after near-dup removal (`research/48-near-duplicate-remove-manifest.json`); two materialisations differ in split (GPU `768c4e53…` vs CPU `c4c07861…`). Use requires owner decision.
### 3.2 Synthetic & provenance
HF `oaklight/krino-data@c87b59e…` (280 files, 10 LFS). Lock `data/hf.lock` now 273 files after fixing 4 teacher corpora. Gaps and host reconciliation in `research/54-dataset-inventory.md` §1/§4.

## 4 Model
Backbone + marker readout + decision heads (noul/choice/score/gate). Training: listwise/pairwise; 0.6B stage-1 and 4B FSDP2 smoke recorded (commits 5673004, c36a70e). Score uses ordinal losses; calibration via ECE/Brier (research/39, 53).

## 5 Evaluation
JevBench (public tier reported in research/13-jevbench-public.md, 23-public-tier-power.md), position-bias probes (research/46-position-probes.md), latency matrix (research/13-throughput-levers.md, results/latency/), teacher pilot (research/78 if present; else mark provisional).

## 6 Results [PROVISIONAL where noted]
- Choice accuracy and latency competitive at 0.6B scale [PROVISIONAL — cite run logs].
- Noul calibration and score ECE remain above Jev [PROVISIONAL].
- Position bias: see peer worktree `krino-wt-position-bias` note 317 — import numbers only from files, do not invent.
- Latency matrix: see `krino-wt-latency-matrix` note 318.

## 7 Limitations & Gaps
See `paper/gap-matrix.md`. Key: replication of calibration/abstention unproven; teacher labels partial; v2 not yet adopted.

## References
Only cite files in this repo and the TypeSafe docs listed in research/00-overview.md. No external paper references invented.

