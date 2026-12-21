# Krino: Reverse-Engineering a Typed Decision Model (Jev System One)

**Status:** Draft v0.2 — expanded for P1 milestone. Provisional sections marked [PROVISIONAL] / [MISSING]. No fabricated references.
**Base commit:** cb3650a (paper draft) on 5673004. Evidence in `paper/evidence-ledger.md` and the 2026-12-21 claim-to-evidence matrix `paper/evidence-index.md`; that index supersedes the provisional/missing markers below without changing the draft's claims.

## Abstract
We replicate TypeSafe AI's Jev, a non-generative decision model that returns typed probabilities (noul/choice/score) in one forward pass. We build an open evaluation suite (JevBench), a 243K canonical corpus with leakage-controlled v2, and encoder+head replicas. This draft reports verified dataset forensics, position-bias probes, and latency levers; teacher-distillation and multi-arm ablations are tracked as open gaps.

## RQs
- **RQ1** Can an open encoder+head match Jev's choice accuracy?
- **RQ2** Does calibration (ECE/Brier) transfer without Jev's RLCD?
- **RQ3** How large is position bias, and is it display vs rank-driven?
- **RQ4** What is the latency/throughput Pareto vs Jev?

## 1 Introduction
LLMs optimised for chat are a poor fit for software-consumed decisions. Jev offers typed decisions with calibrated probabilities and ~70–500 ms latency (research/00-overview.md). We ask whether an open replica matches the accuracy/latency/calibration trade-off.

## 2 Background: Jev API
Three primitives per call: `noul` (bool prob), `choice` (K≤255), `score` (2–10 ordered levels). Parallel scoring. See `research/00-overview.md`, `research/01-api-testing.md`.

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

Research-only exploratory stage (per user priority): chosen rule char 5-grams, 128 perms, 32 bands, seed 42. Held-out never removed. Caveat: two materialisations differ in `split` field (GPU `768c4e53…` vs CPU `c4c07861…`); `research/67-coverage-gaps.md` quarantines v2 for V3 (do not train/eval on v2/heldout_6400/dev_800 in V3).

### 3.3 Synthetic & provenance
HF `oaklight/krino-data@c87b59e…` (280 files, 10 LFS). Lock `data/hf.lock` 273 files. Gaps/host reconciliation in `research/54-dataset-inventory.md` §1/§4.

## 4 Model
Backbone + marker readout + decision heads (research/02, 04, 12). Training: listwise/pairwise; 0.6B stage-1 and 4B FSDP2 smoke (commits c36a70e, 5673004). Score uses ordinal losses; calibration via ECE/Brier (research/39, 53). Teacher distillation uses CE/KL on Jev soft labels (see §6.3 gap).

## 5 Evaluation
JevBench (research/13-jevbench-public.md, 23-public-tier-power.md), abstention (research/30, 237), position-bias probes (research/46-position-probes.md / research/16-corpus-leakage-audit.md lineage), latency (research/13-throughput-levers.md, research/14-efficiency.md).

## 6 Results

### 6.1 Retrieval-style choice
Baselines in `research/33-zero-shot-logit-baselines.md`, `research/34-jevbench-zero-shot-logit.md`. Full trained results require V3 run (gap).

### 6.2 Position bias — 4 probes x K ladder (peer: krino-wt-position-bias)
Source: `research/46-position-probes.md` lineage (#357). K=52 natural cells reproduce: Banking77 72/200, CLINC150 146/200 (hashes `9b4fb0…`, `5e8ed1…`).

| Dataset | Natural spread (0–20%→80–100%) | Display spread | Dominant |
|---|---|---|---|
| Banking77 | 64.6→0.0% (64.6 pp) | 43.6→27.3% (20.2 pp) | class rank (6×) |
| CLINC150 | 82.6→59.1% (13.8 pp) | 86.2→52.0% (34.2 pp) | display (2.5×) |

K ladder: Banking77 dead tail from K=14 natural, never permuted; CLINC150 display gradient only at K=52. Caveat: probes fix K=52 draw and permutation; generalisation to other K draws untested. Trained 4-arms×2-seeds variant [MISSING — owner to provide; see gap matrix].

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

## 7 Limitations & Threats
V3 plans off-repo (research/50-plans.json only hashes); v2 split divergence; teacher labels cover ~98% of canonical; abstention eval single positive arm (research/67-coverage-gaps.md).

## References
Only files in this repo + TypeSafe docs in research/00-overview.md. No external papers invented.
