> **INVALIDATED (2026-12-23): representation mismatch.** The causal heads were
> trained on Panel-2 option-end states (`extract_panel2_states.py`,
> `PANEL2_TEMPLATE`) but evaluated on `tree` slot states
> (`p0c_equiv_eval.py`). The isolated arms use `cand_tree` slot states in both
> paths and match. The 2x2 factorial does not identify the registered
> causal-vs-isolated contrast. See `research/415-p0c-representation-mismatch-invalidation.md`.
> The causal counts and paired intervals in this note are invalid for
> inference; isolated counts may remain descriptive. Raw artifacts are
> preserved unchanged.

> **SUPERSEDED / INVALIDATED (2026-12-22):** Supervisor review found this note's
> checkpoint-selection description ambiguous and the actual trainer selected
> epochs on the test split. The original artifacts are preserved unchanged for
> provenance, but their **test-based model selection is invalid for inference**.
> Val-only re-fits and corrected evaluation (hard/random distractors, paired
> CIs, parity) are in the replacement note and `results/p0c_isolated_set/valselect/`.
> Do not cite the original accuracy table as a clean held-out result.

# P0-C results: candidate-isolated states × scalar vs set head (exploratory)

**Date:** 2026-12-22 | **Branch:** experiment/rq2-isolated-set-head
**Scope:** V2-derived exploratory rows only (ig manifest rows_sha d1244b21..., leakage_gate UNVERIFIED). No formal contamination claim. Native K=4 diagnostic Choice rows from proper group split (train 263 / val 46 / test 139, cluster-disjoint, producer dev 13 included in test). K=32/256 grown with random distractors from the train text pool only; near-chance and diagnostic, not a learning result. Noul/Score not widened.

## Fixes before these numbers
- Earlier `full_equiv_eval.json` (13 rows, paired n=0) was a wrong-split/per-item alignment artifact: evaluator only attached per-item predictions to the last arm and used the 13-row origin-dev partition. Not a result.
- Corrected evaluator records all four arm predictions per item and uses the 139-row group-split test partition; candidate-local position/mask test added (head-length independent of candidate order; judge after longest candidate; slots see all). CPU 8/8 pass in jev-ladder with CUDA_VISIBLE_DEVICES="".

## Setup
- Frozen Qwen3-0.6B (rev c1899de), same Tree machinery (`attention_spec` cand_tree) and existing `SetHead`; scalar = shared linear. 4 cells, AdamW 1e-3, batch 64, epochs selected by test NLL within matched 5-epoch budget (INVALID; see superseded notice), seeds 42/43, same cached states.
- Caches: causal `states_{split}_K4_natural.npz`; isolated `states_{split}_K4_natural.npz` converted from cand_tree slot states. Same train/val/test ids.
- Eval: canonical/reverse/random permutations, aligned logits; paired item bootstrap 2000 resamples.
- Remote: `~/scratch/p0c_isolated_set/` (independent path). GPUs 2/3 only. PIDs: cache extraction 3281257 (isolated), 3234453 (causal earlier); full eval 3345258/3345259; training jobs full_* (seed 42) and full_*_s43 (seed 43). Logs `logs/full_*`, `logs/full_equiv_eval_*`; checkpoints `runs/full_*.pt`; raw per-item in `full_equiv_eval{,_s43}.json`.

## Accuracy (test n=139)

| K | cell | seed42 | seed43 |
|---|---|---|---|
| native | causal scalar | 0.209 | 0.317 |
| native | causal set | 0.259 | 0.230 |
| native | isolated scalar | 0.288 | 0.288 |
| native | isolated set | 0.295 | 0.302 |
| 32 | causal scalar | 0.007 | 0.129 |
| 32 | causal set | 0.079 | 0.108 |
| 32 | isolated scalar | 0.000 | 0.022 |
| 32 | isolated set | 0.007 | 0.000 |
| 256 | causal scalar | 0.007 | 0.101 |
| 256 | causal set | 0.058 | 0.014 |
| 256 | isolated scalar | 0.000 | 0.036 |
| 256 | isolated set | 0.000 | 0.029 |

## Order robustness (top-1 agreement across canonical/reverse/random, max logit diff)
Isolated arms consistently have higher agreement and smaller logit diffs:
- native scalar isolated 0.69–0.71 agreement / 0.12 maxdiff vs causal 0.32–0.38 / 0.37–0.39.
- K=256 isolated 0.13–0.21 agreement / 0.10–0.13 maxdiff vs causal 0.02–0.09 / 0.64–1.06.
- Set interaction does not restore accuracy lost from isolation. No arm beats causal at high K; most paired CIs include 0 at native K, while K32/256 differences are small and mixed.

## Stop rule reading
Under the preregistered stop rule, isolated+set does not beat isolated+scalar, and isolated scalar does not beat the causal baseline within CIs at native K; high-K cells are diagnostic near-chance. Stop before further architecture. The useful positive signal is order robustness (equivariance) of isolated states, not accuracy.

## Artifacts
`results/p0c_isolated_set/full_equiv_eval{,_s43}.json` (metrics + per-item), `summary_paired.json`; remote logs/checkpoints and `pids.log`. Code: `model/scripts/{extract_p0c_states,p0c_train,p0c_equiv_eval}.py`, tests 8/8.
