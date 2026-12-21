# 317b. Hard-distractor and long-candidate gates on the existing trained adapters

Scope: gate-only evaluation of the 8 adapters from note 317a (4 arms x seeds 42, 43). No training, no new data. Same 100 items from the same rows (`rows_sha256 d1244b21de4c…`), probe seed 0, pinned code tree `d309efd`, `smoke: true` at run time (manifest `UNVERIFIED`; leakage verified afterwards on the same digest, see 317a). `code_commit` is not recorded in the artifacts.

Cells per adapter: hard distractors K=32 and K=256, and random distractors with candidates 3x longer at K=32. Artifacts: `results/position_bias/hardgate_v3/` (24 gate JSONs, `summary.tsv`, `hardgate_launcher.sh`).

## Result

All 24 cells: verdict STOP, cell status FAIL. The flip CI lower bound is above 0.10 in every cell (minimum 0.110, s43 cand_tree hard K=32). Per-K files give single-cell results only, so this is not a K<=256 GO/STOP.

| arm | hard K=32 flip | hard K=256 flip | long x3 K=32 flip | hard K=32 acc | hard K=256 acc |
|---|---|---|---|---|---|
| list_score_cand_tree | 0.153-0.216 | 0.244-0.277 | 0.191-0.199 | 0.183 | 0.213-0.222 |
| panel2 | 0.659-0.665 | 0.969 | 0.666-0.668 | 0.288-0.292 | 0.087-0.096 |
| list_score_chain | 0.666-0.703 | 0.794-0.843 | 0.659-0.696 | 0.249-0.251 | 0.184-0.205 |
| marker_causal | 0.593-0.608 | 0.603-0.612 | 0.581-0.609 | 0.282-0.298 | 0.280-0.304 |

Ranges are over seeds 42 and 43. Per-cell values with CI lower bounds and primacy gap are in `summary.tsv`.

## Reading

- Harder distractors and longer candidates did not change the ordering found with random distractors (317a): cand_tree has the lowest flip, panel2 collapses at K=256 (accuracy below 0.10, primacy gap 0.39-0.58).
- cand_tree flip stays 0.15-0.28, above the 0.10 gate. Its accuracy is 0.18-0.22, below the frozen native head on the same cells (0.36-0.39 at hard K=32 in the logs), so the trained adapter is not a quality gain on this set.
- Chain has negative primacy gap (-0.19 to -0.27): a recency tilt.

## Limits

- Same 100 items and probe seed in every run; two seeds share the evaluation sample.
- The holdout shares producer generators with the training rows (not an independent dev). 46% of candidate texts also occur in training rows (317a).
- `smoke: true`: no loader-verified leakage report at run time.
- No fp32 equivariance rerun of the trained cand_tree adapters. No content-null decomposition.
- No per-item correctness is stored, so no paired between-arm test.
