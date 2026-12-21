# 320: V2 exploratory per-row readout — Tree/Chain/Panel-2/Marker at K=32/256 on Choice, Noul, Score

Status: exploratory and 已完成. Per-row probes: 已完成 and 已验证 (64 of 64 cells `status: ok`; the per-item logs recompute the stored summaries and all 16 pre-existing choice gate files to within 3.8e-9). Latency/VRAM: 已完成 for 8 of 8 V2 gold-plan adapters and 4 of 4 seed-42 V3 adapters at ctx 1024 and 4096. Paired tests: 已完成 (same items, same orders). Held-out claim: none. The V2-derived rows are quarantined (`leakage_gate: UNVERIFIED_EXPLORATORY`) and every row is tagged exploratory.

## Answers first

1. **V2 gold-plan adapters collapse at K=32/256.** On the plan-order V2 rows, the four V2 gold-plan adapters (trained on natural-K lists only) score at natural K: panel-2 0.382/0.383, marker 0.376/0.366, chain 0.296/0.298, tree 0.250/0.276 (seeds 42/43). At K=32 the best arm is marker 0.178/0.185 and the others are 0.05 to 0.09; at K=256 marker is 0.117/0.110 and the others 0.025 to 0.048. Panel-2 and chain flip their top-1 choice on 95% to 99.6% of order pairs at K=256 (chance 1/K is 0.031 at K=32 and 0.004 at K=256).
2. **The V3 choice-trained adapters hold up at K=32/256 on the same V2 rows.** At K=32: marker 0.351/0.355, tree 0.300/0.241, chain 0.263/0.258, panel-2 0.219/0.223; at K=256: marker 0.300/0.302, tree 0.292/0.288, chain 0.177/0.210, panel-2 0.035/0.034. Tree keeps the lowest top-1 flip (0.16 to 0.20 at K=256); marker is 0.58 to 0.62; chain 0.75 to 0.84; panel-2 0.99.
3. **On choice rows (V3 clean-row test split, 100 items), the paired tests separate the arms.** At K=256, tree beats chain by +0.290 (s42, exact McNemar p=3.7e-9) and +0.260 (s43, p=2.6e-6); tree is not different from marker (+0.06 p=0.42; +0.16 p=0.014) or panel-2 (+0.07/+0.06, p>=0.32). Tree flips 0.20 to 0.28 against chain 0.81 to 0.84 and panel-2 0.96 to 0.97. At K=32 tree beats chain (+0.260/+0.180) and marker is the highest-accuracy arm (0.294 to 0.302) but flips 0.57 to 0.60.
4. **Latency and peak memory depend on the arm, not on training.** Merged V3 adapters and merged V2 gold-plan adapters give the same numbers within noise at ctx 1024, 64 tokens per option: panel-2 30 ms / 1.56 GiB (K=32) and 231 ms / 3.54 GiB (K=256); marker 35 ms / 1.63 and 301 to 305 ms / 4.05; chain 34 ms / 1.61 and 287 to 291 ms / 3.95; tree 45 ms / 1.64 and 645 to 656 ms / 5.07. Tree costs 2.2x to 2.3x chain and marker at K=256.
5. **No answer on held-out quality.** V2 is contaminated (leakage gate FAIL for V3), the 100 items per cell are a subsample, and 376 of the 2999 V2 rows share a normalised state text with another row. Every number here is exploratory. Do not quote them as a gate or as P2.

## Setup

- **Probe code**: commit `97dd61b` on branch `experiment/paired-per-item-probe` (based on `103ea0f`). Adds `--per-item-output` (one meta row: code, model, adapter, data and args hashes plus `config_sha256`; one row per item and order: `sample_id`, `order_family`, `run_index`, `display_to_natural`, `gold`, `gold_slot`, `top1`, `top1_slot`, `correct`, `scores`, `code_of_slot`; no wall-clock content), `--exploratory-rows` (flat rows without a manifest gate, tagged exploratory) and per-cell `wall_s` and `peak_vram_gib`. Score layout is the LM-head pilot's layout (`lmhead_pilot.arm_panel2`, `arm_marker`, cand-tree mask), attention sdpa, bf16, Qwen3-Reranker-0.6B revision `e61197ed...`.
- **Tests (torch-free, laptop CPU)**: `python -m pytest tests/test_position_bias_probe_per_item.py tests/test_paired_per_item.py tests/test_position_bias.py tests/test_position_bias_train.py tests/test_lmhead_readout.py -q` → 129 passed: 14 probe per-item tests, 5 paired tests, 55 position-bias, 55 lmhead readout. `--selftest` and `--dry-run` still work.
- **Adapters** (merged before scoring, LoRA r16 a32 last 8 blocks):
  - V3 adapters: the eight choice-trained adapters of note 319 (`ig_run_d309efd_s42/s43`), sha256 prefixes seed 42 panel-2 ce4a8931, chain 41f4bbf2, marker fec00325, tree 0445788b; seed 43 4c3a1ce8, 0988bbf1, 0dfd2932, e8845f51. Trained on V3 choice rows with K 8 to 64 random distractors.
  - V2 gold-plan adapters (peer session): tree s42 a36bb355 / s43 571c9e81, chain s42 34e15cc0 / s43 258018fc, marker s42 81a06d40 / s43 4d28148f (plan `cbc3dbda...`, 2400 train items, 3 epochs, lr 3e-5). Panel-2 e3 adapters (`e3_s42_ce`, `e3_s43_ce`) were stored as a bare `lora` state; a wrapper with the same cfg (`rank 16, alpha 32, last_n_layers 8`) was written locally and merged by the probe (wrapper sha 71f3ca9b / c1e4f2b5; source lora.pt sha 6199a737 / a9a2e60e; shapes identical to the V3 panel-2 adapter).
- **Choice rows**: the clean-row test split of `ig/rows.jsonl` (sha `d1244b21...`, 139 protected rows, smoke manifest), 100 items sampled by probe seed 0, `n_random` 10 (24 orders per item at most).
- **V2 exploratory rows** (`v2_rows_manifest_plan_order.json`): built by `model/scripts/build_v2_planorder_rows.py` from `plan_indep` val (3000 items, plan sha `86dae18a...`) with `build_rows(plan, noul_gold="role")` and plan option order; 2999 rows written (1 skipped: `apigen-next-00183`, duplicate option texts), sha `a8842812...`: choice 1426, noul 872, score 701, interleaved round-robin. The probe takes 100 items (`--n-items 100`): 46 choice, 30 noul, 24 score. An earlier canonical-order rows file (built with `options_for`, sha `2153e3e1...`) was replaced because its option order differs from the plan's per-row permutation; those cells stay on the host under `runs/v2exp` and are not used here.
- **Independent overlap checks** (`overlap_checks_planorder.json`, normalised state sha256 and ids): vs the gold-plan **train** split (2400 items): 0 ids, 0 states; vs the gold-plan **val** split (1500 items): 0 ids, 1 shared state text (`synthetic-commonsense_decision-0060-choice-0` and `commonsenseqa-train-02191`, "Where do you see tiny bottles of shampoo when away from home?"); vs the V3 `ig/rows.jsonl` (448 rows): 0 ids, 0 states; vs JevBench (231 items): 0 ids, 0 states; vs dev_800 (828 items): 0 ids, 0 states. Within the eval rows, 376 share a normalised state text (so item-level bootstrap is not a cluster bootstrap).
- **Verification**:
  - Every cell's stored report point (28 fields) equals `pb.analyze` recomputed from the per-item log: max abs diff 5.1e-10 on choice, 3.0e-10 on V2 rows with V3 adapters, 0.0 on V2 rows with V2 adapters (`paired_*.json` `stored_check`).
  - The 16 new choice logs, cut to the 6 random orders of the earlier pre-registered gates, reproduce the existing `gate_k32.json` and `gate_k256.json` summaries (both seeds, 4 arms, 28 fields) with max abs diff 3.8e-9 (`old_gate_reproduction_check.json`).
  - On the same 100 natural-K items the probe's canonical top-1 matches the peer session's `v2arch_eval` predictions 92 to 100 of 100 items (panel-2 100/100 both seeds; chain 95 and 98; marker 95 and 97; tree 92 and 95); reverse 93 to 100. The differences are bf16 near-ties (score gaps of about 0.06 to 0.12 on both sides, e.g. -1.438 against -1.375) (`probe_vs_v2arch_eval_agreement.json`).
- **Outputs**: `results/v2_exploratory/`. Full per-item logs with all orders and score vectors, and the 2999-row files, stay on the training host (`scratch/v2bench/`); their sha256 is in `cells_*.json` (`per_item_sha256`). Repo holds the cell summaries, paired comparisons, canonical-order per-item predictions (`cells_*_per_item_canonical.jsonl`), latency rows, manifests and overlap checks.

## Tables (probe seed 0, `n_random` 10, wall in seconds under 1 to 4 concurrent probes, peak VRAM from the probe)

### Choice rows, V3 adapters (100 protected test items)

| arm | seed | K | acc | 95% CI | top-1 flip | primacy gap | choice | noul | score | wall s | peak VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| panel-2 | 42 | 32 | 0.284 | [0.229, 0.336] | 0.657 | -0.077 | - | - | - | 127 | 1.6 |
| marker | 42 | 32 | 0.302 | [0.260, 0.340] | 0.601 | -0.097 | - | - | - | 138 | 1.6 |
| chain | 42 | 32 | 0.245 | [0.215, 0.276] | 0.686 | -0.262 | - | - | - | 137 | 1.6 |
| tree | 42 | 32 | 0.208 | [0.149, 0.273] | 0.217 | -0.031 | - | - | - | 187 | 1.6 |
| panel-2 | 43 | 32 | 0.279 | [0.233, 0.329] | 0.673 | -0.113 | - | - | - | 129 | 1.6 |
| marker | 43 | 32 | 0.294 | [0.246, 0.340] | 0.569 | -0.191 | - | - | - | 140 | 1.6 |
| chain | 43 | 32 | 0.237 | [0.207, 0.273] | 0.661 | -0.254 | - | - | - | 137 | 1.6 |
| tree | 43 | 32 | 0.201 | [0.135, 0.278] | 0.159 | -0.030 | - | - | - | 191 | 1.6 |
| panel-2 | 42 | 256 | 0.091 | [0.077, 0.106] | 0.964 | +0.583 | - | - | - | 279 | 1.8 |
| marker | 42 | 256 | 0.280 | [0.233, 0.324] | 0.595 | -0.136 | - | - | - | 591 | 2.3 |
| chain | 42 | 256 | 0.195 | [0.175, 0.219] | 0.812 | -0.206 | - | - | - | 514 | 2.2 |
| tree | 42 | 256 | 0.221 | [0.163, 0.290] | 0.276 | +0.026 | - | - | - | 1533 | 2.3 |
| panel-2 | 43 | 256 | 0.085 | [0.072, 0.102] | 0.969 | +0.438 | - | - | - | 145 | 1.8 |
| marker | 43 | 256 | 0.268 | [0.223, 0.318] | 0.559 | -0.216 | - | - | - | 235 | 2.3 |
| chain | 43 | 256 | 0.198 | [0.171, 0.224] | 0.763 | -0.208 | - | - | - | 271 | 2.2 |
| tree | 43 | 256 | 0.274 | [0.200, 0.350] | 0.258 | +0.013 | - | - | - | 1589 | 2.3 |

### V2 exploratory rows (100 items: 46 choice, 30 noul, 24 score), V3 choice-trained adapters

### v2plan
| arm | seed | K | acc | 95% CI | top-1 flip | primacy gap | choice | noul | score | wall s | peak VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| panel-2 | 42 | natural | 0.353 | [0.279, 0.417] | 0.518 | -0.114 | 0.36 | 0.47 | 0.20 | 68 | 1.7 |
| marker | 42 | natural | 0.354 | [0.281, 0.420] | 0.494 | -0.001 | 0.38 | 0.42 | 0.22 | 67 | 1.7 |
| chain | 42 | natural | 0.284 | [0.241, 0.323] | 0.661 | +0.042 | 0.22 | 0.43 | 0.22 | 106 | 1.7 |
| tree | 42 | natural | 0.322 | [0.234, 0.402] | 0.160 | +0.032 | 0.22 | 0.58 | 0.18 | 104 | 1.7 |
| panel-2 | 43 | natural | 0.351 | [0.280, 0.419] | 0.500 | -0.174 | 0.36 | 0.45 | 0.20 | 67 | 1.7 |
| marker | 43 | natural | 0.357 | [0.284, 0.424] | 0.430 | -0.093 | 0.38 | 0.38 | 0.28 | 109 | 1.7 |
| chain | 43 | natural | 0.306 | [0.257, 0.358] | 0.691 | -0.119 | 0.21 | 0.50 | 0.24 | 64 | 1.7 |
| tree | 43 | natural | 0.286 | [0.196, 0.362] | 0.167 | +0.043 | 0.19 | 0.55 | 0.13 | 108 | 1.7 |
| panel-2 | 42 | 32 | 0.219 | [0.180, 0.257] | 0.808 | -0.182 | 0.27 | 0.23 | 0.11 | 104 | 1.8 |
| marker | 42 | 32 | 0.351 | [0.296, 0.396] | 0.556 | -0.192 | 0.41 | 0.41 | 0.17 | 113 | 1.8 |
| chain | 42 | 32 | 0.263 | [0.231, 0.293] | 0.738 | -0.221 | 0.22 | 0.33 | 0.26 | 208 | 1.8 |
| tree | 42 | 32 | 0.300 | [0.228, 0.386] | 0.174 | +0.016 | 0.27 | 0.30 | 0.36 | 211 | 1.8 |
| panel-2 | 43 | 32 | 0.223 | [0.181, 0.264] | 0.798 | -0.186 | 0.29 | 0.19 | 0.14 | 91 | 1.8 |
| marker | 43 | 32 | 0.355 | [0.314, 0.395] | 0.583 | -0.262 | 0.38 | 0.43 | 0.20 | 207 | 1.8 |
| chain | 43 | 32 | 0.258 | [0.221, 0.289] | 0.709 | -0.238 | 0.19 | 0.36 | 0.26 | 100 | 1.8 |
| tree | 43 | 32 | 0.241 | [0.168, 0.330] | 0.184 | -0.009 | 0.23 | 0.31 | 0.18 | 220 | 1.8 |
| panel-2 | 42 | 256 | 0.035 | [0.028, 0.044] | 0.992 | +0.375 | 0.02 | 0.05 | 0.03 | 205 | 2.2 |
| marker | 42 | 256 | 0.300 | [0.241, 0.345] | 0.578 | -0.267 | 0.34 | 0.37 | 0.14 | 325 | 2.7 |
| chain | 42 | 256 | 0.177 | [0.156, 0.204] | 0.835 | -0.187 | 0.15 | 0.20 | 0.20 | 598 | 2.6 |
| tree | 42 | 256 | 0.292 | [0.208, 0.380] | 0.203 | -0.003 | 0.33 | 0.22 | 0.32 | 1772 | 2.8 |
| panel-2 | 43 | 256 | 0.034 | [0.027, 0.043] | 0.992 | +0.352 | 0.02 | 0.05 | 0.03 | 155 | 2.2 |
| marker | 43 | 256 | 0.302 | [0.252, 0.339] | 0.619 | -0.294 | 0.32 | 0.39 | 0.16 | 399 | 2.7 |
| chain | 43 | 256 | 0.210 | [0.181, 0.235] | 0.753 | -0.221 | 0.15 | 0.31 | 0.19 | 327 | 2.6 |
| tree | 43 | 256 | 0.288 | [0.207, 0.363] | 0.159 | +0.018 | 0.26 | 0.30 | 0.33 | 1415 | 2.8 |

### V2 exploratory rows, V2 gold-plan adapters

### v2archplan
| arm | seed | K | acc | 95% CI | top-1 flip | primacy gap | choice | noul | score | wall s | peak VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| panel-2 | 42 | natural | 0.382 | [0.322, 0.435] | 0.649 | +0.246 | 0.37 | 0.48 | 0.28 | 107 | 1.7 |
| marker | 42 | natural | 0.376 | [0.326, 0.430] | 0.656 | +0.168 | 0.34 | 0.45 | 0.34 | 84 | 1.7 |
| chain | 42 | natural | 0.296 | [0.254, 0.336] | 0.701 | +0.609 | 0.23 | 0.45 | 0.22 | 65 | 1.7 |
| tree | 42 | natural | 0.250 | [0.176, 0.335] | 0.219 | +0.012 | 0.19 | 0.40 | 0.18 | 105 | 1.7 |
| panel-2 | 43 | natural | 0.383 | [0.329, 0.434] | 0.664 | +0.266 | 0.37 | 0.50 | 0.26 | 67 | 1.7 |
| marker | 43 | natural | 0.366 | [0.309, 0.423] | 0.630 | +0.174 | 0.34 | 0.43 | 0.33 | 67 | 1.7 |
| chain | 43 | natural | 0.298 | [0.251, 0.343] | 0.689 | +0.579 | 0.23 | 0.47 | 0.22 | 67 | 1.7 |
| tree | 43 | natural | 0.276 | [0.195, 0.363] | 0.223 | +0.011 | 0.19 | 0.48 | 0.17 | 139 | 1.7 |
| panel-2 | 42 | 32 | 0.080 | [0.063, 0.099] | 0.952 | +0.016 | 0.11 | 0.08 | 0.04 | 185 | 1.8 |
| marker | 42 | 32 | 0.178 | [0.147, 0.212] | 0.858 | +0.445 | 0.23 | 0.11 | 0.16 | 150 | 1.8 |
| chain | 42 | 32 | 0.060 | [0.052, 0.066] | 0.970 | +0.819 | 0.05 | 0.08 | 0.05 | 106 | 1.8 |
| tree | 42 | 32 | 0.051 | [0.020, 0.092] | 0.266 | -0.004 | 0.05 | 0.06 | 0.04 | 213 | 1.8 |
| panel-2 | 43 | 32 | 0.085 | [0.068, 0.101] | 0.952 | +0.041 | 0.11 | 0.08 | 0.05 | 96 | 1.8 |
| marker | 43 | 32 | 0.185 | [0.152, 0.224] | 0.842 | +0.394 | 0.23 | 0.12 | 0.19 | 104 | 1.8 |
| chain | 43 | 32 | 0.058 | [0.051, 0.064] | 0.970 | +0.792 | 0.05 | 0.07 | 0.05 | 106 | 1.8 |
| tree | 43 | 32 | 0.064 | [0.033, 0.098] | 0.308 | -0.017 | 0.06 | 0.08 | 0.06 | 290 | 1.8 |
| panel-2 | 42 | 256 | 0.025 | [0.020, 0.032] | 0.996 | +0.403 | 0.01 | 0.05 | 0.02 | 317 | 2.2 |
| marker | 42 | 256 | 0.117 | [0.086, 0.150] | 0.881 | +0.379 | 0.17 | 0.06 | 0.10 | 475 | 2.7 |
| chain | 42 | 256 | 0.040 | [0.034, 0.045] | 0.995 | +0.627 | 0.04 | 0.04 | 0.03 | 314 | 2.6 |
| tree | 42 | 256 | 0.048 | [0.017, 0.093] | 0.426 | -0.001 | 0.05 | 0.04 | 0.04 | 1797 | 2.8 |
| panel-2 | 43 | 256 | 0.025 | [0.019, 0.032] | 0.996 | +0.394 | 0.01 | 0.05 | 0.01 | 156 | 2.2 |
| marker | 43 | 256 | 0.110 | [0.080, 0.145] | 0.867 | +0.271 | 0.16 | 0.05 | 0.09 | 351 | 2.7 |
| chain | 43 | 256 | 0.039 | [0.034, 0.045] | 0.995 | +0.611 | 0.04 | 0.04 | 0.03 | 297 | 2.6 |
| tree | 43 | 256 | 0.042 | [0.011, 0.083] | 0.419 | -0.011 | 0.04 | 0.04 | 0.04 | 1637 | 2.8 |

## Paired comparisons (same seed, same 100 items and orders; exact McNemar on canonical top-1; paired bootstrap 2000 draws over items; full lists in `paired_*.json`)

Choice rows, V3 adapters:
- K=32: tree - chain +0.260 (s42, p=8.7e-7) and +0.180 (s43, p=0.0014); tree - marker -0.030 (p=0.77) and -0.060 (p=0.47); tree - panel-2 +0.160 (p=0.014) and +0.090 (p=0.15); marker - chain +0.290 / +0.240; marker - panel-2 +0.190 / +0.150.
- K=256: tree - chain +0.290 (p=3.7e-9) and +0.260 (p=2.6e-6); tree - marker +0.060 (p=0.42) and +0.160 (p=0.014); tree - panel-2 +0.070 (p=0.32) and +0.060 (p=0.42); marker - chain +0.230 / +0.100; marker - panel-2 +0.010 (p=1) / -0.100 (p=0.087); chain - panel-2 -0.220 / -0.200.

V2 rows, V3 adapters (`paired_v2plan.json`, per-tier lists in `comparisons_by_tier`):
- K=32: tree - chain +0.260 / +0.180; marker - chain +0.290 / +0.240; marker - panel-2 +0.190 / +0.150; tree - marker -0.030 (p=0.77) / -0.060 (p=0.47); tree - panel-2 +0.160 (p=0.014) / +0.090 (p=0.15).
- K=256: tree - chain +0.290 / +0.260 (p<=2.6e-6); tree - marker +0.060 (p=0.42) / +0.160 (p=0.014); tree - panel-2 +0.070 / +0.060 (ns); chain - panel-2 -0.220 / -0.200; marker - chain +0.230 / +0.100.
- natural K: only chain - panel-2 is below 0.05 (-0.140 s42 p=0.020; -0.130 s43 p=0.024).

V2 rows, V2 gold-plan adapters (`paired_v2archplan.json`):
- K=32: marker - tree +0.230 (p=1.5e-5) / +0.260 (p=6.2e-6); marker - panel-2 +0.230 / +0.260; chain - panel-2 +0.160 (p=0.0025) / +0.190 (p=0.0003); tree - chain -0.160 / -0.190; tree - panel-2 0.000 (p=1) both seeds.
- K=256: marker - tree +0.220 / +0.180; tree - chain -0.120 / -0.100; marker - panel-2 +0.130 (p=0.041) / +0.070 (p=0.25); chain vs panel-2 +0.010 (p=1).
- natural K: no pair differs at p<0.05 (the largest delta is marker - panel-2 +0.040 / +0.070).

## Latency and peak memory (bench_latency_matrix, merged adapters, one adapter per idle GPU, ctx 1024, 64 tokens per option)

| arm | V3 adapters K=32 ms / GiB | V3 adapters K=256 ms / GiB | V2 gold-plan K=32 ms / GiB (s42, s43) | V2 gold-plan K=256 ms / GiB (s42, s43) |
|---|---|---|---|---|
| panel-2 | 30.0 / 1.56 | 230.5 / 3.54 | 30.0, 30.2 / 1.56 | 231.1, 230.8 / 3.54 |
| marker | 34.8 / 1.63 | 305.4 / 4.05 | 35.0, 34.9 / 1.63 | 301.4, 304.9 / 4.05 |
| chain | 34.2 / 1.61 | 287.6 / 3.95 | 34.2, 34.4 / 1.61 | 286.8, 291.4 / 3.95 |
| tree | 45.1 / 1.64 | 655.4 / 5.07 | 45.1, 44.8 / 1.64 | 655.8, 645.4 / 5.07 |

The V3 rows are the seed-42 adapters (`latency_raw.json`, `v3adapters`); the V2 rows are both seeds (`latency_raw.json`, `v2arch`). ctx 4096 rows are in the same file. The tree's 2.2x to 2.3x K=256 cost against chain and marker is the layout mask, and it does not change when the adapter is trained on different data.

## Limits

- **Exploratory only.** V2 is quarantined for V3 (leakage gate FAIL). The plan-order rows carry `leakage_gate: UNVERIFIED_EXPLORATORY`; nothing here is a held-out result, a P2 gate or a basis for model selection. The 100-item sample differs from the peer session's 3000-item table; natural-K accuracy on this sample is higher than on the full 3000 items (for example panel-2 V2 gold-plan 0.382 here against 0.350 on all 3000).
- **Item independence.** 376 of 2999 V2 rows share a normalised state text (for example several contract items share a clause). The paired bootstrap resamples items, not clusters.
- **Two seeds are training-run variation.** Both seeds were evaluated on the same 100 items and the same probe seed; they are not independent samples.
- **K=32/256 lists are built by random distractors from the combined V2 option pool** (choice options, `no`/`yes`, rubric level texts), one pool for all three question types. The K=256 and K=32 numbers are not natural-K numbers and the per-tier counts are small (46, 30, 24).
- **Wall times in the cell tables** were taken while 1 to 4 probe processes shared a GPU and include model load and the whole battery; they are not latency. The clean p50/VRAM numbers are the latency table.
- **bf16 near-ties.** Probe-vs-eval agreement is 92 to 100 of 100 per cell; ties and near-ties in bf16 can flip a top-1.
