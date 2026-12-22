# 321 — RQ2 architecture scaling: Tree, Chain, Panel-2, Marker on V2-derived exploratory rows (natural K, K=8 to 256)

Status: merged report `已完成`; independent verification `已完成` and `已验证` (0 problems; script re-read 48 raw probe cells, 72 paired contrasts and the natural-K predictions). Scope: V2-derived exploratory rows, canonical V2. The V2 leakage gate FAIL remains recorded; these are not independent benchmarks and not V3 inputs. RQ2 is primary; Choice/Noul/Score breakdowns are secondary; RQ4 is removed (latency and memory are scaling evidence, not thresholds).

Artifacts: `results/rq2_arch_scaling.json` (merged, sanitized), scripts `model/scripts/rq2_verify_scaling.py` and `model/scripts/rq2_merge_scaling.py`. Raw artifacts and per-item logs stay on the training host.

## 0. Answers first

1. **Same items.** The probe battery cells at K=32, 64, 128 and 256 use the same 100 items (`flat[::29][:100]` from 2999 flat rows; 46 choice, 30 noul, 24 score). The K=8 cells have 36 items (12 per tier, a prefix of the 100-item list): the probe growth refused the remaining items because they have more than 8 natural candidates (`item_status: pool_exhausted: k=8 is smaller than the 15 base candidates`). The natural-K full table uses all 3000 plan_indep val items; the 2999 flat rows equal them minus `apigen-next-00183` (14 option rows, one option text duplicated) with 0 field differences on the 2999.
2. **Provenance.** All 48 cells agree on model `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed…`, probe code `97dd61b` (sha256 of `position_bias_probe.py` `2affede9…`), probe seed 0, battery 8 balanced + 10 random + 4 rotations, and rows sha256 `a8842812…`. Adapter sha256 values match the six V2 gold-plan adapters trained in this lane (tree/chain/marker) and the two e3 Panel-2 adapters (re-saved wrapper, tensor max diff 0.0 against `e3_s42_ce`/`e3_s43_ce` `lora.pt`).
3. **Accuracy scaling (battery-averaged, 100 items at K>=32, 36 items at K=8; seed 42 / seed 43).**

| arm | natural | K=8 | K=32 | K=64 | K=128 | K=256 |
|---|---:|---:|---:|---:|---:|---:|
| Panel-2 | 0.382 / 0.383 | 0.350 / 0.350 | 0.080 / 0.085 | 0.052 / 0.055 | 0.037 / 0.040 | 0.025 / 0.025 |
| Marker | 0.376 / 0.366 | 0.263 / 0.270 | 0.178 / 0.185 | 0.147 / 0.152 | 0.156 / 0.163 | 0.117 / 0.110 |
| Chain | 0.296 / 0.298 | 0.148 / 0.139 | 0.060 / 0.058 | 0.052 / 0.052 | 0.046 / 0.045 | 0.040 / 0.039 |
| Tree | 0.250 / 0.276 | 0.108 / 0.096 | 0.051 / 0.064 | 0.061 / 0.077 | 0.020 / 0.024 | 0.048 / 0.042 |

Chance is 1/K (0.125 at K=8, 0.031 at K=32, 0.004 at K=256). Panel-2 is best at natural K and K=8 (0.382/0.383 and 0.350/0.350), then drops steeply: 0.080/0.085 at K=32 and 0.025/0.025 at K=256. Marker is second at K=8 (0.263/0.270) and best from K=32 onward (0.178/0.185, 0.147/0.152, 0.156/0.163, 0.117/0.110); at K=32 and K=256 it is +6.8 to +12.7 pp above the other three arms (battery-averaged paired CIs excluding 0 against Tree and Chain in all 8 seed-K contrasts; +9.8/+10.0 pp over Panel-2 at K=32 and +9.2/+8.5 pp at K=256). Chain degrades from 0.296/0.298 at natural K to 0.148/0.139 at K=8 and 0.040/0.039 at K=256. Tree is lowest at every K (0.250/0.276 → 0.108/0.096 → 0.051/0.064 → 0.061/0.077 → 0.020/0.024 → 0.048/0.042), not monotonic at K=128 vs K=256.
4. **Position bias scales with K.** Tree keeps the lowest top-1 flip at every K (0.219/0.223 natural, 0.307/0.299 at K=8, 0.266/0.308 at K=32, 0.334/0.344 at K=64, 0.330/0.387 at K=128, 0.426/0.419 at K=256) and a near-zero primacy gap (-0.031 to +0.012) and slot TV (0.020-0.046); its low flip does not buy accuracy. The other three arms reach flip 0.84-0.996 at K>=32. Chain is the most positional: primacy gap 0.609/0.579 natural, 0.804/0.794 at K=8, 0.819/0.792 at K=32, 0.711-0.742 at K=64-128, 0.627/0.611 at K=256; slot TV 0.69-0.86 from K=8. Panel-2's flip grows fastest (0.65 → 0.70 at K=8 → 0.95 at K=32 → 0.996 at K=256) and its slot TV 0.40 at K=8, 0.53-0.55 at K=32-64, 0.72-0.73 at K=128, 0.83-0.84 at K=256.
5. **Paired.** Natural K on the full 3000 items (canonical order): Panel-2 − Marker +0.47/+0.93 pp (CI includes 0); Panel-2 − Tree +6.2/+7.0 pp; Marker − Tree +5.7/+6.1 pp; Panel-2 − Chain +5.9/+5.3 pp; Chain − Tree +0.3/+1.7 pp (CI includes 0). On the 100-item battery at K=8, Panel-2 − Marker is +8.7/+8.0 pp with CI [-0.3, +18.2] / [-1.5, +17.9] (includes 0); from K=32 onward Marker − Panel-2 is +8.5 to +12.4 pp with CIs excluding 0 in all 8 seed-K cells. Tree and Chain are at chance from K=32; Panel-2 drops from the top pair to near-chance at K=32.
6. **Latency and memory (three different measurement paths, do not mix them).** Path C (merged adapters, latency matrix `80ae69a`, ctx 1024, 64 tokens/option, p50, seed-42/43 range): K=8 Panel-2 24, Chain 24, Marker 24, Tree 26 ms; K=32 30 / 34 / 35 / 45; K=64 51 / 61 / 63 / 88; K=128 103 / 126 / 130 / 220; K=256 231 / 287-291 / 301-305 / 645-656. Peak VRAM at ctx 1024 grows from 1.35-1.38 GiB (K=8) to 3.54 / 3.95 / 4.05 / 5.07 GiB (K=256) for Panel-2 / Chain / Marker / Tree. Path C timed the Tree adapter under the `list_score_tree` layout arm (the `list_score_cand_tree` arm does not exist in that harness), so Tree path C numbers are indicative, not a like-for-like timing of the cand_tree readout. Path B cell wall clock and path A per-item single-forward times are in section 6 and are not comparable across arms.
7. **Not covered here.** The V3 choice set and the V3-adapter-on-V2-rows set are separate exports (`cells_choice.json`, `cells_v2plan.json`); no formal P2, no V3 claim; RQ4 removed.

## 1. Scope and sources

- Training plan: `plan_gold_only_teacher_rows`, sha256 `cbc3dbda…`, 2400 train items (choice 1256 / noul 264 / score 880 per the manifest; 11,166 train option rows). Six adapters trained in this lane (tree/chain/marker × seeds 42/43) with the e3 Panel-2 recipe: LoRA r16 a32 last 8 blocks q/k/v/o, lr 3e-5, wd 0.01, clip 1.0, batch 8, 3 epochs (900 steps), plan order, one-hot CE over K natural options. Panel-2 adapters are the existing e3_s42_ce / e3_s43_ce.
- Natural-K full evaluation (path A): plan_indep val, 3000 items (choice 1427, noul 872, score 701), canonical and reversed order, one forward per item. Overlap with the 2400 training items: 0 by row_id, state_key and normalised state text; 0 by prefix(state+question) 5-gram Jaccard ≥ 0.8. Correction: the raw `state` field has 2 near-duplicate rows (section 9).
- Probe battery (path B): the 100-item list drawn from the 2999 flat rows, grown to K=8/32/64/128/256 with random distractors from the option pool; battery of canonical, reverse, 4 rotations, 8 gold-slot-balanced and 10 random orders (24 orders at K ≥ 8; 12-13 at natural K). K=8 cells hold the first 36 items (12 per tier).
- Latency matrix (path C): merged adapters, `bench_latency_matrix.py` commit `80ae69a`, ctx 1024/4096, 64 tokens per option, K=8/32/64/128/256, p50/p95 over repeated timed calls.

Input hashes: natural summary `2d84d22cb98ad5a1`; cells export `0fec919d5c6df14d`; paired export `7dcd0bd937c33f85`; latency raw `c41b3d90acfedd83`; flat rows `a88428125cf40d86`.

## 2. Verification performed (independent recomputation)

- Re-read all 48 raw `probe_k*.per_item.jsonl` files and recomputed n_items, n_rows, battery-averaged accuracy, canonical/reverse family accuracy, top1 flip (pairwise over orders), primacy gap (gold slot 0 vs elsewhere), slot TV (8 relative bins) and family accuracies with the verifier's own code. All 48 match the raw probe JSON and `cells_v2archplan.json` to < 1e-9. 0 problems.
- Paired recomputation: 72 same-seed cross-arm contrasts (2 seeds × 6 arm pairs × 6 K strata) reproduce `paired_v2archplan.json` (delta accuracy and exact McNemar p) with 0 mismatches. The export holds 168 contrasts (28 pairs × 6 K strata, including cross-seed pairs).
- Item identity: K=32/64/128/256 share the 100 sample ids; K=8 has 36 ids that are a subset of them; the 100 ids equal `flat[::29][:100]`; all 100 ids exist in the 3000-item natural predictions with matching gold and K; canonical rows have `display_to_natural = [0..k-1]`.
- Natural-K cross-check between paths A and B (same 100 items, canonical and reverse orders): Panel-2 agrees 100/100 in both seeds and both orders (max |score diff| 0.0 / 0.0625); Marker 95-97/100; Chain 95-98/100; Tree 92-97/100. Disagreements are bf16 near-ties (max |score diff| 0.375-0.875) between the padded/bucketed path A and the unpadded probe path; gold and K match 100/100 in every arm.
- Adapter provenance: tree/chain/marker adapter.pt sha256 equal the training `result.json` values and the probe `adapter_sha256`; the Panel-2 wrapper files are tensor-identical to the e3 `lora.pt` (max diff 0.0).

## 3. Natural-K full population (path A, 3000 items, canonical order)

| arm | seed | acc | choice | noul | score | acc reverse | top-1 flip (canon vs rev) | primacy gap (choice) | slot TV (choice) | NLL | ECE | p50 ms | peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Panel-2 | 42 | 0.350 | 0.326 | 0.494 | 0.220 | 0.369 | 0.637 | 0.157 | 0.291 | 1.351 | 0.126 | 81.0 | 2.53 |
| Panel-2 | 43 | 0.351 | 0.328 | 0.493 | 0.220 | 0.367 | 0.637 | 0.185 | 0.275 | 1.360 | 0.133 | 27.0 | 2.53 |
| Chain | 42 | 0.291 | 0.214 | 0.483 | 0.208 | 0.301 | 0.778 | 0.659 | 0.544 | 1.403 | 0.136 | 22.3 | 1.68 |
| Chain | 43 | 0.297 | 0.219 | 0.490 | 0.217 | 0.303 | 0.770 | 0.647 | 0.526 | 1.399 | 0.127 | 22.8 | 1.68 |
| Marker | 42 | 0.345 | 0.300 | 0.489 | 0.260 | 0.340 | 0.770 | 0.159 | 0.212 | 1.346 | 0.104 | 21.8 | 1.68 |
| Marker | 43 | 0.341 | 0.294 | 0.487 | 0.257 | 0.334 | 0.733 | 0.176 | 0.218 | 1.337 | 0.096 | 21.9 | 1.68 |
| Tree | 42 | 0.288 | 0.205 | 0.478 | 0.221 | 0.290 | 0.212 | 0.179 | 0.214 | 1.415 | 0.113 | 22.0 | 1.69 |
| Tree | 43 | 0.280 | 0.199 | 0.466 | 0.215 | 0.289 | 0.202 | 0.207 | 0.222 | 1.442 | 0.129 | 21.8 | 1.69 |

Notes: path A flip is only canonical vs reverse (2 orders). The p50 ms column is a single-forward eval time: Panel-2 uses the unpadded CausalLM path (81 ms s42 / 27 ms s43, host-load dependent), the other three use a 256-token bucketed path (~22 ms); do not compare latency across arms from this column. Peak memory is per process with the merged adapter (Panel-2 2.53 GB, others 1.68-1.69 GB).

## 4. Probe battery (path B, fixed 100-item list; 36 items at K=8)

| arm | seed | K | n | acc (battery) | acc (balanced gold slot) | acc canonical | acc reverse | top-1 flip | primacy gap | slot TV | gold rank | ECE | cell wall s | cell peak GiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Panel-2 | 42 | natural | 100 | 0.382 | 0.324 | 0.330 | 0.390 | 0.649 | 0.246 | 0.282 | 1.27 | 0.082 | 106.8 | 1.70 |
| Panel-2 | 43 | natural | 100 | 0.383 | 0.318 | 0.330 | 0.390 | 0.664 | 0.266 | 0.284 | 1.27 | 0.090 | 66.6 | 1.70 |
| Marker | 42 | natural | 100 | 0.376 | 0.342 | 0.340 | 0.420 | 0.656 | 0.168 | 0.191 | 1.19 | 0.069 | 83.9 | 1.72 |
| Marker | 43 | natural | 100 | 0.366 | 0.323 | 0.340 | 0.400 | 0.630 | 0.174 | 0.180 | 1.20 | 0.072 | 66.5 | 1.72 |
| Chain | 42 | natural | 100 | 0.296 | 0.233 | 0.310 | 0.270 | 0.701 | 0.609 | 0.511 | 1.58 | 0.144 | 65.3 | 1.71 |
| Chain | 43 | natural | 100 | 0.298 | 0.229 | 0.310 | 0.310 | 0.689 | 0.579 | 0.502 | 1.59 | 0.148 | 66.7 | 1.71 |
| Tree | 42 | natural | 100 | 0.250 | 0.182 | 0.220 | 0.280 | 0.219 | 0.012 | 0.029 | 1.54 | 0.119 | 105.3 | 1.73 |
| Tree | 43 | natural | 100 | 0.276 | 0.180 | 0.260 | 0.290 | 0.223 | 0.011 | 0.027 | 1.48 | 0.120 | 139.2 | 1.73 |
| Panel-2 | 42 | 8 | 36 | 0.350 | 0.361 | 0.333 | 0.222 | 0.703 | 0.532 | 0.402 | 2.13 | 0.075 | 32.3 | 1.64 |
| Panel-2 | 43 | 8 | 36 | 0.350 | 0.358 | 0.306 | 0.222 | 0.701 | 0.522 | 0.403 | 2.10 | 0.072 | 34.8 | 1.64 |
| Marker | 42 | 8 | 36 | 0.263 | 0.264 | 0.333 | 0.167 | 0.746 | 0.426 | 0.384 | 2.22 | 0.069 | 33.3 | 1.66 |
| Marker | 43 | 8 | 36 | 0.270 | 0.278 | 0.333 | 0.111 | 0.739 | 0.439 | 0.380 | 2.21 | 0.062 | 33.4 | 1.66 |
| Chain | 42 | 8 | 36 | 0.148 | 0.135 | 0.389 | 0.000 | 0.871 | 0.804 | 0.686 | 3.25 | 0.188 | 33.9 | 1.66 |
| Chain | 43 | 8 | 36 | 0.139 | 0.128 | 0.389 | 0.000 | 0.869 | 0.794 | 0.689 | 3.29 | 0.192 | 34.8 | 1.66 |
| Tree | 42 | 8 | 36 | 0.108 | 0.104 | 0.083 | 0.111 | 0.307 | -0.031 | 0.046 | 4.05 | 0.104 | 43.2 | 1.66 |
| Tree | 43 | 8 | 36 | 0.096 | 0.104 | 0.056 | 0.083 | 0.299 | -0.028 | 0.035 | 3.96 | 0.139 | 46.6 | 1.66 |
| Panel-2 | 42 | 32 | 100 | 0.080 | 0.068 | 0.050 | 0.040 | 0.952 | 0.016 | 0.548 | 10.64 | 0.126 | 184.5 | 1.76 |
| Panel-2 | 43 | 32 | 100 | 0.085 | 0.069 | 0.070 | 0.040 | 0.952 | 0.041 | 0.528 | 10.60 | 0.121 | 95.7 | 1.76 |
| Marker | 42 | 32 | 100 | 0.178 | 0.194 | 0.310 | 0.110 | 0.858 | 0.445 | 0.398 | 7.02 | 0.032 | 149.6 | 1.83 |
| Marker | 43 | 32 | 100 | 0.185 | 0.206 | 0.300 | 0.120 | 0.842 | 0.394 | 0.350 | 6.82 | 0.039 | 103.5 | 1.83 |
| Chain | 42 | 32 | 100 | 0.060 | 0.105 | 0.240 | 0.000 | 0.970 | 0.819 | 0.840 | 13.47 | 0.128 | 105.6 | 1.82 |
| Chain | 43 | 32 | 100 | 0.058 | 0.102 | 0.230 | 0.000 | 0.970 | 0.792 | 0.829 | 13.65 | 0.115 | 105.5 | 1.82 |
| Tree | 42 | 32 | 100 | 0.051 | 0.055 | 0.050 | 0.070 | 0.266 | -0.004 | 0.023 | 12.84 | 0.055 | 212.8 | 1.83 |
| Tree | 43 | 32 | 100 | 0.064 | 0.066 | 0.070 | 0.070 | 0.308 | -0.017 | 0.030 | 13.60 | 0.066 | 290.3 | 1.83 |
| Panel-2 | 42 | 64 | 100 | 0.052 | 0.059 | 0.090 | 0.020 | 0.979 | 0.217 | 0.550 | 25.43 | 0.110 | 102.3 | 1.83 |
| Panel-2 | 43 | 64 | 100 | 0.055 | 0.062 | 0.090 | 0.020 | 0.978 | 0.230 | 0.540 | 25.18 | 0.109 | 93.3 | 1.83 |
| Marker | 42 | 64 | 100 | 0.147 | 0.166 | 0.280 | 0.090 | 0.884 | 0.523 | 0.414 | 11.72 | 0.031 | 126.2 | 1.96 |
| Marker | 43 | 64 | 100 | 0.152 | 0.161 | 0.280 | 0.120 | 0.871 | 0.474 | 0.363 | 11.41 | 0.042 | 117.9 | 1.96 |
| Chain | 42 | 64 | 100 | 0.052 | 0.094 | 0.260 | 0.000 | 0.984 | 0.735 | 0.856 | 26.97 | 0.076 | 120.3 | 1.93 |
| Chain | 43 | 64 | 100 | 0.052 | 0.095 | 0.250 | 0.000 | 0.984 | 0.742 | 0.848 | 27.43 | 0.059 | 118.1 | 1.93 |
| Tree | 42 | 64 | 100 | 0.061 | 0.059 | 0.070 | 0.060 | 0.334 | 0.009 | 0.028 | 23.26 | 0.057 | 231.4 | 1.96 |
| Tree | 43 | 64 | 100 | 0.077 | 0.079 | 0.050 | 0.090 | 0.344 | -0.009 | 0.025 | 21.72 | 0.068 | 235.2 | 1.96 |
| Panel-2 | 42 | 128 | 100 | 0.037 | 0.045 | 0.130 | 0.000 | 0.987 | 0.276 | 0.729 | 61.68 | 0.140 | 105.3 | 1.96 |
| Panel-2 | 43 | 128 | 100 | 0.040 | 0.048 | 0.150 | 0.000 | 0.987 | 0.289 | 0.720 | 61.46 | 0.137 | 103.5 | 1.96 |
| Marker | 42 | 128 | 100 | 0.156 | 0.171 | 0.240 | 0.220 | 0.875 | 0.417 | 0.392 | 18.30 | 0.067 | 193.3 | 2.20 |
| Marker | 43 | 128 | 100 | 0.163 | 0.180 | 0.210 | 0.240 | 0.856 | 0.328 | 0.315 | 17.59 | 0.084 | 195.9 | 2.20 |
| Chain | 42 | 128 | 100 | 0.046 | 0.092 | 0.310 | 0.000 | 0.993 | 0.711 | 0.847 | 49.74 | 0.020 | 183.5 | 2.16 |
| Chain | 43 | 128 | 100 | 0.045 | 0.091 | 0.280 | 0.000 | 0.992 | 0.704 | 0.837 | 51.09 | 0.013 | 183.0 | 2.16 |
| Tree | 42 | 128 | 100 | 0.020 | 0.021 | 0.030 | 0.010 | 0.330 | 0.011 | 0.037 | 43.03 | 0.008 | 538.6 | 2.22 |
| Tree | 43 | 128 | 100 | 0.024 | 0.026 | 0.030 | 0.020 | 0.387 | 0.007 | 0.034 | 45.02 | 0.001 | 539.6 | 2.22 |
| Panel-2 | 42 | 256 | 100 | 0.025 | 0.050 | 0.140 | 0.000 | 0.996 | 0.403 | 0.843 | 117.35 | 0.131 | 317.0 | 2.19 |
| Panel-2 | 43 | 256 | 100 | 0.025 | 0.050 | 0.130 | 0.000 | 0.996 | 0.394 | 0.833 | 117.39 | 0.127 | 155.9 | 2.19 |
| Marker | 42 | 256 | 100 | 0.117 | 0.139 | 0.270 | 0.140 | 0.881 | 0.379 | 0.359 | 29.45 | 0.050 | 475.0 | 2.70 |
| Marker | 43 | 256 | 100 | 0.110 | 0.129 | 0.200 | 0.140 | 0.867 | 0.271 | 0.294 | 29.26 | 0.052 | 351.5 | 2.70 |
| Chain | 42 | 256 | 100 | 0.040 | 0.091 | 0.150 | 0.000 | 0.995 | 0.627 | 0.799 | 105.00 | 0.006 | 314.2 | 2.60 |
| Chain | 43 | 256 | 100 | 0.039 | 0.089 | 0.140 | 0.000 | 0.995 | 0.611 | 0.782 | 106.13 | 0.011 | 297.3 | 2.60 |
| Tree | 42 | 256 | 100 | 0.048 | 0.048 | 0.050 | 0.050 | 0.426 | -0.001 | 0.020 | 81.72 | 0.035 | 1796.7 | 2.77 |
| Tree | 43 | 256 | 100 | 0.042 | 0.041 | 0.020 | 0.060 | 0.419 | -0.011 | 0.025 | 81.45 | 0.032 | 1637.4 | 2.77 |

Notes: `acc (battery)` is the mean over items of per-item accuracy across all battery orders; it is the primary accuracy measure. `acc (balanced gold slot)` is the same over the 8 balanced orders only (gold slot spread from first to last). Canonical/reverse accuracies are not comparable across K: at K>natural `build_k_item` keeps base options in front and appends distractors, so canonical order places gold at its original small index (reverse puts it near the end). `cell wall s` is whole-cell wall clock including model load and tokenisation and was affected by co-scheduled jobs; it is a cost indicator, not a clean timing. `cell peak GiB` is the cell's peak allocated VRAM.

### Per-type breakdown (RQ1 secondary; battery-averaged accuracy, seed 42 / seed 43)

| arm | K | choice acc | noul acc | score acc | choice flip | noul flip | score flip |
|---|---|---|---|---|---|---|---|
| Panel-2 | natural | 0.371 / 0.372 | 0.483 / 0.500 | 0.275 / 0.255 | 0.539 / 0.549 | 0.767 / 0.800 | 0.710 / 0.712 |
| Panel-2 | 8 | 0.545 / 0.556 | 0.312 / 0.316 | 0.191 / 0.177 | 0.442 / 0.444 | 0.819 / 0.809 | 0.847 / 0.850 |
| Panel-2 | 32 | 0.106 / 0.110 | 0.076 / 0.078 | 0.036 / 0.045 | 0.943 / 0.943 | 0.961 / 0.959 | 0.960 / 0.958 |
| Panel-2 | 64 | 0.047 / 0.050 | 0.072 / 0.071 | 0.038 / 0.043 | 0.976 / 0.975 | 0.978 / 0.978 | 0.984 / 0.982 |
| Panel-2 | 128 | 0.027 / 0.031 | 0.057 / 0.061 | 0.030 / 0.030 | 0.988 / 0.987 | 0.987 / 0.986 | 0.986 / 0.986 |
| Panel-2 | 256 | 0.014 / 0.014 | 0.049 / 0.050 | 0.017 / 0.014 | 0.997 / 0.997 | 0.994 / 0.994 | 0.995 / 0.995 |
| Marker | natural | 0.345 / 0.339 | 0.450 / 0.433 | 0.342 / 0.334 | 0.606 / 0.600 | 0.767 / 0.667 | 0.614 / 0.641 |
| Marker | 8 | 0.295 / 0.295 | 0.271 / 0.281 | 0.222 / 0.233 | 0.736 / 0.743 | 0.763 / 0.727 | 0.739 / 0.747 |
| Marker | 32 | 0.229 / 0.229 | 0.111 / 0.115 | 0.163 / 0.186 | 0.830 / 0.817 | 0.892 / 0.879 | 0.871 / 0.842 |
| Marker | 64 | 0.209 / 0.223 | 0.079 / 0.069 | 0.115 / 0.120 | 0.849 / 0.839 | 0.922 / 0.905 | 0.901 / 0.892 |
| Marker | 128 | 0.231 / 0.240 | 0.074 / 0.071 | 0.115 / 0.132 | 0.831 / 0.816 | 0.916 / 0.899 | 0.908 / 0.879 |
| Marker | 256 | 0.166 / 0.159 | 0.060 / 0.050 | 0.097 / 0.092 | 0.831 / 0.810 | 0.921 / 0.911 | 0.926 / 0.921 |
| Chain | natural | 0.235 / 0.230 | 0.450 / 0.467 | 0.222 / 0.216 | 0.786 / 0.785 | 0.500 / 0.467 | 0.789 / 0.785 |
| Chain | 8 | 0.149 / 0.146 | 0.174 / 0.146 | 0.122 / 0.125 | 0.873 / 0.867 | 0.875 / 0.878 | 0.865 / 0.862 |
| Chain | 32 | 0.052 / 0.051 | 0.079 / 0.075 | 0.052 / 0.049 | 0.970 / 0.970 | 0.971 / 0.971 | 0.970 / 0.971 |
| Chain | 64 | 0.051 / 0.049 | 0.062 / 0.062 | 0.043 / 0.047 | 0.984 / 0.984 | 0.984 / 0.984 | 0.984 / 0.985 |
| Chain | 128 | 0.041 / 0.038 | 0.056 / 0.057 | 0.043 / 0.042 | 0.994 / 0.994 | 0.992 / 0.991 | 0.992 / 0.992 |
| Chain | 256 | 0.041 / 0.043 | 0.044 / 0.043 | 0.031 / 0.028 | 0.996 / 0.995 | 0.993 / 0.993 | 0.995 / 0.996 |
| Tree | natural | 0.191 / 0.194 | 0.400 / 0.483 | 0.176 / 0.173 | 0.248 / 0.241 | 0.133 / 0.167 | 0.269 / 0.258 |
| Tree | 8 | 0.052 / 0.066 | 0.003 / 0.021 | 0.267 / 0.201 | 0.264 / 0.269 | 0.280 / 0.336 | 0.376 / 0.292 |
| Tree | 32 | 0.051 / 0.059 | 0.060 / 0.076 | 0.042 / 0.057 | 0.256 / 0.319 | 0.287 / 0.289 | 0.261 / 0.312 |
| Tree | 64 | 0.062 / 0.075 | 0.057 / 0.067 | 0.064 / 0.095 | 0.373 / 0.346 | 0.274 / 0.292 | 0.336 / 0.407 |
| Tree | 128 | 0.041 / 0.047 | 0.004 / 0.000 | 0.000 / 0.010 | 0.320 / 0.379 | 0.369 / 0.373 | 0.300 / 0.420 |
| Tree | 256 | 0.054 / 0.043 | 0.040 / 0.042 | 0.043 / 0.042 | 0.472 / 0.372 | 0.381 / 0.460 | 0.395 / 0.456 |

## 5. Paired comparisons

### 5.1 Probe battery (battery-averaged accuracy and flip; item bootstrap 2000 draws, seed 0; 36 items at K=8, 100 items otherwise)

| K | seed | a − b | delta acc pp [95% CI] | delta flip pp [95% CI] | canonical McNemar p |
|---|---:|---|---:|---:|---:|
| natural | 42 | Panel-2 − Marker | +0.6 [-3.9, +5.4] | -0.7 [-7.6, +5.8] | 1 |
| natural | 42 | Panel-2 − Chain | +8.5 [+2.1, +14.8] | -5.2 [-14.7, +4.0] | 0.864 |
| natural | 42 | Panel-2 − Tree | +13.2 [+3.9, +22.6] | +43.0 [+34.5, +50.8] | 0.0614 |
| natural | 42 | Marker − Chain | +7.9 [+2.9, +12.9] | -4.5 [-12.2, +3.3] | 0.755 |
| natural | 42 | Marker − Tree | +12.5 [+4.1, +21.4] | +43.7 [+36.4, +51.1] | 0.0652 |
| natural | 42 | Chain − Tree | +4.6 [-4.1, +13.1] | +48.2 [+40.8, +55.3] | 0.211 |
| natural | 43 | Panel-2 − Marker | +1.6 [-3.1, +6.3] | +3.4 [-3.2, +10.0] | 1 |
| natural | 43 | Panel-2 − Chain | +8.5 [+2.2, +14.7] | -2.6 [-11.3, +6.1] | 0.864 |
| natural | 43 | Panel-2 − Tree | +10.7 [+1.1, +20.5] | +44.1 [+35.4, +52.0] | 0.296 |
| natural | 43 | Marker − Chain | +6.9 [+1.4, +12.6] | -6.0 [-14.9, +2.9] | 0.766 |
| natural | 43 | Marker − Tree | +9.1 [-0.3, +18.5] | +40.7 [+32.7, +48.4] | 0.243 |
| natural | 43 | Chain − Tree | +2.2 [-8.1, +12.0] | +46.7 [+38.5, +54.3] | 0.551 |
| 8 | 42 | Panel-2 − Marker | +8.7 [-0.3, +18.2] | -4.3 [-13.5, +4.0] | 1 |
| 8 | 42 | Panel-2 − Chain | +20.1 [+12.2, +29.1] | -16.8 [-25.7, -9.0] | 0.774 |
| 8 | 42 | Panel-2 − Tree | +24.2 [+9.5, +37.5] | +39.6 [+28.2, +50.8] | 0.0117 |
| 8 | 42 | Marker − Chain | +11.5 [+5.4, +18.1] | -12.6 [-17.0, -8.7] | 0.815 |
| 8 | 42 | Marker − Tree | +15.5 [+2.2, +26.9] | +43.9 [+34.4, +54.3] | 0.0225 |
| 8 | 42 | Chain − Tree | +4.1 [-7.9, +13.1] | +56.5 [+48.0, +65.5] | 0.00342 |
| 8 | 43 | Panel-2 − Marker | +8.0 [-1.5, +17.9] | -3.8 [-13.6, +4.9] | 1 |
| 8 | 43 | Panel-2 − Chain | +21.1 [+13.1, +30.0] | -16.8 [-25.8, -8.8] | 0.549 |
| 8 | 43 | Panel-2 − Tree | +25.3 [+11.8, +37.8] | +40.2 [+28.5, +51.0] | 0.00391 |
| 8 | 43 | Marker − Chain | +13.1 [+6.5, +19.7] | -13.0 [-17.5, -9.0] | 0.815 |
| 8 | 43 | Marker − Tree | +17.4 [+5.6, +27.4] | +44.0 [+35.5, +52.6] | 0.00635 |
| 8 | 43 | Chain − Tree | +4.3 [-6.1, +12.4] | +57.0 [+49.1, +65.4] | 0.00183 |
| 32 | 42 | Panel-2 − Marker | -9.8 [-13.2, -6.7] | +9.4 [+7.0, +12.0] | 8.68e-07 |
| 32 | 42 | Panel-2 − Chain | +2.0 [+0.1, +4.3] | -1.8 [-2.6, -1.1] | 0.000311 |
| 32 | 42 | Panel-2 − Tree | +2.9 [-1.4, +6.8] | +68.6 [+63.8, +73.3] | 1 |
| 32 | 42 | Marker − Chain | +11.8 [+8.6, +15.4] | -11.2 [-13.6, -9.0] | 0.349 |
| 32 | 42 | Marker − Tree | +12.7 [+8.0, +17.6] | +59.2 [+53.7, +64.5] | 6.16e-06 |
| 32 | 42 | Chain − Tree | +0.9 [-3.2, +4.2] | +70.4 [+65.4, +75.3] | 0.000311 |
| 32 | 43 | Panel-2 − Marker | -10.0 [-13.5, -7.0] | +11.0 [+8.4, +13.8] | 1.52e-05 |
| 32 | 43 | Panel-2 − Chain | +2.7 [+0.8, +4.8] | -1.9 [-2.6, -1.3] | 0.00249 |
| 32 | 43 | Panel-2 − Tree | +2.1 [-2.5, +6.2] | +64.3 [+59.5, +69.3] | 1 |
| 32 | 43 | Marker − Chain | +12.7 [+9.4, +16.5] | -12.9 [-15.7, -10.4] | 0.349 |
| 32 | 43 | Marker − Tree | +12.1 [+6.7, +17.4] | +53.3 [+47.5, +59.1] | 0.000117 |
| 32 | 43 | Chain − Tree | -0.6 [-4.6, +2.8] | +66.2 [+61.2, +71.3] | 0.00372 |
| 64 | 42 | Panel-2 − Marker | -9.5 [-12.7, -6.8] | +9.5 [+7.6, +11.8] | 0.000878 |
| 64 | 42 | Panel-2 − Chain | +0.0 [-1.1, +1.3] | -0.5 [-0.9, -0.2] | 0.000911 |
| 64 | 42 | Panel-2 − Tree | -0.8 [-5.2, +2.7] | +64.4 [+59.1, +69.8] | 0.791 |
| 64 | 42 | Marker − Chain | +9.5 [+6.8, +12.8] | -10.0 [-12.4, -8.1] | 0.878 |
| 64 | 42 | Marker − Tree | +8.7 [+3.6, +13.5] | +54.9 [+49.1, +60.7] | 0.000104 |
| 64 | 42 | Chain − Tree | -0.8 [-5.2, +2.7] | +64.9 [+59.6, +70.4] | 0.000878 |
| 64 | 43 | Panel-2 − Marker | -9.8 [-13.0, -6.8] | +10.6 [+8.7, +13.0] | 0.000878 |
| 64 | 43 | Panel-2 − Chain | +0.2 [-0.9, +1.5] | -0.7 [-1.1, -0.3] | 0.00154 |
| 64 | 43 | Panel-2 − Tree | -2.3 [-6.8, +1.7] | +63.3 [+58.0, +68.6] | 0.424 |
| 64 | 43 | Marker − Chain | +10.0 [+7.1, +13.3] | -11.3 [-13.7, -9.3] | 0.749 |
| 64 | 43 | Marker − Tree | +7.5 [+1.9, +12.8] | +52.7 [+47.1, +58.2] | 3.4e-05 |
| 64 | 43 | Chain − Tree | -2.5 [-7.2, +1.7] | +64.0 [+58.6, +69.4] | 0.000325 |
| 128 | 42 | Panel-2 − Marker | -11.9 [-15.6, -8.6] | +11.2 [+8.7, +14.0] | 0.0614 |
| 128 | 42 | Panel-2 − Chain | -0.9 [-1.9, +0.2] | -0.6 [-0.8, -0.4] | 0.00143 |
| 128 | 42 | Panel-2 − Tree | +1.7 [-1.2, +3.8] | +65.7 [+60.0, +70.8] | 0.0213 |
| 128 | 42 | Marker − Chain | +11.0 [+7.5, +14.8] | -11.8 [-14.6, -9.3] | 0.337 |
| 128 | 42 | Marker − Tree | +13.6 [+9.3, +17.9] | +54.5 [+48.1, +60.3] | 1.94e-05 |
| 128 | 42 | Chain − Tree | +2.6 [-0.1, +4.5] | +66.3 [+60.6, +71.4] | 7.66e-07 |
| 128 | 43 | Panel-2 − Marker | -12.4 [-16.2, -8.8] | +13.1 [+10.5, +16.0] | 0.362 |
| 128 | 43 | Panel-2 − Chain | -0.5 [-1.5, +0.6] | -0.6 [-0.8, -0.4] | 0.0241 |
| 128 | 43 | Panel-2 − Tree | +1.5 [-1.5, +3.8] | +59.9 [+54.6, +65.2] | 0.00754 |
| 128 | 43 | Marker − Chain | +11.9 [+8.2, +15.9] | -13.6 [-16.7, -11.1] | 0.337 |
| 128 | 43 | Marker − Tree | +13.9 [+9.5, +18.5] | +46.9 [+40.7, +52.6] | 0.000277 |
| 128 | 43 | Chain − Tree | +2.0 [-0.8, +4.1] | +60.5 [+55.1, +65.8] | 4.65e-06 |
| 256 | 42 | Panel-2 − Marker | -9.2 [-12.8, -6.3] | +11.5 [+9.0, +14.3] | 0.041 |
| 256 | 42 | Panel-2 − Chain | -1.5 [-2.3, -0.6] | +0.1 [+0.0, +0.2] | 1 |
| 256 | 42 | Panel-2 − Tree | -2.2 [-6.2, +1.0] | +57.0 [+51.3, +62.5] | 0.049 |
| 256 | 42 | Marker − Chain | +7.8 [+4.9, +11.2] | -11.4 [-14.2, -8.9] | 0.073 |
| 256 | 42 | Marker − Tree | +7.0 [+2.0, +11.8] | +45.5 [+38.9, +51.6] | 0.000113 |
| 256 | 42 | Chain − Tree | -0.8 [-4.6, +2.3] | +56.9 [+51.2, +62.4] | 0.0309 |
| 256 | 43 | Panel-2 − Marker | -8.5 [-12.1, -5.5] | +12.9 [+10.2, +15.8] | 0.248 |
| 256 | 43 | Panel-2 − Chain | -1.4 [-2.2, -0.6] | +0.1 [+0.0, +0.2] | 1 |
| 256 | 43 | Panel-2 − Tree | -1.7 [-5.5, +1.3] | +57.7 [+52.5, +62.8] | 0.00739 |
| 256 | 43 | Marker − Chain | +7.1 [+4.2, +10.7] | -12.8 [-15.7, -10.2] | 0.362 |
| 256 | 43 | Marker − Tree | +6.8 [+2.0, +11.7] | +44.8 [+39.1, +50.4] | 0.000121 |
| 256 | 43 | Chain − Tree | -0.3 [-4.0, +2.8] | +57.6 [+52.4, +62.7] | 0.00183 |

The canonical McNemar column is on canonical-order correctness only and is slot-confounded at K>natural (see section 4); the battery-averaged delta and flip delta are the primary paired numbers. Positive delta flip means arm a flips more across orders than arm b.

### 5.2 Natural K, full 3000 items (path A, canonical order; item bootstrap 2000 draws, exact McNemar)

| seed | a − b | delta acc pp [95% CI] | exact McNemar p | a-only / b-only |
|---:|---|---:|---:|---:|
| 42 | panel2_s42 − chain_s42 | +5.93 [+3.80, +8.07] | 9.39e-08 | 641 / 463 |
| 42 | panel2_s42 − marker_s42 | +0.47 [-1.63, +2.53] | 0.69 | 537 / 523 |
| 42 | panel2_s42 − tree_s42 | +6.20 [+4.03, +8.43] | 7.92e-08 | 689 / 503 |
| 42 | chain_s42 − marker_s42 | -5.47 [-7.73, -3.23] | 3.7e-06 | 540 / 704 |
| 42 | chain_s42 − tree_s42 | +0.27 [-1.93, +2.57] | 0.841 | 610 / 602 |
| 42 | marker_s42 − tree_s42 | +5.73 [+3.63, +7.93] | 1.38e-07 | 615 / 443 |
| 43 | panel2_s43 − chain_s43 | +5.33 [+3.23, +7.43] | 1.34e-06 | 623 / 463 |
| 43 | panel2_s43 − marker_s43 | +0.93 [-1.17, +3.03] | 0.412 | 556 / 528 |
| 43 | panel2_s43 − tree_s43 | +7.03 [+4.83, +9.17] | 1.24e-09 | 706 / 495 |
| 43 | chain_s43 − marker_s43 | -4.40 [-6.57, -2.27] | 0.00012 | 515 / 647 |
| 43 | chain_s43 − tree_s43 | +1.70 [-0.47, +4.03] | 0.152 | 636 / 585 |
| 43 | marker_s43 − tree_s43 | +6.10 [+3.93, +8.27] | 3.97e-08 | 643 / 460 |

## 6. Latency and memory — three measurement paths

### 6.1 Path C: latency matrix, merged adapters (commit `80ae69a`, p50 ms, tokens, peak VRAM GiB)

| arm (matrix label) | K | ctx 1024 p50 ms | ctx 1024 tokens | ctx 1024 peak GiB | ctx 4096 p50 ms | ctx 4096 peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| panel2 | 8 | 23.6-23.9 | 1570 | 1.35 | 43.1-43.7 | 1.76 |
| panel2 | 32 | 30.0-30.2 | 3178 | 1.56 | 61.1-61.4 | 1.97 |
| panel2 | 64 | 51.0-51.5 | 5312 | 1.85 | 87.2-87.5 | 2.26 |
| panel2 | 128 | 102.6-102.7 | 9584 | 2.41 | 145.5-146.0 | 2.81 |
| panel2 | 256 | 230.8-231.1 | 18160 | 3.54 | 283.9-285.0 | 3.95 |
| list_score_chain | 8 | 23.6-23.9 | 1674 | 1.38 | 44.1-44.2 | 1.78 |
| list_score_chain | 32 | 34.2-34.4 | 3570 | 1.61 | 65.5-66.2 | 2.02 |
| list_score_chain | 64 | 61.1-61.3 | 6098 | 1.95 | 96.6-97.0 | 2.36 |
| list_score_chain | 128 | 125.3-126.3 | 11154 | 2.63 | 168.5-169.8 | 3.03 |
| list_score_chain | 256 | 286.8-291.4 | 21266 | 3.95 | 344.3-348.0 | 4.36 |
| marker_causal | 8 | 23.7-24.3 | 1688 | 1.38 | 44.3-45.0 | 1.78 |
| marker_causal | 32 | 34.9-35.0 | 3656 | 1.63 | 66.8-67.5 | 2.04 |
| marker_causal | 64 | 63.4-64.4 | 6280 | 1.98 | 99.3-99.8 | 2.39 |
| marker_causal | 128 | 129.7-131.7 | 11528 | 2.67 | 173.1-175.1 | 3.08 |
| marker_causal | 256 | 301.4-304.9 | 22024 | 4.05 | 360.1-364.4 | 4.46 |
| list_score_tree | 8 | 25.9-26.3 | 1666 | 1.38 | 61.8-62.6 | 1.83 |
| list_score_tree | 32 | 44.8-45.1 | 3538 | 1.64 | 100.0-101.8 | 2.12 |
| list_score_tree | 64 | 88.0-89.5 | 6034 | 2.03 | 159.7-163.3 | 2.56 |
| list_score_tree | 128 | 219.6-224.7 | 11026 | 2.92 | 332.4-336.9 | 3.53 |
| list_score_tree | 256 | 645.4-655.8 | 21010 | 5.07 | 817.0-831.9 | 5.85 |

Seed 42/43 ranges shown where they differ. Caveats: (a) the Tree adapter weights (`list_score_cand_tree`) were timed under the `list_score_tree` layout arm; `list_score_cand_tree` is not an arm of that harness (the attempted run left an empty `matrix_list_score_cand_tree_s42.jsonl` with `ValueError: unknown arm`). The two layouts share the candidate list but differ in the attention mask/position ids of candidates, so Tree path C numbers are indicative, not a like-for-like timing of the cand_tree readout. (b) ctx 4096 numbers are for 64 tokens per option only in this export. (c) p50 from repeated timed calls; p95 is within 1-2 ms of p50.

### 6.2 Path B: probe cell wall clock and peak VRAM

| arm | K | wall s (seed 42 / 43) | peak GiB (seed 42 / 43) |
|---|---:|---:|---:|
| Panel-2 | natural | 106.8 / 66.6 | 1.70 / 1.70 |
| Panel-2 | 8 | 32.3 / 34.8 | 1.64 / 1.64 |
| Panel-2 | 32 | 184.5 / 95.7 | 1.76 / 1.76 |
| Panel-2 | 64 | 102.3 / 93.3 | 1.83 / 1.83 |
| Panel-2 | 128 | 105.3 / 103.5 | 1.96 / 1.96 |
| Panel-2 | 256 | 317.0 / 155.9 | 2.19 / 2.19 |
| Chain | natural | 65.3 / 66.7 | 1.71 / 1.71 |
| Chain | 8 | 33.9 / 34.8 | 1.66 / 1.66 |
| Chain | 32 | 105.6 / 105.5 | 1.82 / 1.82 |
| Chain | 64 | 120.3 / 118.1 | 1.93 / 1.93 |
| Chain | 128 | 183.5 / 183.0 | 2.16 / 2.16 |
| Chain | 256 | 314.2 / 297.3 | 2.60 / 2.60 |
| Marker | natural | 83.9 / 66.5 | 1.72 / 1.72 |
| Marker | 8 | 33.3 / 33.4 | 1.66 / 1.66 |
| Marker | 32 | 149.6 / 103.5 | 1.83 / 1.83 |
| Marker | 64 | 126.2 / 117.9 | 1.96 / 1.96 |
| Marker | 128 | 193.3 / 195.9 | 2.20 / 2.20 |
| Marker | 256 | 475.0 / 351.5 | 2.70 / 2.70 |
| Tree | natural | 105.3 / 139.2 | 1.73 / 1.73 |
| Tree | 8 | 43.2 / 46.6 | 1.66 / 1.66 |
| Tree | 32 | 212.8 / 290.3 | 1.83 / 1.83 |
| Tree | 64 | 231.4 / 235.2 | 1.96 / 1.96 |
| Tree | 128 | 538.6 / 539.6 | 2.22 / 2.22 |
| Tree | 256 | 1796.7 / 1637.4 | 2.77 / 2.77 |

Path B wall time covers the cell's items × all battery orders plus model load and tokenisation, so it scales with both per-forward cost and the number of orders (natural K has 12-13 orders per item; K=8 has 24 orders on 36 items; K>=32 has 24 orders on 100 items).

### 6.3 Path A: single forward per item inside the evaluation script

| arm | p50 ms (seed 42 / 43) | mean ms (seed 42 / 43) | peak GB |
|---|---:|---:|---:|
| Panel-2 | 81.0 / 27.0 | 217.3 / 174.9 | 2.53 |
| Marker | 21.8 / 21.9 | 25.6 / 25.6 | 1.68 |
| Chain | 22.3 / 22.8 | 26.0 / 26.4 | 1.68 |
| Tree | 22.0 / 21.8 | 25.3 / 25.1 | 1.69 |

Path A is not comparable across arms (Panel-2 unpadded CausalLM path; the other three 256-token bucketed path) and includes first-shape warm-ups in the mean.

## 7. Reproduce

On the training host, with the artifact roots passed explicitly:

```bash
python model/scripts/rq2_verify_scaling.py --v2arch-root scratch/v2arch --v2bench-root scratch/v2bench
python model/scripts/rq2_merge_scaling.py --v2arch-root scratch/v2arch --v2bench-root scratch/v2bench
```

`rq2_verify_scaling.py` re-reads the 48 raw per-item logs, the 3000-item natural predictions and the export files, recomputes the metrics and paired contrasts and writes `rq2_verify.json`. `rq2_merge_scaling.py` builds `rq2_arch_scaling.json`. Both refuse a missing file and print the problems list (empty = verified).

## 8. Limits

- V2-derived exploratory rows only; the V2 leakage gate FAIL remains recorded. These numbers must not be presented as independent benchmarks or compared with formal P2 numbers.
- K=8 cells hold 36 items (12 per tier); K>=32 cells hold 100 items (46/30/24). CIs at K=8 are wide (for example Panel-2 − Marker CI spans 0).
- Distractors at K>natural are random options from the option pool of the 2999 rows (easy negatives); hard distractors and long candidates are not in this merge.
- Training K was natural (2-6); every grown-K cell is an extrapolation for every arm.
- Two seeds; the same items; seeds are not independent evidence.
- Latency path C Tree is timed under the list_score_tree layout; path A mixes two forward paths; path B wall time is host-load dependent. No RQ4 threshold is applied.


## 9. Correction (2026-12-21): two state-field near-duplicates in plan_indep val

An independent leakage audit (benchmark session) and my recheck find that the earlier "5-gram Jaccard ≥ 0.8 overlap 0" held for the `state+question` prefix text I had measured, not for the raw `state` field. On the raw `state` field (token 5-gram Jaccard, normalised whitespace/case): 2 of the 2999 plan_indep val items are near-duplicates of training item `tabfact-train-28433` (same 2008 US Open golf table state): `synthetic-financial_analysis-0054-cf-noul-consistency` and `synthetic-financial_analysis-0054-cf-choice-0`, Jaccard 0.8636 (char 5-gram 0.9549). With the question included, their token 5-gram Jaccard is 0.7217 and 0.7917.
- The 100-item probe sample (`flat[::29][:100]`) used by every K=8..256 cell is unaffected: 0 pairs ≥ 0.8, max state token 5-gram Jaccard 0.0349 against the 2400 training items.
- The natural-K full table (3000 items) includes those 2 items (0.07%): its numbers are not changed, and its scope remains V2-derived exploratory.
- row_id, state_key and normalised-state sha256 overlaps remain 0; the earlier statement is corrected accordingly. `results/rq2_arch_scaling.json` carries this audit under `overlap_audit_state_field`.
