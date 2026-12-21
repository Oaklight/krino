# 321 — RQ2 architecture scaling: Tree, Chain, Panel-2, Marker on V2-derived exploratory rows (natural K, K=32, K=256)

Status: merged report `已完成`; independent verification `已完成` and `已验证` (0 problems; script re-read 24 raw probe cells, 36 paired contrasts and the natural-K predictions). Scope: V2-derived exploratory rows, canonical V2. The V2 leakage gate FAIL remains recorded; these are not independent benchmarks and not V3 inputs. RQ2 is primary; Choice/Noul/Score breakdowns are secondary; RQ4 is removed (latency and memory are scaling evidence, not thresholds).

Artifacts: `results/rq2_arch_scaling.json` (merged, sanitized), scripts `model/scripts/rq2_verify_scaling.py` and `model/scripts/rq2_merge_scaling.py`. Raw artifacts and per-item logs stay on the training host.

## 0. Answers first

1. **Same items.** The probe battery cells at natural K, K=32 and K=256 use the same 100 items (`flat[::29][:100]` from 2999 flat rows; 46 choice, 30 noul, 24 score). The 2999 flat rows equal the 3000 plan_indep val items minus one item (`apigen-next-00183`, 14 option rows, one option text duplicated) with 0 field differences on the 2999. The natural-K full table uses all 3000 items.
2. **Provenance.** All 24 cells agree on model `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed…`, probe code `97dd61b` (sha256 of `position_bias_probe.py` `2affede9…`), probe seed 0, battery 8 balanced + 10 random + 4 rotations, and rows sha256 `a8842812…`. Adapter sha256 values match the six V2 gold-plan adapters trained in this lane (tree/chain/marker) and the two e3 Panel-2 adapters (re-saved wrapper, tensor max diff 0.0 against `e3_s42_ce`/`e3_s43_ce` `lora.pt`).
3. **Accuracy collapses with K for every arm (battery-averaged, 100 items).** Panel-2 0.382/0.383 → 0.080/0.085 → 0.025/0.025; Marker 0.376/0.366 → 0.178/0.185 → 0.117/0.110; Tree 0.250/0.276 → 0.051/0.064 → 0.048/0.042; Chain 0.296/0.298 → 0.060/0.058 → 0.040/0.039. Chance is 1/32 = 0.031 and 1/256 = 0.004. At natural K Panel-2 ≈ Marker > Chain ≈ Tree; at K=32 and K=256 Marker is the best arm (+6.8 to +12.7 pp over Tree/Chain/Panel-2, battery-averaged paired CIs excluding 0 in all eight seed-K contrasts against Tree and Chain; Marker − Panel-2 is +9.8/+10.0 pp at K=32 and +9.2/+8.5 pp at K=256).
4. **Position bias scales with K.** Tree keeps the lowest top-1 flip at every K (0.22 → 0.27-0.31 → 0.42-0.43) and a near-zero primacy gap and slot TV; every other arm approaches flip ≈ 0.87-0.996 at K=256. Chain is the most positional (primacy gap 0.58-0.61 natural, 0.79-0.82 at K=32, 0.61-0.63 at K=256; slot TV 0.78-0.84). Panel-2 has the steepest flip growth (0.65 → 0.95 → 0.996).
5. **Paired.** At natural K on the full 3000 items (canonical order): Panel-2 − Marker +0.47/+0.93 pp (CI includes 0); Panel-2 − Tree +6.2/+7.0 pp; Marker − Tree +5.7/+6.1 pp; Panel-2 − Chain +5.9/+5.3 pp; Chain − Tree +0.3/+1.7 pp (CI includes 0). On the 100-item battery at K=32/256 the ordering flips: Marker is ahead of all three other arms; Tree and Chain are at chance; Panel-2 drops from the natural-K top pair to near-chance (0.08 at K=32, 0.025 at K=256).
6. **Latency and memory (three different measurement paths, do not mix them).** Path C (merged adapters, latency matrix `80ae69a`, ctx 1024, 64 tokens/option, p50): K=32 Panel-2 30 ms, Chain 34, Marker 35, Tree 45; K=256 Panel-2 231, Chain 287-291, Marker 301-305, Tree 645-656. Peak VRAM at K=256: 3.54 / 3.95 / 4.05 / 5.07 GiB. Path C timed the Tree adapter under the `list_score_tree` layout arm (the `list_score_cand_tree` arm does not exist in that harness), so the Tree latency is not a like-for-like timing of the cand_tree readout. Path B cell wall clock (100 items × 24 orders, model load included) and cell peak VRAM are in section 6; path A per-item single-forward times are also listed there and are not comparable across arms.
7. **Not covered here.** The K=8/64/128 paired sweep is running in the benchmark session and is not merged; the V3 choice set and V3-adapter strata are separate exports; no formal P2, no V3 claim.

## 1. Scope and sources

- Training plan: `plan_gold_only_teacher_rows`, sha256 `cbc3dbda…`, 2400 train items (choice 1256/noul 264/score 880 items per the manifest; 11,166 train option rows). Six adapters trained in this lane (tree/chain/marker × seeds 42/43) with the e3 Panel-2 recipe: LoRA r16 a32 last 8 blocks q/k/v/o, lr 3e-5, wd 0.01, clip 1.0, batch 8, 3 epochs (900 steps), plan order, one-hot CE over K natural options. Panel-2 adapters are the existing e3_s42_ce / e3_s43_ce.
- Natural-K full evaluation (path A): plan_indep val, 3000 items (choice 1427, noul 872, score 701), canonical and reversed order, one forward per item. Overlap with the 2400 training items: 0 by row_id, state_key, normalised state text and 5-gram Jaccard ≥ 0.8.
- Probe battery (path B): 100 items drawn from the 2999 flat rows, grown to K=32 and K=256 with random distractors from the option pool; battery of canonical, reverse, 4 rotations, 8 gold-slot-balanced and 10 random orders (24 orders at K ≥ 8; 12-13 at natural K).
- Latency matrix (path C): merged adapters, `bench_latency_matrix.py` commit `80ae69a`, ctx 1024/4096, 64 tokens per option, K=32/256, p50/p95 over repeated timed calls.

Input hashes: natural summary `2d84d22cb98ad5a1`; cells export `e35f03ee726b3b99`; paired export `47db6b186a0a5afb`; latency raw `f452d4543fc4f6a2`; flat rows `a88428125cf40d86`.

## 2. Verification performed (independent recomputation)

- Re-read all 24 raw `probe_k*.per_item.jsonl` files and recomputed n_items, n_rows, battery-averaged accuracy, canonical/reverse family accuracy, top1 flip (pairwise over orders), primacy gap (gold slot 0 vs elsewhere), slot TV (8 relative bins) and family accuracies with the verifier's own code. All 24 match the raw probe JSON and `cells_v2archplan.json` to < 1e-9. 0 problems.
- Paired recomputation: 36 same-seed cross-arm contrasts (2 seeds × 6 arm pairs × 3 K strata) reproduce `paired_v2archplan.json` (delta accuracy and exact McNemar p) with 0 mismatches. The export holds 84 contrasts (28 pairs × 3 K strata, including cross-seed pairs).
- Item identity: natural/K32/K256 share the same 100 sample ids; the 100 ids equal `flat[::29][:100]`; all 100 ids exist in the 3000-item natural predictions with matching gold and K; canonical rows have `display_to_natural = [0..k-1]`.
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

## 4. Probe battery (path B, 100 items, full order battery)

| arm | seed | K | acc (battery) | acc (balanced gold slot) | acc canonical | acc reverse | top-1 flip | primacy gap | slot TV | gold rank | ECE | cell wall s | cell peak GiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tree | 42 | natural | 0.250 | 0.182 | 0.220 | 0.280 | 0.219 | 0.012 | 0.029 | 1.54 | 0.119 | 105.3 | 1.73 |
| Tree | 43 | natural | 0.276 | 0.180 | 0.260 | 0.290 | 0.223 | 0.011 | 0.027 | 1.48 | 0.120 | 139.2 | 1.73 |
| Chain | 42 | natural | 0.296 | 0.233 | 0.310 | 0.270 | 0.701 | 0.609 | 0.511 | 1.58 | 0.144 | 65.3 | 1.71 |
| Chain | 43 | natural | 0.298 | 0.229 | 0.310 | 0.310 | 0.689 | 0.579 | 0.502 | 1.59 | 0.148 | 66.7 | 1.71 |
| Marker | 42 | natural | 0.376 | 0.342 | 0.340 | 0.420 | 0.656 | 0.168 | 0.191 | 1.19 | 0.069 | 83.9 | 1.72 |
| Marker | 43 | natural | 0.366 | 0.323 | 0.340 | 0.400 | 0.630 | 0.174 | 0.180 | 1.20 | 0.072 | 66.5 | 1.72 |
| Panel-2 | 42 | natural | 0.382 | 0.324 | 0.330 | 0.390 | 0.649 | 0.246 | 0.282 | 1.27 | 0.082 | 106.8 | 1.70 |
| Panel-2 | 43 | natural | 0.383 | 0.318 | 0.330 | 0.390 | 0.664 | 0.266 | 0.284 | 1.27 | 0.090 | 66.6 | 1.70 |
| Tree | 42 | 32 | 0.051 | 0.055 | 0.050 | 0.070 | 0.266 | -0.004 | 0.023 | 12.84 | 0.055 | 212.8 | 1.83 |
| Tree | 43 | 32 | 0.064 | 0.066 | 0.070 | 0.070 | 0.308 | -0.017 | 0.030 | 13.60 | 0.066 | 290.3 | 1.83 |
| Chain | 42 | 32 | 0.060 | 0.105 | 0.240 | 0.000 | 0.970 | 0.819 | 0.840 | 13.47 | 0.128 | 105.6 | 1.82 |
| Chain | 43 | 32 | 0.058 | 0.102 | 0.230 | 0.000 | 0.970 | 0.792 | 0.829 | 13.65 | 0.115 | 105.5 | 1.82 |
| Marker | 42 | 32 | 0.178 | 0.194 | 0.310 | 0.110 | 0.858 | 0.445 | 0.398 | 7.02 | 0.032 | 149.6 | 1.83 |
| Marker | 43 | 32 | 0.185 | 0.206 | 0.300 | 0.120 | 0.842 | 0.394 | 0.350 | 6.82 | 0.039 | 103.5 | 1.83 |
| Panel-2 | 42 | 32 | 0.080 | 0.068 | 0.050 | 0.040 | 0.952 | 0.016 | 0.548 | 10.64 | 0.126 | 184.5 | 1.76 |
| Panel-2 | 43 | 32 | 0.085 | 0.069 | 0.070 | 0.040 | 0.952 | 0.041 | 0.528 | 10.60 | 0.121 | 95.7 | 1.76 |
| Tree | 42 | 256 | 0.048 | 0.048 | 0.050 | 0.050 | 0.426 | -0.001 | 0.020 | 81.72 | 0.035 | 1796.7 | 2.77 |
| Tree | 43 | 256 | 0.042 | 0.041 | 0.020 | 0.060 | 0.419 | -0.011 | 0.025 | 81.45 | 0.032 | 1637.4 | 2.77 |
| Chain | 42 | 256 | 0.040 | 0.091 | 0.150 | 0.000 | 0.995 | 0.627 | 0.799 | 105.00 | 0.006 | 314.2 | 2.60 |
| Chain | 43 | 256 | 0.039 | 0.089 | 0.140 | 0.000 | 0.995 | 0.611 | 0.782 | 106.13 | 0.011 | 297.3 | 2.60 |
| Marker | 42 | 256 | 0.117 | 0.139 | 0.270 | 0.140 | 0.881 | 0.379 | 0.359 | 29.45 | 0.050 | 475.0 | 2.70 |
| Marker | 43 | 256 | 0.110 | 0.129 | 0.200 | 0.140 | 0.867 | 0.271 | 0.294 | 29.26 | 0.052 | 351.5 | 2.70 |
| Panel-2 | 42 | 256 | 0.025 | 0.050 | 0.140 | 0.000 | 0.996 | 0.403 | 0.843 | 117.35 | 0.131 | 317.0 | 2.19 |
| Panel-2 | 43 | 256 | 0.025 | 0.050 | 0.130 | 0.000 | 0.996 | 0.394 | 0.833 | 117.39 | 0.127 | 155.9 | 2.19 |

Notes: `acc (battery)` is the mean over items of per-item accuracy across all battery orders; it is the primary accuracy measure. `acc (balanced gold slot)` is the same over the 8 balanced orders only (gold slot spread from first to last). Canonical/reverse accuracies are not comparable across K: at K=32/256 `build_k_item` keeps base options in front and appends distractors, so canonical order places gold at its original small index (reverse puts it near the end). `cell wall s` is whole-cell wall clock including model load and tokenisation and was affected by co-scheduled jobs (for example Panel-2 K=32 184.5 s vs 95.7 s); it is a cost indicator, not a clean timing. `cell peak GiB` is the cell's peak allocated VRAM.

### Per-type breakdown (RQ1 secondary; battery-averaged accuracy, seed 42 / seed 43)

| arm | K | choice acc | noul acc | score acc | choice flip | noul flip | score flip |
|---|---|---|---|---|---|---|---|
| Panel-2 | natural | 0.371 / 0.372 | 0.483 / 0.500 | 0.275 / 0.255 | 0.539 / 0.549 | 0.767 / 0.800 | 0.710 / 0.712 |
| Panel-2 | 32 | 0.106 / 0.110 | 0.076 / 0.078 | 0.036 / 0.045 | 0.943 / 0.943 | 0.961 / 0.959 | 0.960 / 0.958 |
| Panel-2 | 256 | 0.014 / 0.014 | 0.049 / 0.050 | 0.017 / 0.014 | 0.997 / 0.997 | 0.994 / 0.994 | 0.995 / 0.995 |
| Marker | natural | 0.345 / 0.339 | 0.450 / 0.433 | 0.342 / 0.334 | 0.606 / 0.600 | 0.767 / 0.667 | 0.614 / 0.641 |
| Marker | 32 | 0.229 / 0.229 | 0.111 / 0.115 | 0.163 / 0.186 | 0.830 / 0.817 | 0.892 / 0.879 | 0.871 / 0.842 |
| Marker | 256 | 0.166 / 0.159 | 0.060 / 0.050 | 0.097 / 0.092 | 0.831 / 0.810 | 0.921 / 0.911 | 0.926 / 0.921 |
| Chain | natural | 0.235 / 0.230 | 0.450 / 0.467 | 0.222 / 0.216 | 0.786 / 0.785 | 0.500 / 0.467 | 0.789 / 0.785 |
| Chain | 32 | 0.052 / 0.051 | 0.079 / 0.075 | 0.052 / 0.049 | 0.970 / 0.970 | 0.971 / 0.971 | 0.970 / 0.971 |
| Chain | 256 | 0.041 / 0.043 | 0.044 / 0.043 | 0.031 / 0.028 | 0.996 / 0.995 | 0.993 / 0.993 | 0.995 / 0.996 |
| Tree | natural | 0.191 / 0.194 | 0.400 / 0.483 | 0.176 / 0.173 | 0.248 / 0.241 | 0.133 / 0.167 | 0.269 / 0.258 |
| Tree | 32 | 0.051 / 0.059 | 0.060 / 0.076 | 0.042 / 0.057 | 0.256 / 0.319 | 0.287 / 0.289 | 0.261 / 0.312 |
| Tree | 256 | 0.054 / 0.043 | 0.040 / 0.042 | 0.043 / 0.042 | 0.472 / 0.372 | 0.381 / 0.460 | 0.395 / 0.456 |

## 5. Paired comparisons

### 5.1 Probe battery, 100 items (battery-averaged accuracy and flip; item bootstrap 2000 draws, seed 0)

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

The canonical McNemar column is on canonical-order correctness only and is slot-confounded at K=32/256 (see section 4); the battery-averaged delta and flip delta are the primary paired numbers. Positive delta flip means arm a flips more across orders than arm b.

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
| panel2 | 32 | 30-30 | 3178 | 2 | 61-61 | 2 |
| panel2 | 256 | 231-231 | 18160 | 4 | 284-285 | 4 |
| list_score_chain | 32 | 34-34 | 3570 | 2 | 66-66 | 2 |
| list_score_chain | 256 | 287-291 | 21266 | 4 | 344-348 | 4 |
| marker_causal | 32 | 35-35 | 3656 | 2 | 67-68 | 2 |
| marker_causal | 256 | 301-305 | 22024 | 4 | 360-364 | 4 |
| list_score_tree | 32 | 45-45 | 3538 | 2 | 100-102 | 2 |
| list_score_tree | 256 | 645-656 | 21010 | 5 | 817-832 | 6 |

Seed 42/43 ranges shown where they differ. Caveats: (a) the Tree adapter weights (`list_score_cand_tree`) were timed under the `list_score_tree` layout arm; `list_score_cand_tree` is not an arm of that harness (the attempted run left an empty `matrix_list_score_cand_tree_s42.jsonl` with `ValueError: unknown arm`). The two layouts share the candidate list but differ in the attention mask/position ids of candidates, so Tree path C numbers are indicative, not a like-for-like timing of the cand_tree readout. (b) ctx 4096 numbers are for 64 tokens per option only in this export. (c) p50 from repeated timed calls; p95 is within 1-2 ms of p50.

### 6.2 Path B: probe cell wall clock and peak VRAM

| arm | K | wall s (seed 42 / 43) | peak GiB (seed 42 / 43) |
|---|---:|---:|---:|
| Panel-2 | natural | 106.8 / 66.6 | 1.70 / 1.70 |
| Panel-2 | 32 | 184.5 / 95.7 | 1.76 / 1.76 |
| Panel-2 | 256 | 317.0 / 155.9 | 2.19 / 2.19 |
| Chain | natural | 65.3 / 66.7 | 1.71 / 1.71 |
| Chain | 32 | 105.6 / 105.5 | 1.82 / 1.82 |
| Chain | 256 | 314.2 / 297.3 | 2.60 / 2.60 |
| Marker | natural | 83.9 / 66.5 | 1.72 / 1.72 |
| Marker | 32 | 149.6 / 103.5 | 1.83 / 1.83 |
| Marker | 256 | 475.0 / 351.5 | 2.70 / 2.70 |
| Tree | natural | 105.3 / 139.2 | 1.73 / 1.73 |
| Tree | 32 | 212.8 / 290.3 | 1.83 / 1.83 |
| Tree | 256 | 1796.7 / 1637.4 | 2.77 / 2.77 |

Path B wall time covers 100 items × all battery orders plus model load and tokenisation, so it scales with both per-forward cost and the number of orders (natural K has 12-13 orders per item; K=32/256 has 24).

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

`rq2_verify_scaling.py` re-reads the 24 raw per-item logs, the 3000-item natural predictions and the export files, recomputes the metrics and paired contrasts and writes `rq2_verify.json`. `rq2_merge_scaling.py` builds `rq2_arch_scaling.json`. Both refuse a missing file and print the problems list (empty = verified).

## 8. Limits

- V2-derived exploratory rows only; the V2 leakage gate FAIL remains recorded. These numbers must not be presented as independent benchmarks or compared with formal P2 numbers.
- 100 probe items (46 choice / 30 noul / 24 score): the K=32/256 CIs are wide (for example ±4-5 pp on accuracy at K=32) and the canonical McNemar tests at natural K are underpowered (n=100).
- Distractors at K=32/256 are random options from the option pool of the 2999 rows (easy negatives); hard distractors and long candidates are not in this merge.
- Training K was natural (2-6); K=32/256 is an extrapolation for every arm.
- Two seeds; the same 100 items; seeds are not independent evidence.
- K=8/64/128 sweep is in progress in the benchmark session and not merged.
- Latency path C Tree is timed under the list_score_tree layout; path A mixes two forward paths; path B wall time is host-load dependent. No RQ4 threshold is applied.

