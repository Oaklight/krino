# 328: RQ2 high-K (K=512), repeat seeds (44/45), and candidate-order robustness

Status: **EXPLORATORY**, not formal evidence. Round-2 order-battery and
K=256 length comparisons are `已完成` (20/20 rc=0; 64 `status=ok` cells, all
gate FAIL). Round-3 K=304 matched probes are `已完成` (16/16 rc=0: 8 lf1
`status=ok`, 2,400 item rows each, actual K=304, all gate FAIL; 8 lf4 refused
`pool_exhausted` with 0 item rows). Round-4 matched K=304 order-seed-1 probes
and Panel-2 code-shuffle mitigation are `已完成` (12/12 rc=0, all gate FAIL; 8 K304 order-seed-1 ok, 4 panel2_codeshuf ok).
Panel-2 K=512 is a verified capacity refusal (304 single-token codes in the
space-prefixed form used here), not a measurement. The tokenizer has 9,901
bare-form single-token codes; those were not tested, so 304 is not a
tokenizer-wide capacity claim. No calibration gate was required; no leakage gate was waived.
V2 remains `FAIL`.

## 1. What was run and why

The existing RQ2 notes 321/322 cover K=8/32/64/128/256 on the clean matched
V3-generator choice rows (`ig/rows.jsonl`, 448 rows, protected test split 139
rows) with four adapters trained on seeds 42/43. This study fills the missing
**K=512** high-K point and adds **repeat training seeds 44/45** with the same
200-step recipe on the same rows. Every probe uses the 24-order battery
(canonical, reverse, 4 rotations, 8 balanced, 10 seeded random), `--n-items 100`,
`--n-random 10`, `--n-boot 200`, `--budget-min 60`, and writes per-item logs.

The matched rows manifest has `leakage_gate=UNVERIFIED` (`producer_gate`:
producer-side only; `reported_gate_result: PASS` without an embedded independent
report). No PASS manifest exists for these rows on the host; the loader refuses
non-smoke runs. All runs therefore use `--smoke` and are labeled EXPLORATORY
here. **The raw probe metadata sets `data.exploratory=false` for `--items-file`
even when `smoke=true`; `cells.json` overrides this with `exploratory=true` and
records the raw flag in `raw_data_exploratory_flag=false`.** The same legacy
field is `false` in the 322 choice cells (`results/v2_exploratory/cells_choice.json`)
despite the same UNVERIFIED manifest; treat those choice cells as exploratory
too. This is a labeling correction, not a leakage clearance.

## 2. Provenance and execution

- Code snapshot: main commit `cb2267a` (`position_bias_probe.py` sha256
  `2affede9506b02f6d8f586b011562c1f8203a9526097f767bb392594201e1ee9`,
  `position_bias.py` sha256 `655f75df224e2b12f940f298d1d8eaf3853408cbaf6810faa4a483dbe89bd235`,
  `lmhead_readout.py` sha256 `a473a6cdc1e757d3043c6c4e25ffd78e224655532496c0121f18529a0b92e6be`).
- Model: `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- Rows: `ig/rows.jsonl` sha256 `d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f`;
  manifest sha256 `64f7815c95c753b681694ab7cf149c39e34912f75b14e9da80cb4ba6f2770070`;
  manifest `leakage_gate=UNVERIFIED`. Protected test items `n=139`; probe uses
  first 100; option pool `n=1014`.
- Baseline adapters seeds 42/43: retained from the prior `d309efd` training
  runs (4 arms each). New repeat adapters seeds 44/45: 8 runs with `--smoke`,
  200 steps, accum 4, ks `8,16,32,64`, lr `1e-4`, lambda 0.5, rank 16, alpha 32,
  last 8 blocks, bfloat16; `n_train=263`, `n_val=46`, `n_test_protected=139`.
- Compute isolation: RQ2 used 4 GPUs (0-3); peer RQ3 used GPUs 4-7 concurrently
  and was not touched. Worker PIDs, GPU ids, start/end UTC, rc, wall seconds,
  relative log names and adapter hashes are in
  `results/rq2_highk_20261221/runs.tsv` (34 worker rows, including the 4
  running tree_full K=512 jobs launched 00:05:51 UTC).
- Per-item logs: full 24-order logs are host-only; per-cell sha256 and row counts
  are in `cells.json`; compact canonical/per-item battery summaries are committed
  in `per_item_canonical.jsonl` (1,681 rows).

## 3. High-K K=512 results (100-item paired 24-order battery unless noted)

| arm | seed | status | n | acc | top1_flip | primacy_gap | family_spread | canonical acc | wall_s | VRAM GiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| panel2 | 42 | refused (304 codes; 512 requested) | 0 | — | — | — | — | — | 13 | — |
| marker_causal | 42 | ok (gate FAIL) | 100 | 0.231 | 0.594 | -0.141 | 0.099 | 0.300 | 392 | 3.06 |
| list_score_chain | 42 | ok (gate FAIL) | 100 | 0.170 | 0.834 | -0.179 | 0.180 | 0.010 | 336 | 2.86 |
| list_score_cand_tree | 42 | budget (81/100; not gated) | 81 | 0.231 | 0.266 | -0.001 | 0.049 | 0.259 | 3616 | 3.08 |
| panel2 | 43 | refused (304 codes; 512 requested) | 0 | — | — | — | — | — | 9 | — |
| marker_causal | 43 | ok (gate FAIL) | 100 | 0.211 | 0.571 | -0.171 | 0.109 | 0.290 | 393 | 3.06 |
| list_score_chain | 43 | ok (gate FAIL) | 100 | 0.197 | 0.699 | -0.207 | 0.173 | 0.050 | 337 | 2.86 |
| list_score_cand_tree | 43 | budget (82/100; not gated) | 82 | 0.163 | 0.250 | +0.016 | 0.024 | 0.146 | 3641 | 3.08 |

- Panel-2 has capacity 304 single-token codes in space form; K=512 refused by
  the existing `lmhead_readout` guard after model load (no scoring, 0 items).
  This is a capacity refusal, not a K=512 accuracy result.
- Tree seed 42 ran to the 60-minute deadline after 81 complete items; it is
  `status=budget`, not gated, and is not directly comparable to 100-item cells.
  For the 81 common items, tree minus marker battery delta is +0.020
  (CI [-0.076, +0.114]) and tree minus chain is +0.062 (CI [-0.013, +0.147]);
  tree lowers flip by 0.338 vs marker and 0.566 vs chain (both CIs exclude 0).
- Context against prior K=256 (note 322, seeds 42/43): marker 0.280/0.268,
  chain 0.195/0.198, tree 0.221/0.274, panel-2 0.091/0.085. Marker is lower at
  K=512 by about 5-6 pp; chain is similar; tree partials are 0.231 (81 items,
  seed 42) and 0.163 (82 items, seed 43).
- Mask check: `list_score_cand_tree` uses the `cand_tree` additive attention
  bias (candidates attend head and self; candidates share start position; slots
  attend head, all candidates, judge, self); `marker_causal` and
  `list_score_chain` use `arm_marker` layouts; no mask change was made.

## 4. Repeat seeds 44/45

### Training (same recipe, `--smoke`, all completed)

| seed | arm | wall_s | train/val/test | adapter sha256 (12) | final loss |
|---:|---|---:|---|---:|---:|
| 44 | panel2 | 938.2 | 263/46/139 | `c73ffbe83c23` | 2.252 |
| 44 | marker_causal | 1012.4 | 263/46/139 | `98c644288049` | 1.383 |
| 44 | list_score_chain | 982.4 | 263/46/139 | `330060bad8dd` | 1.725 |
| 44 | list_score_cand_tree | 1281.8 | 263/46/139 | `532770fc9805` | 1.673 |
| 45 | panel2 | 933.7 | 263/46/139 | `1ef038251d08` | 3.151 |
| 45 | marker_causal | 1000.8 | 263/46/139 | `2375062cebb7` | 2.730 |
| 45 | list_score_chain | 971.4 | 263/46/139 | `211dc3e79345` | 2.177 |
| 45 | list_score_cand_tree | 1294.4 | 263/46/139 | `26d6d9627ff9` | 1.730 |

### K=128 battery accuracy: baseline seeds 42/43 vs repeat seeds 44/45

| arm | seed 42 | seed 43 | mean 42/43 | seed 44 | seed 45 | mean 44/45 |
|---|---:|---:|---:|---:|---:|---:|
| panel2 | 0.117 | 0.112 | 0.115 | 0.099 | 0.114 | 0.106 |
| marker_causal | 0.274 | 0.268 | 0.271 | 0.275 | 0.278 | 0.276 |
| list_score_chain | 0.213 | 0.213 | 0.213 | 0.210 | 0.196 | 0.203 |
| list_score_cand_tree | 0.217 | 0.246 | 0.232 | 0.240 | 0.235 | 0.238 |

Repeat seeds reproduce the K=128 ordering within about 1 pp mean: marker > tree
> chain >> panel-2. Order robustness at K=128 repeats: marker flip 0.612/0.552, spread 0.038/0.090; chain flip 0.738/0.686, spread 0.155/0.140; tree flip
0.203/0.178, spread 0.040/0.019; panel-2 flip 0.947/0.935, spread 0.270/0.310.
The tree mask remains the lowest-flip arm; marker remains the highest-accuracy
arm, with a large marker-vs-panel-2 battery gap (seed 44 +0.175 CI [+0.139,
+0.212]; seed 45 +0.164 CI [+0.124, +0.206]) and marker-vs-chain gap (+0.065 CI
[+0.025, +0.104]; +0.082 CI [+0.038, +0.128]).

### K=512 repeat seeds

| arm | seed 42 | seed 43 | mean 42/43 | seed 44 | seed 45 | mean 44/45 |
|---|---:|---:|---:|---:|---:|---:|
| panel2 | refused | refused | — | refused | refused | — |
| marker_causal | 0.231 | 0.211 | 0.221 | 0.223 | 0.205 | 0.214 |
| list_score_chain | 0.170 | 0.197 | 0.183 | 0.188 | 0.176 | 0.182 |

Marker remains above chain by 3.5 pp (seed 44) and 2.9 pp (seed 45) on the
battery mean; battery CIs are [-0.079, +0.005] and [-0.075, +0.013] (do not
exclude zero); canonical-order paired McNemar is significant in the opposite
slot-sensitive direction (deltas -0.250 / -0.320, p<1e-6; read the battery
columns, not canonical alone). Tree K=512 seeds 42/43 were budget-partial; the
four aligned full-100 tree K=512 reruns completed in Section 9. On the 82
seed-43 budget items, tree minus marker battery delta is -0.034 (CI [-0.106,
+0.040]) and tree minus chain is -0.023 (CI [-0.084, +0.045]); tree flip is
lower by 0.336 and 0.436.

## 5. Paired order-robustness summary

`paired_battery.json` reports paired item-battery differences (2,000 item
bootstrap, seed 0) and canonical exact McNemar from the compact per-item rows.
`paired_canonical.json` runs `paired_per_item.py --n-boot 200` over all 28
complete per-item logs (28 cells, 3 strata, 122 arm comparisons; every
`stored_check.matched=true`, max abs diff 1.7549e-9). Key battery contrasts:

- K=512 chain minus marker: seed 42 -0.061 (CI [-0.107, -0.015]); seed 43
  -0.014 (CI [-0.055, +0.022]); repeat seed 44 -0.035 (CI [-0.080, +0.003]);
  seed 45 -0.029 (CI [-0.073, +0.015]). Flip increases by 0.129 to 0.240 in
  every seed (CIs exclude 0).
- K=128 chain minus marker: seed 44 -0.065 (CI [-0.105, -0.022]); seed 45
  -0.082 (CI [-0.128, -0.041]); flip difference +0.126/+0.134 (CIs exclude 0).
- K=128 tree vs marker accuracy is not separated (deltas -0.035 CI [-0.114,
  +0.048] and -0.043 CI [-0.126, +0.046]); tree flip is lower by 0.409 and
  0.374 (CIs exclude 0). Tree vs panel-2 accuracy is higher (+0.141/+0.122)
  with much lower flip (-0.745/-0.756).
- All 44 complete `status=ok` gated cells (including the K=64/length set)
  record `gate.status=FAIL`; none passes the hard position-bias gate. This
  study is not a gate waiver and not formal evidence.

## 6. Limits and unresolved items

- **EXPLORATORY only**: manifest `leakage_gate=UNVERIFIED`, all runs `--smoke`,
  no embedded independent leakage report; no non-smoke K=512 run was valid.
  Do not present these numbers as held-out, formal, or V2/V3 gate evidence.
- Panel-2 K=512 is refused in the space-prefixed code form used by this study
  (304 codes; 0 items, 0 rows; 1103-byte meta-only per-item files), not
  evaluated. The 9,901 bare-form codes were not tested. See Section 9.
- Tree K=512 seeds 42/43 budget copies remain archived (81/100, 82/100; not
  gated); the four aligned full-100 tree K=512 reruns are complete (Section 9).
- 100 items, random distractors from a 1,014-text pool, canonical-order paired
  tests are slot-sensitive; battery-averaged columns are primary here.
- Legacy 322 choice cells have `exploratory=false` while their manifest is
  UNVERIFIED; label them exploratory in any use.

## 7. Artifacts and verification

- `results/rq2_highk_20261221/cells.json` (50 collected cells: 44 ok, 4 refused,
  2 budget; all `exploratory=true`), `manifest.json`, `trains.json`,
  `per_item_canonical.jsonl` (4,563 rows), `paired_canonical.json` (28 cells
  through K=256, 122 comparisons), `paired_battery.json` (68 pairs including
  lf4-vs-lf1), `runs.tsv` (58 rows, all completed).
- Config/scripts: `experiments/rq2_scale_20261221/study_config.json`,
  `make_jobs.py`, `run_jobs.py`, `collect.py`, `battery_pairs.py`.
- Committed artifact hashes after this continuation: cells `4d960788...`,
  manifest `42f32ad3...`, trains `5d094273...`, per-item canonical
  `9e651697...`, paired canonical `8c36d123...`, paired battery `7955ce58...`,
  runs `132fd52e...`.
- Checks: per-item compact rows recompute stored summaries; `paired_canonical`
  `stored_check.matched` true for all 16 cells (max abs diff 1.75e-9); row/log
  counts in `cells.json`; `runs.tsv` has 58 worker rows (0 running) and no absolute paths.

## 8. Continuation check and next matched high-K launch (2026-12-22 00:05 UTC)

- PID 1893912 (tree K=512 seed 43, GPU 3) had already exited cleanly:
  ledger `END 2026-12-21T23:02:00Z rc=0 wall_s=3668.5`, output status `budget`
  with 82/100 items. No hung process existed, so nothing was terminated.
- Raw verification: 1,968 per-item rows = 82 items x 24 orders; every row has
  `k="512"`, `item_k=512`, and 512 score entries; order counts 82 canonical /
  82 reverse / 328 rotations / 656 balanced / 820 random; per-item sha256
  `0dd34927...`. The manifest is `UNVERIFIED` and every row is from a `--smoke`
  run; there is no valid non-smoke row set, and the smoke effective K is 512.
  All raw outputs remain under `runs/highk_s42` and `runs/highk_s43`.
- Next matched comparison launched: four aligned 100-item `list_score_cand_tree`
  K=512 probes, seeds 42-45 (seeds 42/43 baseline adapters, 44/45 repeat
  adapters), all with `--smoke --budget-min 100`, 24-order battery, per-item
  output, code `cb2267a`, GPUs 0-3 only:
  - `tree_full_s42` GPU0 PID 2098568
  - `tree_full_s43` GPU1 PID 2098569
  - `tree_full_s44` GPU2 PID 2098570
  - `tree_full_s45` GPU3 PID 2098571
  Logs: `runs/tree_full_s{seed}/list_score_cand_tree_k512/probe.log`; started
  00:05:51 UTC. GPUs 4-7 were not touched (RQ3 peer activity there is disjoint).
- `cells.json` now collects 22 cells (16 ok, 4 refused, 2 budget; 1,763 compact
  per-item rows); old raw per-item logs remain host-only with sha256 rows.

## 9. Four Tree K=512 runs completed; Panel-2 diagnosis; next K=256 repeat probes

### 9.1 Full 100-item Tree K=512 (budget 100 min; all `status=ok`)

Four aligned `list_score_cand_tree` K=512 probes (seeds 42/43 baseline adapters,
44/45 repeat adapters) ran on GPUs 0-3 from 00:05:51 UTC and all exited rc=0
(wall 4,376-4,510 s). Each has exactly 2,400 item rows = 100 items x 24 orders
(100 canonical / 100 reverse / 400 rot / 800 bal / 1,000 rand); every row has
`k="512"`, `item_k=512`, and 512 scores. All are `smoke=true` with manifest
`leakage_gate=UNVERIFIED` (EXPLORATORY), and all gate statuses are FAIL.

| seed | status | n | acc | top1_flip | primacy_gap | family_spread | canonical acc | wall_s | VRAM GiB | per-item sha256 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 42 | ok (gate FAIL) | 100 | 0.230 | 0.272 | -0.013 | 0.029 | 0.250 | 4509.6 | 3.08 | `a73b49c3...` |
| 43 | ok (gate FAIL) | 100 | 0.183 | 0.242 | +0.045 | 0.042 | 0.180 | 4468.1 | 3.08 | `00619d54...` |
| 44 | ok (gate FAIL) | 100 | 0.224 | 0.245 | +0.010 | 0.030 | 0.240 | 4376.5 | 3.08 | `85013cde...` |
| 45 | ok (gate FAIL) | 100 | 0.279 | 0.225 | +0.004 | 0.020 | 0.270 | 4502.1 | 3.08 | `4159ded1...` |

K=512 four-seed means: Tree 0.229 (range 0.183-0.279), Marker 0.217
(0.205-0.231), Chain 0.183 (0.170-0.197); flip means Tree 0.246, Marker 0.591,
Chain 0.769; spread means Tree 0.030, Marker 0.115, Chain 0.179. Paired battery
Tree vs Marker deltas: -0.001 [-0.086,+0.080], -0.028 [-0.095,+0.042], +0.002
[-0.077,+0.084], +0.073 [-0.012,+0.161] (no CI excludes 0). Tree vs Chain:
+0.060 [-0.008,+0.131], -0.013 [-0.072,+0.045], +0.037 [-0.032,+0.110], +0.102
[+0.014,+0.190]; Tree flip is lower by 0.322-0.368 vs Marker and 0.457-0.562
vs Chain in every seed (CIs exclude 0).

### 9.2 Panel-2 K=512 1103-byte outputs: explicit capacity refusal

Four Panel-2 K=512 runs (seeds 42-45) produced 1103-byte per-item files and
~4.2 KB gate JSONs with no score rows: `per_item` has exactly 1 meta line and
0 item rows; cell status is `refused: tokenizer offers only 304 single-token
codes in form 'space'; 512 requested`; `report`, `gate`, `wall_s`,
`per_item_rows` are absent/null. Mechanism: `select_single_token_codes`
(`model/evaluation/lmhead_readout.py:105-145`, raise at line 144) refuses
rather than truncating when tokenizer single-token capacity is below K; max is
304 in space form. Thus Panel-2 has no K=512 accuracy, flip, or gate result;
the four cells stay in `cells.json` as refused, not as measurements. No code
or tokenizer change was made to force 512; a matched comparison including
Panel-2 is valid only at K<=304 (next matched set uses K=256). Raw meta also
carries `data.exploratory=false` due to the known items-file/smoke flag bug;
the collector records `exploratory=true` and `raw_data_exploratory_flag=false`.

### 9.3 Next matched experiment completed: K=256 repeat seeds 44/45, all arms

After the Tree runs exited, 8 matched probes (4 arms x seeds 44/45; `--ks 256`,
100 items, 24-order battery, `--smoke`, GPUs 0-3) launched at 01:22:37 UTC and
all exited rc=0 (`ALL DONE n=8 failures=0`; completed by 01:47:50 UTC). All 8
cells are `status=ok`, 100 items, 2,400 item rows each, gate FAIL:
- seed 44: panel2 PID 2244268 gpu0 acc 0.088, flip 0.965, spread 0.380, 100.5s;
  marker PID 2244270 gpu2 acc 0.283, flip 0.606, spread 0.027, 198.7s; chain
  PID 2244271 gpu3 acc 0.196, flip 0.802, spread 0.210, 177.3s; tree PID
  2247618 gpu0 acc 0.228, flip 0.245, spread 0.028, 1244.3s.
- seed 45: panel2 PID 2247619 gpu1 acc 0.089, flip 0.966, spread 0.390, 100.7s;
  marker PID 2249503 gpu3 acc 0.265, flip 0.561, spread 0.095, 198.9s; chain
  PID 2250083 gpu2 acc 0.177, flip 0.768, spread 0.183, 176.5s; tree PID
  2250675 gpu1 acc 0.221, flip 0.172, spread 0.030, 1246.9s.
K=256 repeat means: panel2 0.089, marker 0.274, chain 0.187, tree 0.225; these
match baseline seeds 42/43 (0.088, 0.274, 0.196, 0.247) within expected run
variation. Tree has the lowest flip/spread; marker has the highest accuracy;
Panel-2 is far below the other three at feasible K=256. Logs:
`runs/repeat_s44|s45/<arm>_k256/probe.log`; results `gate_k256.json`. All
remain EXPLORATORY; GPUs 4-7 were untouched.

## 10. Failure-cause inspection and matched K=64 length intervention (long_factor 4 vs 1)

### 10.1 What the gate failures are

At K=512, `list_score_cand_tree` fails only `G1_flip` in all four seeds
(0.225-0.272 against the <=0.10 threshold); `G2_primacy` (-0.013 to +0.045),
`G2b_gold_bins`, `G3_slot_tv`, `G4_logit_bias`, `G5_family`, `G7`, `G8` and
all soft gates pass or hold. Marker/Chain fail `G1_flip`, `G2_primacy`
(negative: -0.135 to -0.256), `G4_logit_bias`, `G5_family`, and often
`G2b_gold_bins`/`G3_slot_tv` plus S1-S3; Panel-2 fails nearly every gate
(flip 0.829-0.966, slot TV 0.68-0.74, logit bias 1.57-1.65) and collapses in
accuracy. For Tree K=512 seed 42, 71/100 items show at least one top-1 flip;
canonical top1-top2 margins are small (median 0.125, 50/100 <0.125, 3 exact
ties, 77/100 <0.25), so the remaining G1 failure is near-tie/order sensitivity,
not only exact ties.

### 10.2 Matched controlled length intervention (new cells, no repeats)

Design: same clean rows (`rows_sha256 d1244b21...`), same 100 items, seed 44/45
adapters, all four arms, K=64, random distractors, 24-order battery, probe seed
0, `--smoke`; compare `--long-factor 4` (joins four pool texts per candidate)
against matched `--long-factor 1` baseline on the same seed/arm/items. This is
not a repeat: seeds 44/45 at K=64 and all lf4 cells were previously unrun
(317b used K=32 lf3 on seeds 42/43). Started 02:05:15 UTC on GPUs 0-3, done
02:18:55 UTC (`ALL DONE n=16 failures=0`); 16/16 `status=ok`, 100 items each,
2,400 rows each, actual K=64, all gate FAIL. Long4 cells use `--budget-min 90`;
baseline uses 60.

Table: seed, arm, lf1 acc/flip, lf4 acc/flip, paired battery delta acc (95% CI),
delta flip (95% CI).

| seed | arm | lf1 acc | lf4 acc | lf1 flip | lf4 flip | delta acc [CI] | delta flip [CI] |
|---:|---|---:|---:|---:|---:|---|---|
| 44 | panel2 | 0.195 | 0.177 | 0.836 | 0.842 | -0.017 [-0.041, +0.007] | +0.006 [-0.016, +0.030] |
| 44 | marker_causal | 0.278 | 0.287 | 0.603 | 0.660 | +0.010 [-0.018, +0.037] | +0.058 [+0.035, +0.081] |
| 44 | list_score_chain | 0.242 | 0.224 | 0.729 | 0.717 | -0.018 [-0.042, +0.010] | -0.012 [-0.027, +0.003] |
| 44 | list_score_cand_tree | 0.242 | 0.251 | 0.211 | 0.207 | +0.009 [-0.092, +0.110] | -0.004 [-0.062, +0.056] |
| 45 | panel2 | 0.205 | 0.182 | 0.829 | 0.844 | -0.022 [-0.044, +0.001] | +0.015 [-0.007, +0.038] |
| 45 | marker_causal | 0.260 | 0.281 | 0.552 | 0.602 | +0.021 [-0.005, +0.047] | +0.050 [+0.025, +0.074] |
| 45 | list_score_chain | 0.230 | 0.223 | 0.682 | 0.655 | -0.007 [-0.029, +0.016] | -0.027 [-0.045, -0.010] |
| 45 | list_score_cand_tree | 0.183 | 0.178 | 0.192 | 0.191 | -0.005 [-0.088, +0.072] | -0.001 [-0.056, +0.050] |

Reading: 4x candidate length does not repair any failed gate. Tree flip is
unchanged (deltas ~0), Chain flip moves slightly down, Panel-2 remains
collapsed, and Marker flip becomes worse by +0.050/+0.058 (CIs exclude 0).
Accuracy is unchanged within noise for all arms. This rules out simple
candidate-length dilution as the cause of the remaining G1/G2 failures.

### 10.3 Actual PIDs/logs (new 16-job job list)

GPU 0-3, process PIDs (all rc=0):
- lf1 K64 baseline: s44 panel2 2314346 (gpu1), marker 2314348 (gpu2), chain
  2316512 (gpu1), tree 2316690 (gpu2); s45 panel2 2316511 (gpu0), marker
  2316691 (gpu3), chain 2319528 (gpu0), tree 2320041 (gpu3).
- lf4 K64: s44 panel2 2323778 (gpu2), marker 2327527 (gpu2), chain 2327746
  (gpu3), tree 2327526 (gpu0); s45 panel2 2343301 (gpu3), marker 2345831
  (gpu3), chain 2343302 (gpu2), tree 2345722 (gpu1).
Logs: `runs/repeat_s44|s45/<arm>_k64/probe.log` and
`runs/length_k64_lf4_s44|s45/<arm>/probe.log`. `runs.tsv` now has 58 rows
(0 running); manifest/cells/paired_battery updated. These are EXPLORATORY; GPUs
4-7 were not touched.

## 11. 44/44 gate diagnosis and round-2 matched order/length launch (04:06 UTC)

### 11.1 Matched per-item diagnosis of the 44 complete cells

All 44 `status=ok` cells fail `G1_flip`. Failure frequencies over 44:
`G1_flip` 44, `G2_primacy` 32, `G4_logit_bias` 31, `S1_js`/`S2_spearman`/
`S3_top5` 32 each, `G5_family` 28, `G2b_gold_bins` 24, `G3_slot_tv` 23,
`S4_ece_gap` 14, `G8_debias` 4. Tree fails ONLY `G1_flip` in 10/12 cells
(`G1+G2_primacy` in 2/12); Marker fails `G1+G2+G4+S1-S3` in 12/12; Chain fails
`G1+G2+S1-S3` in 12/12 and `G2b/G4/G5` in 11/12; Panel-2 fails `G1` plus most
hard/soft gates in all 8 cells. Matched per-item battery deltas (seeds 42-45,
items matched): Tree flip is 0.35-0.58 lower than Marker/Chain at every K; at
K<=256 Marker accuracy is 4-7 pp higher than Tree, while at K=512 Tree is
1.2 pp higher than Marker; Chain is below Marker at every K. The common
failure is order-induced top-1 flip (near ties; K512 Tree median margin 0.125),
with Marker/Chain adding negative primacy and logit/slot prior; Panel-2 is a
slot-code collapse. This motivates order-battery and candidate-length probes
at matched K/seeds rather than another identical baseline.

### 11.2 Round-2 matched comparisons launched (20 jobs, GPUs 0-3)

- **Order sensitivity**: probe battery seed 0 -> 1 (new balanced/random order
  draws; canonical/reverse/rotations unchanged), same adapters/checkpoints,
  rows, items and K. K=256 all four arms seeds 44/45 (8 cells) and K=512
  supported arms Marker/Chain seeds 44/45 (4 cells; Panel-2 remains capacity-
  refused at 512; Tree K512 seed-1 is not included for runtime).
- **Length at high supported K**: `--long-factor 4` at K=256 for all four arms
  seeds 44/45 (8 cells), matched to the existing K=256 lf1 cells. Panel-2 is
  feasible at K=256; Tree K256 lf4 is supported.
- All use `--smoke`, manifest `UNVERIFIED`, code `cb2267a`, 100 items,
  24-order battery, per-item output; no data/calibration edits. Runner is
  per-GPU sequential (PID 2814702) with four active jobs verified:
  - PID 2814708 GPU0 `order_s1_k256_s44_list_score_cand_tree` (probe seed 1)
  - PID 2814709 GPU1 `length_k256_lf4_s44_list_score_cand_tree` (lf4, budget 90)
  - PID 2814710 GPU2 `order_s1_k256_s45_list_score_cand_tree` (probe seed 1)
  - PID 2814711 GPU3 `length_k256_lf4_s45_list_score_cand_tree` (lf4, budget 90)
  Logs under `runs/order_s1_k256_s{44,45}/list_score_cand_tree/probe.log` and
  `runs/length_k256_lf4_s{44,45}/list_score_cand_tree/probe.log`; all four
  created meta records at 04:07 UTC. Sixteen light jobs (K512 order Marker/
  Chain x2 seeds; K256 order and length Marker/Chain/Panel-2 x2 seeds) queue
  behind the Tree jobs on the four GPUs. GPUs 4-7 untouched.

## 12. Round-2 completion, diagnosis, and round-3 K=304 probe (05:02 UTC)

### 12.1 Round-2 exit ledger and effective-K verification

All 20 round-2 jobs exited `rc=0` (`ALL DONE n=20 failures=0`; finish
22:47:55 local = 04:47:55 UTC). Each of the 20 outputs is `status=ok` with
2,401 lines = 1 meta + 2,400 item rows = 100 items x 24 orders; every row has
actual `k=item_k=scores length` 256 (16 cells) or 512 (4 cells), and per-item
sha256/nonzero logs are recorded. All 20 gate statuses are FAIL. Order-battery
seed 1 (12 cells) and lf4 K=256 (8 cells) change none of the gate outcomes.

Round-2 paired battery (2,000 item bootstrap, 114 pairs total in
`paired_battery.json`):
- Order seed 1 minus seed 0: accuracy deltas -0.018 to +0.013, flip deltas
  -0.006 to +0.014; every 95% CI is narrow and most include 0. K=512 Marker/
  Chain order deltas -0.009/+0.005 and -0.002/+0.006 acc; flip +0.011/+0.011
  and -0.003/+0.011. The G1 failures are therefore not an artifact of the
  seed-0 random/balanced order draw.
- K=256 length lf4 minus lf1: **Tree flip worsens** by +0.124 [0.066, 0.182]
  (seed 44) and +0.068 [0.009, 0.124] (seed 45), accuracy -0.049/+0.029 (CIs
  include 0); Marker flip worsens +0.033/+0.045; Panel-2 flip worsens
  +0.015/+0.012; Chain flip improves -0.032/-0.078 and seed-45 accuracy
  +0.030 [0.011, 0.050]. Length is a real K-dependent effect but does not
  rescue any gate: Tree long4 at K=256 reaches flip 0.369/0.241 vs 0.245/0.172
  and fails G1 (seed 45 also G2/G5).

### 12.2 Round-3 matched high-K probes launched at K=304

K=304 is the maximum common supported K for all four arms in the tested
space-prefixed code form (Panel-2 has 304 such codes; 9,901 bare-form codes were
not tested); matched adapters/checkpoints seeds 44/45, same rows,
items, 24-order battery, `--smoke`, code `cb2267a`. Design: K=304 x {random
lf1, random lf4} x 4 arms x 2 seeds = 16 cells. Jobs started 05:02:34 UTC in a
per-GPU queue runner (PID 2927021), GPUs 0-3 only:
- **K=304 lf1 (supported all four arms)**: active heavy Tree PIDs `2927026`
  (GPU0, seed 44) and `2927029` (GPU2, seed 45); other verified active/queued
  lf1 jobs include Marker PID `2930086` and Panel-2 PID `2931125`. All four
  `per_item.jsonl` meta files exist (1.1 KB) and active GPU utilization was
  45-76% at 05:03 UTC.
- **K=304 lf4 is infeasible and refused, not a measurement**: all 8 jobs end
  with `pool_exhausted: distractor pool exhausted; refusing to repeat
  candidates` (for K=304 the long-factor-4 growth needs more unique pool texts
  than the 1,014-text pool supplies). Five refusals were logged within ~10-13 s
  each; the rest exit the same way. K=256 is the maximum K tested with lf4
  under the current pool; no truncation/repetition was attempted.
- Logs: `runs/repeat_s44|s45/<arm>_k304/probe.log`; `runs/length_k304_lf4_s44|s45/<arm>/probe.log`.
  GPUs 4-7 (RQ3) untouched.


## 13. Round-3 K=304 completion and round-4 order/mitigation launch (06:05 UTC)

### 13.1 Round-3 verification

Runner for round 3 finished at 23:37 local (05:37 UTC) with `ALL DONE n=16
failures=0`; all 16 exit codes are 0 in the study ledger. No round-3 probe
process remains.

- **K=304 lf1 (8/8 `status=ok`, gate FAIL)**: every per-item log has 2,401
  lines (1 meta + 2,400 item rows = 100 items x 24 orders) and every row has
  `k=304`, `item_k=304`, and `scores` length 304. Point estimates (accuracy /
  top1_flip): s44 panel2 0.080/0.975, marker 0.259/0.628, chain 0.220/0.792,
  tree 0.227/0.259; s45 panel2 0.083/0.973, marker 0.250/0.584, chain
  0.203/0.793, tree 0.202/0.165. Gate failures per cell s44 panel2 11, marker
  10, chain 9, tree 2; s45 panel2 11, marker 7, chain 9, tree 2. All fail
  `G1_flip`; tree still passes everything except G1 (+primacy).
- **K=304 lf4 (8/8 refused, not a measurement)**: status
  `pool_exhausted: distractor pool exhausted; refusing to repeat candidates`,
  0 item rows, no gate result. The 1,014-text pool cannot supply 4x304 unique
  distractors.
- Per-item file sha256 prefixes: s44 tree `26a975d073b7`, marker
  `9b2c9d10ac2e`, chain `192e3e8506ac`, panel2 `1b52b6151c78`; s45 tree
  `ae206a05be37`, marker `398164498496`, chain `152c80bccd52`, panel2
  `eeafe4be6be1`. Full hashes are in `cells.json`; wall times: tree
  1689.1/1692.6 s, marker 230.7/231.5 s, chain 205.3/205.2 s, panel2
  107.9/106.8 s.
- K=304 pairwise battery contrasts (2,000-resample item bootstrap): Tree vs
  Chain accuracy +0.008 [-0.061, 0.080] (s44) and -0.001 [-0.066, 0.070]
  (s45), while Tree flip is lower by 0.533 [0.491, 0.575] and 0.628
  [0.587, 0.670]. Tree vs Marker accuracy -0.032/-0.048 (CIs include 0),
  flip lower by 0.369/0.420. Chain is below Marker by 0.040/0.047 accuracy and
  higher flip by 0.164/0.209. Panel-2 is 0.120-0.179 below the other arms in
  accuracy. The `paired_battery.json` now has 126 pairs; `cells.json` has 86
  collected cells (72 ok, 12 refused/pool_exhausted, 2 budget-partial) and
  `per_item_canonical.jsonl` has 7,363 rows.

### 13.2 Round-4 matched high-K order robustness and targeted mitigation launch

Twelve jobs launched at 06:00:20 UTC on GPUs 0-3 only, code `cb2267a`, same
adapters/checkpoints, rows, 100 items, 24-order battery, `--smoke`, EXPLORATORY
(manifest `leakage_gate=UNVERIFIED`):

1. **K=304 order-battery seed 1 (8 cells)**: all four arms x seeds 44/45,
   matched to the completed K=304 seed-0 cells (probe seed 1 changes the 18
   balanced/random order draws; canonical/reverse/rotations unchanged). This is
   the high-K order-robustness check at Panel-2's maximum common supported K.
2. **Targeted Panel-2 code-shuffle mitigation (`panel2_codeshuf`, 4 cells)**:
   K=256 and K=304 x seeds 44/45 using the same `panel2` adapters; the readout
   decouples the 304 space-prefixed single-token codes from display slots to
   test whether the Panel-2 slot-code collapse is separable from order
   sensitivity.

Runner command: `python -u config/run_jobs.py --jobs
config/jobs_round4_order_k304_codeshuf_12.json --code-root code --python
.../jev-ladder/bin/python --ledger ledger.tsv --study-ledger
gpu_ledger_rbh101.tsv` (paths relative to the study root). Runner PID 3026899;
verified active worker PIDs at launch/06:05 UTC:
- GPU0: PID 3026904 `order_s1_k304_s44_list_score_cand_tree` (running, ~28 min)
- GPU1: PID 3026905 `order_s1_k304_s45_list_score_cand_tree` (running, ~28 min)
- GPU2: PID 3026906 `order_s1_k304_s44_list_score_chain` (finished rc=0,
  wall 229.8 s), then PID 3031520 `order_s1_k304_s45_list_score_chain`
- GPU3: PID 3026907 `order_s1_k304_s44_panel2` (finished rc=0, wall 132.9 s),
  PID 3030020 `order_s1_k304_s45_panel2` (finished rc=0, wall 129.8 s), then
  PID 3032747 `codeshuf_k304_s45_panel2_codeshuf`
- Queued on GPUs 0/1 after heavy Tree jobs: Marker K304 seed 44/45 and
  Panel-2 code-shuffle K256 seed 44/45; GPU2 queues code-shuffle K304 seed 44.
  Logs are under `runs/order_s1_k304_s{44,45}/<arm>/probe.log` and
  `runs/codeshuf_k{256,304}_s{44,45}/panel2_codeshuf/probe.log`.
- Note: the launch passed `--ledger ledger.tsv --study-ledger
  gpu_ledger_rbh101.tsv`; this writes the central-format rows into the study
  ledger and START/END rows into the central ledger. Both contain the actual
  PIDs/commands; round-4 rows will be merged into the sanitized `runs.tsv`
  after completion. GPUs 4-7 (RQ3) were not touched.

## 14. Round-4 completion: K304 order-seed-1 and Panel-2 code-shuffle (2026-12-22 06:45 UTC)

Runner PID 3026899 finished `ALL DONE n=12 failures=0`; both ledgers show `rc=0` for all 12 END rows (06:45:34/54 last). GPUs 0/1 now idle (nvidia-smi 0% / 4 MiB). No rerun of completed cells. New verified cells (host):

- **K304 order battery seed 1 (8/8 `status=ok`, gate FAIL)**: every row 2,401 lines, actual `k=item_k=scores=304`. Acc/flip: s44 panel2 0.080/0.973, marker 0.259/0.621, chain 0.208/0.799, tree 0.227/0.265; s45 panel2 0.084/0.974, marker 0.254/0.589, chain 0.201/0.799, tree 0.198/0.166. All fail G1; order-seed-1 effect is indistinguishable from seed 0 (paired deltas within bootstrap CI, consistent with round-2 order result).
- **Panel-2 code-shuffle (`panel2_codeshuf`, 4/4 `status=ok`, gate FAIL)**: K304 acc 0.031/0.032 flip 0.992/0.992, wall 752/761 s; K256 acc 0.035/0.036 flip 0.988/0.987, wall 751/760 s (per-item 2,401 lines, actual K 304/256). Compared to aligned Panel-2 (s44 0.080/0.973, s45 0.084/0.974 at K304; 0.088/0.965 at K256), code-shuffle worsens accuracy by 0.05 and increases flip, not a mitigation. Per-item files are host-only; sha256 recorded in `cells.json`.
- Collect now 94 cells (80 ok, 12 refused/pool_exhausted, 2 budget), 8,163 compact rows; `paired_battery.json` 126 pairs recomputed. Ledger fix: round-4 wrote central-format rows into `ledger.tsv` and START/END rows into `gpu_ledger_rbh101.tsv`; merged into sanitized `runs.tsv` (106 rows, 0 running, ledger PIDs preserved).

GPUs 2/3 are now released for the isolated-set prototype; P0-A curriculum pilot starts on GPU0/1 only.

Post-closeout correction: the 94 cells/80 ok and 126-pair counts above were a collector alias artefact. The generic repeat loop and explicit `repeat_k304` specs named the same physical runs twice. After the fix (research/349; `experiments/rq2_round4_recollect_independent_2026-12-22.json`), the canonical result is 98 cells = 84 unique ok + 12 refused/pool_exhausted + 2 budget, 8,563 compact rows, 84 unique ok per-item SHA (0 aliases), and 150/150 paired contrasts reproduced. `results/rq2_highk_20261221/highk_raw_per_item_manifest.json` maps all 98 host raw per-item files (205,512 item rows) to the committed cells with 0 SHA/row mismatch; the 18 uncollected repeat specs stay missing, not measured. The 16 high-K adapters are inventoried in `results/rq2_highk_20261221/checkpoint_inventory.json`; `experiments/rq2_checkpoint_verification_2026-12-23.json` records 28/28 high-K plus P0-A adapter files matching their committed SHA-256 (147,382,228 bytes, 0 mismatch). Host adapters stay host-only.
