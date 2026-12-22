# 328: RQ2 high-K (K=512), repeat seeds (44/45), and candidate-order robustness

Status: **EXPLORATORY**, not formal evidence. `部分完成`: high-K marker/chain,
tree K=512 seeds 42/43 (budget-partial: 81 and 82 of 100 items), repeat
training, and repeat K=128/K=512 cells are `已完成` and their per-item summaries
are `已验证`. Four aligned full-100 tree K=512 rerun jobs (seeds 42-45, budget
100 min) were launched on GPUs 0-3 at 00:05:51 UTC on 2026-12-22 and are
`进行中` (PIDs 2098568-2098571). All new gated cells FAIL the hard position-bias
gate. No calibration gate was required for this study, and no leakage gate was
waived. V2 remains `FAIL`.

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
columns, not canonical alone). Tree K=512 seeds 42/43 were budget-partial; four
aligned full-100 tree K=512 reruns (seeds 42-45, budget 100 min) are now running
(PIDs 2098568-2098571 on GPUs 0-3). On the 82 seed-43 budget items, tree minus
marker battery delta is -0.034 (CI [-0.106, +0.040]) and tree minus chain is
-0.023 (CI [-0.084, +0.045]); tree flip is lower by 0.336 and 0.436.

## 5. Paired order-robustness summary

`paired_battery.json` reports paired item-battery differences (2,000 item
bootstrap, seed 0) and canonical exact McNemar from the compact per-item rows.
`paired_canonical.json` runs `paired_per_item.py --n-boot 200` over all 16
complete per-item logs (16 cells, 2 strata, 56 arm comparisons; every
`stored_check.matched=true`, max abs diff <= 1.8e-9). Key battery contrasts:

- K=512 chain minus marker: seed 42 -0.061 (CI [-0.105, -0.016]); seed 43
  -0.014 (CI [-0.054, +0.025]); repeat seed 44 -0.035 (CI [-0.079, +0.005]);
  seed 45 -0.029 (CI [-0.075, +0.013]). Flip increases by 0.129 to 0.240 in
  every seed (CIs exclude 0).
- K=128 chain minus marker: seed 44 -0.065 (CI [-0.104, -0.025]); seed 45
  -0.082 (CI [-0.128, -0.038]); flip difference +0.126/+0.134 (CIs exclude 0).
- K=128 tree vs marker accuracy is not separated (deltas -0.035 CI [-0.115,
  +0.051] and -0.043 CI [-0.132, +0.046]); tree flip is lower by 0.409 and
  0.374 (CIs exclude 0). Tree vs panel-2 accuracy is higher (+0.141/+0.122)
  with much lower flip (-0.745/-0.756).
- All 16 `status=ok` gated cells record `gate.status=FAIL`; none passes the
  hard position-bias gate. This study is not a gate waiver and not formal
  evidence.

## 6. Limits and unresolved items

- **EXPLORATORY only**: manifest `leakage_gate=UNVERIFIED`, all runs `--smoke`,
  no embedded independent leakage report; no non-smoke K=512 run was valid.
  Do not present these numbers as held-out, formal, or V2/V3 gate evidence.
- Panel-2 K=512 is refused by the 304-code capacity, not evaluated.
- Tree K=512 seeds 42/43 are budget-truncated (81/100, 82/100; not gated).
  The four aligned full-100 tree K=512 reruns are running; old raw outputs are
  retained in `highk_s42/highk_s43` and new outputs go to `tree_full_s42..s45`.
- 100 items, random distractors from a 1,014-text pool, canonical-order paired
  tests are slot-sensitive; battery-averaged columns are primary here.
- Legacy 322 choice cells have `exploratory=false` while their manifest is
  UNVERIFIED; label them exploratory in any use.

## 7. Artifacts and verification

- `results/rq2_highk_20261221/cells.json` (21 collected cells; 16 ok, 4 refused,
  1 budget; all `exploratory=true`), `manifest.json`, `trains.json`,
  `per_item_canonical.jsonl` (1,681 rows), `paired_canonical.json`,
  `paired_battery.json`, `runs.tsv`.
- Config/scripts: `experiments/rq2_scale_20261221/study_config.json`,
  `make_jobs.py`, `run_jobs.py`, `collect.py`, `battery_pairs.py`.
- Committed artifact hashes after the continuation update: cells
  `dfc4647a...`, manifest `3cfaa87e...`, trains `5d094273...`, per-item
  canonical `fc3ead8d...`, paired canonical `ef41e176...`, paired battery
  `374557e5...`, runs `9f459bfd...`.
- Checks: per-item compact rows recompute stored summaries; `paired_canonical`
  `stored_check.matched` true for all 16 cells (max abs diff 1.75e-9); row/log
  counts in `cells.json`; `runs.tsv` has 34 worker rows (4 running) and no absolute paths.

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
