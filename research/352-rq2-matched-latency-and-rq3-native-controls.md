# 352: RQ2 matched four-arm latency and RQ3 native-readout controls

Status: `已完成` and `已验证` for the two runs in this note. RQ2 primary: one H100, one harness, four trained arms, and the actual candidate-wise Tree layout. RQ3 complementary: pretrained native-readout controls on the existing 3,000-item four-order/cross-K instrument. V2-derived exploratory evidence only. No new training, no new sample, no test-set tuning, no calibration or leakage-gate claim, and no 100 ms target.

Evidence directory: `results/matched_controls_20261222/`. Code: `model/evaluation/latency_matrix.py`, `model/scripts/bench_latency_matrix.py`, `model/scripts/rq2_matched_latency.py`, `model/scripts/rq3_native_common.py`, `model/scripts/rq3_native_control.py`, `model/scripts/rq3_native_control_analysis.py`, `model/scripts/rq3_native_control_smoke.py`. Tests: `tests/test_rq2_matched_latency.py`, `tests/test_rq3_native_common.py`, `tests/test_rq3_native_control_analysis.py`.

## 1. RQ2: matched candidate-wise Tree timing

The existing timing does not close the gap. `results/v2_exploratory/latency_raw.json` has four arms, but its Tree row is `list_score_tree`, not the trained `list_score_cand_tree`. The separate `candtree_timing.json` has candidate-wise Tree but no matched Panel-2/Marker/Chain rows. This run measures all four trained arms in one harness.

Timing readout: LoRA adapters are merged into the frozen backbone and scored through the LM-head readout (`lmhead_pilot.arm_panel2` / `arm_marker`). This is not the RQ3 `frozen_head` or `joint` learned-head path. The candidate-wise Tree uses the `cand_tree` layout. Sweep order was seed 42 then 43, with arm order panel2, marker_causal, list_score_chain, list_score_cand_tree, and K order 8,16,32,64,128,256. No cross-arm drift correction is applied.

Latency is a resource metric; no 100 ms target is used.

已验证: 48/48 cells `status=ok`, 20 repetitions, both seeds, K=8/16/32/64/128/256, ctx 1024, 64 tokens/option, bf16, SDPA, one H100, GPU 4. The GPU had 4 MiB/0% before launch and 4 MiB/0% after all runs. `model/scripts/rq2_matched_latency.py` fails on missing cells, wrong shapes, short repetitions, non-ok status, or a `list_score_tree` row. Mutation tests cover those checks. The first pass omitted K=16; it was rerun with the full required grid. The final artifact directory is the 48-cell set.

| arm | K | seed 42 p50/p95 ms | seed 43 p50/p95 ms | seed 42/43 VRAM GiB |
|---|---:|---:|---:|---:|
| panel2 | 8 | 23.5/23.6 | 23.6/23.7 | 1.35/1.35 |
| panel2 | 16 | 24.3/24.4 | 24.4/24.6 | 1.42/1.42 |
| panel2 | 32 | 30.2/30.6 | 30.2/30.5 | 1.56/1.56 |
| panel2 | 64 | 50.5/51.0 | 51.1/51.5 | 1.85/1.85 |
| panel2 | 128 | 100.9/101.6 | 102.0/102.9 | 2.41/2.41 |
| panel2 | 256 | 226.7/229.5 | 227.9/230.2 | 3.54/3.54 |
| marker_causal | 8 | 23.7/24.1 | 23.8/24.3 | 1.38/1.38 |
| marker_causal | 16 | 25.0/25.5 | 25.2/25.4 | 1.45/1.45 |
| marker_causal | 32 | 34.8/35.2 | 34.8/35.0 | 1.63/1.63 |
| marker_causal | 64 | 63.3/64.0 | 63.6/64.2 | 1.98/1.98 |
| marker_causal | 128 | 130.4/131.0 | 131.2/131.7 | 2.67/2.67 |
| marker_causal | 256 | 301.0/302.7 | 300.4/302.4 | 4.05/4.05 |
| list_score_chain | 8 | 23.9/24.2 | 23.8/24.2 | 1.38/1.38 |
| list_score_chain | 16 | 25.1/25.4 | 25.0/25.3 | 1.45/1.45 |
| list_score_chain | 32 | 34.1/34.6 | 34.2/34.6 | 1.61/1.61 |
| list_score_chain | 64 | 61.4/62.0 | 61.6/62.8 | 1.95/1.95 |
| list_score_chain | 128 | 126.2/126.8 | 126.5/126.9 | 2.63/2.63 |
| list_score_chain | 256 | 286.7/288.0 | 287.3/288.2 | 3.95/3.95 |
| list_score_cand_tree | 8 | 28.3/28.5 | 28.9/29.1 | 1.38/1.38 |
| list_score_cand_tree | 16 | 34.3/34.6 | 34.5/34.6 | 1.46/1.46 |
| list_score_cand_tree | 32 | 58.3/58.4 | 58.6/58.7 | 1.65/1.65 |
| list_score_cand_tree | 64 | 127.6/128.2 | 128.2/128.4 | 2.05/2.05 |
| list_score_cand_tree | 128 | 355.2/356.5 | 356.4/358.0 | 2.94/2.94 |
| list_score_cand_tree | 256 | 1127.1/1135.3 | 1138.8/1140.7 | 5.15/5.15 |

The candidate-wise Tree/Chain p50 ratio at K=256 is 3.93 (seed 42) and 3.96 (seed 43). Two K=16-inclusive runs gave the same ratio to about 1% (3.92/3.90 in the first, 3.93/3.96 in the final); the final artifact directory is the latest 48-cell set. The old 655.8 ms and 2.3x values are slot-only Tree values and must not be used for the trained candidate-wise Tree.

Provenance:
- Model `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`.
- Code commit `53b002a7a690eb1416e63056782e062f8ba4f0ff`.
- Adapters: Panel-2 `ce4a8931…`/`4c3a1ce8…`; Marker `fec00325…`/`0dfd2932…`; Chain `41f4bbf2…`/`0988bbf1…`; cand-Tree `0445788b…`/`e8845f51…`.
- Raw JSONL, commands, PIDs, and analysis: `results/matched_controls_20261222/rq2_latency/` and `logs/`.

## 2. RQ3: pretrained native-readout controls

已验证: four controls completed on GPU 5, all with 3,000 items per order, 3,616 cross-K rows, matching file hashes, and exact per-item ID/task/gold/K parity against the existing `eval_orders_k` files. GPU 5 was free before launch and idle after completion.

Design:
- Same `plan_indep` val plan sha `86dae18a…`, same four orders, same cross-K subset selection and seeds as the existing 36-checkpoint instrument.
- Fresh frozen-head control: existing 900-step `frozen_head` arm, same readout/seed. No new training or sample. The source checkpoint SHA-256, plan SHA-256, source tag, strategy and source `meta.json` are verified against the existing `eval_orders_k` artifact, not only read from the control metadata.
- Native control: pretrained LM-head readout with no trained head, no LoRA branch, no checkpoint state. The named frozen-head checkpoint is only a provenance pair.
- Score RPS/MAE use parsed level order. Softmax NLL is invariant under an option-to-level permutation, so NLL is the same under option-index and level orderings; the contract score NLL is reported as `nll_level`, while `order_option_nll_mean`/`canonical_option_nll` name the option-index form explicitly. The analysis computes both forms separately, tests their equality, and adds 32 explicit score level-NLL contrasts across the paired combinations, for 272 total.
- Native is deterministic across seed labels because it has no seed-dependent state. Seeds 42/43 identify the paired control arms; they are not independent native runs.

Reproduction:
- The self-contained evaluator in this worktree reproduces the first 8 items of each completed control with max score difference 0.0 for every order, both readouts, and cross-K.
- Native control vs `lmhead_pilot` native path: same top-1 on all smoke items. Max absolute score difference 0.4375 from padded/bucketed vs unpadded bf16 paths.

Order-averaged metrics:

| readout | seed | arm | choice acc | noul acc | score RPS | score MAE | order TV | 4-order agreement |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Marker | 42 | native | 0.2828 | 0.5143 | 0.2018 | 1.0205 | 0.3737 | 0.2901 |
| Marker | 42 | frozen_head | 0.2472 | 0.5140 | 0.1747 | 1.0119 | 0.1811 | 0.1587 |
| Marker | 42 | LoRA | 0.2884 | 0.5181 | 0.1693 | 0.9794 | 0.1182 | 0.3601 |
| Marker | 42 | joint | 0.3289 | 0.4963 | 0.1683 | 0.9815 | 0.1270 | 0.1801 |
| Marker | 43 | native | 0.2828 | 0.5143 | 0.2018 | 1.0205 | 0.3737 | 0.2901 |
| Marker | 43 | frozen_head | 0.2686 | 0.5195 | 0.1746 | 1.0011 | 0.1972 | 0.1290 |
| Marker | 43 | LoRA | 0.3010 | 0.5120 | 0.1694 | 0.9781 | 0.1136 | 0.4088 |
| Marker | 43 | joint | 0.3676 | 0.5095 | 0.1672 | 0.9633 | 0.1384 | 0.2371 |
| Panel-2 | 42 | native | 0.3098 | 0.5083 | 0.1944 | 1.0544 | 0.2951 | 0.1741 |
| Panel-2 | 42 | frozen_head | 0.2430 | 0.4983 | 0.2388 | 1.1698 | 0.4372 | 0.0397 |
| Panel-2 | 42 | LoRA | 0.3513 | 0.5129 | 0.1725 | 0.9949 | 0.1123 | 0.2801 |
| Panel-2 | 42 | joint | 0.2747 | 0.4948 | 0.1801 | 1.0322 | 0.2918 | 0.0170 |
| Panel-2 | 43 | native | 0.3098 | 0.5083 | 0.1944 | 1.0544 | 0.2951 | 0.1741 |
| Panel-2 | 43 | frozen_head | 0.2703 | 0.4934 | 0.2025 | 1.0771 | 0.3583 | 0.0413 |
| Panel-2 | 43 | LoRA | 0.3543 | 0.5120 | 0.1726 | 0.9931 | 0.1127 | 0.2878 |
| Panel-2 | 43 | joint | 0.2905 | 0.4948 | 0.1750 | 1.0050 | 0.1992 | 0.0343 |

Paired contrasts (item bootstrap 95% CI):
- Native − frozen-head choice accuracy: Marker +3.56 pp [+1.98, +5.12] at seed 42 and +1.42 pp [-0.37, +3.19] at seed 43. Panel-2 +6.68 pp [+4.89, +8.43] and +3.94 pp [+2.28, +5.68].
- Native − frozen-head score RPS: Marker +0.0271 [+0.0174, +0.0368] and +0.0272 [+0.0167, +0.0372]. Panel-2 -0.0444 [-0.0564, -0.0329] and -0.0081 [-0.0174, +0.0016].
- Native − frozen-head score MAE: Marker +0.0087 [-0.0388, +0.0550] and +0.0194 [-0.0308, +0.0673]. Panel-2 -0.1154 [-0.1686, -0.0627] and -0.0227 [-0.0663, +0.0224].
- Native − frozen-head noul order accuracy: every CI includes 0.
- LoRA − native choice accuracy: Marker +0.56 pp [-0.95, +2.00] and +1.82 pp [+0.33, +3.23]. Panel-2 +4.15 pp [+2.82, +5.50] and +4.45 pp [+3.09, +5.84].
- Joint − native choice accuracy: Marker +4.61 pp [+3.03, +6.29] and +8.49 pp [+6.63, +10.33]. Panel-2 -3.51 pp [-5.21, -1.84] and -1.93 pp [-3.63, -0.26].
- Cross-K TV native − frozen: Marker +0.1174/+0.1175 at k=2, +0.1151/+0.1135 at k=3, +0.0897/+0.0819 at k=4, all CIs exclude 0. Panel-2 -0.0229/-0.0038 at k=2, -0.1679/-0.0539 at k=3, -0.1745/-0.0922 at k=4.

Consequences for the paper:
- Do not write “adaptation beats frozen” without naming the control.
- Marker: native is above the frozen linear head on choice at seed 42 but not resolved at seed 43. Marker LoRA is not uniformly above native; joint is above native at both seeds.
- Panel-2: native is above the frozen linear head on choice at both seeds. LoRA is above native at both seeds. Joint is below native at both seeds.
- Score RPS ranks Marker native worse than the frozen head while choice accuracy ranks it higher. Keep task-specific metrics.
- Noul stays near chance.

Artifacts: `results/matched_controls_20261222/rq3_native_control/` includes controls, reproduction smoke, analysis JSON, commands, PIDs, and logs. Launcher failures from the development pass are under `logs/attempts/`; they produced no result rows used here.

## 3. Verification and tests

已验证:
- `python3 -m pytest tests/ -q` → `2680 passed, 64 skipped in 173.41s`.
- `ruff check` on all added files → `All checks passed!`.
- RQ2: `matched_latency_summary.json` `ok: true`, 48 cells.
- RQ3: `native_control_analysis.json` `ok: true`, 16 arms, 272 contrasts (240 original + 32 explicit score level-NLL contrasts).
- Recomputed frozen-head contract metrics match stored eval summaries exactly on compared fields.
- Review corrections at the merged head: `nll_level` is labeled as the contract metric and computed separately from option NLL; the analysis command uses recursive discovery and the documented `controls/full_*` layout; the timing validator checks model/dtype/code commit/attention/adapter provenance and duplicate cells; source checkpoint/plan/tag are verified against the existing `eval_orders_k` metas; the manifest reuses existing families instead of adding an archive ref that the archive head does not contain; CI retains `fetch-depth: 0`.
- No `/home/` or `/Users/` paths in `results/matched_controls_20261222`.
- Main merge: `origin/main` after PR #417, archive test fixed by keeping the new artifacts inside existing manifest families; CI retains `fetch-depth: 0`.

未验证:
- No 4B timing.
- No 1,800-step or alternate 1,500-item native controls.
- No new training, no test-set tuning.
- No formal/confirmatory claim; all V2-derived results remain exploratory.

## 4. Limits

- V2-derived rows, exploratory and uncalibrated.
- 0.6B backbone, one GPU type, two seeds for trained arms; native is deterministic.
- RQ2 latency covers K=8/16/32/64/128/256, ctx 1024, 64 tokens/option, 20 repetitions.
- RQ3 covers 900-step arms, 3,000 items, four orders, cross-K 2/3/4.
- Item-bootstrap CIs treat items as independent; repeated-state and source clustering are not modeled.
- Cross-K TV is a stress-test metric, not proof of independence of irrelevant alternatives.
- The native control is a readout control, not a new trained arm.
