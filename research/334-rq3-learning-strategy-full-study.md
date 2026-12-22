# 334 — RQ3 learning-strategy full study: Marker vs Panel-2 × frozen_head / joint / LoRA (900 steps, seeds 42 and 43)

Status: `已完成` (exploratory run finished 2026-12-21 21:35 UTC; both seeds pass the run-completeness gate). Exploratory only: V2-derived training/evaluation rows, not an independent benchmark, not V3 input, not calibrated and not confirmatory. The V2 leakage gate FAIL remains recorded.

## Design (from research/323, pre-registered at `842e419`)

The 60-step pilot (seed 42, 600-item eval slice) passed its gate: all six arms finished, wrote per-item predictions, no NaN, peak memory below 30 GiB. This run executes the pre-registered full study it opened:

| item | value |
|---|---|
| arms | Marker (`marker_causal`) and Panel-2 (`panel2`) × 3 strategies: `frozen_head`, `joint`, `lora` |
| seeds | 42 and 43 (the pilot at seed 42, 60 steps, is superseded, not reused) |
| budget | 900 steps × 8 rows × 2 orders = 3 epochs over the 2,400-row train plan |
| training data | `plan_gold_only_teacher_rows`, train split, 2,400 items (sha256 `cbc3dbda…`) |
| eval data | `plan_indep`, val split, all 3,000 items (`--eval-stride 1`, sha256 `86dae18a…`) |
| code | commit `981ccdda97c7` (branch `experiment/contract-eval-wiring`), the newest pre-registered trainer with contract checks wired in |
| loss/optimizer | identical to pilot: symmetric CE over 2 orders + 0.5 × generalised JS; AdamW wd 0.01, head lr 1e-3, LoRA lr 3e-5 |
| artifacts per run | `checkpoint.pt`, `adapter.pt` (lora), `train_log.jsonl`, `train_result.json`, `eval/predictions.jsonl`, `eval/summary.json` |

Hypotheses H-LS1 to H-LS5, metrics (choice accuracy and flip, noul accuracy, score RPS and expected-level MAE, NLL, ECE) and the paired item-bootstrap/McNemar contrasts are those of research/323 and are not changed here.

## Launch

- 12 processes, one per (readout, strategy, seed), 4 GPU lanes, 3 waves; allocated GPUs disjoint from RQ2 (RQ2 reserved GPUs 0–3 by agreement with the registry session; this study uses GPUs 4–7 only).
- Launch files: `launch.sh` and `launch_missing.sh` on the GPU host under `rq3_study/`; ledger lines appended to the host GPU ledger with PID, GPU and log path; per-run `run.log` and `train_log.jsonl` hold step-wise loss, grad norm, elapsed seconds and peak memory.
- W&B is not configured on the host (no API key); logging is the host ledger plus the JSON/JSONL artifacts.
- Tests on the host before launch: `tests/test_rq2_learning_eval_wiring.py`, `tests/test_rq2_learning_head_capacity.py`, `tests/test_contract_checks.py`, `tests/test_rq2_contract_eval.py` → 26 passed.

## Caveats recorded at launch

- Exploratory only; no calibration-ready or confirmatory claim.
- Code caveats carried from the calibration-gate review of `981ccdd`: residuals R3, R5, R9 and R10 (see research/332–333) remain open on the calibration gate; they concern calibration/eval-gate semantics, not the learning-strategy trainer, and this run does not claim calibration readiness.
- Peak memory and training wall time differ between strategies by design (frozen_head does not back-propagate through the backbone); reported, not hidden.

## Results (all 12 runs, 900 steps, seeds 42 and 43, 3,000 eval items)

All 12 processes exited with code 0. Each run wrote `train_log.jsonl` (900 steps), `checkpoint.pt` (plus `adapter.pt` for the three LoRA strategies), `eval/predictions.jsonl` (3,000 items) and `eval/summary.json` (`contract_version: krino.output_semantics/1.0`, `n_primary_items` 2,999). Gate per seed: 6/6 arms complete, 900 steps, eval stride 1, no NaN, first-quarter → last-quarter train loss falls in every arm, peak memory 1.71 GiB (< 30). Per-item predictions, checkpoints and logs stay on the GPU host; the sanitized summary is `results/rq3_learning_full_s42_s43.json` (sha256 `8aec43b4b634445138f5af44905d7073419765624aa2e4adb5cca9884e25f4c9`).

| seed | readout | strategy | train loss Q1 → Q4 | acc (pooled top-1) | choice acc | noul acc | score RPS | score level MAE | choice flip | choice ECE | noul ECE | score ECE (levels pooled) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | Marker | frozen_head | 1.268 → 1.259 | 0.323 | 0.245 | 0.513 | 0.1747 | 1.012 | 0.736 | 0.126 | 0.082 | 0.034 |
| 42 | Marker | joint | 1.256 → 1.215 | 0.367 | 0.329 | 0.513 | 0.1683 | 0.982 | 0.662 | 0.047 | 0.052 | 0.008 |
| 42 | Marker | lora | 1.313 → 1.228 | 0.357 | 0.299 | 0.517 | 0.1693 | 0.979 | 0.612 | 0.067 | 0.160 | 0.007 |
| 42 | Panel-2 | frozen_head | 1.663 → 1.647 | 0.318 | 0.241 | 0.532 | 0.2388 | 1.170 | 0.562 | 0.340 | 0.255 | 0.178 |
| 42 | Panel-2 | joint | 1.541 → 1.247 | 0.335 | 0.277 | 0.517 | 0.1801 | 1.032 | 0.869 | 0.086 | 0.330 | 0.054 |
| 42 | Panel-2 | lora | 1.309 → 1.216 | 0.371 | 0.347 | 0.512 | 0.1725 | 0.995 | 0.569 | 0.038 | 0.098 | 0.014 |
| 43 | Marker | frozen_head | 1.269 → 1.256 | 0.323 | 0.258 | 0.503 | 0.1746 | 1.001 | 0.807 | 0.122 | 0.093 | 0.042 |
| 43 | Marker | joint | 1.259 → 1.208 | 0.379 | 0.360 | 0.494 | 0.1672 | 0.963 | 0.644 | 0.015 | 0.081 | 0.023 |
| 43 | Marker | lora | 1.325 → 1.228 | 0.354 | 0.298 | 0.513 | 0.1694 | 0.978 | 0.614 | 0.051 | 0.149 | 0.008 |
| 43 | Panel-2 | frozen_head | 1.631 → 1.625 | 0.329 | 0.274 | 0.507 | 0.2025 | 1.077 | 0.697 | 0.273 | 0.223 | 0.114 |
| 43 | Panel-2 | joint | 1.517 → 1.242 | 0.346 | 0.302 | 0.517 | 0.1750 | 1.005 | 0.792 | 0.040 | 0.185 | 0.027 |
| 43 | Panel-2 | lora | 1.304 → 1.213 | 0.379 | 0.351 | 0.520 | 0.1726 | 0.993 | 0.588 | 0.022 | 0.089 | 0.018 |

Pooled top-1 includes score top-1, which is secondary; score is measured by RPS and expected-level MAE. `train loss Q1 → Q4` differences are small for the two frozen-head control arms (1.268 → 1.259 and 1.663 → 1.647): the linear probe on frozen states has little left to optimise at this learning rate.

Paired item contrasts on pooled canonical correctness (same 3,000 items within a seed; item-bootstrap 95% CI; exact McNemar p):

| seed | readout | contrast | Δ acc (pp) | 95% CI | p |
|---:|---|---|---:|---|---:|
| 42 | Marker | joint − frozen_head | +4.4 | [+2.7, +6.1] | 5.1e-7 |
| 42 | Marker | lora − frozen_head | +3.3 | [+1.1, +5.5] | 0.0030 |
| 42 | Marker | joint − lora | +1.1 | [−0.9, +3.1] | 0.31 |
| 42 | Panel-2 | joint − frozen_head | +1.7 | [−0.2, +3.6] | 0.086 |
| 42 | Panel-2 | lora − frozen_head | +5.3 | [+3.3, +7.0] | 9.1e-8 |
| 42 | Panel-2 | lora − joint | +3.6 | [+1.9, +5.3] | 8.2e-5 |
| 43 | Marker | joint − frozen_head | +5.6 | [+3.8, +7.3] | 6.6e-10 |
| 43 | Marker | lora − frozen_head | +3.1 | [+1.0, +5.3] | 0.0052 |
| 43 | Marker | joint − lora | +2.5 | [+0.1, +4.7] | 0.039 |
| 43 | Panel-2 | joint − frozen_head | +1.7 | [−0.4, +3.6] | 0.10 |
| 43 | Panel-2 | lora − frozen_head | +5.0 | [+3.0, +6.9] | 8.5e-7 |
| 43 | Panel-2 | lora − joint | +3.3 | [+1.7, +5.0] | 8.8e-5 |

Score RPS direction (lower is better): joint and lora beat frozen_head in both readouts and both seeds (largest: Panel-2 frozen_head 0.2388 → 0.1725 with lora, seed 42). Choice ECE is lower for joint and lora than frozen_head in all four readout-seed cells; noul ECE is not (Marker lora 0.160/0.149 and Panel-2 joint 0.330/0.185 exceed their frozen_head 0.082/0.093 and 0.255/0.223).

Pre-registered hypotheses (rules from research/323; both seeds):
- **H-LS1 (joint ≥ lora ≥ frozen_head in both readouts):** NOT supported. The ordering fails in both seeds for Marker (joint > lora > frozen_head, adjacent joint−lora CIs include 0 at seed 42) and for Panel-2 (lora > joint > frozen_head). 1 and 2 adjacent CIs exclude 0 at seeds 42 and 43 respectively, short of the rule.
- **H-LS2 (Panel-2 gains more than Marker):** NOT resolved. Difference-of-differences (best − frozen_head, Panel-2 minus Marker) is +0.87 pp [−1.67, +3.37] at seed 42 and −0.57 pp [−3.20, +2.00] at seed 43; for lora vs frozen_head it is +1.93 pp [−0.97, +4.77] and +1.90 pp [−0.97, +4.73]. All CIs include 0.
- **H-LS3 (joint has the lowest flip per readout; Panel-2 flip > Marker flip per strategy):** NOT supported. lora has the lowest Marker flip in both seeds (0.612/0.614); Panel-2 flip is not uniformly above Marker (e.g. seed 42 frozen_head 0.562 vs 0.736, lora 0.569 vs 0.612).
- **H-LS4 (ECE and score RPS lower for joint/lora than frozen_head in both readouts):** part supported: score RPS ordering holds in all four cells and choice ECE ordering in all four; noul ECE ordering fails in Marker (lora) and Panel-2 (joint). Decision rule requires both, so NOT supported as stated.
- **H-LS5 (score top-1 and RPS rank strategies differently):** observed in only 1 of 4 readout-seed cells (Marker seed 42: top-1 ranks lora > joint > frozen_head while RPS ranks joint < lora < frozen_head); same ranking in the other 3 cells.

Reading (exploratory, V2-derived rows, 2 seeds, 900 steps): adapting beyond a frozen linear head improves pooled top-1 by about +3 to +6 pp over frozen_head in both readouts, and for Panel-2 LoRA-only is the best arm in both seeds (about +5 pp; joint adds less). Marker's best strategy is not consistent (joint seed 43, lora seed 42 within ~1 pp). The pilot's "Panel-2 is helped more by adaptation" pattern does not hold at 900 steps: both readouts gain, and the difference-of-differences CIs include 0. No claim of calibration readiness: these are exploratory numbers on V2-derived data and the calibration gate remains FAIL/REFUSED. No full-study hypothesis is claimed confirmed from one run of each seed.

## Seed 44 continuation (third matched seed, provisional/exploratory)

Launched 2026-12-21 22:03 UTC on the same GPUs 4–7 after the seed-42/43 runs finished; same code (`981ccdd`), 900 steps, 3,000 eval items, identical plan hashes. All six arms exited `rc=0` and wrote 900 train steps, a loading checkpoint (adapter for LoRA), 3,000 predictions matching the summary sha256 with identical ids across arms. Evidence index for all 18 runs (42, 43, 44): `results/rq3_learning_full_evidence_index_s42_s43_s44.json` (sha256 `c577bb2d001aeacfbf500a0d6389cd13e86e900d7b87f1f60083495c78db06c3`); combined summary: `results/rq3_learning_full_s42_s43_s44.json` (sha256 `879e52fd5054413232b44f8d0ce2e2d44d56aba023103391be60fab3f713ed96`).

**Gate: seed 44 FAILS the run-completeness gate on one arm.** `panel2_frozen_head_s44` train loss rose from first-quarter 1.642 to last-quarter 1.768 (the linear probe on frozen states at lr 1e-3 oscillates; no NaN, peak 1.71 GiB, artifacts complete). The other five arms drop. Seed 44 is reported as provisional and is not used to confirm anything; rerunning it with a lower head lr would be a new, post-hoc arm.

| readout | strategy | train loss Q1 → Q4 | acc | choice acc | noul acc | score RPS | score level MAE | choice flip | choice ECE | noul ECE | score ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marker | frozen_head | 1.269 → 1.258 | 0.317 | 0.257 | 0.491 | 0.1758 | 1.009 | 0.780 | 0.115 | 0.098 | 0.036 |
| Marker | joint | 1.256 → 1.212 | 0.363 | 0.324 | 0.494 | 0.1683 | 0.977 | 0.661 | 0.030 | 0.072 | 0.016 |
| Marker | lora | 1.316 → 1.229 | 0.357 | 0.299 | 0.512 | 0.1687 | 0.975 | 0.623 | 0.065 | 0.140 | 0.007 |
| Panel-2 | frozen_head | 1.642 → 1.768 (gate fail) | 0.310 | 0.236 | 0.514 | 0.1960 | 1.046 | 0.862 | 0.327 | 0.342 | 0.117 |
| Panel-2 | joint | 1.535 → 1.255 | 0.356 | 0.318 | 0.517 | 0.1761 | 1.004 | 0.795 | 0.026 | 0.124 | 0.058 |
| Panel-2 | lora | 1.312 → 1.223 | 0.376 | 0.351 | 0.516 | 0.1716 | 0.992 | 0.562 | 0.026 | 0.080 | 0.006 |

Paired pooled top-1 contrasts (seed 44): Marker joint − frozen_head +4.6 pp [+2.9, +6.3] p=4.7e-8; Marker lora − frozen_head +4.0 pp [+1.8, +6.1] p=0.00037; Marker joint − lora +0.7 pp [−1.5, +2.7]. Panel-2 joint − frozen_head +4.6 pp [+2.9, +6.3] p=8.7e-8; Panel-2 lora − frozen_head +6.6 pp [+4.8, +8.6] p=3.4e-11; Panel-2 lora − joint +2.0 pp [+0.3, +3.8] p=0.024. Difference-of-differences (Panel-2 minus Marker): lora +2.67 pp [−0.20, +5.43], joint −0.03 pp [−2.40, +2.37], best +2.00 pp [−0.40, +4.53]; all include 0.

Across the three seeds the direction repeats: joint and lora beat frozen_head in both readouts; Panel-2 lora is the top arm with +5.0, +5.3 and +6.6 pp over its frozen head; Marker's best arm alternates between joint and lora within about 1 pp; no H-LS2 readout-by-strategy difference is resolved. Exploratory only, no calibrated or confirmatory claim.

## Secondary held-out evaluation and 1,800-step budget extension (2026-12-22, provisional/exploratory)

**Budget extension, seed 42, 1,800 steps** (2× the pre-registered budget, 6 epochs): all six arms exited `rc=0`, 1,800 train steps, checkpoint (adapter for LoRA), 3,000 plan_indep predictions and summary; run window 00:09–00:56 UTC. The 900-step and 1,800-step seed-42 runs share seed, data order and options for the first 900 steps, so this is a controlled budget contrast. `results/rq3_learning_ext1800_seed42_summary.json` (sha256 `e03ad90e284672ecb2854af26941383c1dabf3112027d102828e773e0d2a6a5f`); evidence index `results/rq3_learning_ext1800_seed42_evidence_index.json` (sha256 `5c20e42fa998233c9d76721f1ef2a3bcd0a730108af100f16c851abff9c45835`). My 900-step summary script flags the extension with `steps_ok=false` only because it hard-codes 900 expected steps; the other gate items pass.

| seed 42, plan_indep | acc 900 → 1,800 | choice acc | score RPS | choice ECE |
|---|---|---|---|---|
| Marker frozen_head | 0.323 → 0.329 | 0.245 → 0.264 | 0.1747 → 0.1779 | 0.126 → 0.133 |
| Marker joint | 0.367 → 0.379 | 0.329 → 0.346 | 0.1683 → 0.1726 | 0.047 → 0.140 |
| Marker lora | 0.357 → 0.360 | 0.299 → 0.318 | 0.1693 → 0.1689 | 0.067 → 0.103 |
| Panel-2 frozen_head | 0.318 → 0.312 | 0.241 → 0.250 | 0.2388 → 0.2185 | 0.340 → 0.285 |
| Panel-2 joint | 0.335 → 0.363 | 0.277 → 0.330 | 0.1801 → 0.1748 | 0.086 → 0.037 |
| Panel-2 lora | 0.371 → 0.374 | 0.347 → 0.346 | 0.1725 → 0.1710 | 0.038 → 0.056 |

Doubling the budget leaves Panel-2 lora and Marker lora flat; Panel-2 joint gains +2.8 pp and Marker joint +1.2 pp, while Marker joint/lora choice ECE rises.

**Secondary held-out set** `plan_gold_only_all` val (1,500 items: choice 581, noul 434, score 485; sha256 `1850bd4afece041e…`), disjoint from the 2,400 training rows and from `plan_indep` val by id and state. Eval-only from all 24 checkpoints (18 × 900-step, 6 × 1,800-step), 24/24 exited `rc=0`, 1,500 predictions each with identical ids and prediction sha256 matching the summary; artifacts 00:57–01:06 UTC. Summary `results/rq3_alt_heldout_summary_24ckpt.json` (sha256 `69620702c0e7c219eda5261ba3f79ab6f241250cc57af005017539425037fd4c`); evidence index `results/rq3_alt_heldout_evidence_index.json` (sha256 `417988433c19604fe27e89e848ccfa827fdf2fdb1149bb0e61651a107550bd36`).

Pooled top-1 accuracy on the alternate held-out set (900-step arms, seeds 42/43/44): Marker frozen_head 0.335/0.363/0.369, joint 0.380/0.360/0.375, lora 0.380/0.392/0.372; Panel-2 frozen_head 0.321/0.320/0.341, joint 0.341/0.356/0.369, lora 0.380/0.372/0.379. 1,800-step seed 42: Marker frozen_head 0.351, joint 0.380, lora 0.369; Panel-2 frozen_head 0.331, joint 0.359, lora 0.386. Score RPS stays around 0.164–0.169 for all adapted arms; Panel-2 frozen_head 0.188–0.241. Paired contrasts on the alternate set: Panel-2 1,800-step lora − frozen_head +6.5 pp [+3.5, +9.5], Panel-2 1,800-step joint − frozen_head +3.8 pp [+1.9, +5.7], Marker 1,800-step joint − frozen_head +4.5 pp [+1.9, +7.3]. 1,800-step vs 900-step same-arm differences are small and none excludes 0 (Panel-2 lora +0.6 pp [−1.7, +2.8]; Marker joint 0.0 pp [−2.9, +2.7]; Panel-2 joint +1.9 pp [−0.6, +4.4]).

Direction holds on the second held-out set: adaptation beats the frozen head in both readouts, Panel-2 lora is the strongest arm, and doubling the budget gives no resolved gain. Still exploratory and uncalibrated.

## 1,800-step seeds 43 and 44 and the 36-checkpoint alternate eval (2026-12-22, provisional/exploratory)

Twelve more 1,800-step runs (seeds 43 and 44 × 6 arms, same code `981ccdd`, same plans and options) ran 01:06–02:07 UTC on GPUs 4–7. All 12 exited `rc=0`, each with 1,800 train steps, a loading checkpoint (adapter for LoRA), 3,000 plan_indep predictions matching the summary sha256 and identical ids. Combined 3-seed 1,800-step evidence: `results/rq3_learning_ext1800_s42_s43_s44_summary.json` (sha256 `3819b1c68f8b4b27a6b89b88f8d53b3500eb4af415d024962d1ebfcccfcc9111`), `results/rq3_learning_ext1800_evidence_index.json` (sha256 `1398a1209fcff47eba1103c85d9989f0119f980170b90bc59a729709d3d56310`).

Gate note: at 1,800 steps the `panel2_frozen_head` arm's train loss rises over the run for seeds 43 and 44 (1.626 → 1.705; 1.646 → 1.718; seed 44 at 900 steps also rose). Its linear probe on frozen states is not converging at lr 1e-3, so the loss-drop check fails for those two seeds; all other arms drop and no arm has NaN.

Pooled top-1 accuracy, seeds 42/43/44 mean ± sd, 900 → 1,800 steps (plan_indep, 3,000 items):

| readout | strategy | 900-step acc | 1,800-step acc | 900-step score RPS | 1,800-step score RPS | 1,800-step choice ECE |
|---|---|---:|---:|---:|---:|---:|
| Marker | frozen_head | 0.321 ± 0.004 | 0.325 ± 0.004 | 0.1751 | 0.1775 | 0.144 |
| Marker | joint | 0.370 ± 0.008 | 0.382 ± 0.003 | 0.1679 | 0.1694 | 0.110 |
| Marker | lora | 0.356 ± 0.002 | 0.373 ± 0.011 | 0.1691 | 0.1674 | 0.074 |
| Panel-2 | frozen_head | 0.319 ± 0.010 | 0.320 ± 0.007 | 0.2124 | 0.2089 | 0.271 |
| Panel-2 | joint | 0.346 ± 0.010 | 0.366 ± 0.006 | 0.1771 | 0.1740 | 0.041 |
| Panel-2 | lora | 0.375 ± 0.004 | 0.381 ± 0.008 | 0.1722 | 0.1714 | 0.044 |

Same-seed 900 → 1,800 paired accuracy changes are small (per arm range −0.7 to +2.8 pp; Panel-2 lora +0.3/+1.0/+0.5 pp) and none of the alternate-set 1,800-vs-900 same-arm CIs excludes 0 except one negative (Marker frozen_head seed 44 −3.3 pp [−5.5, −1.1]). Doubling the budget does not improve the best arms; it costs choice calibration on Marker (mean choice ECE: joint 0.031 at 900 → 0.110 at 1,800; lora 0.061 → 0.074).

**Alternate held-out set, all 36 checkpoints** (18 × 900-step, 18 × 1,800-step): `plan_gold_only_all` val, 1,500 items. All 36 eval-only jobs exited `rc=0`; 1,500 predictions each, ids identical, prediction sha256 matches summary. `results/rq3_alt_heldout_summary_36ckpt.json` (sha256 `f06cb30674b4a6072a34bc70fbb9e29b78f3ad75d5fa6c5edb316d0ed24ab5c8`), evidence index `results/rq3_alt_heldout_evidence_index_36ckpt.json` (sha256 `cb45d8d42ed85f787a2283b8ec4d4cd69c0683d6c206fa4d2e04b830ab58ecaa`). The 24-checkpoint files from the earlier pass are kept as the subset.

1,800-step alternate-set pooled top-1 accuracy (seeds 42/43/44): Marker frozen_head 0.351/0.363/0.337, joint 0.380/0.375/0.372, lora 0.369/0.362/0.380; Panel-2 frozen_head 0.331/0.337/0.337, joint 0.359/0.368/0.369, lora 0.386/0.378/0.377. The alternate set repeats the plan_indep direction: Panel-2 lora and Marker adapted arms beat the frozen heads; 1,800 steps do not separate from 900 steps for the best arms.

Exploratory and uncalibrated; no calibration gate was awaited or claimed.

## Matched multi-order and cross-K evaluation of all 36 checkpoints (2026-12-22, provisional/exploratory)

All 36 checkpoints (18 × 900 steps, 18 × 1,800 steps) were re-evaluated on all 3,000 `plan_indep` val items under four matched display orders (canonical, reversed, two seeded random permutations shared across arms) and deterministic cross-K subsets of choice items (`k_sub` 2, 3, 4; gold kept; `k_sub=2/3/4` with n_compared 1,426/1,426/764 per arm). Run 04:06–05:07 UTC on GPUs 4–7; 36/36 exited `rc=0`; each arm wrote 3,000 rows per order file and 3,616 cross-K rows, all file sha256s match `meta.json`. Summary `results/rq3_orders_k_analysis.json` (sha256 `0a75445425b02a8f8cc49577f899e46484881bc7f7545671b4eb63cc3e40b241`); paired contrasts `results/rq3_orders_k_paired.json` (sha256 `a3fca66207b1a7ca1d62b8eefe63b62113cc7731216c2e19c664b34a41f80f65`).

**Order robustness** (primary rows; order TV is the mean total variation of softmax score vectors over order pairs; agreement is the share of items with the same top-1 in all four orders). Across-seed paired contrasts, 900 steps:

| readout | contrast | Δ order-averaged acc (pp) | Δ order TV | Δ agreement (pp) |
|---|---|---:|---:|---:|
| Marker | lora − frozen_head | +1.98 ± 0.60 (3/3) | −0.073 ± 0.010 | +24.2 ± 3.9 |
| Marker | joint − frozen_head | +4.36 ± 0.28 (3/3) | −0.056 ± 0.003 | — |
| Panel-2 | lora − frozen_head | +6.34 ± 0.87 (3/3) | −0.295 ± 0.043 | +26.7 ± 4.1 |
| Panel-2 | joint − frozen_head | +2.28 ± 1.25 (3/3) | −0.182 ± 0.053 | — |

Panel-2 `frozen_head` is the most order-fragile arm (order TV 0.36–0.44, agreement 2–4%); Panel-2 `lora` (TV 0.105–0.113, agreement 28–34%) and Marker `lora` (0.114–0.119, agreement 36–41%) are the most order-stable. At 1,800 steps lora − frozen_head order-accuracy is +4.24 ± 1.75 pp (Marker) and +6.58 ± 0.16 pp (Panel-2), order TV −0.041 ± 0.037 and −0.310 ± 0.028.

**Cross-K invariance** (subset distribution vs full distribution restricted to the subset; lora − frozen_head, 900 steps): mean TV at `k_sub=2` −0.050 ± 0.003 (Marker), −0.168 ± 0.015 (Panel-2); at `k_sub=4` −0.052 ± 0.003 and −0.261 ± 0.046. Subset top-1 accuracy rises +2.8 ± 2.4 pp (Marker) and +14.6 ± 0.8 pp (Panel-2) at `k_sub=2`, and +9.7 ± 3.1 / +15.2 ± 3.9 pp at `k_sub=4`. `joint` behaves like `lora` on cross-K TV. Absolute cross-K TV is still 0.08–0.14 for the best arms at `k_sub=2/4`; subset accuracy differs from full-restricted accuracy by only a few points (e.g. Panel-2 lora `k_sub=4` at 1,800 steps: subset accuracy 0.538–0.565 vs full-restricted 0.516–0.525 across seeds).

**Budget 1,800 − 900 steps (order/K metrics)**: order-averaged accuracy rises for adapted arms (+1.84 ± 1.28 Marker joint, +2.11 ± 1.38 Marker lora; +3.03 ± 0.79 Panel-2 joint, +0.92 ± 0.39 Panel-2 lora; frozen heads ~0). Order TV rises with budget for Marker joint/lora (+0.070/+0.068) and falls for Panel-2 joint (−0.057); Panel-2 lora unchanged (+0.003). Cross-K TV rises slightly for Marker joint/lora (+0.037 to +0.051) and is mixed for Panel-2; Panel-2 joint gains +6 to +7 pp cross-K subset accuracy.

**Targeted-learning decision**: no further training was launched. The evidence does not justify it under matched conditions: the best arm (Panel-2 lora) gains <1 pp order-averaged accuracy and no cross-K TV improvement from the second 900 steps, Marker joint/lora lose calibration and order/K robustness with budget, and the only arm showing consistent gain (Panel-2 joint, still behind Panel-2 lora) would need a matched multi-seed test rather than a confident extension. The learning curves explain this: joint/LoRA train loss keeps falling to step 1,800 while held-out gains are ≤3 pp (overfit gap).

Exploratory and uncalibrated; no issue triage.

## Targeted exploration: permutation augmentation vs unchanged control (seed 45, 2026-12-22, provisional/exploratory)

The 36-checkpoint order/cross-K evaluation showed order fragility in Panel-2 (and, less, Marker) and residual cross-K TV in the best arms. The targeted learning intervention tested is **permutation augmentation at training time**: the unchanged control keeps the pre-registered `n_perm=2` display orders per item per step (one gold-slot order plus one random order); the augmented arm uses `n_perm=6` (one gold-slot order plus five distinct seeded random orders). Everything else is matched: seed 45 (new seed, not used in seeds 42–44), 900 steps, batch 8 rows, `lam=0.5`, same train plan (`cbc3dbda…`) and eval plan (`86dae18a…`, all 3,000 val items), same code `981ccdd`, and the same four arms: `marker_causal`/`panel2` × `joint`/`lora` (the two adapted strategies; `frozen_head` is not retrained because its probe does not converge). Cost asymmetry: the augmented arm does 3× the item-order forwards per step (48 vs 16); wall time and peak memory are reported, not hidden. Not a 3,600-step extension.

Exploratory hypotheses (directional, single seed 45):
- P1: `aug6` lowers order TV and raises cross-order top-1 agreement relative to `control` for the same arm.
- P2: `aug6` lowers cross-K TV (k_sub 2/3/4) relative to `control` for the same arm.
- P3: `aug6` changes canonical / order-averaged accuracy; no sign is pre-committed, reported with paired item-bootstrap CIs.
- P4: choice flip (canonical vs reversed) is lower under `aug6`.
No calibration or confirmatory claim; V2-derived rows only.

## Targeted permutation augmentation vs unchanged control (seed 45) and equal-forward replication (seed 46, 2026-12-22, provisional/exploratory)

**Training**: seed 45, 900 steps, 8 jobs (Marker/Panel-2 × joint/LoRA) with `control` n_perm=2 vs `aug6` n_perm=6 (gold-slot plus 5 distinct random orders), same data, plan hashes, code `981ccdd`, batch 8, `lam=0.5`, `lr-head 1e-3` / `lr-lora 3e-5`, constant LR. `aug6` does 3× order forwards per step (48 vs 16; wall ~25 min vs ~12 min) at the same 900 optimizer updates. Run windows: controls 05:58–06:11 UTC (PIDs 3022381–3022386) and augmented 06:11–06:37 UTC (PIDs 3042329–3043441). All 8 exit `rc=0`, each with `checkpoint.pt` (adapter for LoRA), 3,000 `plan_indep` predictions and summary. Matched four-order + cross-K evaluation on the 8 checkpoints (04:06–05:07 UTC style, reused) wrote 3,000 rows per order file and 3,616 cross-K rows (k_sub 2/3/4 n 1,426/1,426/764) with sha256 matching `meta.json`. Evidence: `results/rq3_perm_analysis.json` (sha256 `8512a9fe6d5e8ce685cf22c0428d4c18f41213ac276ed2d9092daf45d94ab469`), `results/rq3_perm_train_evidence_index.json` (sha256 `b3f2e6c5cd7f9f39e12fea50f427ff350c5f823096b91d319986a2d35bb0ab34`), `results/rq3_perm_eval_evidence_index.json` (sha256 `e7478c405ff202dd8a975b073d9a9367bcef6915648f13b1935b21000a81200b`).

| seed 45 | readout | strategy | ch acc (aug6 vs control) | flip c-vs-rev | cECE | noul acc / nECE | score RPS / MAE / sECE | order-acc mean (paired) | order TV | agree (4 orders) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marker | joint | 0.323 vs 0.348 (−2.5pp) | 0.609 vs 0.615 | 0.051 vs 0.036 | 0.507 vs 0.510 | 0.1679 vs 0.1697 | — | −0.79pp | 0.126 vs 0.121 / +0.005 | 0.314 vs 0.197 / +11.7pp |
| Marker | lora | 0.320 vs 0.299 (+2.0pp) | 0.598 vs 0.600 | 0.059 vs 0.052 | 0.513 vs 0.515 | 0.1665 vs 0.1701 | — | +1.63pp | 0.113 vs 0.106 / +0.008 | 0.357 vs 0.405 / −4.8pp |
| Panel-2 | joint | 0.363 vs 0.348 (+1.6pp) | 0.701 vs 0.694 | 0.061 vs 0.090 | 0.514 vs 0.516 | 0.1745 vs 0.1740 | — | −0.11pp | 0.127 vs 0.184 / −0.057 | 0.096 vs 0.102 / −0.6pp |
| Panel-2 | lora | 0.352 vs 0.346 (+0.6pp) | 0.543 vs 0.539 | 0.040 vs 0.047 | 0.522 vs 0.516 | 0.1712 vs 0.1711 | — | +0.87pp | 0.087 vs 0.103 / −0.016 | 0.342 vs 0.319 / +2.2pp |

Cross-K (mean TV / subset accuracy): Marker joint k_sub=2 TV 0.099 vs 0.096 / acc 0.677 vs 0.687; Marker lora 0.091 vs 0.091 / 0.598 vs 0.588; Panel-2 joint 0.078 vs 0.120 / 0.619 vs 0.590; Panel-2 lora 0.095 vs 0.110 / 0.661 vs 0.663. Gains where they exist are ≤2 pp item-averaged.

**Equal-forward/token-matched replication** (fresh seed 46): the same four configs were re-trained as `control` n_perm=2 ×900 steps (14,400 order forwards, 900 optimizer updates) vs `aug6` n_perm=6 ×300 steps (14,400 forwards, 300 updates), same constant LR schedule and plans. Run 07:02–07:27 UTC on GPUs 4–7 (PIDs 3139267–3139273 and 3161598–3167036); 8/8 exit `rc=0`, each with 3,000 predictions, then four-order/cross-K re-evaluated (8/8 rc=0). Evidence: `results/rq3_perm_equal_analysis.json` (sha256 `b51b67255ec8ef7da171fe4a21ff75bc718619c9644c754ab1109066776c9d36`), `results/rq3_perm_equal_train_evidence_index.json` (sha256 `c5b1a68e7cad98f9594d7a8c98cb93037be789975aa4e59d0b0098e2d3e67075`), `results/rq3_perm_equal_eval_evidence_index.json` (sha256 `95dff2c5a535bdc33042e95a1e34a889f96a3d6af0aab720b41e299de185a0d5`).

Equal-forward choice accuracy (aug300 vs control900): Marker joint 0.320 vs 0.313 (+0.7pp), Marker lora 0.261 vs 0.281 (−2.0pp), Panel-2 joint 0.290 vs 0.347 (−5.8pp), Panel-2 lora 0.337 vs 0.330 (+0.8pp). Order-averaged accuracy −1.68/−1.64/−2.90/−0.67 pp (Marker joint/lora/Panel-2 joint/lora); order TV −0.036/−0.023/+0.071/+0.027; cross-K TV k_sub=2 −0.029/−0.012/+0.067/+0.034. With equal forwards and only 1/3 the updates, augmentation does not help; the larger per-step order coverage is outweighed by fewer optimizer steps for every arm except the small positive for Panel-2 lora cross-K.

**Decision per `paper/next-phase-experiments.md` P0-B**: the intervention is short-listed only if it yields a useful order TV/flip/accuracy trade-off without compute-matched loss. At equal updates, aug6 offers no consistent order or cross-K advantage and hurts accuracy on two arms; at equal forwards, all order-averaged accuracies fall or are flat and order TV rises. No fresh-seed, fresh-validation replication with two more seeds is warranted now. Raw predictions, checkpoints and logs are retained on the host. The four-order and cross-K paired CIs are in the JSON artifacts above; no new training is launched.

Exploratory and uncalibrated; no issue triage.

## P0-B closeout: negative result at both matched comparisons (2026-12-22)

The targeted permutation-augmentation exploration is closed. All paired effects below are aug6 − control with item-bootstrap 95% CIs (same seed 45 or 46 as stated), reusing `results/rq3_perm_analysis.json` and `results/rq3_perm_equal_analysis.json` (sha256 `8512a9fe6d5e8ce685cf22c0428d4c18f41213ac276ed2d9092daf45d94ab469` and `b51b67255ec8ef7da171fe4a21ff75bc718619c9644c754ab1109066776c9d36`).

**Matched updates (seed 45, n_perm=2 vs 6, both 900 steps, 900 updates; augmented 43,200 vs 14,400 order forwards)**

| arm | Δ pooled top-1 (pp, CI) | Δ score RPS | Δ choice flip (pp) | Δ order-acc mean (pp, CI) | Δ order TV (CI) | Δ cross-K TV k=2 / 4 (CI) |
|---|---|---|---|---|---|---|
| Marker joint | −2.03 [−3.93, −0.07] | +0.0027 [+0.0001, +0.0052] | −9.13 [−11.23, −6.97] | −0.79 [−1.84, +0.29] | +0.0051 [+0.0032, +0.0071] | +0.0027 / +0.0079 |
| Marker lora | +1.93 [+0.77, +3.13] | −0.0048 [−0.0063, −0.0033] | +3.57 [+1.90, +5.30] | +1.63 [+0.95, +2.33] | +0.0075 [+0.0064, +0.0085] | −0.0006 / −0.0022 |
| Panel-2 joint | +0.30 [−1.03, +1.60] | −0.0117 [−0.0142, −0.0092] | +7.17 [+5.63, +8.67] | −0.11 [−0.81, +0.63] | −0.0568 [−0.0595, −0.0541] | −0.0419 / −0.0307 |
| Panel-2 lora | +1.17 [+0.03, +2.27] | −0.0008 [−0.0015, −0.0001] | −0.30 [−1.83, +1.23] | +0.87 [+0.23, +1.51] | −0.0164 [−0.0173, −0.0154] | −0.0147 / −0.0178 |

Pooled top-1 gains are small (one panel arm significant) and order agreement can move the opposite way (Marker joint: −9.13 pp flip, +11.7 pp 4-order agreement). No consistent trade-off across the four arms.

**Equal-forward/token replication (seed 46, control 2 ×900 vs aug 6 ×300 steps, both 14,400 forwards; 900 vs 300 optimizer updates; constant LR, same plan)**

| arm | Δ pooled top-1 (pp, CI) | Δ score RPS | Δ choice flip (pp) | Δ order-acc mean (pp, CI) | Δ order TV (CI) | Δ cross-K TV k=2 / 4 |
|---|---|---|---|---|---|---|
| Marker joint | −1.57 [−3.30, +0.17] | +0.0048 [+0.0023, +0.0074] | +4.67 [+2.50, +6.80] | −1.68 [−2.75, −0.57] | −0.036 [−0.039, −0.034] | −0.0291 / −0.0223 |
| Marker lora | −1.30 [−2.47, −0.10] | −0.0008 [−0.0020, +0.0005] | +3.67 [+2.17, +5.17] | −1.64 [−2.32, −0.93] | −0.023 [−0.024, −0.021] | −0.0120 / −0.0118 |
| Panel-2 joint | −2.97 [−4.63, −1.37] | +0.0085 [+0.0060, +0.0108] | +13.17 [+11.30, +15.03] | −2.90 [−3.81, −1.94] | +0.0713 [+0.0681, +0.0742] | +0.0671 / +0.0989 |
| Panel-2 lora | −0.53 [−2.00, +0.93] | +0.0048 [+0.0034, +0.0062] | +7.53 [+5.73, +9.30] | −0.67 [−1.48, +0.18] | +0.0269 [+0.0251, +0.0287] | +0.0344 / +0.0236 |

**Compute/update caveats**: equal updates (seed 45) changes forward exposure (43,200 vs 14,400) so any gain cannot be called compute-matched; equal forwards (seed 46) changes optimizer updates (300 vs 900), which is the likely reason the shorter arm underperforms despite matching tokens. Constant LR schedule, fixed batch 8 rows, so tokens per forward are the same. Wall time for 900×2 ≈ 12 min per arm; for 300×6 also ≈ 12 min (matched forwards), for 900×6 ≈ 25 min (3× forwards); peak memory 1.7–2.7 GiB per process.

**Negative closeout**: no arm shows a useful order/accuracy trade-off at either comparison, no task-specific metric (choice, noul, score RPS/MAE, ECE) improves consistently, and the equal-forward arm degrades or is flat on every order-averaged metric. No second-seed fresh-validation replication is launched. Raw checkpoints, adapters, logs and per-item predictions remain on the GPU host, indexed by the four perm evidence files in `results/`; this file plus `results/rq3_perm_analysis.json` and `results/rq3_perm_equal_analysis.json` are the record of the negative result. No GPU 4–7 jobs remain; the lane is released for later coordinated experiments. Exploratory and uncalibrated; no issue triage.
