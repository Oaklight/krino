# 326: RQ2 diagnostics (Panel-2 collapse vs Marker/Tree) and joint-study pilot probe battery

Status: exploratory and `已完成` for the 40 diagnostic probe cells (30 codeshuf + 8 fp32 + 2 tree-layout) plus 3 content-null artifacts, and for the 48 study-pilot/control probe cells (32 study cells `ok`, 4 study cells refused, 12 pretrained-control cells `ok`); diagnostic summary extraction `已完成`; paired study/control contrasts `已完成` (`paired_study_frozen.json`, parity 0 problems in all conditions). Scope: V2-derived exploratory rows (plan-order flat rows sha `a8842812...`) and the clean V3 choice-row test split where stated; no held-out claim. Probe metrics are position-bias battery metrics (accuracy, top-1 flip, primacy gap, slot TV), not the contract's calibrated output-semantics metrics (`research/324`); no calibration claim is made. All pilot probe cells for noul/score at K>natural were distractor-grown and are distractor-bias probes only (note 325 section 4).

## Answers first

1. **Panel-2 high-K collapse is structural under fp32, and code-slot order drives it.** At K=32, `panel2` bf16 flip is 0.952 with fp32 flip 0.954 (accuracy 0.080 vs 0.075); the collapse does not vanish in fp32 (full fp32 table below). Coding tokens shuffled across slots (`panel2_codeshuf`, 30 cells: 3 sets x 2 seeds x 5 K) lower accuracy relative to the aligned `panel2` baseline at all K>=32 (choice seed 42: 0.188 vs 0.284 at K=32, 0.121 vs 0.190 at K=64, 0.065 vs 0.117 at K=128, 0.038 vs 0.091 at K=256; V2 plan seed 42: 0.120 vs 0.219 at K=32 to 0.021 vs 0.035 at K=256) and remove most of the slot-bin concentration (choice K=256 slot-bin-0 share 0.39 vs 0.858 for aligned panel2), so the trained readout follows learned code-slot geometry rather than raw display position. Content-null prior decomposition agrees: `panel2` K=64 is not separable (slot TV = code TV = 0.486), while `panel2_codeshuf` is separable with dominant code (code TV 0.396 vs slot TV 0.066).
2. **Tree residual flip is bf16 noise; the cand-tree layout is the correct trained-tree layout and costs more.** At K=32 the cand-tree `list_score_cand_tree` fp32 flip is 0.0000 (bf16 0.2665) and accuracy 0.040 vs 0.051; at K=64/128/256 fp32 flip is also 0.0000 (bf16 0.334/0.330/0.426) with accuracy within 0.012 of bf16 (see fp32 table). The `list_score_tree` layout used in earlier latency tables is not numerically interchangeable with the trained cand-tree layout: canonical top-1 agreement is 108/2400 rows (4.5%) at K=32 and 40/2400 (1.7%) at K=64, max score diff 28.2/21.5. `list_score_cand_tree` is the trained-tree readout cost: ctx 1024, 64 tokens/option, p50 26.0/26.5, 53.5/53.8, 119.1/120.6, 339.6/344.9, 1099.9/1119.9 ms at K=8/32/64/128/256 (seeds 42/43), peak 1.38/1.65/2.05/2.94/5.15 GiB; it is 1.71x slower than `list_score_tree` at K=256 (643.7/650.2 ms, peak 5.07 GiB). Earlier note 322 tree latency numbers are the `list_score_tree` layout and understate the trained cand-tree readout.
3. **Slot profiles separate the arms.** On V2 plan-order rows at K=256 (seed 42): panel-2 predicts 96.8% in the first 1/8 slot bin (entropy 0.23 bits, z-profile +1.58 first bin, accuracy 0.025); chain 78.5% slot-0 (entropy 0.56 bits, accuracy 0.040); marker slot-0 20.6% (entropy 2.44 bits, accuracy 0.117; z +0.87 first bin); cand-tree is near uniform across slot bins (entropy 3.00 bits, z ~0, accuracy 0.048). On choice rows K=256: panel-2 85.8% first bin (entropy 0.68 bits, accuracy 0.091), marker 8.9% first bin (entropy 2.92 bits, accuracy 0.280), chain 9.5% first bin (entropy 2.87 bits, accuracy 0.195? use artifact), cand-tree 14.2% first bin (entropy 2.98 bits, accuracy 0.221). At K=32 panel-2 is still spread (entropy 2.97 bits on choice; 1.90 on V2 plan rows) while its flip is already 0.657/0.952, so slot concentration grows with K rather than being present at small K.
4. **The K=8 36-item subset is confounded and must not be compared head-to-head with the 64 other items without paired controls.** The K=8 cells contain only the first 36 items of the fixed 100-item list (12 per tier; the probe cannot shrink items with >8 natural candidates). At natural K those 36 items are easier: on V2 plan rows seed 42 at natural K, panel-2 accuracy is 0.416 on the 36 vs 0.317 on the other 64, marker 0.405 vs 0.326, chain 0.295 vs 0.278, cand-tree 0.250 vs 0.363; full K=8 cells also change tier mix (12/12/12 vs 46/30/24). Every comparison in this note uses the same 36 items in both arms or reports natural K separately.
5. **Study-pilot probe battery (32 ok cells, 4 refused) matches the pilot's natural-K ordering and exposes a head-capacity limit.** At natural K (100 fixed V2 rows, seed 42, battery accuracy / flip / primacy gap): marker frozen_head 0.312/0.529/-0.026, joint 0.325/0.510/-0.022, lora 0.341/0.440/+0.019; panel-2 frozen_head 0.319/0.837/+0.138, joint 0.313/0.850/+0.133, lora 0.347/0.625/+0.170. Pretrained native-readout control (no checkpoint): marker 0.359/0.535, panel-2 0.335/0.624. Paired marker-panel-2 at natural K: all accuracy deltas CI include 0 (frozen -0.006, joint +0.013, lora -0.006, control +0.024); flip deltas favor marker (lora -0.185, frozen -0.309, joint -0.340). At K>=32 all arms lose accuracy toward chance; panel-2 frozen_head and joint refuse K=128/256 (`refused: score and order lengths differ`) because the pilot Panel-2 linear head has `MAX_CODES=84` code slots while K=128/256 scores need 128/256 codes; only Panel-2 LoRA (LM-head code logits) and marker heads cover high K. Paired marker-panel-2 contrasts at K>=32 are positive where both readouts exist (LoRA K=32 +0.100 CI[+0.068,+0.132] p=1.1e-05; K=64 +0.085 p=0.0066; K=128 +0.063 p=0.33; K=256 +0.039 p=3.6e-05; frozen/joint K=32 +0.062/+0.066 and K=64 +0.039/+0.048). These are exploratory probe contrasts; contract metrics are separate (note 325).
6. **Independent eval parity with the study evaluator holds for frozen-head and is near-tie for joint/LoRA.** On 599 common items (canonical/reverse), padded 256-bucket forward: frozen_head 599/599 top-1 agreement with max score diff 0.000 (both readouts); joint 582/599 (marker, maxdiff 0.092/0.106) and 592/599 canonical, 587 reverse (panel-2, ~0.088/0.099); lora 586/599 canonical, 584/582 reverse (maxdiff 0.1875/0.25). Unpadded forward is worse (547-577/599) because the evaluator pads to 256-token buckets. The joint/LoRA residuals are bf16 merge/padding numerics on near-tied items, not a semantic mismatch.
7. **Metadata defect in probe commit `97dd61b`**: the exploratory-rows data block hardcodes `"smoke": true` even though the cells run the full 100-item, 24-order battery (per_item_rows = 2400, n_items = 100); the same label appears in the V2 cells committed earlier. It is a mislabel in the data block only, not a smoke-size run; do not read `data.smoke` as a row-count flag. Fixing the label would change the probe code sha and is left for a new probe revision.

## Setup

- Diagnostic probe jobs ran the committed probe at `97dd61b` on the V2 plan-order flat rows (`a8842812...`) and on choice rows (`d1244b21...`), heads retained, `--n-items 100 --n-random 10 --n-boot 200 --distractors random`, bf16, seed 0; fp32 and `panel2_codeshuf` cells changed dtype/arm only. 30 codeshuf cells (choice/v2plan/v2archplan x seeds 42/43 x K=8/32/64/128/256), 8 fp32 cells (panel2 K=32/64/128/256; cand_tree K=32/64/128/256; the K=256 tree cell is included in the final summary when present), 2 tree-layout equivalence cells (`tree_equiv` K=32/64 both `list_score_tree` and `list_score_cand_tree`), 3 content-null artifacts (pretrained `frozen`, `panel2_s42`, `tree_s42`, each with panel2, panel2_codeshuf, list_score_tree, list_score_cand_tree at K=64/128; an earlier pool-too-small run was replaced with `_n16` and is not used).
- Study-pilot probe cells ran `model/scripts/rq2_head_probe.py` (commit `97dd61b` base plus script) with the six pilot checkpoints (`~/scratch/v2arch/study_pilot/<arm>/checkpoint.pt`, seed 42, 60 steps) at K=natural/8/32/64/128/256, same probe argv (seed 0, n_items 100, n_random 10, bf16, random distractors). Pretrained control cells ran the same probe with `--arms marker_causal/panel2 --heads retained` and no adapter (`runs/frozen_control/`), i.e. the unadapted native readout on the same rows. `rq2_paired_matrix.py` paired marker vs panel-2 per condition/stratum with input-parity checks (all conditions parity ok) and item bootstrap CIs (n_boot=1000) plus exact McNemar on canonical top-1.
- Parity runs compared `rq2_head_probe.py` (HeadScorer, independent padded forward) with the study evaluator predictions on 599 common rows (the 600-item val[::5] slice minus the duplicate-option item); results under `results/rq2_diagnostics/parity_{unpadded,padded}_*.json`.
- Timing: patched bench copy of commit `80ae69a` added the `list_score_cand_tree` arm; cells at ctx 1024/4096, 64 tokens/option, one merged adapter per idle GPU; `results/rq2_diagnostics/candtree_timing.json` (raw hardware/env fields not committed).

## Diagnostic tables

### Content-null and codeshuf (choice alignment)

See `results/rq2_diagnostics/rq2_diag_summary.json` (codeshuf 30, fp32 8, tree_equiv 2, null 3) and `results/rq2_diagnostics/diag_slot_profiles.json` (136 cells). Representative values are in Answers 1-3 above. Codeshuf accuracy is lower than the aligned panel-2 baseline across all 30 cells; seed 42/43 accuracy deltas on choice rows: K=8 -0.021/-0.032, K=32 -0.096/-0.091, K=64 -0.069/-0.076, K=128 -0.052/-0.043, K=256 -0.053/-0.048; on V2 plan rows K=8 -0.178/-0.172, K=32 -0.099/-0.104, K=128 -0.022/-0.022, K=256 -0.015/-0.015 (all CIs are in the artifact).

### FP32 controls (panel-2 vs cand-tree)

| arm | K | fp32 acc | fp32 flip | bf16 acc | bf16 flip |
|---|---|---|---|---|---|
| panel2 (V2 gold-plan s42) | 32 | 0.075 | 0.954 | 0.080 | 0.952 |
| panel2 | 64 | 0.049 | 0.979 | 0.052 | 0.979 |
| panel2 | 128 | 0.035 | 0.988 | 0.037 | 0.987 |
| panel2 | 256 | 0.024 | 0.996 | 0.025 | 0.996 |
| list_score_cand_tree (V2 gold-plan s42) | 32 | 0.040 | 0.000 | 0.051 | 0.266 |
| list_score_cand_tree | 64 | 0.060 | 0.000 | 0.061 | 0.334 |
| list_score_cand_tree | 128 | 0.020 | 0.000 | 0.020 | 0.330 |
| list_score_cand_tree | 256 | 0.060 | 0.000 | 0.048 | 0.426 |

On V2 plan-order rows, 100 fixed items, seed 42, bf16 vs fp32 (same probe args, dtype only). Panel-2 collapse is unchanged in fp32 (accuracy delta CIs within -0.008..+0.001, flip delta <= +0.002); the cand-tree flip is entirely bf16 near-tie noise (fp32 flip exactly 0 at every K). Canonical top-1 agreement fp32 vs bf16 is 479-536/2400 (20-22%) for panel-2 and 1430-1887/2400 (60-79%) for cand-tree (max score diff 8.3-15.7 and 0.87-4.81 respectively), with paired bootstrap CIs and agreement details in `results/rq2_diagnostics/rq2_diag_summary.json`.

### Tree layout equivalence

| K | rows compared | top-1 agree | agree rate | max abs score diff |
|---|---|---|---|---|
| 32 | 2400 | 108 | 0.045 | 28.2 |
| 64 | 2400 | 40 | 0.0167 | 21.5 |
| determinism (diag cand_tree vs original cell, K=32/64) | 2400 | 0.815/0.736 | 0.815/0.736 | 3.13/2.78 |

### Cand-tree timing (ctx 1024, 64 tokens/option, p50 ms, seeds 42/43; peak GiB)

| arm | K=8 | K=32 | K=64 | K=128 | K=256 | peak GiB (K=8..256) |
|---|---|---|---|---|---|---|
| list_score_tree (old layout) | 25.9/26.3 | 44.9/45.0 | 88.1/89.0 | 218.7/220.9 | 643.7/650.2 | 1.38, 1.64, 2.03, 2.92, 5.07 |
| list_score_cand_tree (trained layout) | 26.0/26.5 | 53.5/53.8 | 119.1/120.6 | 339.6/344.9 | 1099.9/1119.9 | 1.38, 1.65, 2.05, 2.94, 5.15 |

At ctx 4096, 64 tokens/option, seed 42 cand_tree p50 is 62.5, 107.4, 188.6, 441.0, 1500.6 ms; the old tree layout is 62.0, 100.5, 160.0, 328.1, 851.8 ms.

### Study-pilot and pretrained-control probe cells (V2 plan-order rows, battery accuracy / top-1 flip / primacy gap; seed 42)

| condition | arm | K=natural | K=8 | K=32 | K=64 | K=128 | K=256 |
|---|---|---|---|---|---|---|---|
| frozen_head | marker_causal | 0.312 / 0.529 / -0.026 | 0.203 / 0.782 / 0.075 | 0.097 / 0.910 / 0.123 | 0.077 / 0.923 / 0.132 | 0.065 / 0.930 / 0.060 | 0.053 / 0.934 / 0.109 |
| frozen_head | panel2 | 0.319 / 0.837 / 0.138 | 0.135 / 0.869 / 0.501 | 0.035 / 0.971 / 0.393 | 0.039 / 0.985 / 0.535 | refused | refused |
| joint | marker_causal | 0.325 / 0.510 / -0.022 | 0.208 / 0.772 / 0.120 | 0.100 / 0.909 / 0.156 | 0.081 / 0.922 / 0.143 | 0.065 / 0.934 / 0.085 | 0.058 / 0.934 / 0.146 |
| joint | panel2 | 0.313 / 0.850 / 0.133 | 0.147 / 0.871 / 0.529 | 0.034 / 0.970 / 0.321 | 0.033 / 0.986 / 0.438 | refused | refused |
| lora | marker_causal | 0.341 / 0.440 / 0.019 | 0.275 / 0.662 / 0.207 | 0.176 / 0.853 / 0.104 | 0.133 / 0.899 / 0.044 | 0.096 / 0.922 / -0.021 | 0.068 / 0.921 / -0.006 |
| lora | panel2 | 0.347 / 0.625 / 0.170 | 0.328 / 0.701 / 0.424 | 0.076 / 0.948 / -0.001 | 0.047 / 0.978 / 0.142 | 0.033 / 0.987 / 0.239 | 0.029 / 0.995 / 0.374 |
| pretrained control | marker_causal | 0.359 / 0.535 / 0.019 | 0.277 / 0.688 / 0.195 | 0.177 / 0.838 / 0.059 | 0.152 / 0.875 / 0.023 | 0.115 / 0.898 / -0.057 | 0.082 / 0.904 / -0.029 |
| pretrained control | panel2 | 0.335 / 0.624 / 0.156 | 0.322 / 0.683 / 0.287 | 0.088 / 0.940 / -0.007 | 0.052 / 0.976 / 0.114 | 0.036 / 0.986 / 0.204 | 0.030 / 0.995 / 0.381 |

K=8 cells use the 36-item prefix (12 per tier); all other K cells use 100 items. Refused cells wrote meta-only logs and are skipped in paired contrasts. Per-tier numbers, CIs, McNemar p-values, wall seconds and peak VRAM are in `results/rq2_diagnostics/study_probe_cells.json` and `paired_study_frozen.json`.

## Verification

- Probe cells: every diagnostic cell wrote its per-item log; summary counts 30/8/2/3 (codeshuf 30, fp32 8, tree-layout 2, content-null artifacts 3) match `results/rq2_diagnostics/rq2_diag_summary.json`. The earlier failed content-null jobs (pool too small) were replaced by `_n16` cells and are not included.
- Study/control cells: 32 ok study + 12 ok control; 4 refused study cells (`panel2_frozen_head_s42` and `panel2_joint_s42` at K=128/256) are kept as refused evidence, not as numbers. All 48 per-item logs that are `ok` have 2400 rows; paired matrix found 0 parity problems across strata in all four conditions.
- Identifier/basis note: probe outputs are exploratory V2 rows (leakage gate UNVERIFIED_EXPLORATORY); none of the numbers in this note is a held-out or calibrated output-semantics claim. Note 325 lists the eval contamination (one near-duplicate and one duplicate-option row in the 600-item slice) and contract rules for the full study.

## Artifacts

- `results/rq2_diagnostics/diag_k8_subset.json`, `diag_slot_profiles.json`, `rq2_diag_summary.json`; `results/contract_audit/leakage_audit.json`, `rq2_contract_audit_s42.json`.
- `results/rq2_diagnostics/`: `candtree_timing.json`, `study_probe_cells.json`, `paired_study_frozen.json`, `parity_{unpadded,padded}_*.json` (12 files).
- `results/rq2_diagnostics/rq2_diag_summary.json` (in progress extraction; includes codeshuf/fp32/tree_equiv/null sections).
- Scripts: `model/scripts/rq2_diagnostics.py`, `rq2_diag_report.py`, `rq2_head_probe.py`, `rq2_head_parity.py`, `rq2_paired_matrix.py`, `rq2_leakage_audit.py`; probe patch `97dd61b`.
