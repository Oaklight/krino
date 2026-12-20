# 317a — Evidence reconciliation for commit `74496cc` (trained arms s42/s43) — 2026-12-20

**Status:** read-only audit `已完成`. No GPU job was started, no data changed, nothing pushed. Every number below was read from the committed artifacts in `results/position_bias/trained_gated_v3/` (table: `summary.tsv`, 32 rows, one per seed x readout x K) unless marked otherwise.

## 1. Verdicts by readout and K

Each `gate_k*.json` holds one K, so its `verdicts` field is a single-cell result, not a K≤256 verdict. All **32 of 32 cells have gate status FAIL**. A K≤256 GO/STOP verdict was not computed from them (the cells are in separate files, and no cell passed, so none could be GO).

| readout | K | acc (s42-s43) | native acc | top-1 flip (G1 ≤ 0.10) | hard gates FAIL (s42/s43), of 9 |
|---|---|---|---|---|---|
| panel2 | 8 / 32 / 64 / 256 | .34-.35 / .28 / .19-.20 / .09 | .39 / .37 / .36 / .34 | .54-.55 / .66-.68 / .83-.84 / .96-.97 | 4/5, 4/4, 6/7, 8/8 |
| chain | 8 / 32 / 64 / 256 | .24 / .24 / .22-.24 / .19 | .41 / .39 / .37 / .35 | .70-.73 / .67-.69 / .69-.75 / .76-.82 | 7/7 in 3 cells, 7/6 at K=64 |
| marker_causal | 8 / 32 / 64 / 256 | .32-.33 / .30 / .26-.27 / .27-.28 | .40 / .39 / .37 / .34 | .62-.63 / .57-.60 / .59-.60 / .56-.60 | 2/3, 5/6, 5/4, 6/6 |
| cand_tree | 8 / 32 / 64 / 256 | .20-.21 / .20-.21 / .22-.23 / .22-.27 | .40 / .37 / .38 / .33 | .14-.16 / .16-.22 / .18 / .26-.27 | 2/3, 3/2, 2/2, 2/1 |

G1 (flip) fails in every cell; the flip CI lower bound is above 0.10 in all 32 (`summary.tsv`). The remaining hard gates are PASS, HOLD (CI straddles the threshold) or FAIL per cell; counts are in `summary.tsv`. The vacuity gate G6 (accuracy against chance and native) is FAIL for chain and for cand_tree at K≤64, mixed for panel2 and marker (see the `G6_vacuity` column).

## 2. Counts

- **Seeds:** training seeds 42 and 43 only. Each seed has its own plan (`plan_sha256` `4690a1134da2…` for s42, `9fd20c9be085…` for s43; identical across the four readouts within a seed). The gate battery uses probe seed 0 in all 32 cells, so the two seeds are gated on the **same 100 items and the same orders**; seed variation is training only.
- **Training:** 200 steps x 4 items = 800 item visits per run, lr 1e-4, JS weight 0.5, LoRA rank 16 / alpha 32, last 8 blocks, 32 adapted layers.
- **Rows:** 448 flat rows (435 train-file choice + 13 dev-file choice). Split by cluster: train 263, val 46, test 139. The 139 are **126 hash-split rows plus the 13 dev rows**. Commit `74496cc`'s note said "139 plus 13"; that was wrong and is corrected in note 317 section 10.
- **Gated items:** n = 100 per cell, the first 100 of the 139 in file order. None is a dev row; 100 distinct clusters. Native control scored the same 100 items. Orders per item: at least 20 (required 12). 6 random orders plus the fixed battery.
- **Distractors:** `random`, from a 1,014-text pool built from all 448 rows' options. Of the 400 candidate texts of the 100 gated items, 183 (46%) also appear among training-row candidates (short strings, mostly numbers); of the pool, 605 of 1,014 texts do.

## 3. Bindings

| item | value | how checked |
|---|---|---|
| rows file | sha256 `d1244b21de4c…c445f` | in all 32 gate JSONs `data.rows_sha256`, and recomputed on the GPU host |
| producer files | train `1308f4b0…`, dev `cfe040f4…`, batch manifest `4c6af6ac…` | `run_manifest_as_used.json` (committed) |
| leakage report | eval run4 V3-only 998-row report, file `8661408b…`, `report_sha256` `b67f9e6a…` | verified earlier with eval's `verify_report` bound on the train and dev file hashes (`已验证`; not re-run in this audit) |
| manifest at run time | `leakage_gate: UNVERIFIED`, no report embedded; all 32 gate JSONs say `smoke: true` | `run_manifest_as_used.json` |
| code | training pinned tree `d309efd` (`PINNED_SHA` on the GPU host); `git diff d309efd 74496cc -- model` touches only the loader and converter | local `git diff --stat` |
| code commit field | **`unresolved`** in all 8 `result.json` and all 32 gate JSONs (the launcher did not pass `--code-commit`) | read from artifacts |
| base model | revision `e61197ed…` in every gate JSON | read from artifacts |
| adapters (not committed) | sha256 recorded below | computed in this audit on the GPU host after the runs; the hash at training time was not recorded |

Adapter sha256 (s42 / s43): cand_tree `0445788b…` / `e8845f51…`; panel2 `ce4a8931…` / `4c3a1ce8…`; chain `41f4bbf2…` / `0988bbf1…`; marker_causal `fec00325…` / `0dfd2932…`.

## 4. Limitations

1. The run manifest was `UNVERIFIED`; leakage was verified afterwards on the same rows digest. The link rests on that digest match, not on a manifest the loader checked at launch.
2. The pass is **leakage only**; generator terms and licences are unconfirmed. The holdout shares generators and templates with training, so it is not an independent dev (none exists).
3. Four options per base item, random distractors, n = 100, bf16, one backbone, 200 steps. No cell supports a K=256 GO or STOP verdict or a ranking between arms beyond "causal readouts flip heavily, cand_tree much less".
4. cand_tree's equivariance in fp32 was shown for the frozen model only; the fp32 rerun on these adapters has not been done (`未验证`).
5. Both seeds share the gate items and probe seed, so agreement between them does not test item or order sampling.
6. Candidate-text overlap with training (46% of gated candidates) means the holdout does not test unseen answer strings.
7. Adapters are on the GPU host only; the `code_commit: unresolved` field means the code binding is the pinned tree, not a field in the artifact.

## 5. Gold-only `d132fe6` (exploratory comparison only)

`d132fe6` (branch `experiment/v3-gold-only`, note 77 section 6) trains the **panel-2** readout of the same 0.6B backbone with LoRA on **V2-derived rows**, which the V2 hard gate bars from V3; its authors label it exploratory, and I treat it the same way. Its metrics differ from these gates: JevBench (n = 231) natural-versus-reversed flip over two orders, and dev accuracy over mixed task types. Its panel-2 arms flip 0.49-0.58 on JevBench against 0.44 for the frozen model; here panel2 flips 0.54-0.68 at K = 8 and 32 over 20+ orders. Both say that training the panel-2 readout did not bring order flips below about 0.5; the definitions, data, K, learning rate (3e-5 against 1e-4) and step count differ, so no number from one table is comparable with the other. I do not use `d132fe6` for any claim here.
