# 341 — Independent CPU-only recomputation of RQ2/RQ3 evidence statistics

Status: recomputation `已完成` / `已验证` for committed raw/summary artifacts;
GPU/host-only raw RQ3 per-item predictions are not committed, so those exact
bootstrap CIs/raw prediction hashes are `未验证` from repository alone. Script:
`scripts/recompute_rq2_rq3_evidence.py`; machine output:
`experiments/rq2_rq3_raw_recompute_2026-12-21.json`; test:
`tests/test_rq2_rq3_raw_recompute.py`.

## 1. RQ2 high-K / repeat / length study (`results/rq2_highk_20261221`)

Recomputed from the committed compact per-item rows
(`per_item_canonical.jsonl`, 4,563 rows) independently, not via the collector:
- 50 cells: 44 `ok`, 4 capacity refused, 2 budget; 44 compact cells; manifest
  counts match; all 44 ok cells `exploratory=true`, raw smoke=true, gate status
  FAIL.
- For every ok cell, independent means of `item_mean_acc`, `item_top1_flip`
  and canonical `correct` match `cells.json` point accuracy/top1_flip/canonical
  accuracy to <1e-9 (44/44).
- Rebuilt all **68 paired-battery contrasts** (including lf4-vs-lf1 length
  pairs) from compact rows with exact delta/canonical McNemar and item-bootstrap
  CIs (seed 0, 2000 resamples): 68/68 match `paired_battery.json`, including CI
  endpoints.
- Rebuilt all **28 paired-canonical cells and 122 comparisons** from compact
  rows: cell accuracy/flip and comparison acc/delta/flip/delta/only counts/
  McNemar p match 122/122.
- `runs.tsv`: 58 rows, all rc=0; `trains.json`: 8 records, all ok/smoke=true.
- Artifact hashes match research/328 and commit records: cells `4d960788...`,
  manifest `42f32ad3...`, paired_battery `7955ce58...`, paired_canonical
  `8c36d123...`, per_item_canonical `9e651697...`, runs `132fd52e...`, trains
  `5d094273...`.

## 2. RQ2 architecture scaling (321/322)

From `cells_v2archplan_per_item_canonical.jsonl` (4,288 rows / 48 cells),
`cells_choice_per_item_canonical.jsonl` (4,000 / 40), and
`cells_v2plan_per_item_canonical.jsonl` (4,288 / 48): recomputed cell
battery accuracy and top1_flip match all 136 cells (48+40+48) to <1e-9.
`results/rq2_arch_scaling.json` has 48 probe cells and 72 paired contrasts;
current sha256 is `cb527e7efd8550ab9294ba4280a87e064a8e16abfa0b6c06823dec2d1048375a`
(updated by the 321 §9 correction adding `overlap_audit_state_field`: two
raw-state near-duplicate val rows vs train item `tabfact-train-28433`; probe
100-item sample unaffected). Earlier hash `926ac99f...` is superseded.

## 3. RQ3 position-bias and LM-head artifacts

- `trained_gated_v3/summary.tsv`: 32 rows match 32 gate JSONs (accuracy,
  top1_flip, native acc, slot_tv within 1e-3); all FAIL, smoke true, rows sha
  `d1244b21...`.
- `hardgate_v3/summary.tsv`: 24 rows match 24 gate JSONs; all verdict STOP /
  cell FAIL; min `flip_ci_lo` 0.110; smoke true, same rows sha.
- `trained_smoke_v3`: 16 gate JSONs all STOP/FAIL, smoke true; 33 offline
  JevBench-order cells.
- LM-head zero-shot: recomputed `correct` and `n` for all **84 configs**
  (56 reranker + 28 base) from raw `rows`; summary matches 84/84.

## 4. RQ3 learning-strategy full/extension/alternate summaries

Committed per-item predictions for the learning study are host-only; from the
summary JSONs (full 900-step 18 arms, ext1800 seed42 6 arms, ext1800 3-seed 18
arms, alt 24/36 ckpt):
- weighted pooled `acc` recomputed from task counts/metrics for all 42 arm
  records in full/ext files: 42/42 match; alt pooled acc with documented
  plan_gold_only_all val counts (choice 581/noul 434/score 485) matches all
  24+36 arm records.
- Full/ext paired contrasts: 24+72+72 = 168 rows checked; `delta_acc_pp =
  100*(acc_a-acc_b)`, count identity `a_only-b_only = n*(acc_a-acc_b)`, and
  exact McNemar p from `a_only/b_only` match all 168.
- Gate fields, loss-drop/peak/completeness/pass logic and all H-LS1..H-LS4
  hypothesis fields recomputed from arms/paired; 0 mismatches. Ext1800 files
  keep `steps_ok=false`/gate pass false because the summarizer hard-codes 900
  steps (documented); loss-drop/peak logic matches.
- Alt heldout 24/36 summaries: arm counts 24/36, paired 42/90; `delta_acc_pp`
  equals `100*(acc_a-acc_b)` for all 132 pairs; pooled accuracy matches;
  equivalence/checkpoint linkage: all 36 alt evidence-index arms link to the
  matching 900-step/1800-step source checkpoint sha256, counts/steps/seeds
  match, and 24-arm set is a subset of 36-arm set.
- Summary file hashes match research/334 claims; evidence-index arm counts
  18/18/36/24.
- **Limitation**: alt paired `mcnemar_p`/bootstrap CI cannot be independently
  recomputed because alt summaries omit a_only/b_only and all raw per-item
  prediction files are host-only; full/ext bootstrap CIs likewise not
  independently recomputable, although their deltas/counts/McNemar identities
  are verified. Raw prediction sha256 `predictions_sha_matches_summary=true` is
  an evidence-index claim, not rehashed here without host bytes.

## Reproduction

- `python3 scripts/recompute_rq2_rq3_evidence.py --out experiments/rq2_rq3_raw_recompute_2026-12-21.json`
  → `all_verified: true`, exit 0.
- `ruff check scripts/recompute_rq2_rq3_evidence.py tests/test_rq2_rq3_raw_recompute.py tests/test_v3_four_role_independent_audit.py` → exit 0.
- `python3 -m pytest tests/test_rq2_rq3_raw_recompute.py tests/test_v3_four_role_independent_audit.py -q -rx` → 4 passed, exit 0.
- Combined evidence/matrix audit tests → 26 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2754 passed, 66 skipped, exit 0.
