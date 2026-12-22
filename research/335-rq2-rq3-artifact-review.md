# 335 — Independent CPU-only review of existing RQ2/RQ3 artifacts and evidence-matrix update

Status: `已完成` for the artifact consistency audit and matrix update on branch
`review/evidence-matrix-20261221`. No training, no GPU use, no push/merge, no
data deletion, and no change to exploratory runs; the review does not block
exploratory work. Formal 900-step study and P2 remain blocked/unchanged.

## 1. Scope and method

Re-read the committed RQ2 architecture/scaling JSONs and RQ3 position-bias and
LM-head JSONs on main (`cb2267a`), recompute file hashes, counts, and summary
tables against the raw per-cell JSONs, and update the evidence matrix
(`experiments/evidence_matrix_2026-12-21.json`, schema
`krino.evidence_matrix/1`) and `paper/evidence-index.md` §1a. Read-only audit;
no GPU or model execution.

## 2. RQ2 architecture scaling (321/322)

Verified:
- `results/rq2_arch_scaling.json` sha256 `926ac99fb16e5de5f9cb6ce768571761b1bf67151604451a71af047d03572bfe`;
  48 probe cells and 72 same-seed paired contrasts; K=8 cells have 36 items,
  K=32/64/128/256 and natural cells have 100 items; 3,000-item natural table
  dict present.
- `results/v2_exploratory/cells_v2archplan.json` sha256
  `0fec919d5c6df14da166eef8fd26e9236d76356219a274c52690bbb2b4218e39` matches
  `results/rq2_arch_scaling.json` `inputs.probe_export.sha256`.
- `cells_v2archplan_per_item_canonical.jsonl`: 4,288 rows, 48 cells, 100
  sample ids (the 36-item K=8 cells account for the row count); this committed
  per-item file was missing from the old matrix row.
- `cells_choice.json`: 40 cells all `ok`, rows sha `d1244b21...`, exploratory
  false; `cells_v2plan.json`: 48 cells all `ok`, rows sha `a8842812...`,
  exploratory true.
- `cells_choice_per_item_canonical.jsonl`: 4,000 rows, 40 cells.

Findings / corrected matrix claims:
- The merged report records input hashes for `probe_paired`
  (`7dcd0bd937c33f85724ec591737c880b0e44152137a16c0a59c2ddeeae31db9b`) and
  `latency_raw`
  (`c41b3d90acfedd8383b33e1e2609238f54d7103237e032dce3a5a363fb697573`), but the
  committed copies are `results/v2_exploratory/paired_v2archplan.json` sha256
  `d7aad3c1d7d3f9b95bbc476d513ded203e1fcb0547e76697b146a0d3ca1aa4c0` and
  `results/v2_exploratory/latency_raw.json` sha256
  `f81f20ef0bed2fade0066e95b63c8ecd621a68a1a18aa7ab4ec9b6a64d4521c6`. The
  latency object `v2arch` list is equal to merged
  `latency.path_C_latency_matrix_80ae69a`; paired committed file contains 48
  cells and 6 strata x 28 = 168 comparisons. The differing bytes versus the
  recorded host-input hashes are now a matrix threat; do not claim the committed
  bytes are the recorded source bytes.
- Raw per-item probe logs (48 cells) and natural-K predictions (8 arms x 3,000)
  are host-only per `source_artifacts`; the committed per-item JSONL is
  canonical-order only.
- K-grown noul/score cells use `build_k_item`, which appends option-pool
  distractors; these are distractor probes, not task-conditional scaling. This
  was a code-grounded caveat already in the matrix.

## 3. RQ3 position bias (317/317a/317b)

Verified:
- `results/position_bias/trained_gated_v3`: 32 gate JSONs (2 seeds x 4 readouts
  x K=8/32/64/256), all `cell_status` FAIL; `summary.tsv` has 32 rows and
  matches gate JSON accuracy/top1_flip/native_acc/slot_tv within 1e-3. All 32
  have `data.smoke: true`, `rows_sha256`
  `d1244b21de4ce93ef31d60be22d7f7b25677a7d61dd098d9360b6aee66bc445f`, and
  `_provenance.code_commit: unresolved`.
- `results/position_bias/hardgate_v3`: 24 gate JSONs (3 cells x 8 adapters), all
  verdict STOP and cell status FAIL; `summary.tsv` 24 rows matches; min
  `flip_ci_lo` is 0.110 > 0.10; all `smoke: true`, same rows sha.
  `summary.tsv` status `ok` is evaluation status, not gate PASS.
- `results/position_bias/trained_smoke_v3`: 16 gate JSONs all STOP/FAIL,
  `smoke: true`, rows sha
  `91e8dfd5becb2229402eca9d1c65c608d8c01861ee9f553ce8a64dcaa184ee4b`
  (different smoke rows from the gated V3 rows).
- Frozen `rbh_run` artifacts are present: `pb_small.json` (retained 7 arms STOP;
  K=8/32 FAIL; natural recorded as verdict key `6` = INSUFFICIENT by
  `position_bias_probe.py`; K=64 budget), `pb_k256.json` (n=40, all
  INSUFFICIENT), `pb_fp32.json` (n=50 INSUFFICIENT), `pb_k512hard.json` and
  `pb_big_k128_partial.json` (partial), `pb_basenull.partial.json` (base-head
  partial, no verdicts). `offline_jevbench_orders.json` has 33 cells with 2-3
  orders each, below the 12-order gate, diagnostic only.

Findings / corrected matrix claims:
- The old matrix row said `V2 gate FAIL` for the trained-arm hard-gate row.
  Those `trained_gated_v3`/`hardgate_v3` rows are V3-only artifacts, not
  V2-derived. Runtime manifest was `leakage_gate: UNVERIFIED` with
  `smoke: true`; posthoc V3-only leakage report digests are recorded in the V3
  manifest (`report_998` file `8661408b...`, report `b67f9e6a...`) but the
  report itself is not committed and was not re-verified by this audit.
  Leakage-only scope, generator terms/licences unconfirmed, 46% candidate-text
  overlap with training candidates, shared producer templates, 4-option easy
  distractors, n=100. No K=256 GO/STOP or arm-ranking claim.
- The old row conflated the frozen offline 2-3-order pilot with the full frozen
  battery; n=40 K=256 and partial base-head files are now explicit threats.

## 4. RQ3 LM-head readout (316/324)

Verified:
- Six SHA-256 values listed in `research/316` section 8 match committed bytes:
  `zeroshot_reranker.json` `339f8f92...`; `zeroshot_base_model.json`
  `ef805069...`; `ksweep_canonical.json` `ef3d1fe3...`;
  `ksweep_reverse.json` `902a9044...`; `ksweep_shuffle.json` `0f076751...`;
  `ksweep_panel2_cached.json` `0ac13077...`.
- `zeroshot_reranker.json`: 56 configs, all 231 rows; `zeroshot_base_model.json`:
  28 configs, all 231 rows. Spot checks: panel2 canonical plain retained
  110/231, native retained 112/231, base panel2 119/231, base native 82/231.
  `ksweep_canonical.json`: 65 cells (54 ok); reverse 25 ok; shuffle 35 ok;
  panel2_cached 11 cells (10 ok); limits 15 cells.
- Old matrix row omitted `ksweep_reverse`, `ksweep_shuffle`,
  `ksweep_panel2_cached`, `limits`, `validate_fp32`, `interaction`,
  `interaction_fp32`, and `inspect`; they are added to the row.
- The old row repeated the RQ1 default-yes caveat, which belongs to note 315
  base-model judgement, not this LM-head pilot; removed from the LM-head row
  (still present in the RQ1 row).
- Hygiene finding: committed LM-head JSON `_provenance` blocks retain a
  `device_name` hardware detail despite the 316 note saying only home paths
  were redacted to `<host>`. The value is not repeated here; flag for a
  hygiene follow-up if these files are mirrored publicly. No absolute host paths
  were added by this review.

## 5. Evidence-matrix updates

- Updated RQ2 architecture row with per-item canonical files, choice artifacts,
  full merged hash, internal source-hash discrepancy, host-only raw logs, and
  corrected threats.
- Updated RQ3 position-bias row with all committed raw JSONs/partials,
  verified 32/32 FAIL and 24/24 STOP/FAIL counts, correct V3 vs V2 lineage, and
  unverified runtime manifest/report caveats.
- Updated RQ3 LM-head row with all committed artifacts, verified hashes/counts,
  corrected caveats, and provenance-hygiene note.
- Updated the calibration-gate supporting row to `review/calibration-gate-b37afaa@e32ea9a`
  reflecting independently verified b37afaa R5/R9/R10 fixes and remaining R3/R7
  residuals.
- Regenerated `paper/evidence-index.md` §1a from the matrix JSON; preserved §1b
  archive snapshot.

## 6. Tests

- `ruff check tests/test_rq2_rq3_artifact_review.py` → exit 0.
- `python3 -m pytest tests/test_rq2_rq3_artifact_review.py tests/test_evidence_matrix_and_archive.py tests/test_experiment_index.py -q -rx` → 13 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2673 passed, 63 skipped, exit 0.

## 7. Limits

This review checks committed files, hashes, counts, and summary-to-cell
consistency; it does not re-run GPU models, recompute probe per-item metrics
from host-only logs, or re-verify the V3-only leakage report file. Exploratory
runs remain unblocked; no formal-ready claim is made.
