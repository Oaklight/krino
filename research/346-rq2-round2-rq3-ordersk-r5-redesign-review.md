# 346 — Independent review of RQ2 round-2 results, RQ3 matched order/cross-K evidence, and the R5 shared-rubric redesign candidate

Status: RQ2 round-2 and RQ3 order/cross-K effect estimates `已验证` from
committed and host-copy raw artifacts; R5 shared-rubric v1 candidate
`失败` (independent leakage verdict `FAIL`, no PASS); formal calibration,
900-step and P2 remain `阻塞`. Scope: CPU-only, read-only review; no GPU,
training, push, merge, peer-worktree edits, or source cleanup.

## 1. RQ2 round-2 order/length results (`4ba359c`)

Committed artifacts in `results/rq2_highk_20261221/` were verified from raw
compact per-item rows (`per_item_canonical.jsonl`, 6,563 rows) with the
independent script updated for the round-2 conditions:

- 70 cells: **64 `ok`**, 4 capacity refused, 2 budget; compact cells 64; all 64
  ok cells `exploratory=true`, `raw_smoke=true`, gate status FAIL. Manifest
  counts (70/64/4/2) match.
- All 64 ok-cell point accuracy, top-1 flip, canonical accuracy, and n_items
  match independent recomputation to `<1e-9`.
- **114/114 paired-battery contrasts** rebuilt from compact rows match
  `paired_battery.json`, including bootstrap CI endpoints (86
  `arm_within_condition`, 16 `length_lf4_minus_lf1`, 12
  `order_seed1_minus_seed0`; seed 0, 2,000 resamples). The new contrasts are
  correctly distinguished by the script (the earlier merged-branch bug that
  overwrote length pairs with order pairs is fixed).
- 28 paired-canonical cells and 122 comparisons still match 122/122.
- `runs.tsv`: 87 rows = 83 completed `rc=0` + 4 `RUNNING` K=304 jobs; the 4
  running rows match `manifest.round3_running.active_pids`. `trains.json`: 8
  records, all ok/smoke. No round-3 K=304 result is claimed (still running).
- Artifact hashes: cells `80935492...`, manifest `3cc3ca6d...`,
  paired_battery `9a98d4b3...`, paired_canonical `8c36d123...`, per_item
  `f84da3d7...`, runs `86c9fc1e...`, trains `5d094273...`.
- Research/328 §12 values checked against `paired_battery.json`: length lf4
  Tree K=256 flip +0.124 seed 44 and +0.068 seed 45, accuracy ranges, and
  order seed-1 deltas match the committed pairs. All remain EXPLORATORY.

## 2. RQ3 matched order / cross-K evaluation (`d58c551`)

Raw host-copy artifacts (`36` checkpoint arm directories; `180` prediction /
cross-K files) were verified independently from committed JSON:

- All 180 data-file SHA-256 values match each arm's `meta.json`; each arm has
  3,000 rows in each of four orders and 3,616 cross-K rows; 2,999 primary rows
  exclude one duplicate-option-text row.
- Independent recomputation from raw `predictions.<order>.jsonl` and
  `cross_k.jsonl` (per-arm order accuracy/TV/agreement, cross-K TV and
  accuracies; paired item means and 4,000-resample seed-0 bootstrap CIs;
  across-seed aggregate) matches committed
  `results/rq3_orders_k_analysis.json` (`0a754454...`) and
  `results/rq3_orders_k_paired.json` (`a3fca662...`) with **max abs difference
  0.0 and 0 mismatches**: 36 arms, 702 item contrasts, 234 across-seed rows.
- Cross-K n = 1,426 / 1,426 / **764** for `k_sub` 2/3/4. Research/334 writes
  "n ≈ 1,426/1,426/765"; this is a 1-item documentation typo (actual 764;
  1426+1426+764=3,616). Effect estimates and paired JSON use 764.
- Table values in research/334 (order-accuracy/TV/agreement and cross-K
  contrasts, 900 and 1,800 steps; budget deltas) match the paired JSON.
- Independent raw audit record:
  `experiments/rq3_orders_k_independent_audit_2026-12-22.json`.
- Scope reminder: V2-derived exploratory, uncalibrated; no formal/P2 claim.

## 3. R5 shared-rubric redesign candidate (v1)

The uncommitted peer candidate on the shared CPU host
(`r5_shared_rubric_v1`, builder sha `8e48b73f...`, build manifest sha
`83123282...`, role assignment sha `945b01a8...`) was copied read-only and
independently verified. Old four-role plans, gate PASS report, train and
model_selection artifacts remain untouched.

Structural verification (`已验证`):
- New calibration plan sha `6b92712b...` (12,970 rows / 30,984 records) and eval
  plan sha `9a078606...` (12,981 rows / 31,063 records) are subsets of the old
  calibration+eval union; 1,589 dropped rows are all score rows (783 old
  calibration, 806 old eval); 0 retained row content changes; group allocation
  exactly matches per-domain SHA-256 rank (`r5-shared-rubric-v1:`) ceil/floor
  split; train/model_selection plans and manifests are byte-identical copies.
- R5 scale counts are fixed on the candidate: calibration has 4 score scales
  (`L5-39107120257f`: 297, `L5-7fa5fdbe28ff`: 300, `L5-876dd7c086d7`: 290,
  `L5-e7e3f188b67b`: 300) and eval has the same 4 scales (297/300/290/294),
  all >=200 and all covered by calibration. No fit/apply ran.
- Manifests truthfully remain `leakage_gate: UNVERIFIED`, `gate_status:
  not_run`, `independent_leakage_report: null`; reviewer did not set PASS.

Independent leakage findings (`失败`; candidate NOT gate-ready):
1. **240 token-5-gram near-duplicate pairs >= 0.80** (max Jaccard 0.929)
   between calibration and eval, all in `game_strategy`, from two group pairs:
   `synthetic-game_strategy-0182|0198` (150 pairs) and `0192|0191` (90 pairs).
   They span choice, noul and score rows. The gate fails on any such pair.
2. **47 non-role choice option-text overlaps** between calibration and eval,
   all within the same domain (education 25, navigation 10, multi-agent 6,
   game 6); each repeated template option is a gate failure.
3. **Whole-domain family-heldout lost**: all four domain families appear in
   both calibration and eval (only groups are disjoint). The old verified PASS
   audit bound whole-domain separation; that property no longer holds.
4. Groups/ids/state_key/normalized-state overlaps are 0 and duplicate-option
   text ids within each role are 0; score-rubric text overlap (4 shared
   rubrics) is expected/exempt by the gate.

Independent audit record with exact hashes and findings:
`experiments/r5_shared_rubric_v1_independent_audit_2026-12-22.json`.

Peer follow-up note: a proposed v2 would exclude choice rows whose non-role
option texts occur in multiple groups. Independent re-check shows that alone
does not clear the near-duplicate gate: **175/240 pairs survive**, including
135 pure noul/score pairs (96 noul-noul, 20 noul-score, 16 score-noul, 3
score-score). The two near-duplicate group pairs must be merged/co-located or
one group of each pair dropped before a gate PASS is possible. The reviewer
reported this to the peer; no v2 artifacts existed at review time.

## 4. Commands / tests

- `python3 scripts/recompute_rq2_rq3_evidence.py --out experiments/rq2_rq3_raw_recompute_2026-12-21.json`
  → `all_verified: true`, exit 0.
- Independent host-copy RQ3 raw recomputation: 36 arms, 180 files, 702
  contrasts/234 rows, max abs diff 0.0, 0 mismatches.
- Independent R5 v1 audit: structural checks 0 mismatches; leakage findings
  240 near-dup pairs + 47 option overlaps; verdict FAIL/NOT PASS.
- `python3 -m pytest tests/test_rq2_rq3_raw_recompute.py tests/test_rq3_orders_k_independent_audit.py tests/test_r5_redesign_independent_audit.py -q -rx`
  (targeted file list is updated in the commit; final full-suite result is
  recorded in the commit/PR report).
