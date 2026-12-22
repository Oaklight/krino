# 339 — Independent verification of clean V3 source bytes and family-heldout candidate

Status: source-byte and family-separation verification `已完成`; candidate is
`未验收` / not gate-ready; formal calibration/900-step/P2 remain `阻塞`.
Scope: CPU-only, read-only audit on the shared CPU host (no GPU, training,
push, merge, or peer-worktree edits). Peer commit audited:
`4f3919b35e88b6a51cd09be458640f1019b7f63a` on
`experiment/contract-eval-wiring`; peer evidence artifact sha256
`ee250c42d389d83f3df2ec7e50b208af80214cc57d96d49c350e3a7fa4fbd2bf`.
Machine-readable result updated in
`experiments/calibration_split_provenance_2026-12-21.json`.

## 1. Source bytes and rebuild independently verified

On the shared CPU host (read-only streaming; no source rows copied into the
repository):
- Clean V3 artifact `krino-canonical-v3-clean.jsonl`: **120,801,184 bytes**,
  sha256 `a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf`,
  62,421 rows. Matches build manifest (`canonical_v3_build.json`, sha256
  `5e1696c1e6254ba81d54cfe945b35c3d20e627a4df48cf907af17a63031f20ef`).
- Frozen canonical V2 input `krino-canonical-234285.jsonl`: **520,309,688 bytes**,
  sha256 `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5`,
  234,285 rows (matches build manifest `input`).
- Denylist manifest `benchmark_family_denylist.json`: sha256
  `e9a9df6bdd395d290def8f72ce1aacc5b12d28e56019f8c5bb5e733b5b6af7d7` (matches
  build manifest pin and repository commit `2cbc0c2` copy).
- Independent streaming filter from the frozen V2 input using the allowed
  synthetic domains and row rules selected **62,421 rows**, produced the exact
  same sha256 `a27205b9...`, and was byte-identical line-for-line to the clean
  artifact (0 mismatches, 0 trailing bytes). The clean file is exactly the
  denylist-allowed subset, not a post-hoc edit.

## 2. Family separation independently recomputed

Clean V3 (original split): 62,421 unique ids (0 duplicate ids; 0
`answerable=false`; provenance all `gold`; tasks choice 17,693 / noul 35,776 /
score 8,952).
- Original split label counts: train 62,348 / test 73.
- 1,792 groups across 9 domains. **61 groups straddle train/test**, covering
  2,127 rows; **all 73 test rows** lie in straddling groups; **all 9 domains**
  straddle.
- Normalized-state (lowercase + whitespace collapse) cross-split duplicates:
  **71 keys / 999 rows**; all 73 test rows have a normalized-state match in
  train. Exact-state duplicates are also 71 keys / 999 rows.
- Therefore the original clean-V3 per-row split is **not family-separated** and
  must not be used as a calibration split.

Proposed whole-domain family-heldout candidate independently recomputed:
| split | domains | rows | groups | choice | noul | score | normalized states |
|---|---|---:|---:|---:|---:|---:|---:|
| calibration | education_assessment, game_strategy | 13,611 | 392 | 3,870 | 7,784 | 1,957 | 1,174 |
| eval | multi_agent_coordination, navigation_planning | 13,929 | 400 | 3,929 | 8,000 | 2,000 | 1,199 |
| train | product_categorization, resource_management, safety_moderation, sequential_action, spatial_reasoning | 34,881 | 1,000 | 9,894 | 19,992 | 4,995 | 2,992 |

- Counts match peer audit exactly; totals sum to 62,421 rows, 1,792 groups,
  choice 17,693 / noul 35,776 / score 8,952, normalized states 5,365 (union
  equals sum, so disjoint).
- Cross-split groups: **0**; cross-split domains: **0**; cross-split exact-state
  or normalized-state overlaps: **0** (`calibration|eval=0`,
  `train|calibration=0`, `train|eval=0`).
- Preliminary raw-row option check: choice criteria descriptions have 0
  cross-split overlap. Noul `augmented_options` descriptions have 37 shared raw
  descriptions across each pair; whether those become plan option texts depends
  on materialization, so the full gate option-overlap check is still required.

## 3. Provenance / manifest / leakage PASS requirements still missing

The candidate is **not gate-ready**:
1. No contract plan files exist for calibration/eval/train/model_selection;
   rows still carry original `train`/`test` split labels and canonical corpus
   format, not plan rows with `split`/`internal_split` in
   `calibration|eval|train|model_selection` and prefix/suffix/option_index.
2. No calibration manifest with literal `leakage_gate: "PASS"` bound via
   `plan_sha256`/`rows_sha256`/`sha256` to the calibration plan bytes.
3. No committed independent leakage report file with matching `report_sha256`;
   full gate checks (token-5-gram/char-5/sequence near-duplicates, choice
   option-text overlap, cross-role eval|train) have not been run on materialized
   plans. A full near-dup scan of the raw 62k states was not completed in this
   audit; it is required before PASS.
4. No explicit `model_selection` role or `operator_attested_absent` declaration;
   the operator-held `KRINO_CALIBRATION_PROVENANCE_KEY` is not part of split
   provenance and must be set for post-calibration HMAC.
5. Required prereg coverage (three tasks in calibration and eval/test, score
   scale >=200 per rubric) appears satisfied by counts but must be verified on
   materialized plans by the gate.

V2 source plans were not re-read from bytes in this pass; the current V2
refusal report remains the V2 evidence and V2 stays quarantined/FAIL.

## 4. Commands / evidence

- Independent remote streaming audit on the shared CPU host (read-only):
  source hash/bytes, denylist filter hash/line equality, family/group/domain
  straddles, normalized/exact state overlaps, candidate assignment counts and
  cross-split overlaps → all matched the recorded values above.
- `ruff check tests/test_calibration_split_provenance_audit.py` → All checks passed, exit 0.
- `python3 -m pytest tests/test_calibration_split_provenance_audit.py -q -rx` → 5 passed, exit 0.
- Combined audit/matrix tests → 18 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2678 passed, 63 skipped, exit 0.
