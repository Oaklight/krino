# 77 — Gold-only Decision baseline: eligible rows, gates and matched-budget design — 2026-12-18

**Status:** `已完成` for the converter, tests and the full-corpus audit on the CPU host. `未开始` for any training: no GPU job was launched, and no plan was built from the eligible rows. Branch `experiment/v3-gold-only`, local commits only. No pinned plan, canonical file, held-out file or P2 setting was changed.

Evidence: `research/77-gold-only/audit_out_exclude.json`, `audit_out_integer_levels.json`, `audit_arms_a.json`. Code: `data/gold_only.py`. Tests: `tests/test_gold_only.py`.

## 1. Eligible gold rows (CPU host, canonical v2 `c4c07861…`, 234,285 rows)

Provenance of the input: 219,019 gold, 15,266 execution, 0 teacher. 49,281 rows carry `teacher_probs`.

| score policy | eligible rows | choice | noul | score | gold / execution | with teacher_probs |
|---|---:|---:|---:|---:|---|---:|
| `exclude` (today, no unified-score extension) | **101,228** | 35,198 | 66,030 | 0 | 92,443 / 8,785 | 5,582 |
| `integer_levels` (after the P0 extension admits integer levels) | **118,750** | 35,198 | 66,030 | 17,522 | 109,965 / 8,785 | 8,365 |

Both counts exclude the protected populations in section 2. Train pool after a cluster-disjoint 5% dev carve: 96,281 (`exclude`) and 112,867 (`integer_levels`); dev 4,947 and 5,883. Fractional score rows (1,903) are excluded under both policies.

First-reason drops, `exclude` policy (sum with eligible = 234,285): abstention-unsafe 5,765; fractional score 1,903; score pending extension 27,383; protected cluster 48,539; non-train split 12,623; protected id 27,279; label conflict 23; duplicate content 9,542; teacher tier, malformed, unverifiable and invalid 0 (invalid-label hits exist only on withheld-gold rows already counted under abstention). Non-exclusive counts are in each audit file under `reasons_any`.

The directive's teacher-present subset is not a constraint: the converter keeps 101,228 rows without any teacher requirement, of which 5,582 happen to carry teacher probs. A 7,841-row teacher-present budget is infeasible under `exclude` (5,247 in the train pool) and feasible under `integer_levels` (7,879).

## 2. Gates

Order is cluster-first: a `(source, group)` cluster that touches a protected population is dropped whole before row-level dedup. Protected populations: `heldout_6400` (6,424 ids, 928 clusters, file `aeb3c43b…`), the abstention eval selection (11,262 ids, 1,744 clusters), all 58,708 non-train ids of the evaluation plan `6388641e…`, and exact normalised content of JevBench easy/hard/original, authored144, authored_holdout and dev_800. This is stricter than the pinned plan: note 74 found that `plan_a20k` puts 42% of its usable rows inside the abstention clusters, and this converter removes them. It is also why the pool is cluster-first rather than row-first.

Row gates: tier (teacher dropped, unclassifiable dropped), abstention-unsafe (`answerable=false`, withheld gold, `-abstain-` ids, abstain reasons), label validity via `provenance.may_drive_hard_label`, split `train`, duplicate id, duplicate normalised content, and conflicting labels on one content key (dropped whole). Every gate has a test that fails when the gate is disabled (mutation-checked for cluster, teacher, abstention, protected content, score policy and the token-match cap).

## 3. Score rows depend on P0

Score rows are held back by default (`score_pending_unified_extension`, 27,383 rows). `--score-policy integer_levels` admits the 17,522 integer-level rows that survive the gates. I did not coordinate with the `krino-p0-score` session: no message was sent, and that worktree has no commits yet. Which policy matches the unified-score contract is `未确认`. Fractional rows need the extension's own target and stay excluded.

## 4. Matched-budget design

Three arms, one seed, same rows, steps and (proxy) tokens:

| arm | rows | target | question it answers |
|---|---|---|---|
| `gold_only_all` | drawn from all eligible train-pool rows | one-hot gold | coverage without a teacher |
| `gold_only_teacher_rows` | drawn from the teacher-present subset | one-hot gold | the control for the next arm |
| `gold_teacher` | the identical rows | gold plus teacher soft target | what the teacher adds |

Measured at 7,000 rows, `integer_levels`, seed 42, 110 steps at 64 rows per step: type counts are identical in all arms (choice 3,703, noul 959, score 2,338), the proxy token totals are 1,108,339 vs 1,088,882 (ratio 1.018, characters/4 proxy; recount with the tokenizer on the GPU host before any launch), and the `gold_only_teacher_rows` and `gold_teacher` id hash is `892ac8aa…`. A rerun produced byte-identical id files and audit file. The matching draw uses length strata and a length cap; the first version, which matched type only, gave a 3.41 token ratio.

Candidate order is not drawn here. Realising an arm as a plan needs the plan builder's per-row permutation (`permute_options`, balanced gold slot) on the eligible ids. That step was not run (the eligible rows are mostly outside the pinned full plan), so no new plan hash exists. The teacher arm needs a soft-target loss in the trainer, which does not exist (`train_panel2_lora.py` is one-hot only). Any second teacher goes under `teacher_probs["drex"]`, never merged into `["jev"]`.

Independent development evaluation: the dev carve is cluster-disjoint from the train pool (asserted in the audit), is never trained on, and is separate from the official held-out set and JevBench.

## 5. Open items

1. Confirm the score policy with P0 before any score row is trained.
2. Build the arm plans (permute options, new plan hashes) and the teacher soft-target loss.
3. Recount tokens with the real tokenizer; the 1.018 ratio is a proxy.
4. Decide whether the evaluation-plan non-train ids should stay protected; it removes 27,279 rows by id.
5. Launch a GPU run only after 1 to 3, in the owner's partition, and label it exploratory next to the preregistered P2.
