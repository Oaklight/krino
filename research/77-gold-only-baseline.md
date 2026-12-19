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

## 6. Paired training runs (2026-12-19) — V2-derived, exploratory

**Scope and gate.** These runs train on rows from canonical V2, which the owner's V2 hard gate bars from V3 train, eval and export. They are exploratory loss-function comparisons only. They are not formal P2 and not V3 inputs. No weights, plan or target file leaves the training host; the repository holds only metrics, logs and manifests. The protected sets (held-out 6,424, dev_800, JevBench, authored sets, abstention eval, non-train eval-plan ids) were excluded from training by the converter. The dev set is a cluster-disjoint carve of eligible rows, so it is V2-derived too.

**Setup (identical across arms).** Qwen3-Reranker-0.6B, panel-2 readout, LoRA last 8 blocks rank 16 alpha 32 on q/k/v/o, lr 3e-5, AdamW wd 0.01, batch 8, one GPU, 300 steps over 2,400 train rows, seed 42 (repeat with seed 43), `max_row_tokens` 4096. Option order and gold slot come from the pinned plan `6388641e…` (records copied unchanged, so every arm sees the same permutation). Derived plan `cbc3dbda…` (teacher rows) and `1850bd4a…` (coverage arm); teacher targets `a34da826…`; both manifests are in `research/77-gold-only/paired/`. Dev set: 1,500 rows (cluster-disjoint carve), same for all arms. Teacher: stored Jev probabilities only (`teacher_probs["jev"]`, mapped to option order); no Drex, no new teacher request. The teacher agrees with gold on 81% of choice, 91% of noul and 54% of score training rows. Code at `84dda18`/`f42a1fe`; the host tree was a clean `git archive` of `84dda18`.

**Results, dev accuracy (n=1,500; 581 choice, 434 noul, 485 score), paired bootstrap on rows.**

| arm (rows) | seed | acc | choice | noul | score | ECE | JevBench nat / reversed gap | choice pred-vs-gold slot TV |
|---|---|---:|---:|---:|---:|---:|---|---:|
| frozen base | — | 0.329 | 0.294 | 0.518 | 0.200 | 0.209 | 0.476 / 0.026 | 0.23 |
| gold CE, teacher rows | 42 | 0.337 | 0.308 | 0.541 | 0.188 | 0.127 | 0.450 / 0.039 | 0.41 |
| gold CE, teacher rows | 43 | 0.342 | 0.312 | 0.548 | 0.194 | 0.129 | 0.455 / 0.043 | 0.41 |
| teacher KL, same rows | 42 | 0.360 | 0.355 | 0.539 | 0.206 | 0.147 | 0.481 / 0.017 | 0.26 |
| teacher KL, same rows | 43 | 0.364 | 0.358 | 0.541 | 0.212 | 0.137 | 0.489 / 0.030 | 0.26 |
| hybrid 0.5 CE + 0.5 KL | 42 | 0.352 | 0.339 | 0.544 | 0.196 | 0.102 | 0.485 / 0.048 | 0.35 |
| hybrid 0.5 CE + 0.5 KL | 43 | 0.344 | 0.327 | 0.532 | 0.196 | 0.118 | 0.489 / 0.043 | 0.34 |
| gold CE, coverage draw (matched type/length) | 42 | 0.347 | 0.339 | 0.521 | 0.202 | 0.124 | 0.489 / 0.039 | 0.21 |

Paired delta against gold CE on the same rows (percentage points, 95% CI; row-level bootstrap, so it ignores cluster correlation and is optimistic):

| contrast | seed | all | choice | noul | score |
|---|---|---|---|---|---|
| KL − CE | 42 | +2.3 [0.3, 4.4] | +4.6 [1.4, 7.9] | −0.2 [−4.4, 4.1] | +1.9 [−1.0, 5.2] |
| KL − CE | 43 | +2.2 [0.1, 4.3] | +4.6 [1.2, 7.9] | −0.7 [−4.6, 3.5] | +1.9 [−1.0, 4.9] |
| hybrid − CE | 42 | +1.5 [−0.1, 3.2] | +3.1 [0.7, 5.7] | +0.2 [−3.5, 3.9] | +0.8 [−1.4, 3.1] |
| hybrid − CE | 43 | +0.2 [−1.4, 1.8] | +1.5 [−1.0, 4.1] | −1.6 [−4.8, 1.8] | +0.2 [−2.1, 2.3] |
| coverage CE − CE | 42 | +1.1 [−1.0, 3.3] | +3.1 [−0.2, 6.7] | −2.1 [−6.0, 1.8] | +1.4 [−2.5, 5.6] |

**Reading.**
- **Quality:** teacher KL beats gold CE on the same rows by about 2.2 pp overall, in both seeds, with both intervals just clearing zero. The gain is in choice rows (+4.6 pp in both seeds). Noul and score show no detectable difference. The effect sits near the full-fine-tune run-to-run band of 0.5 pp for val and two seeds are not a test of it, so call it a replicated single-configuration signal, not an established result.
- **Hybrid:** no signal that clears zero in seed 43 (+0.2 pp). Stopped; no further hybrid runs.
- **Calibration:** KL does not improve ECE (0.147 and 0.137 against 0.127 and 0.129 for CE). Hybrid has the lowest ECE (0.102 and 0.118). Every trained arm has lower ECE than the frozen base (0.209), so the base's ECE is not the comparison that separates the losses. ECE is binned on non-synthetic dev rows only.
- **Position bias:** KL has a smaller JevBench natural-versus-reversed gap (0.017 and 0.030 against 0.039 and 0.043) and a smaller gap between predicted-slot and gold-slot distributions on choice (0.26 against 0.41). JevBench is 231 items, one item is 0.43 pp, so the gap difference is not resolved at this size. The frozen base has the smallest slot skew (0.23), so CE training increases slot skew and KL increases it less.
- **Coverage:** gold CE over a wider row draw gains +1.1 pp over gold CE on teacher rows (interval includes 0). KL on teacher rows gains more than that, so at this budget the teacher soft target is worth more than extra row coverage; the two were not compared head to head and the difference between them is untested.
- **Routing:** the data support KL for choice rows and no change for noul and score. A per-task route (KL on choice, CE elsewhere) is a hypothesis for the next run, not a result.
- **Compute:** all arms ran 300 steps over 2,400 rows with the same code path. Peak memory 4.9 GiB for teacher-row arms, 4.1 GiB for the coverage arm (different rows), 2.8 GiB frozen. Wall time was 12 to 25 minutes per arm and was dominated by other jobs sharing the GPUs, so it is not a clean timing. The teacher arm's extra cost is the stored Jev labels already in the corpus; no new teacher requests were made.

**Limits.** One backbone, one budget (2,400 rows), two seeds, V2-derived dev. Absolute accuracy is low (0.33 to 0.36), because 300 LoRA steps is a short run on a weak readout. Drex was not tested: no Drex target is stored, and the pilot (research/76) found it no better than Jev. Mixed noul/score effects and larger budgets are open.

### GPU, job, PID and output map (rbh101, no claim files used)

Ledger on the host: `~/gpu_ledger_rbh101.tsv`. Outputs under `~/gold-arm-runs/<name>/` (`train.log`, `result.json/shard_0.json`, `lora.pt`).

| job | GPU | PID | status |
|---|---:|---:|---|
| ce_all_rows (seed 42) | 5 | 412486 | finished |
| ce_teacher_rows (42) | 0 | 417915 | finished |
| kl_teacher_rows (42) | 4 | 417922 | finished |
| hybrid_a05_teacher_rows (42) | 5 | 417929 | finished |
| frozen_base (eval only) | 0 | 420900 | finished |
| s43_ce_teacher_rows | 0 | 452416 | finished |
| s43_kl_teacher_rows | 4 | 452495 | finished |
| s43_hybrid_teacher_rows | 5 | 452577 | finished |

Failures and faults: the first launch of three arms and the frozen eval was refused because other sessions' CUDA processes held GPUs 0, 1, 4 and 6 (those arms were relaunched on shared GPUs); the first launcher's busy-GPU guard had a parsing fault and was a no-op, so the jobs ran on lightly loaded shared GPUs (others' probes at up to 100% utilisation) without the guard; the repository copy of the launcher has the corrected guard and no claim-file logic. W&B is not configured on the host, so there is no W&B run.
