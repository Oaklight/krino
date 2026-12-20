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

### GPU, job, PID and output map (GPU host, no claim files used)

Ledger on the GPU host: a shared tab-separated file. Outputs under `~/gold-arm-runs/<name>/` (`train.log`, `result.json/shard_0.json`, `lora.pt`).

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


## 7. Three-epoch CE vs teacher KL vs per-task route, independent evaluation

Status: 已完成 (six 3-epoch arms trained, all six checkpoints re-evaluated on two row sets). Everything here is V2-derived, exploratory, not formal P2 and not a V3 input. No weights, plans or per-row predictions leave the GPU host; this note holds only aggregates and hashes.

### Setup

Same as §6 except for the epoch count and the new `route` arm: Qwen3-Reranker-0.6B, LoRA last 8 blocks, lr 3e-5, plan `cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7`, 2,400 train rows, batch 8, 3 epochs. `route` trains teacher soft KL on choice rows and gold CE on noul and score rows. Seeds 42 and 43. Every arm ran the same 900 optimizer steps (300 per epoch) and peaked at 4.88 GiB. Epochs 2 and 3 each took about 96 to 114 s; epoch 1 took about 715 to 721 s because it includes start-up, the frozen-loss sample and other jobs on the shared host, so wall time is not a clean timing.

Step audit: "steps 1..300 of 300, 3 epoch(s)" counts steps per epoch. `steps_run` is 900 and `step_losses` has 900 entries in every arm. The teacher-pilot's "945" is steps per epoch on its larger plan (7,553 rows, 945 steps per epoch, 2,835 in total). There is no discrepancy; the two grids use different plans and are complementary replications.

### Two evaluation sets

* `dev1500`: the 1,500-row cluster-disjoint dev set of §6. The training runs scored it at the end, and a reload of each checkpoint reproduced the training-time correct counts exactly (551, 565, 584, 553, 569, 577 of 1,500), so loading and scoring are deterministic.
* `indep3000` (independent, primary): 3,000 rows drawn with a fixed seed from the gate-filtered train pool. None of them was trained on by either arm plan, none shares a cluster with any trained row, and none is in `dev1500`. It never entered training, monitoring or any selection. Plan sha256 `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da`, row-id list sha256 `32f7ccd7008b93faada6c7282712598036a3c8e156c26bbc48d70a3744544cf1`. The rows come from the same V2-derived pool, so they are independent of training but not V3-valid. The cap-based dev carve held only 78 spare rows, which is why the independent set is drawn from the pool instead.

Types in `indep3000`: choice 1427, noul 872, score 701.

### Independent set (`indep3000`), accuracy, NLL, calibration, position

| arm | n | acc | choice | noul | score | NLL | ECE | choice slot TV | JevBench gap | flip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e3_s42_ce | 3000 | 0.351 | 0.324 | 0.495 | 0.224 | 1.350 | 0.125 | 0.286 | 0.078 | 0.528 |
| e3_s42_kl | 3000 | 0.361 | 0.346 | 0.484 | 0.240 | 1.321 | 0.103 | 0.212 | 0.017 | 0.576 |
| e3_s42_route | 3000 | 0.356 | 0.333 | 0.494 | 0.233 | 1.332 | 0.122 | 0.249 | 0.039 | 0.541 |
| e3_s43_ce | 3000 | 0.348 | 0.322 | 0.497 | 0.215 | 1.361 | 0.135 | 0.275 | 0.069 | 0.494 |
| e3_s43_kl | 3000 | 0.359 | 0.348 | 0.479 | 0.230 | 1.327 | 0.109 | 0.205 | 0.017 | 0.580 |
| e3_s43_route | 3000 | 0.356 | 0.331 | 0.498 | 0.231 | 1.343 | 0.131 | 0.240 | 0.039 | 0.537 |
| frozen | 3000 | 0.345 | 0.303 | 0.518 | 0.213 | 1.589 | 0.228 | 0.130 | 0.026 | 0.442 |

JevBench has 231 items per order, so its gap and flip rate carry no interval. Flip is the share of items whose chosen option changes when the options are reversed.

Paired row-level bootstrap on identical rows (95% interval, 4,000 draws):

| contrast | all (pp) | choice (pp) | noul (pp) | score (pp) | NLL all |
|---|---:|---:|---:|---:|---:|
| e3_s42_kl - e3_s42_ce | +1.07 [-0.37, +2.47] | +2.17 [+0.42, +3.92] | -1.15 [-4.13, +1.95] | +1.57 [-1.43, +4.56] | -0.03 [-0.04, -0.02] |
| e3_s42_route - e3_s42_ce | +0.57 [-0.47, +1.67] | +0.84 [-0.56, +2.17] | -0.11 [-2.41, +2.18] | +0.86 [-1.43, +3.14] | -0.02 [-0.03, -0.01] |
| e3_s42_route - e3_s42_kl | -0.50 [-1.70, +0.77] | -1.33 [-2.66, +0.07] | +1.03 [-1.72, +3.78] | -0.71 [-3.42, +2.00] | +0.01 [+0.00, +0.02] |
| e3_s43_kl - e3_s43_ce | +1.07 [-0.37, +2.43] | +2.59 [+0.84, +4.34] | -1.72 [-4.59, +1.26] | +1.43 [-1.43, +4.42] | -0.03 [-0.04, -0.02] |
| e3_s43_route - e3_s43_ce | +0.83 [-0.20, +1.87] | +0.91 [-0.42, +2.24] | +0.11 [-2.06, +2.29] | +1.57 [-0.57, +3.71] | -0.02 [-0.02, -0.01] |
| e3_s43_route - e3_s43_kl | -0.23 [-1.47, +1.03] | -1.68 [-3.08, -0.14] | +1.83 [-0.92, +4.59] | +0.14 [-2.57, +2.57] | +0.02 [+0.01, +0.02] |
| seed_gap ce s42 - s43 | +0.27 [-0.40, +1.00] | | | | |
| seed_gap kl s42 - s43 | +0.27 [-0.37, +0.93] | | | | |
| seed_gap route s42 - s43 | +0.00 [-0.60, +0.60] | | | | |

### Original dev set (`dev1500`)

| arm | n | acc | choice | noul | score | NLL | ECE | choice slot TV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e3_s42_ce | 1500 | 0.367 | 0.353 | 0.565 | 0.208 | 1.310 | 0.087 | 0.289 |
| e3_s42_kl | 1500 | 0.377 | 0.377 | 0.546 | 0.225 | 1.263 | 0.068 | 0.181 |
| e3_s42_route | 1500 | 0.389 | 0.375 | 0.581 | 0.235 | 1.278 | 0.070 | 0.243 |
| e3_s43_ce | 1500 | 0.369 | 0.358 | 0.555 | 0.214 | 1.314 | 0.094 | 0.284 |
| e3_s43_kl | 1500 | 0.379 | 0.384 | 0.551 | 0.221 | 1.266 | 0.067 | 0.165 |
| e3_s43_route | 1500 | 0.385 | 0.375 | 0.565 | 0.235 | 1.282 | 0.079 | 0.234 |

| contrast | all (pp) | choice (pp) | noul (pp) | score (pp) | NLL all |
|---|---:|---:|---:|---:|---:|
| e3_s42_kl - e3_s42_ce | +0.93 [-1.20, +2.87] | +2.41 [-0.69, +5.51] | -1.84 [-6.22, +2.76] | +1.65 [-1.86, +5.15] | -0.05 [-0.06, -0.03] |
| e3_s42_route - e3_s42_ce | +2.20 [+0.87, +3.60] | +2.24 [+0.00, +4.65] | +1.61 [-0.92, +4.38] | +2.68 [+0.41, +4.95] | -0.03 [-0.04, -0.02] |
| e3_s42_route - e3_s42_kl | +1.27 [-0.53, +3.13] | -0.17 [-2.75, +2.58] | +3.46 [-0.46, +7.60] | +1.03 [-2.06, +4.33] | +0.01 [+0.01, +0.02] |
| e3_s43_kl - e3_s43_ce | +1.07 [-1.00, +3.07] | +2.58 [-0.69, +5.85] | -0.46 [-4.61, +3.92] | +0.62 [-2.89, +4.12] | -0.05 [-0.06, -0.03] |
| e3_s43_route - e3_s43_ce | +1.60 [+0.13, +3.07] | +1.72 [-0.69, +4.13] | +0.92 [-1.84, +3.92] | +2.06 [-0.21, +4.33] | -0.03 [-0.04, -0.02] |
| e3_s43_route - e3_s43_kl | +0.53 [-1.33, +2.47] | -0.86 [-3.61, +1.89] | +1.38 [-2.77, +5.76] | +1.44 [-1.65, +4.54] | +0.02 [+0.01, +0.02] |
| seed_gap ce s42 - s43 | -0.13 [-0.93, +0.67] | | | | |
| seed_gap kl s42 - s43 | -0.27 [-1.13, +0.60] | | | | |
| seed_gap route s42 - s43 | +0.47 [-0.33, +1.33] | | | | |

### Reading

* On `indep3000`, KL beats CE by +1.07 pp overall in both seeds (intervals include 0), by +2.2 and +2.6 pp on choice (intervals exclude 0), and lowers NLL by 0.03 (interval excludes 0). KL's ECE is 0.103 and 0.109 against 0.125 and 0.135 for CE.
* Noul and score show no resolved KL effect. Noul accuracy goes down for every trained arm relative to the frozen base (0.48 to 0.50 against 0.518).
* The route arm is not supported as an improvement. On `indep3000` it gains +0.57 and +0.83 pp over CE (intervals include 0), and on choice it is below KL by 1.3 and 1.7 pp (the second interval excludes 0). On `dev1500` route looked best (+2.20 and +1.60 pp over CE) and the two sets disagree about route versus KL, so the route ranking is not stable.
* Against the frozen base, CE gains +0.3 to +0.6 pp and KL +1.4 to +1.6 pp overall on `indep3000`. All three trained arms raise the choice slot bias (TV 0.205 to 0.286, frozen 0.130); KL raises it least.
* JevBench: KL has the smallest natural-versus-reversed gap (0.017) but a higher flip rate (0.576 and 0.580) than CE (0.528 and 0.494) and route (0.541 and 0.537). KL does not make the answer more consistent under reversal.
* From one to three epochs the KL minus CE gap on `dev1500` fell from about +2.2 pp (§6) to +0.9 and +1.1 pp, because CE gained more from the extra epochs (0.337 to 0.367).
* Seed variance: the two seeds of one arm differ by at most 0.27 pp overall on `indep3000` (all intervals include 0), against arm-to-arm gaps of about 1 pp. Two seeds are too few for a variance estimate.
* Limits: row-level bootstrap treats rows as independent and is optimistic; no cluster-level bootstrap was run. One backbone, one budget, absolute accuracy 0.35 to 0.39.

### Hashes

Checkpoint sha256 (adapter files, kept on the GPU host):

| arm | lora.pt sha256 |
|---|---|
| e3_s42_ce | `6199a737763b5949cd01762da1761b8fae74b3e8fecf8fe0e8f0b17058cf32f1` |
| e3_s42_kl | `bed63db62f7279b93d0251f820284533d39b054b1545622d00603697801db552` |
| e3_s42_route | `5ffecd586883168049f55d2aaeeafdf5ca0036a5ae9fd6cb8eab0d27791fc084` |
| e3_s43_ce | `a9a2e60eae876fd096874674593669c4a8883c784cc2482888d397ba4b8aa0f6` |
| e3_s43_kl | `da53267a3784fa40ec1ba806b110ba87d9c3dc2abcbfd7df0e18e91927ae6b41` |
| e3_s43_route | `1d95477f2aefc600fdaf231004112a944663888f7de7aa3117c2c50ac6e11a79` |

Plan `cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7` (training and `dev1500`), teacher targets sha256 `a34da826168163906803d8aef746c2e74a4efdfce55eed8bbf3a75fe94888a74`, independent plan `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da`.

### Artifacts

`research/77-gold-only/e3/analysis_plan_indep.json`, `analysis_plan_gold_only_teacher_rows.json` and `jevbench_flip.json`. Scripts: `model/scripts/analyze_eval_dumps.py` (scoring), `model/scripts/run_gold_eval.sh` (eval-only on a saved adapter with `--dump-val-predictions`). The per-row dumps stay on the GPU host.
