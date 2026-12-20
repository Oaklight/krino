# 78 — Gold-only CE vs Jev soft-target KL vs hybrid: matched 0.6B arms — 2026-12-19

**Status:** `已完成` for the matched runs below (9 trainings, 0 failures) and their
evaluation. `已验证`: loss and plan-reading unit tests, including a mutation check that
fails when the teacher term is disabled. The conclusion is exploratory and
`未确认` beyond this recipe: one 0.6B model, 7.5k train rows, one epoch to three,
two seeds at one epoch, one seed at three.

**Scope limits that matter.**
- **V2-derived, exploratory.** Rows come from the pinned canonical V2 (`c4c07861…`). The
  owner gate that bars V2 and anything derived from it from V3 train, eval and export is
  untouched by this note, and nothing here may feed V3. No checkpoint or data was
  exported. Held-out ids and clusters, the abstention-eval selection, JevBench
  (easy/hard/original), `dev_800` and the authored sets are protected by id, cluster and
  exact content (gates from `data/gold_only.py`).
- **Teacher = saved Jev only** (`teacher_probs["jev"]`, jev-preview per owner, 2-decimal
  values). No Drex label was used as a training target, free or commercial, so this
  note says nothing about either Drex deployment as a teacher (see notes 76, 77).

## 1. Design

| Item | Value |
|---|---|
| Rows | 10,074 gold rows with a valid Jev vector that pass the gold-only gates (choice 5,616, noul 1,001, score 3,457; integer-level score only); one dropped for non-unique option text → 10,073 |
| Split | `build_judgement_plan.py --internal-split`, near-duplicate clusters from note 235, val fraction 0.25 → 7,554 train / 2,519 val (choice 1,402, noul 250, score 867), cluster-disjoint |
| Options | per-row permutation with the gold slot balanced across each stratum; teacher vector re-ordered to the presented order (matched by option text) |
| Backbone | `Qwen/Qwen3-Reranker-0.6B`, full fine-tune, fp32-master AdamW, lr 1e-5, wd 0.01, clip 1.0, batch 8 rows, max 4,096 row tokens, one process per arm |
| Readout | panel-2 vocabulary codes, one forward per row (shipped trainer, `train_panel2_lora.py`) |
| Arms | `gold`: shipped CE. `teacher`: KL(Jev ‖ model). `hybrid`: 0.5·CE + 0.5·KL |
| Matched | same plan (sha `ee1b612d…`), rows, split, tokenizer, option permutation, seed, steps, optimizer; arms differ only in `--target-mode`; the KL arm has the same forward/backward cost |
| Runs | 1 epoch (945 steps) × seeds 42, 43 × 3 arms; 3 epochs × seed 42 × 3 arms |

Code: `model/scripts/train_panel2_lora.py` (`--target-mode`, `--teacher-weight`,
`--dump-val-predictions`), `annotate_plan_teacher.py`, `build_teacher_arm_corpus.py`,
`eval_teacher_arms.py`. Artifacts: `results/teacher_arms/` (eval JSONs, corpus and plan
hashes, GPU/PID ledger lines, val-prediction hashes). Compute: about 23-24 min of
training per 1-epoch arm on one H100 (gold 1,454 s, teacher 1,386 s); 3-epoch arms are
three times the steps at the same per-step cost.

## 2. Results

Paired deltas are against the gold arm on identical validation rows (row bootstrap,
2,000 reps). Accuracy is argmax over the presented options.

**1 epoch (945 steps)**

| seed | arm | acc | NLL(gold) | ECE | Δacc vs gold [CI] | ΔNLL [CI] |
|---|---|---|---|---|---|---|
| 42 | gold | 0.285 | 1.321 | 0.065 | | |
| 42 | teacher | 0.459 | 1.228 | 0.135 | +0.174 [+0.144, +0.203] | −0.093 [−0.124, −0.062] |
| 42 | hybrid | 0.467 | 1.208 | 0.117 | +0.182 [+0.154, +0.209] | −0.113 [−0.145, −0.080] |
| 43 | gold | 0.360 | 1.287 | 0.070 | | |
| 43 | teacher | 0.475 | 1.157 | 0.072 | +0.115 [+0.088, +0.144] | −0.130 [−0.158, −0.101] |
| 43 | hybrid | 0.463 | 1.214 | 0.132 | +0.103 [+0.077, +0.128] | −0.072 [−0.104, −0.040] |

The gold arm is the unstable one: 0.285 vs 0.360 across seeds (7.5 pp), against 0.459 vs
0.475 for teacher. Seed 42's gold arm collapsed onto a slot shortcut (K=4 accuracy by gold
slot `[0.25, 0, 0.80, 0]`). One epoch of gold CE has not converged.

**3 epochs (seed 42, 2,835 steps)**

| arm | acc | NLL(gold) | ECE | choice acc | score acc | noul AUROC |
|---|---|---|---|---|---|---|
| gold | 0.483 | 1.496 | 0.259 | 0.504 | 0.386 | 0.583 |
| teacher | 0.534 | 1.151 | 0.135 | 0.534 | 0.475 | 0.678 |
| hybrid | 0.526 | 1.184 | 0.164 | 0.536 | 0.478 | 0.639 |

Paired vs gold at 3 epochs: teacher Δacc +0.051 [+0.029, +0.073], ΔNLL −0.345
[−0.403, −0.291]; choice Δacc +0.029 [−0.002, +0.061] (CI touches 0), score Δacc +0.089
[+0.047, +0.129]. Hybrid: +0.043 [+0.021, +0.066] overall; choice +0.031 [+0.004,
+0.061]; score +0.091 [+0.053, +0.129].

**What the 1-epoch gap was.** Gold CE at 3 epochs (0.483) already exceeds the 1-epoch
teacher arm (0.459), so most of the 1-epoch gap was sample efficiency. At the longer
budget the teacher gain shrinks to about +5 pp accuracy and stays large in NLL and
calibration (gold overfits: ECE 0.26, NLL 1.50, worse than at 1 epoch).

**noul is not evidence of learning at 1 epoch.** Validation noul is 73.6% yes. All six
1-epoch runs have noul AUROC 0.52-0.63 and balanced accuracy 0.49-0.51. Gold arms
predict "no" on 99-100% of rows; teacher arms predict "yes" on 97%, so their 0.72
accuracy is the majority rate. At 3 epochs the teacher arm's noul AUROC is 0.68 (gold
0.58), n=250 and one seed; treat as weak.

**Position bias.** Accuracy spread across the gold's slot (K=4) at 1 epoch, seed 42:
gold 0.80, teacher 0.42, hybrid 0.27; seed 43: 0.10, 0.24, 0.20. At 3 epochs: gold 0.12,
teacher 0.22, hybrid 0.08 (predicted-vs-gold slot TV 0.057, 0.117, 0.033). No arm is
consistently less position-biased; the 1-epoch gold collapse is the one clear case.

**Teacher fidelity is not quality.** `kl_teacher_to_model` is in `results/…/eval_*.json`;
it falls under teacher targets by construction.

## 3. Reading and decision

1. At **matched compute** and short budgets, soft Jev targets and the hybrid beat gold
   CE on accuracy and NLL, with the gold arm unstable. That signal is real in both
   seeds.
2. At **three epochs** the accuracy gap is about +5 pp (overall), the choice gap
   touches 0, and the lasting benefit is calibration and NLL. This is one seed.
3. All absolute accuracies (0.46-0.53) are far below Jev itself on these row types
   (about 0.8 in note 76), so every arm is under-trained. A conclusion about
   convergence quality needs a larger model or budget.
4. Hybrid and teacher-only are indistinguishable at this n; hybrid keeps a gold term and
   is the safer default under the gold-priority rule.
5. Route per task as follows until a larger run exists: choice and score may use the Jev
   soft target (hybrid); noul has no demonstrated signal in any arm, so keep gold
   one-hot and do not distill noul from this evidence.
6. **Stopped:** the noul arm-level comparison (no signal at 1 epoch). **Not run:** Drex
   as a training teacher (pilot: free Drex does not beat Jev, so no label query was
   justified), a 3-epoch second seed, larger backbones, JevBench evaluation.

## 4. Limitations

- Rows are those with saved Jev scores, a non-random fifth of V2; val comes from the same
  population (cluster-disjoint from train, not from JevBench).
- Score rows are integer-level only and the plan permutes score options, so ordinal
  structure is not used; score here means "pick the level slot".
- The 3-epoch grid is one seed; the 1-epoch seed spread (7.5 pp for gold) is larger than
  several of the deltas above.
- Val dumps are evaluated once at the end; no early-stopping or checkpoint selection was
  used.
- Gold labels for choice rows can disagree with a correct teacher on noisy benchmarks.

## Addendum: second seed at 3 epochs (seed 43)

Same plan, code archive and hyperparameters as the seed-42 3-epoch arms; GPUs 0/1/2, one arm each. Results in `results/teacher_arms/eval_ep3_s43.json`. Still V2-derived and exploratory.

| Seed | Arm | Acc | Δacc vs gold [95% CI] | ΔNLL | choice Δ | score Δ | noul AUROC |
|---|---|---|---|---|---|---|---|
| 42 | gold | 0.483 | | | | | 0.583 |
| 42 | teacher | 0.534 | +0.051 [+0.029, +0.073] | −0.345 | +0.029 | +0.089 | 0.678 |
| 42 | hybrid | 0.526 | +0.043 [+0.021, +0.066] | −0.311 | +0.031 | +0.091 | 0.639 |
| 43 | gold | 0.498 | | | | | 0.638 |
| 43 | teacher | 0.533 | +0.035 [+0.011, +0.058] | −0.203 | +0.017 (CI crosses 0) | +0.067 | 0.732 |
| 43 | hybrid | 0.536 | +0.038 [+0.016, +0.061] | −0.183 | +0.039 [+0.010, +0.066] | +0.045 | 0.716 |

- The direction replicates: both KL arms beat gold on accuracy and NLL on both seeds. Gold arm spread across seeds is 1.5 pp (was 7.5 pp at 1 epoch).
- Choice-only gain is small: hybrid's CI excludes 0 on seed 43 and on seed 42 (+0.031 [+0.004, +0.061]); teacher-only's CI crosses 0 on both seeds.
- Position stability (accuracy spread over the gold slot, K=4): gold 0.117/0.171, teacher 0.222/0.324, hybrid 0.083/0.094 (seed 42/43). Teacher-only is the most slot-dependent on both seeds (pred-vs-gold-slot TV 0.117/0.179 vs gold 0.057/0.085); hybrid is the most stable and lower than gold on both seeds. This revises the earlier "no consistent position-bias difference": at 3 epochs teacher-only shows more position bias, hybrid less. Two seeds, so treat as indicative.
- noul AUROC: teacher > hybrid > gold on both seeds (0.68/0.73, 0.64/0.72, 0.58/0.64), still weak (n=250).
- Routing consequence: prefer hybrid over teacher-only for choice and score. Whether noul should use the soft target is now plausible (AUROC), not settled.
- Not run: larger backbone/budget, JevBench evaluation, Drex as teacher. The same grid should be repeated on V3 once V2 is migrated.

### Step-count clarification

The trainer log line `steps 1..945 of 945, N epoch(s)` gives steps per epoch, not total steps. In `gold_s42_ep3` the log shows `epoch 1/2/3 step 945/945` and `metrics_rank0.jsonl` has 2840 lines (3 × 945 = 2835 optimizer steps plus 5 non-step lines). A 3-epoch run is therefore 2835 steps. The separate gold-only grid (different plan, LoRA, 2400 train / 1500 val rows) is a complementary replication, not the same population; its CE/KL/route paired comparison awaits row-level predictions.

### Cross-check of the gold-only CE/KL/route grid

The gold-only session's per-row dumps (LoRA, 3 epochs, seeds 42/43, 3,000 independent rows, plan sha256 `86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da`) were rescored here with `eval_teacher_arms.py` (a `q_type` alias was added in a scratch copy; the dumps stay on the GPU host). The scoring code is separate from theirs.

| Seed | Arm | Acc | NLL | ECE | Δacc vs CE [95% CI] | ΔNLL | choice Δacc |
|---|---|---|---|---|---|---|---|
| 42 | CE | 0.351 | 1.351 | 0.126 | | | |
| 42 | KL | 0.361 | 1.321 | 0.103 | +0.011 [−0.003, +0.025] | −0.030 | +0.022 [+0.005, +0.040] |
| 42 | route | 0.356 | 1.332 | 0.122 | +0.006 [−0.005, +0.016] | −0.019 | +0.008 [−0.006, +0.023] |
| 43 | CE | 0.348 | 1.361 | 0.135 | | | |
| 43 | KL | 0.359 | 1.327 | 0.109 | +0.011 [−0.003, +0.024] | −0.033 | +0.026 [+0.007, +0.043] |
| 43 | route | 0.356 | 1.343 | 0.131 | +0.008 [−0.001, +0.019] | −0.018 | +0.009 [−0.006, +0.023] |

This matches the gold-only session's reported deltas. Direction agrees with the full-FT grid above (KL ≥ CE on accuracy, NLL and ECE). The effect is smaller (+1.1 pp overall vs +3.5 to +5 pp), and route is not better than KL. noul AUROC is ≈0.5 for all six LoRA arms on these rows, so no noul claim can rest on this grid. The two grids differ in plan, adapter vs full-FT, lr and size, so they are replications, not pooled evidence.
