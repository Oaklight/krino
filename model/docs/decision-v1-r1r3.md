# decision-v1 R1-R3 controlled matrix

Engineering for four controlled arms on the single-forward joint decision model
(`model/docs/decision-v1.md`). Status: **code, tests, a functional smoke and an
H100 latency benchmark exist. No comparative accuracy has been run or may be
claimed yet**: scored comparison is gated on a verified clean-heldout whitelist
(see "Evaluation gate").

The labels here are this matrix's own. They are not the R0-R3 of the "Experiment
plan" in `decision-v1.md` (which sweeps readout, then loss, then abstention).

## Arms

| Arm | Backbone | Candidate head | Loss | Isolates |
|---|---|---|---|---|
| `r1` | frozen Qwen3-0.6B-Base | `Linear(H, 1)` on the candidate's own `[CEND]` state | hard CE | baseline |
| `r2` | frozen | joint MLP over `[CEND]`, `[DECIDE]`, their product (global context) | hard CE | head |
| `r3` | frozen + LoRA (last 8 blocks, q/k/v/o, r16, a32) | same as `r2` | hard CE | LoRA |
| `r2_kl` | frozen | same as `r2` | `KL(teacher ‖ model)` | loss |

Checkpoint is `Qwen/Qwen3-0.6B-Base` (the unsuffixed `Qwen/Qwen3-0.6B` that
`joint_decision_model.DEFAULT_BACKBONE` points at is the post-trained model).
LoRA settings match Track A2's `0.6B` recipe so the two lines stay comparable.

Decisions made here, each recorded in `config.json` and open to review:

* **Marker rows train in every arm.** `[CEND]` and `[DECIDE]` are new tokens
  whose rows are not pretrained. `MarkerEmbedding` makes only those two rows
  trainable (2,048 parameters), so "frozen" means the 28-layer stack and the
  existing vocabulary are frozen. This needs backward through the backbone.
  `train_markers: false` in the config switches it off for an ablation.
* **R1 reads the candidate state only.** The v0 doc sketches the linear row as
  `Linear(3H, 1)` over `[CEND, DECIDE, product]`; that already contains global
  context and would blur the R1 vs R2 contrast. R1 here is `Linear(H, 1)`.
* **No abstention head.** There is no labeled abstain data for decision-v1.
* **Heads run in float32** over states gathered from a bf16 backbone. The v0
  model casts heads to the backbone dtype.
* **Bare backbone.** `AutoModel` (no LM head), reading `last_hidden_state`. The
  v0 path builds `[B, L, vocab]` logits and stores all hidden states; see the
  benchmark below for what that costs.
* **KL vs soft CE.** `soft_kl_loss` has the same gradient as
  `soft_distribution_loss` (they differ by the teacher entropy, a constant).
  The `r2_kl` arm therefore tests *teacher targets vs gold targets*, not KL vs
  CE as a functional form. Teacher probabilities are used as given; per the v0
  doc, Jev/Drex scores are not calibrated, so a real teacher needs a
  calibration decision before this arm means anything.

## What is held fixed across arms

One pinned split (`data/decision_v1_split.py`: stable id-hash split, manifest
with id digests and source file sha256, overlap check on ids and normalised
content), one row order (a function of rows, steps, batch size and seed only;
checked identical across arms in the smoke), the same seed, steps, batch size,
learning rates, `max_length`, and one evaluation routine. Head init depends on
`(seed, head type)`, so `r2`, `r3`, `r2_kl` start from identical heads (their
step-0 loss matched exactly in the smoke: 1.0658).

Evaluation is against the hard gold for every arm and reports accuracy,
chance-corrected accuracy, NLL, ECE (10 bins), and order checks: each item is
rescored with candidates reversed and with a seeded shuffle, probabilities are
mapped back, and argmax-flip rate and total-variation shift are reported. Every
batch, in training and evaluation, asserts that candidate positions are strictly
increasing `[CEND]` tokens followed by `[DECIDE]`.

Each arm writes `config.json`, `train_log.jsonl` (per-step loss, grad norm, row
ids), `checkpoint.pt` (trainable tensors only, with a sha256 in `result.json`)
and `result.json` (metrics, gate, data manifest, git head and dirty flag, library
versions, backbone commit hash).

## Evaluation gate

`gate_eval_data` allows scored evaluation only for (a) the synthetic fixture
(ids start with `fx-`; never comparative) or (b) an eval set restricted to a
clean whitelist, with every val id inside it and no train id inside it.

The whitelist adapter reads `krino-clean-eval-whitelist/v1` files (plain or
`.json.gz`) from the leakage review (`8a9471a`, `research/74-*`). The loader
refuses a file unless: the decompressed-bytes sha256 equals the pin passed on the
command line; a set name is given and exists; ids are unique; `clean_rows`
equals the id count; and `clean_ids_sha256` (sha256 of the sorted ids joined by
newlines) matches. Verified independently on both committed files: the
decompressed digests equal the evidence file's (`87abb093…` row, `f182424a…`
cluster-disjoint), all 37 sets in each file pass the checks above, and every
cluster-disjoint set is a subset of its row set. The `.gz` container hashes are
different (`c86105a5…`, `f4e03bc8…`); pin the decompressed digest.

What a verified file buys, and nothing more:

* Scope label `exploratory_clean_subset`. Arms may be compared **inside that one
  population**; `result.json` and the summary table carry the label, the set
  name, the row count and the cluster-disjoint flag. It is not a formal P2 result
  and does not replace a pre-registered population.
* "Clean" means no overlap found by the review's two methods against the two
  *active plans* (`plan_a20k`, evaluation-plan train). It does not cover
  pretraining overlap, and the review says so. The statement holds for this
  matrix only if the training pool is drawn from those plans; the runner cannot
  check that, so the training file's provenance must be recorded by whoever
  builds it.
* **Pool scope (confirmed by the leakage review).** "Clean" covers exactly two
  sets: `plan_a20k` (plan sha256 `e191cd4c…`, 19,392 usable rows) and the
  evaluation-plan train usable rows (plan sha256 `6388641e…`, 69,644 rows), over
  canonical v2 `c4c07861…`. It does not extend to the wider non-heldout canonical
  pool: 37 of 144 `authored144` ids are pool members, `dev_800` is carved from
  canonical train rows, JevBench has one borderline item
  (`hard-opus-c-long_policy-05`, adjudication L19 unsigned), and both plans break
  the abstention exclusion contract. Which pool R1-R3 trains on is the owner's
  call and is not decided. A pool outside those two plans needs
  `scripts/leakage_independent_check.py recheck` with that pool as the training
  set before any clean label is used. The review will not edit these files in
  place; a change ships as new files with new digests.
* The row whitelist is not cluster-disjoint from training
  (`cluster_disjoint_from_training: false`); the cluster-disjoint one is.
  `--require-cluster-disjoint` refuses the former. The source run's gate verdict
  was `FAIL` on the full sets, which is why only subsets are offered; it is
  copied into the gate record.
* A bare id list (the earlier assumed format) still loads but is
  `unverified_id_list`: scored numbers, no comparison.
* Eval rows come from a separate pinned eval file. Rows the whitelist drops are
  neither evaluated nor trained on, and the training pool may not share any id
  with the whole eval file.

Coverage reported by the review (rows kept of rows in the set), usable for
planning: `jevbench_public_231` 231/231 and `authored_holdout_255` 255/255 in
both variants; `dev_800` 751/828 in both; `heldout_6400` 5,482/6,424;
`abstention_eval_11262` 723 (row) and only 454 (cluster-disjoint) of 11,262;
`evalplan_val_nonsynthetic` 6,532 (row) and 1,267 (cluster-disjoint) of 9,923.
Abstention at 454 rows is too small for the abstention comparison this matrix
does not run anyway (no abstention head).

## Run

```bash
# functional smoke on a GPU host: synthetic fixture, a few steps, not evidence
python -m model.scripts.run_joint_r1r3 --fixture 96 --steps 4 --batch-size 8 --out-root OUT
python -m model.scripts.summarize_joint_r1r3 OUT
# latency / throughput / memory (single GPU)
python -m model.scripts.bench_joint_r1r3_gpu --output OUT.json
```

Real data: build the pool and eval file on the CPU host, then pass them pinned.

```bash
# CPU host, stdlib only: converts, filters and writes train.jsonl, eval.jsonl, build_manifest.json
python -m model.scripts.build_decision_v1_real --corpus C --corpus-sha256 SHA --plan P --plan-sha256 SHA \
    --xcheck-plan X --xcheck-plan-sha256 SHA --whitelist W.json.gz --whitelist-sha256 SHA \
    --whitelist-set evalplan_val_nonsynthetic --out-dir NEW_DIR --require-teacher
# GPU host, one GPU
python -m model.scripts.run_joint_r1r3 --arms r1 r2 r2_kl r3 --steps 600 --lr-head 1e-4 --lr-marker 1e-4 \
    --seed 42 --out-root OUT --data-jsonl NEW_DIR/train.jsonl --data-sha256 SHA \
    --eval-jsonl NEW_DIR/eval.jsonl --eval-sha256 SHA --clean-whitelist W.json.gz \
    --whitelist-sha256 SHA --whitelist-set evalplan_val_nonsynthetic
python -m model.scripts.summarize_joint_r1r3 OUT [W_CD.json.gz SHA evalplan_val_nonsynthetic]
```

## Exploratory pool (real data)

Scope, agreed with the leakage review: the training pool is the **usable rows of
`plan_a20k` only**, and the eval set is the row whitelist's
`evalplan_val_nonsynthetic`. Nothing here speaks about the wider canonical pool,
JevBench, the authored holdout or the abstention instrument (none were run), and
nothing here is a formal P2 result.

Conversion (`data/decision_v1_convert.py`, one rule per type, no fallbacks):

* `choice` -> candidates are `question.criteria` values in file order, gold is the
  key named by `label`. `noul` -> candidates `["yes", "no"]`; `typed_decisions`
  stores its label as the string `"true"`/`"false"`, which is accepted exactly.
* `score` rows are not converted (an ordinal level is not a choice among
  candidates, and its metric differs). 3,570 of 19,392 pool rows.
* Context is `state` then `instructions`; the collator left-truncates, so the
  question survives truncation.
* Teacher: the recorded `teacher_probs["jev"]`, kept only if its keys equal the
  option keys, every value is finite and >= 0, and the sum is within 0.005 of 1.
  A missing or malformed vector is never filled from the gold.
* Items with duplicate candidate texts are dropped (12 train, 7 eval).

The pool needs a teacher on every row so all four arms train on identical rows
(r2_kl cannot train without one). That keeps 7,841 of the 15,810 convertible rows
(4,663 choice, 3,178 noul). Rows with no recorded teacher (7,969: `synthetic`
4,713, `apigen_*` 2,526, `typed_decisions` 730) are excluded, so this pool is
benchmark-source rows, not the plan's mixture: 44 `synthetic` rows survive. A
conclusion drawn here does not carry to the synthetic and apigen share of the plan.
Teacher quality: the teacher's argmax equals gold on 78.4% of choice rows (3,656
of 4,663) and 83.5% of noul rows (2,655 of 3,178). It is a recorded Jev output,
not a gold copy, and is wrong about one row in five. Training on it (r2_kl)
therefore also trains on its errors; the KL arm tests exactly that.

Pins (CPU host copies match the audit's pins): canonical v2 `c4c07861…`,
`plan_a20k` `e191cd4c…`, evaluation plan `6388641e…`, whitelist (decompressed)
`87abb093…`, cluster-disjoint whitelist `f182424a…`. Built outputs:
`train.jsonl` sha256 `b003cc84b5b8f3fc12b0528991059b83f2bc303abc81d7c5a6ca2d4651ba988c`
(7,841 rows), `eval.jsonl` sha256 `8a24c1ecdddc2924f5b887ddbd2dc92760bd6557d631086ca752661c4ec31854`
(5,667 rows: 3,285 choice, 2,382 noul; 858 score rows and 7 duplicate-candidate
rows not converted). The builder asserts that no eval id is in the plan pool or in
the evaluation plan's train usable rows (69,644), and both counts are 0.
Further filter at run time: items whose candidates leave under 128 of the 1,024
tokens for context are dropped identically for every arm (train 26, eval 16);
376 kept train rows and 17 eval rows still have context truncated.

Two data observations: the pool contains at least one pair of rows with identical
content under different ids (the in-pool integrity check trips on 4 of 5 salts
tried; the pilot used a salt that passes); and 865 whitelisted ids are not in the
eval file (score rows and the filters above).

## Evidence so far

Tests: the targeted run of `tests/test_joint_r1r3.py` (CPU, stub backbone),
`tests/test_decision_v1_convert.py` (28, torch-free: converter, builder, position
prior) and the 43 existing decision-v1 tests gives 100 passed. The converter and
builder guards were mutation-checked, 8 of 8 caught (teacher vector order, noul
index, duplicate candidates, teacher sum check, malformed teacher, eval-overlap
check, split filter, input pin). Checks that each guard fails when disabled (mutation
run): marker rows ignored, alignment check off, permutation keeping the old gold
index, gate trusting the fixture, whitelist-leak check off, frozen backbone left
trainable. One mutation survived by design: the second padding mask in
`soft_kl_loss` is redundant (padded teacher entries are zero).

Smoke (real Qwen3-0.6B-Base, bf16, one H100, fixture of 96 items, 4 steps per
arm): all four arms train, checkpoint and evaluate; trainable parameters r1
3,073, r2/r2_kl 3,149,825, r3 4,460,545. Accuracy and loss from 4 steps on
synthetic data mean nothing and are not tabulated.

H100 NVL, bf16, synthetic token tensors, 30 reps after 5 warmup, CUDA events;
`model/experiments/joint_r1r3_h100_latency.json` holds the full grid (75 cells
per variant, every call verified to run the backbone exactly once):

| Variant | B=1, L=2048, N=4: p50 ms | B=32, N=8, L=2048: items/s | B=1 act. GiB | B=32 act. GiB |
|---|---|---|---|---|
| frozen_linear (r1) | 19.7 | 65.6 | 0.27 | 8.63 |
| frozen_joint (r2, r2_kl) | 19.9 | 65.4 | 0.27 | 8.63 |
| lora_joint (r3, unmerged) | 22.7 | 60.6 | 0.27 | 8.63 |
| lora_merged (r3 after merge) | 20.0 | 65.4 | 0.27 | 8.63 |
| legacy_v0 (CausalLM + hidden states) | 27.6 | 45.3 | 0.91 | 29.14 |

Reading: at B=1 latency is flat from 512 to 2,048 tokens and from 4 to 32
candidates (about 20 ms), so it is dominated by per-layer launch overhead, not
FLOPs; throughput saturates near 65 items/s (about 134k tokens/s) at L=2048.
The head choice is below measurement resolution. Unmerged LoRA costs about 14%;
merging removes it. The v0 CausalLM path costs about 39% more latency and 3.4x
the activation memory at both B=1 and B=32. Caveats: random token ids, one GPU,
attention implementation left at the library default, readout path only (no
tokenisation or collation). Against the goal doc's "<100 ms per question at 2K
tokens on one H100" gate the readout path has large headroom; this is not a
claim about end-to-end serving latency.

## Exploratory real-data results (two seeds)

Population: 5,651 whitelisted `evalplan_val_nonsynthetic` rows (3,269 choice, 2,382
noul), and the 1,264-row cluster-disjoint subset of it. Training: 600 steps, batch
16 (9,600 rows, about 1.2 epochs of the 7,815 kept pool rows), `lr_head` =
`lr_marker` = `lr_lora` = 1e-4, same row order for every arm, seeds 42 and 43,
code commit a777038 (exported tree, not a dirty copy). Full numbers:
`model/experiments/joint_r1r3_exploratory_results.json`. Exploratory, one pool,
not a formal P2 result.

| Arm | acc s42 | acc s43 | mean | acc on cluster-disjoint (s42 / s43) | NLL (s42 / s43) |
|---|---|---|---|---|---|
| r1 | 0.4357 | 0.4332 | 0.4344 | 0.5617 / 0.5372 | 1.244 / 1.248 |
| r2 | 0.4594 | 0.4661 | 0.4627 | 0.5269 / 0.5372 | 1.221 / 1.227 |
| r2_kl | 0.4465 | 0.4261 | 0.4363 | 0.5514 / 0.5514 | 1.220 / 1.283 |
| r3 | 0.5082 | 0.4845 | 0.4964 | 0.6068 / 0.5546 | 1.145 / 1.163 |
| position prior (control) | 0.4226 | | | | |

The position prior predicts, per (type, candidate count), the position that is most
often gold in the training pool (`model.scripts.position_prior_baseline`): all 0.4226,
choice 0.2924, noul 0.6012. On choice rows the arms reach 0.30 (r1), 0.35 (r2),
0.33-0.34 (r2_kl) and 0.39-0.40 (r3); on noul rows 0.56-0.66, so the noul
accuracy of r1, r2 and r2_kl is within about 4 pp of "always yes-majority".

Paired differences (a - b, 95% bootstrap CI over eval items; it does not cover
training-seed variance):

| Pair | full set s42 | full set s43 | cluster-disjoint s42 | cluster-disjoint s43 |
|---|---|---|---|---|
| r2 - r1 | +2.4 [+0.7, +4.1] | +3.3 [+2.0, +4.6] | -3.5 [-7.4, +0.2] | 0.0 [-1.9, +1.9] |
| r3 - r2 | +4.9 [+3.4, +6.3] | +1.8 [+0.6, +3.0] | +8.0 [+4.6, +11.7] | +1.7 [+0.2, +3.4] |
| r2_kl - r2 | -1.3 [-2.7, +0.2] | -4.0 [-5.4, -2.7] | +2.5 [-1.3, +6.0] | +1.4 [-0.2, +3.2] |

Seed band: two seeds is not enough for a standard deviation, but the same arm moved
by up to 2.4 pp between seeds (r3 0.508 vs 0.485, r2_kl 0.447 vs 0.426; r1 and r2
moved 0.3 and 0.7 pp), and the r3 - r2 gap moved from +4.9 to +1.8 pp. Differences
below about 2-3 pp are therefore not resolved by this matrix.

Order checks (reversed candidates, all arms and seeds): the argmax flips on 66-81% of
items and accuracy under reversal falls to 0.34-0.38. Order-averaged accuracy
(original, reversed, shuffled) is 0.38-0.44, about the position prior (0.42). r3
flips least in seed 42 (0.66) but not in seed 43 (0.76), so there is no evidence
that LoRA fixes order dependence.

Run cost: each arm trained 600 steps in 170-420 s on one GPU (r1 ran first and its
421 s includes cold start; do not read it as a speed difference), peak 27.8 GiB
(30.4 GiB r3), scoring about 3 min per arm. Pilot for the learning rate: online
training loss of r2 for 300 steps at 3e-4, 1e-4 and 3e-5 gave last-100 means 1.244,
1.250 and 1.253 against a chance NLL of 1.272, so every rate left the frozen readout
barely below chance in 300 steps. 1e-4 was kept. The pre-stated tie rule (lower rate
within 0.01) would have picked 3e-5; it was overridden because the 3e-5 curve lagged
(mean 1.370 vs 1.335 over steps 100-200). No scored set was used for this choice.
The rate was tuned on r2 only and applied to all arms, which may favour the head
arms over r1.

## Hypotheses against the declared rules

* **H1 head (r2 vs r1).** Declared expectation: no difference. Result: r2 is 2.4 and
  3.3 pp above r1 on the full set (CIs exclude 0), driven by choice rows (r2 0.35 vs
  r1 0.30; noul is flat or lower). On the cluster-disjoint subset, which is 80%
  noul, the sign is -3.5 then 0.0 pp. Reading: the global-context head helps on
  multi-candidate choice, not on yes/no. Two seeds, one eval-item CI; the
  full-set gain is above the observed seed band only barely. Not settled.
* **H2 adaptation (r3 vs r2).** Declared expectation: r3 > r2. Result: positive in
  all four comparisons (+4.9, +1.8 full; +8.0, +1.7 cluster-disjoint), each CI
  excluding 0, magnitude not stable across seeds. Supported in sign, not in size.
* **H3 teacher targets (r2_kl vs r2).** Declared expectation: no accuracy gain.
  Result: no gain; -1.3 and -4.0 pp on the full set (the second excludes 0), +2.5
  and +1.4 pp on the cluster-disjoint subset (CIs include 0 in 3 of 4). ECE was
  higher for r2_kl in both seeds (0.055, 0.088 vs 0.040, 0.053). The teacher agrees
  with gold on 78-84% of rows, so training on it also trains on its errors. No
  calibration control was run.
* **H4 order sensitivity.** Declared expectation: flip rate well above 0. Result:
  66-81%, far above the expectation, and order-averaged accuracy is near the position
  prior. This is the largest finding: with candidate order fixed during training,
  the single-pass readout mostly keys on position. A candidate-order-shuffled training
  control was then run; see the H4 control section.
* **Other.** None of the pre-registered branches covered "effect sign depends on
  the population" (H1) or "effect size not stable across seeds" (H2, H3); both are
  reported as observed, without picking the more favourable population.

## H4 control: candidate-order-shuffled training (two seeds)

Same pool, eval file, pins, backbone, 600-step budget, learning rates and seeds as
above; the only change is `--shuffle-train-candidates` (each training item's
candidates are permuted anew at every step, a pure function of seed, step and id; the
gold index and teacher vector follow the permutation; the row order is unchanged;
eval order is untouched). Code commit c32bf71, outputs in separate run roots, numbers in
`model/experiments/joint_r1r3_shuffle_control_results.json`. A test that disables the
shuffle fails (mutation checked).

| Arm | acc fixed (s42 / s43) | acc shuffled (s42 / s43) | order-avg acc fixed | order-avg acc shuffled | flip(rev) fixed | flip(rev) shuffled |
|---|---|---|---|---|---|---|
| r1 | 0.436 / 0.433 | 0.415 / 0.405 | 0.384 / 0.405 | 0.416 / 0.412 | 0.77 / 0.68 | 0.47 / 0.71 |
| r2 | 0.459 / 0.466 | 0.422 / 0.410 | 0.397 / 0.399 | 0.437 / 0.420 | 0.75 / 0.74 | 0.59 / 0.73 |
| r2_kl | 0.447 / 0.426 | 0.416 / 0.395 | 0.409 / 0.404 | 0.410 / 0.421 | 0.73 / 0.81 | 0.73 / 0.76 |
| r3 | 0.508 / 0.485 | 0.470 / 0.436 | 0.440 / 0.420 | 0.464 / 0.445 | 0.66 / 0.76 | 0.57 / 0.65 |

Paired, shuffled minus fixed, original-order accuracy on the full set: r1 -2.1 / -2.8
pp, r2 -3.7 / -5.6, r2_kl -3.1 / -3.1, r3 -3.9 / -4.9; every CI excludes 0 (eval items
only). On the cluster-disjoint subset the effect is mixed (r3 -7.6 then -0.2 pp, r2
-1.8 then +0.6, r2_kl -3.1 then -5.4, r1 -5.2 then +0.2).

Reading, within this pool and two seeds:

* Part of the fixed-order accuracy was a positional shortcut. Removing it costs 2-6
  pp of original-order accuracy in every arm and both seeds. After shuffling, r1,
  r2 and r2_kl sit at or below the position prior (0.423) on original-order
  accuracy, so they show no content signal above that prior in this budget; only r3
  (0.470 / 0.436) is clearly above it in seed 42.
* The position-neutral measure, order-averaged accuracy, rises with shuffling in 8 of
  8 arm-seed cells, but r2_kl seed 42 only by 0.06 pp. Gains run from 0.06 to 4 pp,
  partly inside the seed band.
* Order dependence is reduced but not removed: reversal flip rate falls in 7 of 8
  cells (0.77 to 0.47 for r1 seed 42 is the largest drop) but stays at 47-76%. r2_kl
  barely moves. r2_kl also trains on teacher vectors that were produced for one
  fixed order, which this control does not test.
* The H2 ordering holds under shuffling: r3 - r2 is +4.7 and +2.5 pp (CIs exclude 0).
  The H1 gain disappears: r2 - r1 is +0.7 and +0.5 pp (CIs include 0), which
  suggests the fixed-order r2 > r1 gap was partly the head exploiting position. The
  H3 sign repeats (r2_kl - r2 -0.6 and -1.5 pp).
* This does not show that a causal single-pass readout can be made order-invariant by
  shuffling at 600 steps; it shows the training-time shortcut is real and that the
  residual order dependence is large. Untested remedies: longer budget, order-
  symmetrised inference (average over permutations), or a bidirectional candidate block.

## Not done / gates

* No formal P2, no full training, no JevBench or authored-holdout run, nothing pushed
  or merged. JevBench and authored need their own converters and are not in this
  pool's scope.
* Claims are limited to: this pool (7,841 benchmark-source rows of `plan_a20k` with
  a recorded teacher; 44 synthetic rows, no apigen), this eval set, two seeds, 600
  steps, one learning rate tuned on r2.
* The cluster-disjoint subset is mostly noul (1,017 of 1,267 whitelisted rows), so
  it measures yes/no more than choice.
* The leakage review reports that the formal-P2 primary population itself fails the
  zero-tolerance gate against `plan_a20k` (1,052 of 9,923 rows flagged). These
  exploratory numbers must not be compared with a formal P2 number.
* Not compared against Track A2's panel-2 readout (a different architecture on the
  Reranker checkpoint); this matrix does not duplicate it.
* Needed before any stronger claim: more seeds (the band above is two points), a
  longer-budget shuffled arm, permutation-averaged inference, an lr sweep per arm, and
  a teacher calibration control.

## Hypotheses and decision rules (declared before any real-data run)

These were fixed before the first real-data run; the outcomes are in the section
above. All comparisons are paired, inside one whitelist set, on hard-gold accuracy
with a paired bootstrap CI; NLL and ECE are secondary. (The exact McNemar test named
in the first draft was not computed; the bootstrap CI and the discordant counts were.)

* **H1 head (r2 vs r1).** The frozen backbone's `[CEND]` states already carry
  what a linear readout needs, so global context adds little. Expectation: no
  difference beyond noise. A difference is claimed only if the paired CI
  excludes 0.
* **H2 backbone adaptation (r3 vs r2).** The frozen backbone is the bottleneck.
  Expectation: r3 > r2. Same rule. Cost side is already measured: merged LoRA
  adds no latency, unmerged adds about 14%.
* **H3 teacher targets (r2_kl vs r2).** Gold-only CE and teacher KL differ in
  accuracy against gold only if the teacher carries information beyond gold or
  is biased. Expectation: no gain on accuracy; possible ECE change. The teacher
  is uncalibrated, so a gain is not attributed to "soft targets" without a
  calibration control.
* **H4 order sensitivity (all arms).** Causal readout makes predictions depend
  on candidate order; the reversed and shuffled flip rates are the measure.
  Expectation: flip rate well above 0 for every arm. A rate near 0 would point at
  a degenerate readout, not at order invariance.
* **Resolution.** The two usable small sets, JevBench 231 and authored holdout
  255, give a binomial SE near 3.3 pp per arm. A paired difference with a 20%
  discordant rate has SE about sqrt(0.2/231) = 2.9 pp, so a 95% interval is about
  +/-6 pp. Differences under roughly 6 pp on these sets are not resolvable with
  one seed. Larger sets (`heldout_6400` 5,482 rows, `evalplan_val_nonsynthetic`
  6,532 rows) resolve about 1 pp but have the leakage limits in the review. Prior
  full-FT runs show a 0.5 pp run-to-run band on val.
* **Other.** If no hypothesis fires, the result is "no difference detected at
  this resolution" and is reported as such, not tuned.
