# 319a: Audit of notes 319 tables, paired held-out evaluation plan, missing-artifact checklist

Status: audit 已完成 and 已验证 (script run, 0 problems, 48 raw files read). Plan and checklist: 已完成 as documents; nothing in the plan has been run (未验证). Exploratory; this is not the formal P2 gate and defines no new metric: every metric below already exists in the position-bias gate.

## 1. Audit result

Method: `model/scripts/audit_trained_tradeoff.py <results> <gate-dir> <hard-gate-dir> results/trained_tradeoff/audit.json`. It re-reads the raw gate JSON with its own field walk (not the code that built the tables) and compares. Output: `results/trained_tradeoff/audit.json`. The raw gate files hold host paths, stay on the training host and were read from a copy.

Verified (result: pass, `problems` empty):
- `table.json`: 16 rows = 4 arms x 2 seeds x K in {32, 256}; every accuracy, interval, flip, primacy gap and verdict equals the raw trained-arm cell (tolerance 1e-12); every cell is random distractors, long factor 1.
- `table_hard.json`: 24 rows = 4 arms x 2 seeds x {hard K32, hard K256, random long-3x K32}; trained and native cell equal the raw cells; condition fields in every cell equal the file name.
- Same across all 40 gate files: model, revision, base head, bf16, rows sha256, 139 protected test rows, 100 items, probe seed 0, smoke flag True, 32 merged adapter modules.
- Training side: per seed the four arms share one plan digest, split (263 train, 46 val, 139 test), step count and learning rate; the two seeds have different plan digests (4690a113..., 9fd20c9b...).
- Recomputed claims of note 319: all 40 verdicts STOP; K=256 flip tree 0.26 to 0.27, chain 0.76 to 0.82, marker 0.56 to 0.60, panel-2 0.96 to 0.97; native cell 0.370 to 0.393 at K=32 and 0.333 to 0.347 at K=256; in none of the 24 hard/long cells does the trained arm reach its own native cell's accuracy.

Findings that limit comparison (new; note 319 now carries them):
1. **Random-group and hard-group gates ran with different resampling settings:** random-distractor files (`table.json`) used 6 random permutations, 200 bootstrap draws, 40 min budget; hard/long files used 10, 400 and 60. So the hard-minus-random differences in note 319 compare point values from different permutation sets. Flip and primacy gap in particular depend on the permutation set. Treat those differences as indicative only; the interval widths of the two groups are not comparable.
2. **Seeds are not independent evidence:** same 100 items, same probe seed, same test rows. They show training-run variation only.
3. **No content-null reference:** every file has `n_null` 60 but an empty `null` list, so any gate quantity defined against a null is absent from these files. 未确认 what each hard gate does without it.
4. **`code_commit` is "unresolved"** in all 40 gate files and all 8 training `result.json`; the trainer revision (d309efd) comes from the ledger and the folder name, not from the artifacts.
5. **Latency was measured only for random distractors, long factor 1, ctx 1024 / 4096, seed-42 adapters.** The long-candidate (3x) configuration changes token counts and has no timing.
6. **Native cell = list-arm adapter weights scored pointwise.** No arm was trained as pointwise, and no frozen-model gate exists on the same items. The native column is therefore not a baseline for "does training help".
7. **Train-final-loss differs widely across seeds** (tree 2.12 vs 1.34) and is the last accumulation step only; it is not a usable comparison and the tables do not use it.
8. **Training Ks were 8 to 64**; K=256 is an extrapolation for every arm. The training plan draws hard and random distractors 50/50.

## 2. Paired held-out evaluation plan (not run)

Goal: decide whether the four list readouts differ in accuracy and order stability at K=32 and K=256, and whether any beats pointwise scoring, on items none of them saw.

Design
1. **Held-out set.** Items disjoint from training by cluster (group by state text; three same-state sibling pairs exist in the V3-only train file) and from the protected benchmark hashes. The current 139 test rows come from the same 435-row source as training (producer-shared source), so a stricter held-out set is required: a V3 dev pool built from sources independent of the training batch, with a leakage gate bound to its hash. Size: see the power table. Until one exists, results stay smoke-labelled.
2. **Same items and same orders for every arm.** Per item and K: fixed distractor draw (seeded by item id), fixed set of permutations (canonical, reverse, then a fixed list of seeded shuffles), identical across arms and seeds. Hard and random distractors are separate strata, not mixed.
3. **Arms.** The four list arms, each trained from one shared plan (one plan digest per seed, as now), plus two reference arms that are missing today: the frozen backbone with each readout, and a pointwise arm trained with the same budget. Without these, "training helps" and "list readout vs pointwise" cannot be answered.
4. **Seeds.** At least 3 training seeds with different plans, evaluated on the same held-out items; report between-seed spread separately from item sampling.
5. **Per-item logging (the missing artifact).** For every (arm, seed, K, stratum, item, order): the score vector or at least the top-1 index, the gold index, the order. Without it no paired test is possible.
6. **Metrics.** Only existing ones: top-1 accuracy, top-1 flip across orders, primacy gap, and the gate's verdicts. Defined once, computed from the per-item log by one script, and checked equal to the gate's own numbers on the existing 100-item runs before any new claim.
7. **Paired statistics.** Exact McNemar on per-item top-1 correctness (canonical order) for each arm pair; paired cluster bootstrap (cluster = state text) for accuracy and flip differences; Holm correction over the 6 arm pairs x 2 K x strata. The seed spread is reported next to, not inside, the item-level interval.
8. **Pre-registration.** Thresholds, arm pairs and the decision rule written and hashed before the first held-out run; a branch for "no difference" named in advance. This note is not that registration.

Power (arithmetic from assumptions, not measured): with a discordant-pair rate d between two arms and a true accuracy difference D, a two-sided exact-style McNemar test at 5% with 80% power needs about n = (1.96 sqrt(d) + 0.84 sqrt(d - D^2))^2 / D^2 paired items.

| d (assumed) | D = 0.05 | D = 0.10 | D = 0.15 |
|---|---|---|---|
| 0.2 | 626 | 155 | 68 |
| 0.3 | 940 | 234 | 103 |
| 0.4 | 1254 | 312 | 138 |

The current gate has 100 items, so only differences of about 0.15 or more with a high discordance rate are detectable. The accuracy gaps among the list arms in note 319 are 0.03 to 0.10. The real d is unknown; it can be read from the first per-item log.

## 3. Missing-artifact checklist

Architecture / readout
- [ ] Per-arm readout spec as data, not code reading: layout name, slot token positions, mask type (causal, candidate-wise tree), the yes/no or code token ids, panel-2 code table (space form), attention implementation per run.
- [ ] Frozen-backbone gate on the same items for each readout (no adapter).
- [ ] A pointwise arm trained under the same plan and budget.
- [ ] Mask equivalence record between the position-bias `list_score_cand_tree` and the benchmark `list_score_tree` (assumed equal in notes 318 and 319, not tested).
- [ ] Latency for the long-candidate (3x) and hard-distractor configurations, and for unmerged adapters.

Loss / training
- [ ] Loss definition stored in each `result.json`: here read from the trainer source as CE over per-order score softmax plus lambda x generalised JS across orders, lambda 0.5, 2 orders per item, same for all four arms (the trainer file is on another branch; 未验证 that the run used exactly that revision, see "code commit").
- [ ] Per-step training curves per arm and seed with the loss split (CE, JS) and the evaluation on the 46 validation rows; only the final step is in `result.json` today.
- [ ] Training K and distractor schedule with realised counts (K 8/16/32/64, hard/random 50/50 by plan); K=256 never seen in training.
- [ ] Adapter sha256 inside `result.json` and the gate files (today only a directory name).
- [ ] Resolved `code_commit` in `result.json` and every gate file.

Evaluation
- [ ] Per-item, per-order outputs (section 2, item 5).
- [ ] Content-null runs actually stored (the `null` list is empty).
- [ ] Same resampling settings (permutations, bootstrap draws) across all configurations, or both recorded as strata.
- [ ] Held-out set independent of the training source with its own bound leakage report.
- [ ] The hard-distractor builder revision and a sample of built items per K for inspection; long-candidate token-length distribution.
- [ ] At least 3 seeds with different plans.
- [ ] Pre-registered decision rule committed before the held-out run.

Out of scope here: any GPU job, training, formal P2, push or merge.
