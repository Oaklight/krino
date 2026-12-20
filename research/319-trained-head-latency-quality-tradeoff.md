# 319: Trained Tree / Chain / Panel-2 / Marker heads: matched post-training latency, memory and quality at K=32 and K=256

Status: 已完成 for latency and training cost (merged adapters, 8 of 8 timed). Quality is the position-bias lane's gate output, copied here, 未确认 as evidence of any arm difference: small data, one split, smoke label (see Limits). Pairwise arm: 未开始 (no trainer; reason below).

## Answers first

1. Merging a trained LoRA adapter does not change inference cost. Merged/frozen p50 is 0.98 to 1.00 for all four arms, in both adapter sets (16 + 16 cells, note 318 addendum). Latency differences between arms are the architecture's, not the training's.
2. At K=256 (ctx 1024, 64 tokens per option) p50 is panel-2 227 ms, chain 291, marker 304, tree 644. The tree costs 2.2x the chain and 2.1x the marker arm.
3. Training the tree adapter took 1.34x the wall time of the chain adapter (1299 and 1319 s against 967 and 985 s for 200 steps; same plan, batch, budget). Peak training memory was 1.4 to 1.6 GB for every arm (small items, K 8 to 64 in training), so memory does not separate the arms at this size.
4. Quality does not separate arms. At K=256 all 8 cells fail the position-bias gate (STOP). Point accuracy is 0.09 (panel-2), 0.19 (chain), 0.27 to 0.28 (marker), 0.22 to 0.27 (tree); chance is 0.004. The tree's top-1 flip across permutations is 0.26 to 0.27, the lowest; the others flip 0.56 to 0.97. Panel-2 collapses at K=256 (flip 0.96 to 0.97, primacy gap +0.44 to +0.58).
5. Every gate file also holds a `native` cell (pointwise scoring, one prompt per option). The probe merges the adapter into the shared backbone before any cell runs (`position_bias_probe.py`, `--adapter`), so this cell is pointwise scoring with the adapter-merged weights, not the frozen model. It reaches accuracy 0.33 to 0.35 at K=256 and 0.37 to 0.39 at K=32, top-1 flip 0.00 to 0.05, in all 16 files, above every trained list arm in this table. Its values differ a little between files because the adapters differ. A frozen-model baseline is not in these files; note 318 has frozen numbers on other data. Native costs 2,636 ms at K=256 in note 318 (548 ms with shared-prefix KV). Reading: scoring each option on its own through the same tuned weights beats the joint list readouts here, at 4.1 to 11.6 times their latency (tree 4.1x, marker 8.7x, chain 9.1x, panel-2 11.6x); with shared-prefix KV it is 1.8x to 2.4x the chain, marker and panel-2 cost and 0.85x the tree's.
6. So the trained tradeoff on this data: the tree buys order stability at about 2x the chain's inference cost and 1.3x its training cost, without a measured accuracy gain. Whether that holds on a larger clean set is 未确认.

## Setup (same for every arm)

- Backbone Qwen3-Reranker-0.6B, bf16, sdpa attention. LoRA rank 16, alpha 32, last 8 blocks, q/k/v/o; learning rate 1e-4, 200 steps, accumulation 4, consistency weight 0.5, training K in 8 to 64.
- Data: 435 leakage-gated V3 choice rows (rows sha256 d1244b21...), cluster split: 263 train, 46 val, 139 protected test. Distractors are random options from the pool, so they are easy negatives.
- Seeds 42 and 43. Plan digests (identical across the four arms of a seed): seed 42 4690a113..., seed 43 9fd20c9b.... Trainer code commit d309efd (position-bias branch).
- Adapter sha256 (first 16 hex): seed 42 panel-2 ce4a8931, chain 41f4bbf2, marker fec00325, tree 0445788b; seed 43 panel-2 4c3a1ce8, chain 0988bbf1, marker 0dfd2932, tree e8845f51. The adapters stay on the training host.
- Timing: `bench_latency_matrix.py --adapter` (commit 80ae69a), merged adapter, one arm per GPU on an otherwise idle card, ctx 1024 and 4096, 64 tokens per option, K=32 and 256; seed-42 adapters. The tree adapter was timed with the `list_score_tree` arm; same mask layout assumed, not checked.
- Quality: the position-bias gate (each gate file holds a `native` cell and the trained-arm cell; the table takes the trained-arm cell only, the native numbers are quoted in answer 5) (n=100 test items per cell, pre-registered hard gates), numbers copied by `model/scripts/tradeoff_table.py` into `results/trained_tradeoff/table.json`. I did not recompute them.

## Table (gate numbers copied; latency p50, ctx 1024, 64 tokens per option)

| seed | arm | K | acc [95% CI] | top-1 flip | primacy gap | gate | p50 ms |
|---|---|---|---|---|---|---|---|
| 42 | panel-2 | 32 | 0.28 [0.23, 0.34] | 0.66 | -0.07 | STOP | 30 |
| 42 | panel-2 | 256 | 0.09 [0.08, 0.11] | 0.96 | +0.58 | STOP | 227 |
| 42 | chain | 32 | 0.24 [0.21, 0.27] | 0.69 | -0.26 | STOP | 34 |
| 42 | chain | 256 | 0.19 [0.17, 0.21] | 0.82 | -0.20 | STOP | 291 |
| 42 | marker | 32 | 0.30 [0.26, 0.33] | 0.60 | -0.09 | STOP | 35 |
| 42 | marker | 256 | 0.28 [0.23, 0.33] | 0.60 | -0.14 | STOP | 304 |
| 42 | tree | 32 | 0.21 [0.15, 0.28] | 0.22 | -0.03 | STOP | 45 |
| 42 | tree | 256 | 0.22 [0.16, 0.29] | 0.27 | +0.03 | STOP | 644 |
| 43 | panel-2 | 32 | 0.28 [0.24, 0.33] | 0.68 | -0.11 | STOP | 30 |
| 43 | panel-2 | 256 | 0.09 [0.07, 0.11] | 0.97 | +0.44 | STOP | 227 |
| 43 | chain | 32 | 0.24 [0.21, 0.27] | 0.67 | -0.26 | STOP | 34 |
| 43 | chain | 256 | 0.19 [0.17, 0.21] | 0.76 | -0.20 | STOP | 291 |
| 43 | marker | 32 | 0.30 [0.26, 0.34] | 0.57 | -0.20 | STOP | 35 |
| 43 | marker | 256 | 0.27 [0.22, 0.32] | 0.56 | -0.22 | STOP | 304 |
| 43 | tree | 32 | 0.20 [0.13, 0.28] | 0.16 | -0.03 | STOP | 45 |
| 43 | tree | 256 | 0.27 [0.20, 0.35] | 0.26 | +0.02 | STOP | 644 |

Latency is from the seed-42 adapters in both seed blocks (merged cost does not depend on the seed; ratios in note 318).

## Exploratory: hard distractors and long candidates (24 gate files)

Source: eight adapters (seeds 42 and 43) each gated on three extra configurations by the position-bias lane: hard (lexically similar) distractors at K=32 and K=256, and random distractors with candidates 3x longer at K=32. Table: `results/trained_tradeoff/table_hard.json` (`tradeoff_table.py <results> <hard-gate-dir> hard`). Exploratory: smoke-labelled rows, 100 shared test items, no pre-registration for these configurations beyond the gate's own thresholds, no paired tests.

Validation I ran on the files (read-only, no GPU): 24 of 24 final files present, each with a matching partial file whose cells are identical; 3 configurations x 4 arms x 2 seeds complete; file names agree with the recorded distractor, long-factor and K; every file names the adapter of its own seed and arm directory; adapter sha256 on the host matches the digests above and the files predate the gate runs; rows sha256 d1244b21... and 139 protected test rows in all 24; probe seed 0 and 100 items in all 24; head `retained`; 32 adapter modules merged; no error in the gate logs; every cell status ok. Not checked: the hard-distractor construction itself (read from the probe's docstring only) and per-item results (not saved).

Result: no arm's picture changes. All 24 cells are STOP. Against the random-distractor cells of the same arm, seed and K, hard distractors change trained accuracy by -0.06 to +0.02 (the largest drop is the tree, seed 43, K=256: 0.21 against 0.27; its interval is about 0.14 wide) and top-1 flip by -0.01 to +0.04. Tree keeps the lowest flip (0.15 to 0.28); the others stay at 0.59 to 0.97. Candidates 3x longer at K=32 change accuracy by -0.02 to +0.03 and flip by -0.02 to +0.03 against the normal K=32 cell. The native cell stays at 0.35 to 0.40 under all three configurations. Per-cell numbers: `table_hard.json`. Comparability caveat (found in the audit, note 319a): the hard and long files were gated with 10 random permutations and 400 bootstrap draws, the random-distractor files with 6 and 200, so these differences compare point values from different permutation sets, and the interval widths of the two groups are not comparable.

## Limits

- Small and easy: 435 four-option choice rows, random distractors. K=32 and 256 items are the same items padded with easy negatives, so accuracy at K=256 is not a hard-negative result.
- Paired quality test: not done. I have the gate's summary numbers only, not per-item outcomes, so no McNemar or paired bootstrap between arms. The intervals above come from the gate's own resampling; I do not know whether they cover the item sampling, and I did not treat them as tests. Both seeds use the same 100 test items and probe seed 0, so agreement between seeds is not a sampling-variance estimate. The gate does not save per-item correctness, so a paired test is not possible from existing artifacts.
- The gate files were rows-bound to a leakage-only PASS; generator terms and source licences are unconfirmed. Every artifact from this data stays smoke-labelled until that changes.
- Latency: one run per cell, p50 only; unmerged adapters not timed; tree arm mapping assumed.
- Pairwise arm: 未开始. It needs a pairwise training objective and loop that no session has written, and 13 to 16 independent test choice items could not support a pairwise vs tree claim. Pairwise inference cost and untrained quality are in note 318.
- Checkpoints, raw gate files and host logs stay on the training host (they hold host paths); the digests above identify them.

See note 319a for the audit of both tables against the raw files, a paired held-out evaluation plan (not run) and the missing-artifact checklist.

## Reproduce

`python model/scripts/tradeoff_table.py results <gate-dir>` rebuilds `results/trained_tradeoff/table.json` from the gate files. Timing: `bench_latency_matrix.py --mode matrix --adapter <adapter.pt> --arms <arm> --ctx 1024,4096 --opt 64 --ks 32,256`, output in `results/latency_trained/`. Training and gate: position-bias branch `model/scripts/position_bias_train.py` with the plan and seeds above.
