# 319: Trained Tree / Chain / Panel-2 / Marker heads: matched post-training latency, memory and quality at K=32 and K=256

Status: 已完成 for latency and training cost (merged adapters, 8 of 8 timed). Quality is the position-bias lane's gate output, copied here, 未确认 as evidence of any arm difference: small data, one split, smoke label (see Limits). Pairwise arm: 未开始 (no trainer; reason below).

## Answers first

1. Merging a trained LoRA adapter does not change inference cost. Merged/frozen p50 is 0.98 to 1.00 for all four arms, in both adapter sets (16 + 16 cells, note 318 addendum). Latency differences between arms are the architecture's, not the training's.
2. At K=256 (ctx 1024, 64 tokens per option) p50 is panel-2 227 ms, chain 291, marker 304, tree 644. The tree costs 2.2x the chain and 2.1x the marker arm.
3. Training the tree adapter took 1.34x the wall time of the chain adapter (1299 and 1319 s against 967 and 985 s for 200 steps; same plan, batch, budget). Peak training memory was 1.4 to 1.6 GB for every arm (small items, K 8 to 64 in training), so memory does not separate the arms at this size.
4. Quality does not separate arms. At K=256 all 8 cells fail the position-bias gate (STOP). Point accuracy is 0.09 (panel-2), 0.19 (chain), 0.27 to 0.28 (marker), 0.22 to 0.27 (tree); chance is 0.004. The tree's top-1 flip across permutations is 0.26 to 0.27, the lowest; the others flip 0.56 to 0.97. Panel-2 collapses at K=256 (flip 0.96 to 0.97, primacy gap +0.44 to +0.58).
5. Every gate file also holds a `native` cell (pointwise scoring, one prompt per option). It reaches accuracy 0.33 to 0.35 at K=256 and 0.37 to 0.39 at K=32, top-1 flip 0.00 to 0.05, in all 16 files, above every trained list arm in this table. Native costs 2,636 ms at K=256 in note 318 (548 ms with shared-prefix KV). Whether the adapter was applied to the native cell is 未确认; its values differ slightly between files (0.333 to 0.347 at K=256), which fits either an adapter effect or run noise. Either way, no trained list arm here beats pointwise scoring on quality.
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

## Limits

- Small and easy: 435 four-option choice rows, random distractors. K=32 and 256 items are the same items padded with easy negatives, so accuracy at K=256 is not a hard-negative result.
- Paired quality test: not done. I have the gate's summary numbers only, not per-item outcomes, so no McNemar or paired bootstrap between arms. The intervals above come from the gate's own resampling; I do not know whether they cover the item sampling, and I did not treat them as tests. Both seeds use the same 100 test items and probe seed 0, so agreement between seeds is not a sampling-variance estimate. The gate does not save per-item correctness, so a paired test is not possible from existing artifacts.
- The gate files were rows-bound to a leakage-only PASS; generator terms and source licences are unconfirmed. Every artifact from this data stays smoke-labelled until that changes.
- Latency: one run per cell, p50 only; unmerged adapters not timed; tree arm mapping assumed.
- Pairwise arm: 未开始. It needs a pairwise training objective and loop that no session has written, and 13 to 16 independent test choice items could not support a pairwise vs tree claim. Pairwise inference cost and untrained quality are in note 318.
- Checkpoints, raw gate files and host logs stay on the training host (they hold host paths); the digests above identify them.

## Reproduce

`python model/scripts/tradeoff_table.py results <gate-dir>` rebuilds `results/trained_tradeoff/table.json` from the gate files. Timing: `bench_latency_matrix.py --mode matrix --adapter <adapter.pt> --arms <arm> --ctx 1024,4096 --opt 64 --ks 32,256`, output in `results/latency_trained/`. Training and gate: position-bias branch `model/scripts/position_bias_train.py` with the plan and seeds above.
