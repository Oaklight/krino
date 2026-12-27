# Batched native shared-prefix training and matched benchmark (2026-12-24)

## Question

The per-item shared-prefix path encodes one item head as a batch-1 prefill,
then runs candidate suffix groups over the cached prefix. The small-K profile
in note 92 showed the serial batch-1 prefix and suffix groups dominate. This
follow-up adds batched execution: several item heads in one prefill forward,
and candidate rows from several items and orders packed into shared suffix
forwards. It then measures the matched dense control under the same batching
and runs a larger matched training budget.

## Implementation

`model/scripts/train_candidate_local_matched.py` (commit 559bd4e3, archived
at implementation SHA-256 `daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2`):

- `begin_shared_prefix_batch` right-pads item heads in one prefill forward,
  masks padded slots, and retains per-row prefill K/V tensors for autograd.
- `shared_prefix_batch_order_states` selects each suffix row's own item prefix
  from the prefill snapshot, masks every other slot, sets suffix positions to
  the item's own head length, and packs rows across items and orders. A
  training step uses one backward per item micro-batch.
- `dense_batch_order_states` packs `head + candidate` rows across items and
  orders in the same row chunks, giving the dense matched control the same
  cross-item batching.
- `CandidateLocalModel` gains `execution` (`item` or `batched`) and `row_batch`.
  Training and model-selection use batched execution when requested. Evaluation
  still uses the per-item path; it is the same representation, and batched and
  per-item fp32 outputs are tested equal.
- `tests/test_candidate_local_shared_prefix.py` has 14 tests, including fp32
  equivalence of batched shared/dense with the per-item path, row-batch
  invariance, cross-item and candidate isolation, gradient equality with the
  per-item path, and model-level score equality. Mutation checks: detaching
  the prefix cache fails the gradient test; sharing only the first item's
  prefix rows fails the equivalence, gradient and model tests.
- `model/scripts/bench_candidate_local_batched.py` records the benchmark.

The benchmark artifacts were regenerated from the archived public entry point
`bench_candidate_local_batched.py` (SHA-256 recorded in the evidence). The fixed
script uses one backward per item after summing its orders, identical loss
normalization in both execution modes, synthetic content-free distractors, and
`statistics.median`. The package binds the script, trainer, and both JSON
artifacts by SHA-256.

## Matched GPU benchmark

frozen arm, bf16, four items per K, `grad=True` (training-style, one warm-up
discarded, median of 2). Row batch 16/32 for batched; per-item dense uses
candidate batch 4.

| rep | K | per-item s | batched s (rb32) | ratio | per-item GiB | batched GiB (rb32) | score max delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 4 | 0.197 | 0.142 | 1.38x | 1.45 | 3.38 | 0.000 |
| dense | 32 | 1.412 | 1.098 | 1.29x | 1.67 | 5.19 | 0.107 |
| dense | 256 | 10.809 | 8.257 | 1.31x | 1.67 | 5.19 | 0.112 |
| shared | 4 | 0.271 | 0.096 | 2.83x | 1.41 | 2.35 | 0.053 |
| shared | 32 | 1.507 | 0.330 | 4.57x | 1.41 | 3.34 | 0.116 |
| shared | 256 | 11.441 | 2.279 | 5.02x | 1.41 | 3.34 | 0.125 |

At K=256, batched shared is 3.62x faster than batched dense (2.279 vs 8.257 s)
and uses 3.34 vs 5.19 GiB. At K=4, batched shared is also faster than batched
dense (0.096 vs 0.142 s), while per-item dense is faster than per-item shared
(0.197 vs 0.271 s). Batched dense differs from per-item dense at K=32/256
because bf16 reductions change with row packing. No bitwise gate is enforced.

LoRA arm (K=4/32 only; a K=256 attempt ran out of device memory and was not
retained):

| rep | K | per-item s | batched s (rb32) | ratio | per-item GiB | batched GiB (rb32) | score max delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 4 | 0.373 | 0.225 | 1.66x | 3.83 | 12.81 | 0.000 |
| dense | 32 | 2.799 | 1.747 | 1.60x | 19.86 | 79.49 | 0.112 |
| shared | 4 | 0.507 | 0.161 | 3.16x | 2.03 | 4.92 | 0.053 |
| shared | 32 | 2.916 | 0.509 | 5.73x | 4.70 | 15.62 | 0.108 |

Dense LoRA batched K=32 memory is high because the full backward graph for
all four items is retained; shared stays much lower because each suffix row
reuses one cached prefix graph.

## Larger matched training

Protocol: Qwen3-0.6B, bf16, Choice, `execution=batched`, item micro-batch 4,
row batch 32, 512 steps, 4 examples per step (2048 examples), 512 rows in the
train pool, 128 model-selection rows and 128 eval rows per type, `n_perm=2`,
selection evaluation every 32 steps. Checkpoints are selected on
model-selection macro NLL only. All 12 training runs and all 12 evaluation
runs returned rc 0; the private ledger has 24 matching START/END pairs. W&B
was unset and the trainer has no W&B integration; local JSONL artifacts are
authoritative. No run failed.

| run | selected step | selection NLL | train s | ex/s | peak GiB | eval s | eval GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shared frozen s42 | 320 | 0.5340 | 715.6 | 2.862 | 2.81 | 741.5 | 1.46 |
| shared lora s42 | 320 | 0.5186 | 1495.8 | 1.369 | 5.84 | 819.8 | 1.46 |
| shared full s42 | 256 | 0.1929 | 1292.8 | 1.584 | 19.22 | 759.2 | 1.46 |
| dense frozen s42 | 320 | 0.5284 | 669.6 | 3.058 | 3.85 | 775.4 | 1.80 |
| dense lora s42 | 320 | 0.5025 | 1490.4 | 1.374 | 4.13 | 859.0 | 1.80 |
| dense full s42 | 480 | 0.2727 | 1542.5 | 1.328 | 9.75 | 791.3 | 1.80 |
| shared frozen s43 | 128 | 0.3773 | 752.9 | 2.720 | 2.87 | 732.5 | 1.44 |
| shared lora s43 | 128 | 0.3653 | 1587.0 | 1.291 | 6.37 | 808.0 | 1.44 |
| shared full s43 | 160 | 0.1343 | 1337.4 | 1.531 | 20.66 | 751.1 | 1.44 |
| dense frozen s43 | 128 | 0.3777 | 692.3 | 2.958 | 3.97 | 775.3 | 1.76 |
| dense lora s43 | 128 | 0.3619 | 1543.0 | 1.327 | 4.26 | 865.6 | 1.76 |
| dense full s43 | 288 | 0.1102 | 1589.1 | 1.289 | 9.88 | 785.5 | 1.76 |

Relative training wall time shared vs dense: frozen 6.9% (s42) and 8.7%
(s43) slower; LoRA 0.4% and 2.9% slower; full 16.2% and 15.9% faster. Eval
wall reduction, computed as `1 - shared_wall / dense_wall`, is 4.06-6.65%
for shared, with lower eval peak memory (1.44-1.46 vs 1.76-1.80 GiB).
Dense/shared processed-token-rate ratios span 5.35-7.00; total processed
token-count ratios span 6.38-6.44. These are different metrics. The smaller
token count does not translate directly into wall time because LoRA/full steps
are dominated by other costs.

## Evaluation and order robustness

Selected K32/K256 accuracy is mixed. For example, seed 42 frozen K256 is
0.328 shared vs 0.297 dense; seed 43 full K256 is 0.383 shared vs 0.508 dense.
Seed 42 full K32 is 0.438 shared vs 0.273 dense; seed 43 full K32 is 0.391
shared vs 0.516 dense. Selection NLL ranges overlap (0.110-0.534). These
small cells and two seeds do not support an accuracy claim.

Shared-prefix eval order scores are exactly equal in every shared run: max
absolute score difference 0, mean 0, and 0 prediction flips over 384 items.
Dense matched controls have max absolute order differences 0.157-0.547 and
1-13 flips per run. Eval cell counts match the registered split: seed 42 has
104/24/0 rows for K4 native/native_subset/random, seed 43 has 101/26/1, and
K32/K256 have 128 rows each; every recorded recompute delta is <= 1e-12.

## Limits

- Exploratory only: Choice, two seeds, small model-selection and eval cells,
  production training-corpus admission unaccepted.
- Evaluation runs the per-item path, not batched execution. Training used
  batched execution. The two paths are fp32-equal in tests; bf16 logits differ
  by the benchmark deltas recorded above.
- The batched LoRA K=256 benchmark ran out of device memory; results at
  K=4/32 are reported.
- LSA (`Oaklight/lsa-sm70`) is a separate inference-only sparse-attention path
  and was not used for training.
