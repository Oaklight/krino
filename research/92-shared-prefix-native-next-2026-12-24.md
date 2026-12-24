# 92 — Next-budget matched native shared-prefix pilot and small-K profile (2026-12-24)

Status: 已完成 next-budget training and evaluation; 已验证 public hashes,
recorded raw-metric recomputation, order diagnostics, and small-K profile;
未验证 powered quality claims. Base: `f67f78cf`. Implementation SHA-256:
`32163d504a3ec00b7d541ab3c42693097105ba1535b2b874efb6b7a848686d04`.

## Protocol and completion check

Qwen3-0.6B, bf16, Choice, 512 train rows per type, 128 model-selection rows per
type, 128 eval rows per type, 128 steps, batch 4, `n_perm=2`, evaluation every
16 steps. Checkpoints are chosen by model-selection macro NLL only. Twelve runs
cover frozen/LoRA/full x seed 42/43 x dense/shared-prefix.

All 12 train processes and all 12 eval processes returned rc 0. Every run
completed 128 steps and 512 examples; every selected checkpoint exists and
matches its recorded SHA-256. W&B was unset and the trainer has no W&B
integration. No run failed, so no run was restarted.

## Training throughput and VRAM

`examples/s` is the matched throughput measure. `processed tokens/s` follows
each representation's own accounting: dense re-encodes the head per candidate,
shared-prefix encodes it once.

| Run | Selected step | Selection NLL | Examples/s | Processed tok/s | Peak GiB | Train wall s |
|---|---:|---:|---:|---:|---:|---:|
| shared frozen s42 | 96 | 0.5485 | 0.855 | 374.4 | 1.47 | 599.2 |
| dense frozen s42 | 96 | 0.5518 | 1.252 | 3503.8 | 1.54 | 408.8 |
| shared LoRA s42 | 96 | 0.5397 | 0.364 | 159.3 | 2.54 | 1408.2 |
| dense LoRA s42 | 96 | 0.5354 | 0.461 | 1290.6 | 1.75 | 1109.8 |
| shared full s42 | 112 | 0.4393 | 0.434 | 190.2 | 11.27 | 1179.4 |
| dense full s42 | 112 | 0.3746 | 0.451 | 1260.6 | 9.41 | 1136.3 |
| shared frozen s43 | 128 | 0.3759 | 0.842 | 382.7 | 1.47 | 608.3 |
| dense frozen s43 | 128 | 0.3800 | 1.196 | 3501.6 | 1.55 | 428.1 |
| shared LoRA s43 | 128 | 0.3658 | 0.355 | 161.3 | 2.74 | 1443.4 |
| dense LoRA s43 | 128 | 0.3655 | 0.459 | 1343.1 | 1.78 | 1116.2 |
| shared full s43 | 112 | 0.2115 | 0.430 | 195.7 | 11.80 | 1189.7 |
| dense full s43 | 112 | 0.3240 | 0.450 | 1318.9 | 9.43 | 1136.7 |

At the native small K of this schedule, shared-prefix is 30-32% slower for
frozen, 21-23% slower for LoRA, and 3.7-4.5% slower for full by `examples/s`.
Shared-prefix processes about 6.4x fewer tokens per run. Peak VRAM is higher
for shared LoRA/full (2.54-2.74 vs 1.75-1.78 GiB; 11.27-11.80 vs 9.41-9.43 GiB)
and slightly lower for frozen.

## Choice evaluation

K32/K256 cells have 128 rows. The K4 pool is split into native/subset/random:
104/24/0 at seed 42 and 101/26/1 at seed 43.

| Run | K4 native | K4 subset | K4 random | K32 acc | K256 acc |
|---|---:|---:|---:|---:|---:|
| shared frozen s42 | 0.442 | 0.542 | - | 0.477 | 0.453 |
| dense frozen s42 | 0.462 | 0.542 | - | 0.469 | 0.391 |
| shared LoRA s42 | 0.462 | 0.542 | - | 0.477 | 0.414 |
| dense LoRA s42 | 0.442 | 0.542 | - | 0.477 | 0.398 |
| shared full s42 | 0.490 | 0.667 | - | 0.508 | 0.484 |
| dense full s42 | 0.510 | 0.542 | - | 0.516 | 0.531 |
| shared frozen s43 | 0.495 | 0.500 | 0.000 (1) | 0.492 | 0.383 |
| dense frozen s43 | 0.495 | 0.500 | 0.000 (1) | 0.477 | 0.367 |
| shared LoRA s43 | 0.515 | 0.538 | 0.000 (1) | 0.477 | 0.406 |
| dense LoRA s43 | 0.545 | 0.500 | 0.000 (1) | 0.492 | 0.383 |
| shared full s43 | 0.455 | 0.462 | 0.000 (1) | 0.445 | 0.484 |
| dense full s43 | 0.505 | 0.577 | 0.000 (1) | 0.453 | 0.438 |

The representations are close at K32/K256; dense full s42 is stronger at K256
and shared full s43 is stronger at K256. These are exploratory 128-row cells,
not a powered difference.

## Order robustness

Across all 384 eval rows per run, shared-prefix canonical/reverse/random
scores are exactly equal (`max abs diff 0.0`, no prediction flips). Dense bf16
has max order differences `0.154-0.339` and 0-14 flips per run. Shared-prefix
equality is structural for isolated candidate rows.

## Small-K bottleneck profile

Profile PID `19654`; log `workspace/logs/profile_smallk.log`; artifact
`smallk_profile.json` (18 rows, K=2/4/5/8/16/32, batch=1/2/4). The sample
prefix is 577 tokens and candidate suffixes are 14-22 tokens. `batch=4`:

| K | groups | dense ms | shared ms | ratio | prefix ms | suffix fwd ms | repeat ms | crop ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 21.5 | 43.0 | 2.00 | 19.2 | 20.5 | 0.53 | 0.13 |
| 4 | 1 | 22.5 | 44.9 | 2.00 | 19.2 | 20.7 | 0.53 | 0.13 |
| 5 | 2 | 41.9 | 66.6 | 1.59 | 19.2 | 41.1 | 0.54 | 0.26 |
| 8 | 2 | 42.4 | 68.9 | 1.63 | 19.2 | 41.1 | 0.54 | 0.27 |
| 16 | 4 | 81.9 | 116.8 | 1.43 | 19.3 | 82.2 | 0.54 | 0.53 |
| 32 | 8 | 160.7 | 211.9 | 1.32 | 19.3 | 164.3 | 0.55 | 1.07 |

The bottleneck is not cache repeat/crop (<1.1 ms) or tensor build (<2.7 ms).
It is the serial pair of forwards: the prefix runs as a batch-1 forward
(~19 ms), already close to dense's whole K=2-4 multi-row forward (21-23 ms),
and each suffix group adds ~20 ms. At K=4/5 shared-prefix is about 2x dense;
as K grows, dense's K-row forward grows while the prefix cost is fixed, so the
ratio falls to about 1.3 at K=32. With `batch=1`, K=4 is 1.37x (dense 77.5 ms,
shared 106.2 ms) because shared runs four suffix groups; `batch=4` lets dense
batch all K rows in one forward while shared still pays prefix plus suffix.
Reducing prefix length or batching prefixes across items would amortize the
prefix pass; this pilot did not change the representation or schedule.

## LSA

LSA remains a separate inference-only path. `Oaklight/lsa-sm70` is a
forward-only sparse-attention backend with host-orchestrated discrete
selection, no autograd, a required learned index map, `page_size=1`, and no
CUDA graph. It is not used for training or evaluation here. Qwen3 dense full
attention is intentional for exact, differentiable KV-cache semantics.

## Verification and limits

- `python -I results/shared_prefix_native_next_20261224/verify_evidence.py`
  passes, also under `-O`.
- Raw recomputation matched recorded accuracy, reverse accuracy, NLL, and
  Brier for all 12 runs within `1e-12`.
- All 12 train and eval PIDs returned rc 0; actual PIDs, logs, checkpoints,
  throughput, VRAM, and the profile are in `evidence.json`.
- Limits: one task type, two seeds, 128 rows per K32/K256 cell, exploratory
  selection minima, early full-arm checkpoints, and one-row `choice_K4_random`
  at seed 43.
