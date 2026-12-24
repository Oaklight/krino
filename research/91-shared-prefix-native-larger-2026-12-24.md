# 91 — Larger matched native shared-prefix pilot (2026-12-24)

Status: 已完成 larger exploratory training and evaluation; 已验证 public
hashes, raw-metric recomputation, and order diagnostics; 未验证 powered quality
claims. Base: `9244a2bf`. Implementation SHA-256:
`32163d504a3ec00b7d541ab3c42693097105ba1535b2b874efb6b7a848686d04`.

## Protocol

Qwen3-0.6B, bf16, Choice, 256 train rows per type, 64 model-selection rows per
type, 64 eval rows per type for K32/K256, 64 steps, batch 4, `n_perm=2`,
evaluation every 8 steps. Checkpoints are chosen by model-selection macro NLL
only; the eval plan is never used for selection. Twelve runs cover
frozen/LoRA/full x seed 42/43 x dense/shared-prefix. Registered R5 roles were
used; production training-corpus admission remains unaccepted.

## Training throughput and VRAM

`examples/s` is the matched throughput measure. `processed tokens/s` follows
each representation's own accounting: dense re-encodes the head per candidate,
shared-prefix encodes it once. Peak VRAM is the training run maximum.

| Run | Selected step | Selection NLL | Examples/s | Processed tok/s | Peak GiB | Train wall s |
|---|---:|---:|---:|---:|---:|---:|
| shared frozen s42 | 64 | 0.6528 | 0.754 | 339.9 | 1.44 | 339.3 |
| dense frozen s42 | 64 | 0.6838 | 0.956 | 2771.2 | 1.51 | 267.8 |
| shared LoRA s42 | 64 | 0.6472 | 0.313 | 141.0 | 2.48 | 818.2 |
| dense LoRA s42 | 64 | 0.6666 | 0.360 | 1043.8 | 1.72 | 710.9 |
| shared full s42 | 40 | 0.5070 | 0.375 | 169.1 | 11.17 | 682.2 |
| dense full s42 | 8 | 0.5424 | 0.349 | 1012.0 | 9.42 | 733.3 |
| shared frozen s43 | 64 | 0.3717 | 0.721 | 328.8 | 1.47 | 355.2 |
| dense frozen s43 | 64 | 0.3737 | 0.924 | 2715.5 | 1.53 | 277.0 |
| shared LoRA s43 | 64 | 0.3621 | 0.307 | 140.1 | 2.74 | 833.9 |
| dense LoRA s43 | 64 | 0.3587 | 0.354 | 1041.5 | 1.75 | 722.2 |
| shared full s43 | 48 | 0.1692 | 0.368 | 167.8 | 11.75 | 696.2 |
| dense full s43 | 48 | 0.2177 | 0.341 | 1001.8 | 9.41 | 733.3 |

At the native small K of this schedule, shared-prefix is 21-23% slower for
frozen, 13-15% slower for LoRA, and 5-8% faster for full. It also uses more
VRAM for LoRA/full because the prefix cache graph is retained across orders.
The processed-token savings are real (about 6.4x fewer), but GPU wall time at
small K is dominated by per-group cache/attention work.

## Choice evaluation (64 rows for K32/K256)

K4 native/subset is 52/12 at seed 42 and 50/14 at seed 43.

| Run | K4 native | K4 subset | K32 acc | K256 acc |
|---|---:|---:|---:|---:|
| shared frozen s42 | 0.423 | 0.667 | 0.500 | 0.484 |
| dense frozen s42 | 0.423 | 0.667 | 0.484 | 0.469 |
| shared LoRA s42 | 0.423 | 0.667 | 0.484 | 0.500 |
| dense LoRA s42 | 0.423 | 0.667 | 0.500 | 0.469 |
| shared full s42 | 0.462 | 0.750 | 0.516 | 0.531 |
| dense full s42 | 0.442 | 0.667 | 0.562 | 0.625 |
| shared frozen s43 | 0.420 | 0.429 | 0.422 | 0.422 |
| dense frozen s43 | 0.420 | 0.357 | 0.406 | 0.391 |
| shared LoRA s43 | 0.420 | 0.429 | 0.453 | 0.391 |
| dense LoRA s43 | 0.440 | 0.357 | 0.391 | 0.391 |
| shared full s43 | 0.360 | 0.500 | 0.344 | 0.359 |
| dense full s43 | 0.400 | 0.357 | 0.219 | 0.094 |

The representations are close at seed 42 K32. Seed-42 dense full is stronger at
K256; seed-43 shared full is stronger at K32/K256. These are exploratory
64-row cells with early full-arm selection, not a powered difference.

## Order robustness

Across all 192 eval rows per run, shared-prefix canonical/reverse/random
scores are exactly equal (`max abs diff 0.0`, no prediction flips). Dense has
bf16 order differences: max `0.202-0.352`, with 0-9 flips per run (dense full
s43: 9). Shared-prefix equality is structural for isolated candidate rows.

## Evaluation throughput and VRAM

Eval wall time is 384-435 s for shared and 410-458 s for dense; eval peak VRAM
is 1.44-1.46 GiB for shared and 1.75-1.81 GiB for dense. Each eval covers 192
rows across four cells and three orders.

## LSA

LSA remains a separate inference-only path. `Oaklight/lsa-sm70` is a
forward-only sparse-attention backend with host-orchestrated discrete
selection, no autograd, a required learned index map, `page_size=1`, and no
CUDA graph. It is not used for training or evaluation here. Qwen3 dense full
attention is intentional for exact, differentiable KV-cache semantics.

## Verification and limits

- `python -I results/shared_prefix_native_large_20261224/verify_evidence.py`
  passes, also under `-O`.
- Raw recomputation matched recorded accuracy, reverse accuracy, NLL, and
  Brier for all 12 runs within `1e-12`.
- All 12 train and eval PIDs returned rc 0; actual PIDs, logs, checkpoints,
  throughput, and VRAM are in `evidence.json`.
- Limits: one task type, two seeds, 64 rows per K32/K256 cell, exploratory
  selection minima, and early full-arm checkpoints.
