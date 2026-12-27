# 1024-step matched batched native shared-prefix budget (2026-12-24)

## Question

The larger batched pilot used 512 steps. This round doubles the matched budget
to 1024 steps with the same seeds 42 and 43 to test budget scaling without
changing the representation, adapter, data-role, or evaluation contracts.

## Protocol

Qwen3-0.6B, bf16, Choice, batched execution, item micro-batch 4, row batch 32,
1024 steps, batch 4 examples per step (4096 examples), 512 train rows in the
pool, 128 model-selection rows and 128 eval rows per type, `n_perm=2`, and
selection evaluation every 64 steps. Checkpoints are selected on
model-selection macro NLL only. Evaluation uses the per-item path and K=4, 32,
256 cells. The first 512 schedule steps match the earlier budget for the same
seed. Code record: `71a7b603+batched-native-budget1024`; trainer SHA-256 remains
`daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2`.

All 12 training runs and all 12 evaluation runs returned rc 0. The private
ledger has 24 START/END pairs with matching PIDs and W&B recorded as unset;
the trainer has no W&B integration. Every recorded recompute delta is <= 1e-12.

| run | selected step | selection NLL | train s | peak GiB | eval s | eval GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared frozen s42 | 960 | 0.5212 | 1237.0 | 2.86 | 756.7 | 1.46 |
| dense frozen s42 | 960 | 0.5252 | 1104.0 | 3.85 | 789.1 | 1.80 |
| shared lora s42 | 320 | 0.5152 | 2539.6 | 6.42 | 832.7 | 1.46 |
| dense lora s42 | 320 | 0.4976 | 2349.9 | 4.13 | 856.3 | 1.80 |
| shared full s42 | 256 | 0.2523 | 2150.2 | 20.85 | 768.9 | 1.46 |
| dense full s42 | 256 | 0.1546 | 2409.0 | 9.75 | 797.0 | 1.80 |
| shared frozen s43 | 128 | 0.3773 | 1267.6 | 2.95 | 732.9 | 1.44 |
| dense frozen s43 | 128 | 0.3777 | 1172.9 | 3.97 | 780.9 | 1.76 |
| shared lora s43 | 128 | 0.3641 | 2638.6 | 6.37 | 813.2 | 1.44 |
| dense lora s43 | 256 | 0.3639 | 2505.1 | 4.26 | 865.8 | 1.76 |
| shared full s43 | 512 | 0.2275 | 2258.6 | 20.66 | 767.1 | 1.44 |
| dense full s43 | 960 | 0.2206 | 2586.9 | 9.88 | 800.4 | 1.76 |

Training wall time shared vs dense: frozen 12.1% (s42) and 8.1% (s43) slower;
LoRA 8.1% and 5.3% slower; full 10.7% and 12.7% faster. Eval wall reduction,
computed as `1 - shared_wall / dense_wall`, is 2.7%-6.1%. Eval peak memory is
1.44-1.46 GiB shared vs 1.76-1.80 GiB dense.

## Accuracy and order robustness

Accuracy remains mixed. K32/K256 examples: frozen s42 is 0.594/0.453 shared vs
0.586/0.391 dense; frozen s43 is 0.453/0.367 shared vs 0.477/0.367 dense;
full s42 is 0.500/0.500 shared vs 0.406/0.375 dense; full s43 is 0.555/0.539
shared vs 0.398/0.359 dense. Selection NLL ranges overlap (0.155-0.525).
Doubling the budget does not establish a uniform accuracy advantage.

Shared-prefix order scores are exactly equal in all 6 shared runs: max
absolute difference 0, mean 0, and 0 prediction flips over 384 items per run.
Dense matched controls show max order differences 0.214-0.424 and 1-14 flips
per run. Evidence records reverse and random metrics separately per cell and
reconciles them with aggregate values.

## Limits

- Budget extension only; no new architecture, K mix, or benchmark.
- Choice only, two seeds, 128-row high-K cells, exploratory.
- Training uses batched execution while eval uses the per-item path.
- LSA and TreeChunk are related inference/training work respectively, but
  neither is used or required here.
