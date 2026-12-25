# Bounded Qwen3-4B matched native shared-prefix pilot (2026-12-24)

## Question

Does the batched native shared-prefix candidate-local path scale from Qwen3-0.6B
to Qwen3-4B while preserving candidate isolation, local positions, prefix
gradients, and exact order equality? This is a bounded scaling pilot, not a
throughput or accuracy claim.

## Model and admission checks

Model: `Qwen/Qwen3-4B`, revision
`1cfa9a7208912126459214e8b04321603b3df60c`, config SHA-256
`8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a`.
It is a standard full-attention `Qwen3ForCausalLM`, so the existing DynamicCache
path applies. Trainer implementation SHA-256 is unchanged:
`daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2`.
Code record: `e40eb3c5+qwen3-4b-pilot`.

Before the matched launch, one-step jobs exercised full shared, full dense,
LoRA shared, and LoRA dense. All four returned rc 0. Full shared and full dense
peaked at 75.815 and 75.838 GiB; their fp32-master preflight recorded `ok=true`,
3,633,511,936 parameters, 58,136,190,976 required bytes, and positive remaining
memory above the configured reserve. LoRA shared/dense smokes peaked at 8.723
and 8.245 GiB. These measurements, not the earlier document-based estimate,
are the admission evidence. The four records, PIDs, and sanitized START/END
events are in `preflight` and `preflight_ledger` in `evidence.json`; raw logs
remain in the private preflight ledger.

## Protocol

Qwen3-4B, bf16, Choice, batched execution, item micro-batch 2, row batch 8,
candidate batch 2, 32 steps, batch 2 examples per step (64 examples), 128 train
rows in the pool, 32 model-selection rows and 32 eval rows per type, `n_perm=2`,
selection every 8 steps. Arms: frozen/LoRA/full x seeds 42/43 x dense/shared,
12 runs. Checkpoints are selected on model-selection macro NLL only. Evaluation
uses the per-item path and K=4/32 cells. All 12 training and 12 evaluation runs
returned rc 0; every eval has 64 prediction rows and an existing log. The
private ledger has 24 START/END pairs with matching PIDs and W&B unset.

| run | selected step | selection NLL | train s | train GiB | eval s | eval GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared frozen s42 | 32 | 0.4398 | 183.0 | 8.52 | 103.4 | 7.79 |
| dense frozen s42 | 32 | 0.4399 | 142.9 | 9.18 | 145.7 | 8.06 |
| shared lora s42 | 32 | 0.4397 | 321.4 | 11.61 | 109.1 | 7.80 |
| dense lora s42 | 32 | 0.4374 | 267.1 | 10.23 | 146.6 | 8.07 |
| shared full s42 | 8 | 0.4502 | 372.0 | 75.82 | 160.2 | 7.79 |
| dense full s42 | 8 | 0.4780 | 351.4 | 75.91 | 195.1 | 8.06 |
| shared frozen s43 | 32 | 0.3924 | 181.7 | 8.58 | 102.0 | 7.76 |
| dense frozen s43 | 32 | 0.4091 | 148.0 | 9.20 | 139.0 | 7.99 |
| shared lora s43 | 32 | 0.3884 | 309.7 | 11.85 | 107.9 | 7.77 |
| dense lora s43 | 32 | 0.4038 | 259.2 | 10.26 | 143.2 | 8.01 |
| shared full s43 | 8 | 0.2713 | 347.2 | 75.82 | 163.0 | 7.76 |
| dense full s43 | 32 | 0.2537 | 361.5 | 75.91 | 199.0 | 7.99 |

Training wall time shared vs dense: frozen 28.1% (s42) and 22.8% (s43) slower;
LoRA 20.3% and 19.5% slower; full 5.9% slower for s42 and 3.9% faster for s43.
Eval wall reduction, `1 - shared_wall / dense_wall`, is 17.9%-29.0%. Eval peak
memory is 7.76-7.80 GiB shared vs 7.99-8.07 GiB dense. Full training peaks are
75.82-75.91 GiB on either representation; this bounded configuration has
limited headroom and is not a general 4B full-FT recommendation.

## Accuracy and order robustness

Accuracy is mixed and the cells are small. K32 accuracy: shared/dense frozen
s42 0.625/0.719, frozen s43 0.531/0.531; LoRA s42 0.656/0.656, LoRA s43
0.562/0.531; full s42 0.625/0.625, full s43 0.406/0.406. K4 native/subset
results also vary by arm and seed. Selection NLL spans 0.2537-0.4780. No
accuracy advantage is claimed.

Shared-prefix order scores are exactly equal in all 6 shared runs: max absolute
difference 0, mean 0, and 0 prediction flips over 64 items per run. Dense
controls show max order differences 0.0606-0.1124 and 0-1 flips per run. The
small flip count is a property of this bounded pilot, not evidence that dense
order sensitivity disappears at scale. Reverse and random metrics are recorded
separately per cell and reconciled with aggregates.

## Limits

- Bounded 32-step, 64-example pilot; two seeds and 32-row K32 cells.
- Full-arm memory headroom is limited; no larger batch or longer-budget claim.
- Training uses batched execution while eval uses the per-item path.
- LSA, TreeChunk, and the Qwen3.5 GDN functional branch are separate paths and
  were not used.
