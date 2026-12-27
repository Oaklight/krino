# Draft read-only data/training match and length-aware chunk audit — 2026-12-18

Status: read-only host audit complete; no canonical/data changes, no copy to workstation,
no deletion, no push. Active canonical pin: v2 `c4c07861...` (owner policy 2026-12-18);
archived v1 is historical only. Plan read: frozen plan `e191cd4c...`; eval plan
`6388641e...` on the GPU host using exact commit `5b41c16` checkout; JSON evidence
`gpu-run-cache:krino-data-audit.json` in the GPU-host run cache.

## 1. Shapes and token-length quantiles (tokenizer `Qwen/Qwen3-Reranker-0.6B`, `prompt_of(row)`, no special tokens)

- Plan file `e191cd4c...`: 19,392 answerable train rows after masking 608 `answerable=false`
  rows (20,000 raw); split field `internal_split`; all parsed rows train.
- Eval plan `6388641e...`: 127,564 parsed rows = train 69,644, val 41,232, external 16,688,
  masked 3,137. The registered benchmark-val split is 41,232 rows; the prereg primary
  endpoint `benchmark_val_rows=9,923` is the non-synthetic subset of that val split.

| population | n | P50 | P90 | P95 | P99 | max | mean | >4096 skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plan train, all | 19,392 | 251 | 1403 | 1474 | 2214 | 11576 | 488.9 | 44 |
| Plan train, choice | 9,888 | 308 | 1430.3 | 1488 | 2005 | 6558 | 585.3 | 4 |
| Plan train, noul | 5,934 | 217 | 1014.8 | 1758 | 3528.7 | 11576 | 421.3 | 39 |
| Plan train, score | 3,570 | 227 | 599 | 987.9 | 1898.3 | 4628 | 334.3 | 1 |
| Eval val split, all | 41,232 | 230 | 778 | 1448 | 2091 | 6861 | ~391 | 69 |
| Eval val, choice | 14,235 | 238 | 1100 | 1465 | 2041 | 6324 | 410.8 | 13 |
| Eval val, noul | 21,399 | 212 | 732 | 1420.3 | 2399.1 | 6861 | 383.2 | 52 |
| Eval val, score | 5,598 | 256 | 623.3 | 1202.1 | 2028.1 | 5033 | 374.6 | 4 |
| Eval external split | 16,688 | 244 | 895.3 | 1900 | 7545 | 10411 | ~? | 354 |

- Train >4096 skipped: 44/19,392 (0.23%) — noul 39, choice 4, score 1; longest skipped
  11,576 tokens; capped train = 19,348 rows. Eval val skipped 69/41,232 (0.17%).
- Length tail is driven by noul (P99 3528.7, max 11576) and eval external rows
  (P99 7545); choice/score max are 6558/4628 (plan train) and 6324/5033 (eval val).

## 2. Rank imbalance (world=8, batch_rows=8, strided shard as registered)

- Global per-rank tokens: 1,132,669–1,185,216 (rows 2,418–2,419); max/min = **1.046**,
  max/mean = **1.024** (mild global imbalance).
- Per-step batch token sum across ranks: median max/min = **1.40**, P90 = **4.33**,
  max = **10.846**; step 1 rank sums = [1966, 4775, 1869, 1733, 2914, 2614, 4927, 2328].
  Strided deal leaves heavy per-step skew; `--balance-rows`/bucketing was not in the
  registered command.

## 3. Chunk padding amplification and forwards/step (all 8 ranks × 303 steps, budget×ratio grid, max_rows=8)

| budget | ratio | avg fwd/step/rank | max fwd | % steps 1 fwd | single-row chunks | padded/real | avg padded tok/fwd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 1.0 | 1.156 | 2 | 84.4 | 3 | 2.488 | 8239 |
| 8192 | 1.5 | 2.929 | 7 | 11.4 | 2201 | 1.539 | 2010 |
| 8192 | 2.0 | 2.323 | 5 | 21.5 | 1129 | 1.610 | 2652 |
| 16384 | 1.0 | 1.000 | 1 | 100.0 | 0 | 2.536 | 9705 |
| 16384 | 1.5 | 2.794 | 7 | 24.3 | 2201 | 1.554 | 2128 |
| 16384 | 2.0 | 2.184 | 5 | 35.1 | 1145 | 1.634 | 2863 |
| 32768 | 1.0 | 1.000 | 1 | 100.0 | 0 | 2.536 | 9705 |
| 32768 | 1.5 | 2.794 | 7 | 24.3 | 2201 | 1.554 | 2128 |
| 32768 | 2.0 | 2.184 | 5 | 35.1 | 1145 | 1.634 | 2863 |

- `ratio>1` splits nearly every batch into many small/single-row chunks (2201 single-row
  chunks at 1.5), losing batching and reintroducing serial-shape forwards/attention
  surface; `ratio=1` is the only useful pure batch setting.
- 8192/ratio1 splits only ~15.6% of steps (max 2 forwards) and has slightly lower padded
  amplification (2.49 vs 2.54) for a modest extra forward; 16384 and 32768/ratio1 are
  identical (max step batch sum < 16384): exactly 1 forward/step, padded/real 2.54,
  avg 9,705 padded tokens/forward vs 3,826 real. 32768 and 16384 are operationally
  equivalent for this plan; no benefit to 32768 over 16384 on this data.
- Even at 1 forward/step, ~2.5x token padding is the core cost/attention-shape change;
  a length-aware policy should treat this as a new numerical method, not a tolerance.

## 4. Benchmark representativeness

- `world8_rank0` first 2 batches: step1 tokens sum 1966 max 512 (padded pow2 4096);
  step2 sum 6988 max 3920 (padded 32768; max > P99=2214). `world4_rank1` step1 sum 4862
  max 3102 (padded 32768; ratio 6.74), step2 sum 2527 max 680 (padded 8192).
- The benchmark's two-step helper runs therefore sample extreme padded shapes (one at
  ratio ~6.7) and one low step; they are not a steady-state sample of the 303-step
  distribution (mean padded/real 2.54, mean ~9705 padded tokens/forward at ratio1).
  The observed +4.81% BF16 drift came from such an extreme 3102-token batch; do not
  generalize 4.81% to all steps, and do not set a tolerance from it. Need bounded
  multi-step/representative-batch audit and a fixed reference method.

## 5. Known corpus defects (research/54, 55, 66) — fixed vs accepted residual

Fixed/closed by freeze/reconcile:
- Canonical v2 `c4c07861...` is the active selection with published split; split drift
  mapped (`591`/`565` rows) and no id/label/state changes; active spec pins v2.
- Heldout hash metadata updated (`aeb3c43b...`); historical ids retained.
- HF lock 273 entries: 2 stale synthetic family files corrected; 4 teacher_labels files
  locked; derived manifest 39/39 complete; authoritative store + mirror 309/309 files
  deep-verify 0 errors; 273/273 lock verified on both legacy GPU roots.

Accepted residual / open gates:
- HF `derived/manifest.json` metadata publish blocked HTTP 403 (no remote change); GPU
  shared `ml_lab` mount absent (SSH/rsync mirror active); 7 remote files outside lock
  preserved; older historical plans outside frozen set remain pinned only.
- Teacher-label noise: Jev agreement 74.4% target-30K (score 54.2% exact) / 83.6%
  residual-20K; 650 residual noul rows lack `jev` key.
- Source label defects accepted in corpora: STS-B sentinel (1,379 eval rows label 0.0);
  typed-decisions string bools 124/70 and numeric strings 85/108; 1,905 fractional score
  rows (undefined integer accuracy); 2,000 choice abstention rows withhold gold.
- Coverage/benchmark defects: demand mismatch (corpus 61.9% Classification vs JevBench
  46.8%; Scoring 18 items); 24/72 original JevBench items degenerate constant-answer;
  pairwise path excludes noul (listwise includes since #264); six published heads trained
  on pre-policy corpus without licence field; train_residual near-dup cluster follow-up.
- These are recorded/accepted residuals; active audit does not change canonical bytes.
