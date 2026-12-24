# Qwen3.5-0.8B text-only hybrid architecture pilot

**Date:** 2026-12-23 | **Branch:** `experiment/qwen35-hybrid` | **Status:** architecture inspection `已完成`; bounded real pilot `已完成`; artifact arithmetic `已验证`; reference-kernel CPU tests `已验证`; fused-kernel lane CPU tests `失败` (environment path, not this change); one in-house review `已完成` and its blocker/major findings were fixed before the reported rerun; no claims.

## Answer

`Qwen/Qwen3.5-0.8B-Base` (revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`) is a 24-layer text-only GDN hybrid: 18 Gated DeltaNet (linear-attention) layers and 6 full-attention layers, hidden size 1024. Full attention uses 8 query heads, 2 KV heads, head dimension 256 and partial rotary factor 0.25. The linear layers use conv kernel 4, 16 key/value heads of dimension 128, and a float32 recurrent state.

The shared-prefix branch holds three state kinds per row: keys and values for each full-attention layer, a conv state `[1, 6144, 4]` for each linear layer, and a recurrent state `[1, 16, 128, 128]` for each linear layer. `fork_prefix_cache` copies all three. On the real checkpoint the original cache tensor state was bit-identical after three forks, and a candidate re-run on that same untouched cache was bit-identical.

Candidate isolation holds in the tested pair: swapping two candidate rows left each row bit-identical in bf16 and fp32. One batched row and the same candidate alone differ only at kernel-reduction scale (fp32 hidden max `0.0027`), with no order-dependent leakage.

Local positions are applied and matter: a suffix that continues at the prefix length matches the dense forward within kernel-path differences (bf16 hidden max over two suffixes `0.2188`, fp32 `0.0141`); restarting the suffix at position zero moves the hidden state by `0.6094` in bf16 and `0.6169` in fp32. The linear layers take no position input, so the change is consistent with the full-attention RoPE path; no attention-only ablation was run.

Differentiable training: when autograd needs the prefix graph (grad-enabled inputs or a trainable backbone parameter), backward through a cached GDN branch fails with `one of the variables needed for gradient computation has been modified by an inplace operation` on the recurrent state. The dense path produces finite gradients for the same GDN and attention parameters. `DecisionModel._forward_options_batched` already skips the cache forward when the backbone needs gradients (`model/src/decision_model.py`). Frozen-backbone head-only use of the branch was not separately timed; the supported training path remains dense extraction.

Bounded pilot (16 R5 eval-role rows per type): dense and branch selected the same top-1 in every cell, and the accuracy columns are identical. Choice accuracy was `0.3125` at native K and K=4, and `0.2500` at K=32 and K=256. Noul was `0.5000` and Score `0.1875`. After warming both arms on identical shapes, the branch was faster for Choice (`1.87x` at K=4, `5.89x` at K=32, `7.18x` at K=256, `3.77x` at native K) and for Score (`2.34x`), but slower for Noul at K=2 (`0.94x`, i.e. branch slower): the prefix-cache and fork overhead is not amortised at two options. Peak allocated memory was higher for the branch: `1.35x` at K=256, `1.34x` at K=32, and `1.18x` at K=4/native. The branch holds up to eight row copies of the prefix state, so the observed increase follows the group width and is not monotonic in K.

BF16 branch parity is not exact on Choice: maximum probability difference was `0.011158` at native K and K=4, `0.003178` at K=32 and `0.000726` at K=256, with zero top-1 flips. Noul and Score were within `1e-6`. The shipped `RawReranker._score_option` readout had larger mean difference and flipped 2 of 16 Choice rows at native K; that is consistent with its model-dtype `lm_head` readout, but the comparison also changes prompt padding, so the readout is not isolated as the sole cause.

These are exploratory zero-shot raw-reranker numbers on a bounded subset. They are not calibrated metrics, a quality claim, or a JevBench result.

## Scope and protocol

- Data: R5 eval role, exact registered SHA-256, deterministic per-type subset of 16 items (`load_plan(..., per_type=16, subset_seed=42)`). Choice is scored at native K and at K = 4, 32 and 256; Noul and Score stay at native K (2 and 5). Smaller K keeps the gold plus a seeded subset of other options, emitted in source order; larger K appends seeded distractors from the R5 train-role choice option inventory (`6075` distinct texts). The train plan SHA-256 is checked. Eval-role option texts are never added to the pool.
- Arms: `dense` is one full forward per candidate with `use_cache=False`, using the same bucketed prefix, 64-token suffix floor, mask, continuation positions and float32 two-token readout as the branch. `branch` is one prefix forward plus one forked GDN cache per eight-row group and one batched suffix forward per group. `shipped` is the existing per-option path run on the pilot's stable labels and unpadded prompts at native K only; it is a re-labelled raw-reranker probe, not the registered baseline.
- Both arms are warmed on the first item's exact shapes before the timed pass.
- Text only. No vision tower is loaded or called. No image input, no new data, no training. Existing data was reused, so no `nemochonk-flash` generation call was needed.
- No claim files were written.

## Architecture facts

| Item | Value |
|---|---|
| Text tower | `Qwen3_5TextModel` (24 layers) |
| Linear-attention layers | 18 × `Qwen3_5GatedDeltaNet` |
| Full-attention layers | 6 × `Qwen3_5Attention`, every fourth layer |
| Hidden size | 1024 |
| Attention | 8 query heads, 2 KV heads, head_dim 256, partial rotary 0.25 |
| GDN | conv kernel 4; 16 key heads and 16 value heads × 128; recurrent state float32 |
| Cache class | `DynamicCache` with `LinearAttentionLayer` and `DynamicLayer` |
| Full-layer state | `keys` / `values` `[1, 2, L, 256]` bf16 |
| Linear-layer state | `conv_states` `[1, 6144, 4]` bf16; `recurrent_states` `[1, 16, 128, 128]` fp32 |
| State per row (measured) | 20.0 MiB at prefix 96; 24.8 MiB at 512; 42.8 MiB at 2048 |

State sizes are measured on real caches at the three prefix lengths, not extrapolated.

## Branch behaviour

| Check | Result |
|---|---|
| Cache tensor state unchanged after three forks | bit-identical |
| Candidate re-run on the same untouched cache | bit-identical |
| Candidate order swapped | rows bit-identical (bf16 and fp32) |
| Batched row vs isolated row | fp32 hidden max `0.0027`; bf16 max `0.1875` |
| Dense vs branch, continuation positions | bf16 `0.2188`; fp32 `0.0141` hidden max (two suffixes) |
| Suffix positions reset to zero | bf16 hidden max `0.6094` |
| Backward through a cached branch | `失败`: in-place recurrent-state update |
| Backward through the dense path | finite GDN and attention gradients |

## Bounded real pilot

| Cell | n | K | Acc dense | Acc branch | Acc shipped | Max prob diff d/b | Flips | Rows >1e-3 | Wall s d / b | Speedup | Options/s d / b |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| Choice native (4/5) | 16 | 4,5 | 0.3125 | 0.3125 | 0.2500 | 0.011158 | 0 | 3 | 3.56 / 0.95 | 3.77x | 19.6 / 74.0 |
| Choice K=4 | 16 | 4 | 0.3125 | 0.3125 | - | 0.011158 | 0 | 3 | 1.76 / 0.94 | 1.87x | 36.3 / 67.8 |
| Choice K=32 | 16 | 32 | 0.2500 | 0.2500 | - | 0.003178 | 0 | 3 | 13.95 / 2.37 | 5.89x | 36.7 / 216.4 |
| Choice K=256 | 16 | 256 | 0.2500 | 0.2500 | - | 0.000726 | 0 | 0 | 111.27 / 15.51 | 7.18x | 36.8 / 264.1 |
| Noul native (2) | 16 | 2 | 0.5000 | 0.5000 | 0.5000 | 0.000001 | 0 | 0 | 0.89 / 0.94 | 0.94x | 36.0 / 34.0 |
| Score native (5) | 16 | 5 | 0.1875 | 0.1875 | 0.1875 | 0.000001 | 0 | 0 | 2.20 / 0.94 | 2.34x | 36.4 / 85.1 |

Rows >1e-3 counts rows whose maximum per-option probability difference exceeds `1e-3`. No tolerance is registered.

## Verification

```bash
python -I results/qwen35_hybrid_pilot/verify_evidence.py results/qwen35_hybrid_pilot
# PASS: 6 cells, 96 item entries; architecture, parity, summary, and artifact hashes verified
```

The verifier recomputes accuracy, gold NLL, mean maximum probability and every parity statistic from the stored per-item arrays, reconciles `summary.json` against both artifacts (including rates and speedups computed from wall time), checks the architecture facts quoted above, and verifies every artifact SHA-256. It is pure standard library.

CPU tests on the reference-kernel path:

```bash
python -m pytest tests/test_qwen35_hybrid_pilot.py tests/test_hybrid_prefix.py   tests/test_marker_hybrid_cache.py tests/test_logit_scorer_hybrid.py   tests/test_qwen35_loading.py -q
# 55 passed, 1 skipped
```

The same five files in the fused-kernel lane fail on CPU tiny models because `causal_conv1d` dispatches to a CUDA-only kernel (`Expected x.is_cuda() to be true`). That environment path predates this change; the pilot itself ran in the fused environment. A full-suite attempt on a minimal remote code copy reported 3,503 passed, 125 failed and 24 skipped; every inspected failure referenced an absent `results/`/`model/experiments` artifact or a missing `.git`, not this change.

## Limits and next action

- Sixteen eval rows per type, one bounded run per cell. The accuracy figures are zero-shot raw-reranker exploration, not model quality evidence.
- BF16 parity is not exact; no universal tolerance or bit-exactness is claimed. A future fast evaluator needs a pre-registered parity gate on states, scores and prediction flips before timing is interpreted.
- Timing is one bounded cell per K on one assigned GPU slot; it is not a benchmark replication. Warm-up is applied to both arms. Absolute peak memory, device identity and process id remain in the private run record; the launch log is operator-private and reported out of band.
- The branch must not be used for backbone-gradient training. Keep dense extraction there, or detach the cache state explicitly and document the resulting gradient change.
- One in-house review was run. Its blocker (dense/branch padding-width mismatch) and major findings (cold-start timing, cache-reuse check, fp32 max reporting, distractor docstrings, verifier coverage) were fixed and the pilot and inspection were rerun; the numbers above come from the rerun.

Artifacts: `results/qwen35_hybrid_pilot/` (`arch.json`, `pilot_public.json`, `summary.json`, `verify_evidence.py`).
