# Unified readouts on a real checkpoint: GPU gate (parity, order stability, cost)

Status: `已完成` and `已验证` for the cells below. Frozen zero-shot readouts only; **no training was run**. Items are synthetic and content-free (exact-length random words), so this measures cost, numerical parity and position dependence, **not accuracy**. Accuracy on JevBench for these frozen arms is in `research/316` (peer branch) and is near chance.

## Setup (identical for every cell)

One GPU host, one device per process, bf16 weights, SDPA attention (the tree arm refuses any other implementation), batch of one item, 128 state tokens, 16 tokens per option exactly (asserted per item), template `plain`, canonical order for timing. Checkpoints: `Qwen/Qwen3-0.6B-Base` and `Qwen/Qwen3-Reranker-0.6B`, both through the same prompt style and the same runner (`model/src/unified_runner.py`). Latency is end to end (tokenisation + forward + read), CUDA-synchronised, 2 warmups then up to 20 reps within a 60 s cell budget. The timing runs started on a GPU with no other CUDA process (the queue checks this at launch; a later arrival on that GPU was not excluded); the parity and stability runs shared a lightly loaded GPU and report no timing.

Commits: timing `3a29291`; parity and stability `0f98bac` (same readout code; `3a29291` only added a cache for panel-2 code selection). A first timing pass at `0f98bac` is kept as `repeat_*_pre_codecache.jsonl`: it differs only for panel-2 at K >= 128, where the uncached tokenizer scan was inside the timed call (298 ms at K=256 against 50 ms cached). That is a measurement defect, fixed, with a test. Artifacts: `results/arch_gate/`. Script: `model/scripts/arch_gate_gpu.py`; tables: `model/scripts/summarize_arch_gate.py`.

### Cost: base (`Qwen/Qwen3-0.6B-Base`, bfloat16, sdpa, commit 3a29291)

p50 / p95 per item, peak activation memory, backbone calls `c` and sequences `s`.

| K | pointwise | panel2 | chain | tree |
|---|---|---|---|---|
| 2 | 20 / 20 ms, 0.06 GiB, 1c/2s | 20 / 20 ms, 0.02 GiB, 1c/1s | 20 / 20 ms, 0.03 GiB, 1c/1s | 21 / 21 ms, 0.03 GiB, 1c/1s |
| 8 | 22 / 22 ms, 0.25 GiB, 1c/8s | 20 / 20 ms, 0.04 GiB, 1c/1s | 20 / 20 ms, 0.05 GiB, 1c/1s | 22 / 22 ms, 0.05 GiB, 1c/1s |
| 32 | 66 / 66 ms, 0.51 GiB, 2c/32s | 21 / 21 ms, 0.10 GiB, 1c/1s | 22 / 22 ms, 0.15 GiB, 1c/1s | 24 / 24 ms, 0.15 GiB, 1c/1s |
| 128 | 257 / 258 ms, 0.51 GiB, 8c/128s | 26 / 26 ms, 0.34 GiB, 1c/1s | 42 / 42 ms, 0.55 GiB, 1c/1s | 53 / 54 ms, 0.58 GiB, 1c/1s |
| 256 | 508 / 509 ms, 0.51 GiB, 16c/256s | 50 / 52 ms, 0.67 GiB, 1c/1s | 89 / 90 ms, 1.08 GiB, 1c/1s | 134 / 134 ms, 1.22 GiB, 1c/1s |
| 512 | 1010 / 1012 ms, 0.51 GiB, 32c/512s | refused | 206 / 207 ms, 2.13 GiB, 1c/1s | 383 / 384 ms, 2.73 GiB, 1c/1s |

### Stability and parity: base

Order stability, canonical vs reverse / shuffled display (Spearman of the score vector; top-1 agreement):

| K | pointwise | panel2 | chain | tree |
|---|---|---|---|---|
| 2 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.25, rho_shuf +0.25, top1 0.38/0.62 | rho_rev -1.00, rho_shuf -0.25, top1 0.00/0.38 | rho_rev +0.25, rho_shuf +0.50, top1 0.25/0.50 |
| 8 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.43, rho_shuf -0.05, top1 0.00/0.00 | rho_rev -0.35, rho_shuf -0.14, top1 0.25/0.00 | rho_rev +0.35, rho_shuf +0.76, top1 0.00/0.25 |
| 32 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.28, rho_shuf -0.00, top1 0.00/0.00 | rho_rev -0.73, rho_shuf +0.14, top1 0.00/0.00 | rho_rev +0.48, rho_shuf +0.48, top1 0.25/0.25 |
| 128 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.85, rho_shuf +0.02, top1 0.00/0.00 | rho_rev -0.44, rho_shuf +0.12, top1 0.00/0.00 | rho_rev +0.34, rho_shuf +0.28, top1 0.00/0.12 |
| 256 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.49, rho_shuf -0.01, top1 0.00/0.00 | rho_rev -0.46, rho_shuf +0.08, top1 0.00/0.00 | rho_rev +0.36, rho_shuf +0.45, top1 0.00/0.00 |
| 512 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | - | rho_rev -0.15, rho_shuf +0.03, top1 0.00/0.00 | rho_rev +0.28, rho_shuf +0.34, top1 0.00/0.00 |

| dtype | K | max abs dh | max abs d margin | margin scale | top1 agree |
|---|---|---|---|---|---|
| bfloat16 | 8 | 1.7500 | 0.1250 | 1.25 | 1 |
| bfloat16 | 32 | 2.2500 | 0.2500 | 1.12 | 0 |
| bfloat16 | 128 | 1.7500 | 0.2500 | 1.12 | 0 |
| float32 | 8 | 0.0002 | 0.0000 | 1.18 | 1 |
| float32 | 32 | 0.0002 | 0.0000 | 1.19 | 1 |
| float32 | 128 | 0.0002 | 0.0000 | 1.10 | 1 |

| K | readout | max rel diff | spearman | top1 agree | items |
|---|---|---|---|---|---|
| 8 | pointwise | 0.229 | 0.804 | 0.75 | 4 |
| 8 | panel2 | 0.009 | 0.958 | 1.00 | 4 |
| 8 | chain | 0.118 | 0.976 | 0.75 | 4 |
| 8 | tree | 0.138 | 0.976 | 1.00 | 4 |
| 32 | pointwise | 0.252 | 0.780 | 0.50 | 4 |
| 32 | panel2 | 0.011 | 0.996 | 0.75 | 4 |
| 32 | chain | 0.051 | 0.984 | 1.00 | 4 |
| 32 | tree | 0.146 | 0.897 | 0.50 | 4 |
| 128 | pointwise | 0.244 | 0.827 | 0.25 | 4 |
| 128 | panel2 | 0.012 | 1.000 | 0.75 | 4 |
| 128 | chain | 0.096 | 0.984 | 0.75 | 4 |
| 128 | tree | 0.162 | 0.814 | 0.25 | 4 |


### Cost: reranker (`Qwen/Qwen3-Reranker-0.6B`, bfloat16, sdpa, commit 3a29291)

p50 / p95 per item, peak activation memory, backbone calls `c` and sequences `s`.

| K | pointwise | panel2 | chain | tree |
|---|---|---|---|---|
| 2 | 20 / 20 ms, 0.06 GiB, 1c/2s | 20 / 20 ms, 0.03 GiB, 1c/1s | 20 / 20 ms, 0.03 GiB, 1c/1s | 21 / 21 ms, 0.03 GiB, 1c/1s |
| 8 | 22 / 23 ms, 0.25 GiB, 1c/8s | 20 / 20 ms, 0.04 GiB, 1c/1s | 20 / 20 ms, 0.05 GiB, 1c/1s | 22 / 22 ms, 0.05 GiB, 1c/1s |
| 32 | 65 / 65 ms, 0.51 GiB, 2c/32s | 21 / 21 ms, 0.10 GiB, 1c/1s | 22 / 22 ms, 0.15 GiB, 1c/1s | 24 / 24 ms, 0.15 GiB, 1c/1s |
| 128 | 256 / 256 ms, 0.51 GiB, 8c/128s | 26 / 26 ms, 0.34 GiB, 1c/1s | 42 / 42 ms, 0.55 GiB, 1c/1s | 53 / 53 ms, 0.58 GiB, 1c/1s |
| 256 | 505 / 506 ms, 0.51 GiB, 16c/256s | 49 / 50 ms, 0.66 GiB, 1c/1s | 89 / 90 ms, 1.08 GiB, 1c/1s | 134 / 135 ms, 1.22 GiB, 1c/1s |
| 512 | 1002 / 1004 ms, 0.51 GiB, 32c/512s | refused | 208 / 208 ms, 2.13 GiB, 1c/1s | 385 / 388 ms, 2.73 GiB, 1c/1s |

### Stability and parity: reranker

Order stability, canonical vs reverse / shuffled display (Spearman of the score vector; top-1 agreement):

| K | pointwise | panel2 | chain | tree |
|---|---|---|---|---|
| 2 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.25, rho_shuf +0.25, top1 0.38/0.62 | rho_rev -1.00, rho_shuf -0.25, top1 0.00/0.38 | rho_rev +0.00, rho_shuf +0.25, top1 0.50/0.62 |
| 8 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.67, rho_shuf -0.20, top1 0.00/0.12 | rho_rev +0.34, rho_shuf -0.01, top1 0.00/0.12 | rho_rev +0.27, rho_shuf +0.42, top1 0.38/0.38 |
| 32 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev +0.24, rho_shuf -0.02, top1 0.00/0.25 | rho_rev +0.20, rho_shuf +0.13, top1 0.00/0.00 | rho_rev -0.24, rho_shuf -0.27, top1 0.00/0.00 |
| 128 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev -0.74, rho_shuf +0.04, top1 0.00/0.12 | rho_rev -0.35, rho_shuf -0.04, top1 0.00/0.00 | rho_rev -0.16, rho_shuf -0.08, top1 0.00/0.00 |
| 256 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | rho_rev +0.06, rho_shuf -0.03, top1 0.00/0.00 | rho_rev -0.17, rho_shuf -0.09, top1 0.00/0.00 | rho_rev +0.20, rho_shuf +0.09, top1 0.00/0.00 |
| 512 | rho_rev +1.00, rho_shuf +1.00, top1 1.00/1.00 | - | rho_rev +0.04, rho_shuf +0.12, top1 0.00/0.00 | rho_rev -0.24, rho_shuf -0.09, top1 0.00/0.00 |

| dtype | K | max abs dh | max abs d margin | margin scale | top1 agree |
|---|---|---|---|---|---|
| bfloat16 | 8 | 1.5000 | 0.1250 | 2.38 | 1 |
| bfloat16 | 32 | 1.5000 | 0.1875 | 3.44 | 1 |
| bfloat16 | 128 | 1.7500 | 0.1875 | 2.50 | 1 |
| float32 | 8 | 0.0001 | 0.0000 | 2.43 | 1 |
| float32 | 32 | 0.0002 | 0.0000 | 3.58 | 1 |
| float32 | 128 | 0.0002 | 0.0000 | 2.54 | 1 |

| K | readout | max rel diff | spearman | top1 agree | items |
|---|---|---|---|---|---|
| 8 | pointwise | 0.039 | 0.946 | 1.00 | 4 |
| 8 | panel2 | 0.016 | 1.000 | 1.00 | 4 |
| 8 | chain | 0.124 | 0.994 | 1.00 | 4 |
| 8 | tree | 0.087 | 0.940 | 0.75 | 4 |
| 32 | pointwise | 0.041 | 0.974 | 0.75 | 4 |
| 32 | panel2 | 0.012 | 0.998 | 0.50 | 4 |
| 32 | chain | 0.315 | 0.969 | 0.75 | 4 |
| 32 | tree | 0.058 | 0.984 | 1.00 | 4 |
| 128 | pointwise | 0.032 | 0.985 | 0.50 | 4 |
| 128 | panel2 | 0.010 | 1.000 | 1.00 | 4 |
| 128 | chain | 0.535 | 0.954 | 0.75 | 4 |
| 128 | tree | 0.106 | 0.975 | 0.75 | 4 |


### Joint (Decision V1) readout, bare backbone, fixed 16,384-token sequence

`model/scripts/bench_joint_r1r3_gpu.py`, base checkpoint, batch 1, p50 / p95 ms. **Contended**: another process shared the GPU during this run, so latencies are upper bounds; peak activation was 2.16 GiB in every cell. One backbone call per forward in every cell (asserted by the script). The sequence length is fixed, so latency here tracks length, not K; this is not the equal-option-length sweep above.

| variant | K=2 | 8 | 32 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| frozen_linear | 181/186 | 182/183 | 182/204 | 182/235 | 187/252 | 255/395 |
| frozen_joint | 183/268 | 200/373 | 196/371 | 210/372 | 189/380 | 250/375 |
| lora_joint | 196/390 | 197/376 | 221/283 | 223/280 | 275/283 | 303/356 |
| lora_merged | 208/330 | 209/326 | 267/346 | 204/328 | 254/332 | 271/333 |

## What the gate shows

1. **Tree mask is correct on real weights.** In fp32 the one-forward tree readout equals the exact replicated causal fallback (max hidden difference 2e-4, margin difference 0.0000) at K = 8, 32, 128, both families. In bf16 the same comparison differs by 0.125 to 0.25 in margin against a margin scale of about 1.1 to 3.4, and top-1 flips in 2 of 6 bf16 cells (base, K = 32 and 128). The difference is bf16 noise, not a mask error, but it is as large as the score spread on content-free items.
2. **bf16 changes decisions.** bf16 against fp32 on the same items: top-1 agreement 0.25 to 1.0 (4 items per cell); Spearman 0.78 to 1.0. Pointwise on the base checkpoint is among the worst (top-1 0.25 at K = 128, tied with tree). Panel-2 has the smallest relative score difference (about 0.01) yet top-1 still moves. Any accuracy comparison between readouts that differ by less than this noise floor needs fp32 or a pre-registered tolerance.
3. **One forward, K scores.** Chain, tree and panel-2 ran as 1 call and 1 sequence at every K (guard enforced). Pointwise is K sequences in ceil(K/16) calls. All four are exact for K = 2 to 512 except panel-2, which is **refused at K = 512** (304 single-token codes; no fallback).
4. **Cost.** At K = 256: pointwise 508 ms, panel-2 50 ms, chain 89 ms, tree 134 ms (base). At K = 512: pointwise 1,010 ms, chain 206 ms, tree 383 ms. Peak activation at K = 512: pointwise 0.51 GiB (micro-batches of 16), chain 2.1 GiB, tree 2.7 GiB (the explicit `T x T` mask is part of that). The tree costs 1.3 to 1.9 times the chain at K >= 128 because the explicit mask rules out the flash kernel. K = 2 to 32 is flat near 20 ms, the per-call overhead floor.
5. **Position dependence is large for every set-aware readout and zero for pointwise.** On content-free items a position-free scorer must give the same ranking under reversal. Pointwise does (Spearman +1.00 at every K). Panel-2 and chain give a *negative* Spearman under reversal at most K (down to -0.85), the signature of scores that follow display position and not the candidate. On the base checkpoint tree is the least position-dependent (Spearman +0.28 to +0.48 under reversal) but not invariant, because the candidate order inside the shared prefix still matters. On the reranker checkpoint tree is mixed (-0.25 to +0.20), so no readout ordering by position stability holds across both families. Top-1 under reversal is 0.00 for nearly all set-aware cells. n = 8 items per cell (2 at K >= 256), so single cells are noisy; the sign pattern across K and both families is the evidence.

## Not shown

* Accuracy, calibration, any trained arm, and the pairwise arm (owned by the latency-matrix session, which also holds the K = 256 train-step probes).
* Real-checkpoint K = 256 **backward** memory (that session's probe).
* Joint timing on an uncontended GPU at equal option length.
* A bf16 versus fp32 comparison with more than 4 items per cell.
