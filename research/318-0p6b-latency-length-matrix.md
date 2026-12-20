# 318 — Qwen3-Reranker-0.6B latency and length matrix: native, panel-2, chain, tree and pairwise, with K=256 train-step cost — 2026-12-19

**Status:** inference matrix, K=256 train-step probe, pairwise quality and cross-card repeat `已完成` for the cells below. Code commit `f057cd8` (branch `experiment/latency-length-matrix`, local only, not pushed). Every result file records that commit. No training run was made: the train probe is one optimiser step per cell. LoRA is `未开始`: `peft` is not installed in the benchmark environment.

Artifacts (all in `results/latency_matrix/`): `matrix.jsonl` (864 timed cells plus refusals), `matrix_repro_gpu5.jsonl`, `train.jsonl`, `quality.json`, `validate.json`. Code: `model/evaluation/latency_matrix.py`, `model/scripts/bench_latency_matrix.py`; tests `tests/test_latency_matrix.py` (20, torch-free, run on the laptop) and `tests/test_latency_matrix_torch.py` (5, need torch). All 25 passed on the GPU host; only the 20 ran locally.

## 0. Answers first

1. **Cost order at K=256, 1,024 context tokens, 64 content tokens per option** (p50 ms): panel-2 230, chain 291, marker 305, tree 656, native pointwise 2,636, native with shared-prefix KV 548, full pairwise 2,030, pairwise with batched comparisons 2,025, pairwise with shared-prefix KV 1,004. One-forward arms are 9–11x cheaper than native; the tree costs 2.25x the chain because its 4D mask leaves the fused causal kernel (GPU time 610 vs 252 ms).
2. **Full pairwise (tree + top-3 + 6 comparison forwards) is 3.1x the tree at K=256 and 6.4x at K=8.** The six comparisons re-run the whole list six times (130k processed tokens vs 21k for the tree). Batching the six prompts removes launch overhead only: 107 vs 167 ms at K=8, no gain at K=256 (2,025 vs 2,030 ms) because the arm is compute-bound. Sharing the list's KV cache across the six comparisons cuts processed tokens 3.3x (130k to 39k) and p50 2.0–2.2x at K≥32 (2,030 to 1,004 ms at K=256). It is not a single joint forward: it is 3 backbone calls and 8 sequences.
3. **Training is not forward cost.** One optimiser step at K=256 costs 3.4–3.7x the same no-grad forward without checkpointing and 4.3–4.6x with it (`train.jsonl`: wall step over `fwd_nograd_ms`, 58 cells). The tree needs gradient checkpointing from about 24k tokens: without it the tree ran out of memory at ctx 4096 c=64 (24k tokens), ctx 8192 c=64 (28k) and c=128 (37k) for ctx 128, 1024 and 4096.
4. **Accuracy and stability do not follow the cost.** On 231 JevBench items, pairwise 0.502 vs tree 0.420 in canonical order (McNemar p = 0.090), 0.429 vs 0.403 reversed (p = 0.59), 0.498 vs 0.429 shuffled (p = 0.13). No order reaches p < 0.05. Share of items on which all three orders pick the same candidate: 0.22–0.31 for every arm. At K=32 every arm is near chance and agreement is 0.7–2.2%.
5. **Hardware repeat:** two physical cards of the same model gave p50 within 1.0% on 26 of 28 repeated cells; the other two differ by 1.1% and 3.5% (section 4).

## 1. What was run

Model `Qwen/Qwen3-Reranker-0.6B`, bf16 weights, **batch = one item** (native: padded batches of 16 candidates), attention `sdpa` (enforced: the tree arms pass a boolean 4D mask that eager attention would add to the scores instead of applying; the script raises on any other implementation, and each file records it). Same hardware for every inference cell: one NVIDIA H100 NVL per process, torch 2.11.0+cu128, CUDA runtime 12.8, one process per card, card identity as `uuid_sha8` in each file's meta line. Arms are the pilot's own functions (`lmhead_pilot.py`), wrapped in a reader that counts backbone calls, sequences, processed tokens (padding included), tokenisation time and CUDA-event time. The tokenised prompt is rebuilt every repetition.

Axes: instruction + context {128, 1024, 4096, 8192} tokens (24 of them the question), per-option content {16, 64, 128, 256}, K {2, 8, 32, 64, 128, 256, 512}: 112 shape cells per arm, nine arms. Text is built from words that are single tokens both bare and after a space, so the axis value is the exact token count (checked with the real tokenizer on 3 shapes: 128/1024/8192 context and 16/64/256 content, exact). Ids, codes, slots and wrappers add tokens; the table columns give the processed total. One seeded synthetic item per cell, timed repeatedly (latency depends on shape, not words). Per cell: one untimed warm run, then 3–20 repetitions within a 12 s budget. **p95 is reliable only at n = 20 (366 of 864 cells); the rest carry `p95_reliable: false` and their p95 is near the maximum.**

Native pointwise = the pilot's `native_from_options`: K independent prompts, no KV reuse. `native_prefixkv` is a labelled optimisation: the query's KV is computed once and copied per batch of 16. `pairwise_*` = tree forward, top-3, then 6 ordered comparisons; `full` is the pilot's code, `batched` puts the six full prompts in one right-padded batch, `prefixkv` runs the list prompt once and the six suffixes over its (expanded) KV.

**Validity of the variants** (`validate.json`, 4 shapes, real weights): the winner is identical for both optimised pairwise variants and for native-prefixkv in 4 of 4; comparison margins differ from a sequential reference by at most 0.25 (reference range 3.6–6.2); native-prefixkv margins differ from native by 0.13–0.44 where a batch-shape change alone moves native by 0.31. That is bf16 noise, not equality. Torch unit tests show fp32 equality at 1e-5 for the tree slots, padding and prefix KV.

## 2. Inference latency (p50 / p95 ms)

ctx 1,024, content 64:

| arm | K=2 | 8 | 32 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| native | 26/26 | 79/79 | 337/338 | 1343/1345 | 2636/2641 | 5231/5248 |
| native, prefix KV | 46/46 | 47/48 | 89/89 | 285/290 | 548/550 | 1072/1074 |
| panel-2 | 23/23 | 24/24 | 30/30 | 102/103 | 230/231 | capacity |
| marker (joint C) | 23/23 | 24/24 | 35/35 | 132/134 | 305/306 | window |
| list-then-score chain | 23/23 | 24/24 | 34/34 | 127/129 | 291/292 | window |
| list-then-score tree | 25/25 | 26/26 | 46/46 | 225/226 | 656/663 | window |
| pairwise, full | 71/71 | 167/167 | 226/227 | 838/842 | 2030/2032 | window |
| pairwise, batched | 50/51 | 107/107 | 217/217 | 816/819 | 2025/2027 | window |
| pairwise, prefix KV | 71/71 | 74/74 | 103/104 | 394/396 | 1004/1005 | window |

ctx 128, content 16 (short): panel-2 22 ms at K=8, 26 at K=128, 49 at K=256; chain 90, tree 140, native 505 at K=256; K=512 chain 209, tree 404, native 1000; panel-2 and pairwise at K=512 refuse (capacity). ctx 8,192, content 256: native at K=256 25,043 ms vs native-prefixkv 3,266; every one-forward arm is `window` at K≥128.

- **Floor.** One forward at small K is host-bound at about 22–24 ms (28 layers of kernel launches plus tokenisation); K=2 to 8 is flat for every one-forward arm. Native at K=2 (26 ms) is no slower than panel-2; prefix KV is slower there (46 ms) because of its extra call and copy.
- **Where the time goes at K=256** (ctx 1024, c 64, p50): tokenisation 26–36 ms for one-forward arms, 381 ms for native, 185 ms for full pairwise (it tokenises six full prompts); host orchestration 3–14 ms for one-forward arms.
- **Peak VRAM** (allocated, includes 1.2 GiB bf16 weights): panel-2 3.5, chain 4.0, marker 4.1, tree 5.1, native 3.7, pairwise full 5.1, batched 15.5, prefix KV 13.6 GiB. Batched and prefix-KV pairwise hold the six-fold expanded activations or KV.
- **Boundaries, all recorded rather than assumed** (`status` in `matrix.jsonl`): panel-2 and all pairwise arms refuse K=512 for lack of single-token codes (capacity; 304 in the space form); all one-forward arms stop at the 40,960-token window (e.g. ctx 1024, c 64, K=512 for chain/tree/marker; ctx 128, c 256, K≥256); native-prefixkv ran all 112 cells; native ran 109 and omitted 3 by the pre-set 5M-token cap (ctx 8192, K=512, content 64/128/256). No cell ran out of memory in inference.
- **Native p95** is from 3 repetitions in the heavy cells; read it as a range.
- **GPU time.** CUDA-event time covers the backbone calls and is the number used above. The profiler's summed device time is roughly 2x the event time on the same run (50 vs 27 ms in `validate.json`, 231 vs 106 ms at K=128 chain) and reproduces; the cause is `未确认`, so `gpu_kernel_ms` is in the files but is not quoted.
- **Control drift.** A fixed cell (panel-2, ctx 1024, c 64, K=8) was re-timed between arms: first run 19.8 ms, then 23.7–24.2 ms for seven arms, 24.9 ms (native) and 25.1 ms (end) while four jobs shared the host. Cell-to-cell differences under about 5% are inside this drift.

## 3. K=256 train-step probe (`train.jsonl`)

Regime: full fine-tune, fp32 master weights, bf16 autocast, fused AdamW, batch of one item, one optimiser step per cell (1 warm + 3 timed), loss = softmax cross-entropy over the K slot margins (gold fixed; shape cost only). Checkpointing off/on. Not LoRA. Optimiser step 6–8 ms in every cell; resident weights 2.2 GiB.

ctx 1,024 (p50 ms, peak GiB), K=256:

| arm | content | tokens | no-grad fwd | fwd | bwd | step wall | peak, no ckpt | wall / peak, ckpt |
|---|---|---|---|---|---|---|---|---|
| chain | 16 | 8,978 | 88 | 89 | 205 | 299 | 27.7 | 390 / 9.8 |
| tree | 16 | 8,722 | 146 | 142 | 357 | 515 | 32.1 | 643 / 10.0 |
| marker | 16 | 9,736 | 96 | 97 | 226 | 329 | 29.3 | 421 / 9.8 |
| chain | 64 | 21,266 | 263 | 269 | 659 | 935 | 54.3 | 1194 / 11.5 |
| tree | 64 | 21,010 | 643 | 624 | 1526 | 2160 | 79.4 | 2788 / 12.8 |
| marker | 64 | 22,024 | 277 | 287 | 692 | 984 | 55.9 | 1251 / 11.6 |
| chain | 128 | 37,650 | 642 | 636 | 1577 | 2219 | 89.8 | 2837 / 14.7 |
| tree | 128 | 37,394 | 1801 | 1751 | 6269 | 8029 | OOM | 8029 / 18.7 |
| marker | 128 | 38,408 | 664 | 654 | 1645 | 2310 | 91.3 | 2940 / 14.9 |

- The tree's backward is 1.65–2.94x the chain's and the tree is the first to run out of memory. Six cells ran out of memory, all without checkpointing: tree at c=128 for ctx 128, 1024 and 4096, tree at c=64 for ctx 4096 and 8192, and chain at ctx 4096, c=128. With checkpointing every cell that fits the window ran, at 9.7–20.0 GiB; checkpointing adds 27–31% step time for chain and marker.
- Window refusals: marker at ctx 4096, c=128 and all three arms at ctx 8192, c=128 need more than 40,960 tokens.
- The 72 cells are the 4 x 3 x 3 x 2 grid: 58 ran, 6 ran out of memory, 8 were refused by the window; all are in the file. Each OOM was recorded on a card the owner had declared dedicated; other-process use of that card during the cell was not checked, so an OOM near the 93 GiB limit (e.g. chain ctx 4096 c=128, 15.3 GiB with checkpointing vs OOM without) carries that caveat.
- The joint marker is arm C (`marker_causal`). The unified joint architecture from the other session was not benchmarked.

## 4. Hardware repeat

The slice ctx 1,024 x content 64 x K {2, 8, 32, 128, 256, 512} for the one-forward and pairwise arms ran again on a second card of the same model while the main matrix ran (same commit, same settings). p50 ratio second/first, 28 shared cells (7 arms x K 8, 32, 128, 256): 0.993–1.010 in 26; 1.011 and 1.035 (pairwise prefix KV, K=128 and K=8) in the other two. Different cards, same host, concurrent jobs: this bounds card-to-card and concurrent-load noise at about 1–3% for p50.

## 5. Pairwise quality, shortlist and order (`quality.json`)

JevBench, 231 items at natural K (2–6) and 139 choice items expanded to K=32 with distractors drawn the pilot's way (option texts of other items and the dev-set pool; used only as distractor text). Orders: canonical, reverse, seeded shuffle. Shortlist = top 3 of the tree.

| set, order | chain | tree | panel-2 | pairwise | tree top-3 recall | pairwise vs tree (only-pairwise / only-tree, p) |
|---|---|---|---|---|---|---|
| natural, canonical | 0.346 | 0.420 | 0.476 | 0.502 | 0.905 | 66 / 47, 0.090 |
| natural, reverse | 0.351 | 0.403 | 0.450 | 0.429 | 0.892 | 45 / 39, 0.59 |
| natural, shuffle | 0.338 | 0.429 | 0.494 | 0.498 | 0.879 | 57 / 41, 0.13 |
| K=32, canonical | 0.158 | 0.165 | 0.101 | 0.165 | 0.388 | 13 / 13, 1.0 |
| K=32, reverse | 0.000 | 0.072 | 0.036 | 0.094 | 0.180 | 8 / 5, 0.58 |
| K=32, shuffle | 0.086 | 0.094 | 0.072 | 0.086 | 0.180 | 6 / 7, 1.0 |

- The canonical natural-K counts reproduce the pilot (`research/316`): panel-2 110/231, pairwise 116/231.
- Pairwise cannot recover a gold outside its shortlist: at K=32 the shortlist contains the gold for 18–39% of items (chance 9.4%), which caps pairwise accuracy. Canonical K=32 accuracy of 0.16 is a first-position effect (the gold sits in positions 0–5); reversed or shuffled it falls to 0.0–0.09 against 1/32 = 0.031.
- Order sensitivity: all three orders choose the same candidate on 21.6% (chain), 31.2% (tree), 22.5% (panel-2) and 24.7% (pairwise) of natural items; at K=32, 0.7%, 2.2%, 0.7% and 2.2%. Pairwise does not make the prediction more stable. Canonical vs reverse agreement: 0.28–0.40 natural, 0.01–0.06 at K=32.
- Chain vs tree: the tree is ahead of the chain by 5–9 points at natural K and ties it at K=32; no paired test was run for that contrast.
- K=256 quality was not run here (the position-bias session owns that gate); these quality cells are at K=32 and natural K only.

## 6. Provenance, coordination, limits

- Commands (paths sanitised): `bench_latency_matrix.py --mode matrix --arms panel2,marker_causal,list_score_chain,list_score_tree,pairwise_full,pairwise_batched,pairwise_prefixkv,native_prefixkv,native --cell-budget-s 12 --arm-budget-s 2400`; `--mode train --opt 16,64,128`; `--mode quality`; `--mode matrix --ctx 1024 --opt 64 --ks 2,8,32,128,256,512` for the repeat; `--mode validate`. All from a `git archive` of `f057cd8`, one process per card, no claim files (the host owner abolished them mid-run; a first wrapper that used them was bypassed by killing only its parent shell).
- First commit `a76738b` of the harness had the boolean tree mask with no attention-implementation guard; a peer review (architecture-gate session) flagged that eager attention would silently ignore it. The model uses SDPA, so no number here is affected; `f057cd8` adds the guard and the files record `attn_implementation`.
- Limits: one item per forward (no cross-item batching), so throughput is per item; one synthetic content type; one repetition of each cell on one card except the repeat slice; bf16 only; no flash-attention; no LoRA; the joint architecture of the other session is not covered; the 3 omitted native cells are K=512 at ctx 8,192 (est. 5.2M+ tokens).
- Follow-ups not done: a tree that shares the prefix KV with its own comparison stage (the comparison prompt would use the tree's candidate ids, which changes the prompt and needs its own quality run); K=256 order-stability with the position-bias gate's items; LoRA step cost once `peft` is available.

## Addendum: latency of trained smoke adapters (2026-12-19)

Method: the four LoRA adapters from the position-bias smoke run (rank 16, alpha 32, last 8 blocks, q/k/v/o; 200 steps, seed 42, same plan) were merged into the base weights and timed with the same harness (`--adapter`, code commit 80ae69a), one adapter per GPU, then the frozen arm was re-timed straight after on the same GPU. Cells: context 1024 and 4096, 64 tokens per option, K=32 and 256. Data: `results/latency_trained/`. The adapter sha256 is recorded in each trained file. The tree adapter was trained as `list_score_cand_tree` and timed with the `list_score_tree` arm; I assume these are the same mask layout and did not check it.

Result: merged-adapter p50 over frozen p50 is 0.98 to 1.00 in all 16 cells (tree 0.983 to 0.996, others 0.991 to 1.004), inside the 1 to 3% repeat noise of this harness. A merged adapter costs the same per forward as the frozen arm. Cost differences between arms stay as in the main tables: at K=256, ctx 1024, tree 641 ms, chain 291, marker 304, panel-2 226.

Limits: one run per cell pair, p50 only; the adapters are smoke-only (training rows lack an independent leakage PASS) and this addendum says nothing about their quality. An unmerged adapter would add LoRA matmuls and was not timed.

Second set (adapters trained on the 435 leakage-gated V3 choice rows, seed 42, `results/latency_trained/ig_trained_*.jsonl`, same method and cells, compared with the frozen timings above): merged/frozen p50 ratio is 0.989 to 1.004 for chain, 0.995 to 0.997 for the marker arm and 0.990 to 0.996 for the tree arm, so the first result holds. The panel-2 adapter of this set had not been timed when this was written (its GPU stayed busy); the first set covers panel-2. These timings say nothing about quality: the data is small (435 four-option choice rows, 13 to 16 test items) and the gate scope is leakage only.
