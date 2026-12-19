# 316 — Qwen3-Reranker-0.6B read through an LM head: what was already tested, a matched frozen pilot, K=256 limits, and a gated LoRA proposal — 2026-12-18

**Status:** frozen zero-shot pilot `已完成` and `已验证` for the cells below (code commits `bbd02ca`, `ea954c6`, `ce8f181` on branch `experiment/0p6b-lm-head-readout`, local only, not pushed). No training was run. The matched LoRA test in section 9 is a **proposal**: `未开始`, and it does not change `research/68`.

## 0. Answers first

1. **Is this the same idea as panel-2?** For the head, yes. Panel-2 reads the checkpoint's own output matrix at the last position after the candidate list (`read_logits(..., ("last",), ...)` returns the model's own next-token logits). The "original retained LM head" is therefore exactly what panel-2 already used on the 4B. What panel-2 adds on top of the head is a readout *vocabulary*: one positional single-token code per candidate. The new designs here keep the head and change where and what is read (yes/no at per-candidate slots) or which matrix is applied (base head).
2. **Was 0.6B ever tested?** Yes, for the frozen retained head. `results/jevbench/panel2_Qwen_Qwen3-Reranker-0.6B.json` (2026-11-09) scores panel-2 at **110/231 natural, 103/231 reversed**. This pilot reproduces the natural cell on **231/231** predictions and the reversed cell on 224/231 (all 7 differences are exact bf16 ties; the committed artifact breaks them in display order, the runner in natural-index order per `choose_option`). Never tested before: the base head on the reranker backbone, per-candidate slots and list-then-score layouts at 0.6B, K above 80, trained panel-2 at 0.6B (that is `research/68`, not started).
3. **Does an LM-head readout beat native yes/no, the learned head, marker and panel-2 at 0.6B?** **No, not frozen.** Every frozen LM-head arm sits between 33% and 52% (chance 31.8%). The best reranker-backbone cell, pairwise on the canonical order, is 116/231 against native 112/231 (McNemar 55/51, p = 0.77). No contrast with panel-2 or native clears p < 0.05 in the favourable direction. The learned heads of `research/13` (0.433 for the 0.6B LoRA heads, 0.364 and 0.342 for the HF heads) are not beaten either, but those were trained and this pilot is frozen, so the comparison is only a context line.
4. **Does restoring the base LM head work?** It runs and is usable, and it does **not** help. The reranker's output matrix is its tied input embedding (the checkpoint has no `lm_head.weight`), 151669 rows; the base matrix has 151936 rows with identical token ids on the first 151669. Row cosine 0.991 mean; swapping gives the same code choice on 10 of 12 probe prompts. On JevBench panel-2 plain canonical: 103 vs 110 (retained), reversed 99 vs 104, neither significant.
5. **K=256 is feasible mechanically, and only the native scorer is accurate at it.** One-forward marker layouts run to K=1024 (about 24k tokens, 6.2 GiB for the tree layout). Panel-2 codes are capped by the tokenizer: 84 shipped symbols, 304 single-token codes with an extended non-ASCII pool in the `" X"` form, so K=256 runs and K=512 is refused (`ValueError`, no silent cap). Accuracy is another matter: with the gold position randomised, every frozen one-forward arm is at or near chance from K=32 up, while the **native per-candidate scorer** keeps 0.55–0.65 up to K=512 (20-item synthetic sweep), at O(K) forwards: 2.3 s at K=256, 4.6 s at K=512.
6. **Full-set awareness is measurable and is not accuracy.** Layout C (marker after each candidate) is exactly blind to later candidates (max score change when a later candidate is replaced ≤ 1.8e-4 in fp32; 1–6 logits for every set-aware layout). The set-aware layouts do not score higher frozen at 0.6B.

## 1. What was already measured (no duplication)

| question | prior evidence | covers 0.6B? |
|---|---|---|
| panel-2 vs judgement, frozen | `research/50`: 4B, 162 vs 149/150 of 231 | no (4B) |
| panel-2 LoRA/full-FT, lr sweep, 2x2 | `research/50`, `51`, `53` | no (4B) |
| frozen panel-2 across checkpoints | `results/jevbench/panel2_*.json`: Reranker 0.6B 110, 4B 162, 8B 164, Qwen3-4B 161, 4B-Base 144 | **yes: 110/231** |
| per-request one-forward K slots vs per-option | `research/38`: J-R1 137 vs A 150 on 4B | no (4B) |
| marker readout vs pooled | `research/12`: Ettin-150M encoder, trained | no |
| size ladder, judgement/continuation | `research/36`: 0.6B 96/231 and 91/231 | yes (other readouts) |
| Qwen3-0.6B-Base zero-shot, judgement/continuation | `research/315` (peer branch, not merged): 102 and 108 | base, other readouts |
| native yes/no and merged LoRA, 0.6B | `research/13`: 0.476 untouched, 0.541 merged LoRA | yes, single run |
| trained panel-2 at 0.6B | `research/68`: registered, training `未开始` | no |
| base head on reranker backbone | grep of `research/`, `model/`, `results/`: none | no |

## 2. Head, tokenizer and weights (validated, not assumed)

`results/lmhead/inspect.json` (`model/scripts/lmhead_inspect.py`, CPU, fp32):

| fact | reranker 0.6B | base 0.6B |
|---|---|---|
| `lm_head.weight` tensor in the checkpoint | absent | absent |
| `tie_word_embeddings` | true | true |
| head = input embedding (same storage) | true | true |
| rows × hidden | 151669 × 1024 | 151936 × 1024 |
| layers, max positions | 28, 40960 | 28, 32768 |
| token ids identical on the first 151669 | yes (151669/151669 pairs) | — |

- Reranker-vs-base embedding rows: cosine mean 0.9914, p05 0.9824, min 0.788; relative L2 0.128; final-norm cosine 0.999998; yes/no row cosine 0.987/0.992; code-row cosine mean 0.994. So the fine-tuning moved the tied matrix by about 13% in norm and left the geometry intact.
- "Restoring" the base head therefore means **untying**: input embedding stays the reranker's, the output matrix becomes the base's first 151669 rows. The 267 extra base rows are padding.
- Probe (12 JevBench prompts, panel-2 plain): full-vocabulary top-1 agrees on 5/12 (the two heads disagree on free-text continuation), the code choice agrees on 10/12, code-logit Spearman 0.92, mean absolute yes/no-margin shift 0.23.
- **Tokenizer capacity for single-token codes** (extended pool: panel-2 alphabet first, then Latin-extended, Greek, Cyrillic, CJK, kana, Hangul): `" X"` form **304**, bare form **9901**. 26 of the shipped 84 symbols glue to the period in `"{code}. "`; the same 26 are the only glued codes in the first 256. K=512 in the space form is impossible.

## 3. Design axes covered

Arms (owner A–F): `native` pointwise yes/no (K forwards); **A/D** `panel2` (one global read after the list; D is the same zero-shot read); **B** `verbal` (panel-2 prompt, yes/no for noul, level digit for score, codes for choice); **C** `marker_causal`; **E** `list_score_chain` and `list_score_tree` (list first, then one compact slot per candidate id); **F** `pairwise` (top-3 of E-tree, both orders, at most 6 extra forwards).

Templates for A (identical state, question and untruncated candidates, different wording/order): `plain`, `structured`, `rubric_first`, `contrastive`, `code_after`, `list_then_query`. Orders: canonical, reverse, seeded shuffle (`crc32(item id)`). Panel-2 codes follow display position (relabel under permutation); marker ids `C001…` follow the candidate (stable under permutation). Prompts never truncate: `check_budget` raises `PromptTooLong`; the old `score_options_native` truncates at 8192 tokens, the pilot's native path does not.

## 4. Readout designs and what each slot can see

Notation: `S` state + question, `c1..cK` candidates, `[m]` a read slot (the LM head is applied at its last token), `->` "can attend to". All arms use one prompt budget; no arm truncates a candidate or the rubric (`check_budget` raises `PromptTooLong`).

```
(native)  K forwards   [Instruct,S,ci][m_i]                     each ci sees only itself
(A/D)     1 forward    S c1 c2 ... cK [m]                       [m] -> all c      (one global read, K codes)
(C)       1 forward    S c1 [m1] c2 [m2] ... cK [mK]            [mi] -> c1..ci    (m1 sees 1 of K, mK sees K of K)
(E-chain) 1 forward    S c1 ... cK | s1 [m1] s2 [m2] ... sK [mK]   [mi] -> all c, s1..si   (slots see earlier slots)
(E-tree)  1 forward    S c1 ... cK | s1 [m1] , s2 [m2] , ..., sK [mK]   [mi] -> all c and s_i only
(F)       <=6 extra    E-tree shortlist (top 3), then "Between X and Y" read, both orders
```

E-tree attention mask (rows attend to columns; 1 = visible), T = |prefix| + K*|slot|:

```
            prefix   slot1  slot2 ... slotK
prefix      causal     0      0         0
slot1         1      causal   0         0
slot2         1        0    causal      0
slotK         1        0      0       causal
```
Slot tokens of every slot get the position ids `|prefix| .. |prefix|+|slot|-1`, so each slot is numerically identical to "prefix followed by this slot alone" (validated, see section 6.2). Permuting slots therefore cannot change any score; permuting the candidate list can.

Complexity (L = prefix + K*c tokens, c = mean candidate tokens, s = slot tokens; attention counted as causal query-key pairs):

| arm | forwards | positions run | attention pairs | longest sequence |
|---|---:|---:|---:|---:|
| native, no cache | K | K*(p+c+w) | K*(p+c+w)^2/2 | p+c+w |
| A/D panel-2 | 1 | L | L^2/2 | L |
| C marker | 1 | L+K*s | (L+K*s)^2/2 | L+K*s |
| E-chain | 1 | L+K*s | (L+K*s)^2/2 | L+K*s |
| E-tree | 1 | L+K*s | L^2/2 + K*s*(L+s/2) | L+K*s |
| F | <=6 | <=6*L | <=6*L^2/2 | L+30 |

At K=256 with c=30, p=300, s=8 the one-forward arms need about 8.0k + 2.0k = 10k positions: far inside the 40,960-position window. Native needs 256 forwards of about 400 tokens (about 100k positions) unless the shared prefix is cached.

## 5. Matched frozen pilot (JevBench public, 231 items, bf16, one pass)

All arms: same 231 items, same candidate order per row, same tokenizer, no truncation, same code selection. Source: `results/lmhead/zeroshot_reranker.json`, `zeroshot_base_model.json`; tables from `model.scripts.lmhead_report`.

### 5.1 Reranker backbone, retained head (correct/231; chance 73.5)

| arm | canonical | reverse | shuffle | order agreement (canon vs rev) |
|---|---:|---:|---:|---:|
| native yes/no | 112 | — (order-invariant) | — | 1.00 by construction |
| A panel-2 `plain` | 110 | 104 | 114 | 0.29 |
| A panel-2 `structured` | 107 | 119 | — | 0.39 |
| A panel-2 `contrastive` | 115 | 98 | — | 0.28 |
| A panel-2 `list_then_query` | 95 | 91 | — | 0.20 |
| A panel-2 `code_after` | 93 | 87 | — | 0.20 |
| A panel-2 `rubric_first` | 76 | 78 | — | 0.10 |
| B verbal | 110 | 117 | — | 0.53 |
| C marker (causal) | 103 | 96 | 106 | 0.49 |
| E chain | 80 | 81 | 78 | 0.28 |
| E tree | 97 | 93 | 99 | 0.40 |
| F pairwise (top-3) | 116 | 99 | 115 | 0.31 |

Paired against panel-2 plain canonical (110), exact McNemar b/c: native 37/35 p=0.91; tree 43/56 p=0.23; C 44/51 p=0.54; pairwise 46/40 p=0.59. The cells that differ clearly are the bad ones: `rubric_first` (44/78, p=0.003), `code_after` reversed (p=0.03), E chain (36/66, p=0.004; reverse and shuffle p<0.002). Tree against C: 97 vs 103, b/c 41/47, p=0.59. Pairwise against native: 55/51, p=0.77.

Three-order mean accuracy (canonical, reverse, shuffle), retained head: panel-2 0.473, pairwise 0.476, C 0.440, tree 0.417, chain 0.345. Chance-corrected accuracy of the best cells is 0.26–0.29; the 4B panel-2 cell is 0.56 (`research/50`).

### 5.2 Head and checkpoint contrasts

| contrast | cells | b/c | p |
|---|---|---|---|
| base head vs retained head, panel-2 plain, canonical | 103 vs 110 | 4/11 vs ref | 0.12 |
| base head vs retained head, panel-2 plain, reverse | 99 vs 104 | 6/11 | 0.33 |
| Qwen3-0.6B-Base model (own head) vs reranker, panel-2 plain canonical | 119 vs 110 | 53/44 | 0.42 |
| same, reverse | 122 vs 104 | 60/42 | 0.09 |
| Base model `list_then_query` canonical vs reranker native | 126 vs 112 | 37/23 | 0.09 |
| Base model, reranker prompt (`native`) | 82/231 | — | chance |

The Base checkpoint's own panel-2 reads (119/122, `list_then_query` 126/131) are numerically the highest cells in the pilot, but none is significant against the reranker, and the Base model with the reranker's yes/no prompt is at chance (82), so the Base advantage belongs to the code readout and not to the yes/no scorer. With 50+ contrasts uncorrected, this is a hypothesis for the 68 stage, not a result.

### 5.3 Subgroups and calibration (retained head, canonical)

| arm | choice /139 | noul /74 | score /18 | easy /48 | hard /111 | original /72 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 69 | 35 | 8 | 41 | 35 | 36 | 0.345 |
| panel-2 plain | 62 | 42 | 6 | 34 | 41 | 35 | 0.151 |
| C marker | 62 | 38 | 3 | 36 | 34 | 33 | 0.239 |
| E tree | 54 | 37 | 6 | 26 | 41 | 30 | 0.102 |

Native is best on the easy tier and on choice (4B scores 48/48 on easy); every arm is near chance on the hard tier (111 items, chance about 37). Native is the worst calibrated (ECE 0.345, over-confident: its softmax is over independent yes/no margins), the tree layout the best (0.102). The score subset is 18 items; no ordinal conclusion is drawn.

### 5.4 Latency and VRAM (warm, one H100, bf16)

JevBench items (K ≤ 6, about 600 tokens): single-forward arms 18–20 ms median (panel-2 19.6, C 18.3, chain 18.3, tree 20.1, verbal 19.5, reverse-order configs, shapes already seen); pairwise 130 ms (5.7 forwards); peak 1.9–2.0 GiB. The native scorer's 536 ms median in the zero-shot table is **cold-shape** and must not be quoted; the warm K=8 cell in section 6 is 74 ms. Zero-shot "canonical" latencies in the JSON include first-shape cost for the same reason.

## 6. K sweep and hard limits (synthetic growth, 20 JevBench choice items, canonical order)

Method: each item's real options stay at the front; distractors come from the option texts of other JevBench items (and the 812-row dev set), de-duplicated, never equal to a base option, never repeated; `L=4` joins four texts per distractor (adversarial long candidates). K=2 is not constructible for choice items (they carry 5 or more options); the K=2 stratum is the noul items in section 5. n=20 per cell: Wilson 95% half-width is about ±0.2, so only large gaps are readable. The gold sits in the first 5–6 display positions, so one-forward accuracy in this table includes any **first-position preference**; the reverse and shuffle tables separate it.

Canonical order, L=1 (accuracy / mean gold rank / warm latency / peak VRAM / mean tokens):

| K | native (K fwd) | panel-2 codes | C marker | E chain | E tree |
|---:|---|---|---|---|---|
| 8 | .65 / 0.5 / 74 ms / 5.6 GiB / 6.3k | .45 / 1.4 / 20 ms / 1.9 / 0.8k | .35 / 1.2 / 20 / 2.0 / 0.9k | .25 / 2.8 / 20 / 2.0 | .15 / 1.9 / 24 / 2.0 |
| 32 | .65 / 0.5 / 277 ms / 9.9 / 25k | .15 / 5.5 / 21 / 2.0 / 1.0k | .25 / 5.5 / 23 / 2.0 / 1.5k | .10 / 9.7 / 23 | .05 / 8.3 / 27 |
| 64 | .60 / 0.6 / 557 ms / 10.0 / 50k | .05 / 6.9 / 23 / 2.0 / 1.4k | .15 / 15.1 / 27 / 2.2 | .15 / 19.8 / 26 | .00 / 13.1 / 33 |
| 128 | .60 / 0.5 / 1142 ms / 9.9 / 101k | .40 / 4.1 / 25 / 2.1 / 2.0k | .15 / 47.9 / 41 / 2.3 / 4.0k | .15 / 64.0 / 38 | .15 / 16.4 / 52 / 2.4 |
| 255 | .60 / 0.5 / 2254 ms / 9.9 / 201k | .50 / 3.6 / 36 / 2.3 / 3.4k | .10 / 127.6 / 80 / 2.8 / 7.2k | .15 / 130.8 / 71 | .25 / 16.6 / 111 / 2.8 / 6.2k |
| 256 | .55 / 0.7 / 2275 ms / 10.0 / 202k | .40 / 4.2 / 36 / 2.3 / 3.4k | .10 / 134.2 / 81 / 2.8 / 7.3k | .15 / 158.9 / 72 | .10 / 16.6 / 115 / 2.9 / 6.2k |
| 512 | .55 / 0.8 / 4619 ms / 10.0 / 404k | **refused**: 304 codes | .05 / 295.1 / 177 / 3.6 / 13.8k | .05 / 358.4 / 154 | .25 / 11.2 / 279 / 3.9 / 11.8k |

(Panel-2 latency from the code-selection-cached rerun, `ksweep_panel2_cached.json`; the first sweep billed tokenizer scans to panel-2, 276 ms at K=256.) The `L=4` rows (K ≤ 128) are in `ksweep_canonical.json`; native stays at 0.60–0.65, panel-2 0.20–0.50, the other layouts 0.10–0.40.

Shuffled order (seeded per item, L=1; accuracy / mean gold rank; chance rank is (K-1)/2 = 3.5, 15.5, 63.5, 127.5), `ksweep_shuffle.json`:

| K | native | panel-2 codes | C marker | E chain | E tree |
|---:|---|---|---|---|---|
| 8 | .65 / 0.5 | .25 / 2.7 | .40 / 1.6 | .20 / 3.0 | .40 / 1.5 |
| 32 | .65 / 0.5 | .10 / 11.8 | .10 / 10.8 | .05 / 12.0 | .05 / 16.8 |
| 128 | .60 / 0.5 | .00 / 56.1 | .00 / 40.0 | .00 / 39.0 | .05 / 74.8 |
| 256 | .55 / 0.7 | .00 / 116.2 | .20 / 64.0 | .00 / 107.6 | .00 / 156.9 |

**With the gold position randomised, every frozen one-forward arm is at or near chance from K=32 up** (accuracy 0.00–0.20 against 1/K; mean gold rank within a few ranks of the chance rank or worse; tree at K=128 and 256 is worse than chance rank). Only the native per-candidate scorer keeps 0.55–0.65 and a gold rank under 1. The canonical-order numbers above (panel-2 0.50 at K=255, tree gold rank 11 at K=512) are first-position effects, because the gold sits at positions 0–5. C at K=256 (0.20, rank 64, 4 of 20 items) is the only one-forward cell visibly above chance rank, and n=20 cannot support a claim.

Reverse order (K = 32, 128, 256): panel-2 0.05, 0.00, 0.00; C 0.25, 0.00, 0.15; chain 0.00, 0.00, 0.00; tree 0.00, 0.05, 0.00; native unchanged (0.65, 0.60, 0.55). Panel-2's gold rank goes from 4 to 118 of 256 when the order reverses: **its large-K accuracy is first-position preference**, not discrimination. The causal layouts show the same preference on the other side (C and chain put the gold at rank 134 and 159 of 256 in canonical order).

Hard limits measured (`limits.json`, tree / chain / C, one item): K=512: 11.2k–13.2k tokens, 3.0–3.2 GiB, 0.15–0.24 s; K=768: 16.7k–19.8k tokens, 3.7–4.4 GiB, 0.24–0.46 s; K=1024: 24.2k–28.3k tokens, 4.8–6.2 GiB, 0.39–0.87 s. K=1536 and 2048 were **not run**: the distractor pool (about 1,100 distinct texts) was exhausted and the harness refuses to repeat candidates. The 40,960-position window is projected, not measured: at about 23.6 tokens per tree candidate it allows roughly 1,700 candidates (`max_k_for_context`, unit-tested). The tree layout costs about 1.7× the chain/C latency at K ≥ 512 because the custom mask leaves the fused causal kernel.

## 7. Does the model use the whole set? (interaction test)

Replace the last-displayed candidate and measure the largest score change of every other candidate (20 items, canonical order, `interaction_fp32.json` for K = 8, 32; bf16 `interaction.json` for K = 8, 32, 128):

| arm | max Δ (fp32, K=8 / 32) | items with Δ = 0 | argmax flips (K=8 / 32) |
|---|---|---|---|
| C marker (causal) | 4.7e-5 / 1.8e-4 | 19 / 15 of 20 | 1 / 1 |
| panel-2 | 2.80 / 3.46 | 0 | 9 / 6 |
| E chain | 3.78 / 3.46 | 0 | 5 / 12 |
| E tree | 3.53 / 1.85 | 0 | 7 / 10 |

C is exactly blind to a later candidate (the residual is fp32 reduction noise; in bf16 a K=8 case showed 1.06, which fp32 showed to be rounding, not leakage). Every set-aware layout moves by 2–3 logits when one distractor changes and flips the argmax (counting the replaced candidate) on 25–60% of items for panel-2, chain and tree. **That is sensitivity, not reasoning**: the pilot shows set-aware slots are not more accurate frozen, and the flips on an irrelevant distractor are partly instability. No claim about reasoning is made.

## 8. Verification

| check | method | result |
|---|---|---|
| runner reproduces committed panel-2 | canonical plain, retained head vs `panel2_Qwen_Qwen3-Reranker-0.6B.json` | 231/231 identical predictions; reversed 224/231, 7 exact ties |
| tree mask equals sequential | fp32, K = 4, 16, 64, 6 items each | max margin diff 6.8e-5, 6.8e-5, 1.2e-4; plain-causal control differs by 6.5, 6.8, 5.0; 0 argmax flips (`validate_fp32.json`) |
| bf16 tree vs sequential | same | 0.375 max diff = bf16 rounding of margins; do not read bf16 slot scores below ~0.4 |
| exact score vector | every K-sweep row | 20/20 vectors of length K, all finite, every cell |
| no silent truncation | `PromptTooLong`, panel-2 capacity error | K=512 panel-2 refused, nothing cut |
| tests | `python3 -m pytest tests/test_lmhead_readout.py` | 55 passed (K = 2, 8, 32, 64, 128, 255, 256, 512 for orders, remap, item construction, cost) |

Not covered by an automated test: the GPU runner itself (`lmhead_pilot.py`) needs a model; it is covered by the parity and equivalence checks above.

## 9. Proposal: matched-budget LoRA special-task test (gated, `未开始`)

Do **not** launch before the owner authorizes it and `research/68` stage-1 completes. This does not alter the 68 pre-registration (its stop rules forbid new architecture sweeps); it would be a separately registered stage that reuses 68's data pins and shared training block.

- **Arms (all on the same frozen plan `e191cd4c…`, eval plan `6388641e…`, 303 steps, 64 rows/step, LoRA last 8 blocks rank 16 alpha 32, q/k/v/o, seeds 42 and 43, lr taken from whichever 68 LoRA arm wins; no new lr sweep):** `N` native yes/no (already in 68), `P` trained panel-2 code readout (already in 68), `T` trained E-tree slot readout (new): listwise cross-entropy over the K slot margins, ids stable and bound to the candidate, candidate order permuted per row with remap, same `max_row_tokens`.
- **Why T, and what the frozen data say about it:** T is the only trained one-forward arm without a code-capacity cap (P stops at K=304 in space form and 84 as shipped), so it is the only way to test a trained one-forward scorer at K=256. The frozen pilot gives **no reason to expect T to beat P or N**: shuffled, all one-forward arms are at chance rank at large K, and the tree layout's apparently good canonical rank was first-position preference. T is therefore a capability test (can adaptation make a K=256 one-forward scorer work at all), not an expected win. Pre-registered branch for that case below.
- **Matched means rows, steps and optimizer, not tokens:** T runs about 1.0–1.3× the tokens of P on K ≤ 6 rows and more on long-list rows; report tokens and wall time beside accuracy, per the project's epoch-wall-time rule.
- **Gates, in order:** (G1) 68 stage-1 launch gates pass and its two LoRA arms finish; (G2) the 68 frozen-vs-LoRA panel-2 paired delta on the 9,923 benchmark-val rows is at least +1.0 pp at one seed, otherwise adaptation is uninformative here and T is not run; (G3) the K ∈ {2, 8, 32, 64, 128, 255, 256, 512} tests, the fp32 tree-equivalence check and the no-truncation check pass on the exact commit; (G4) owner approves GPU-hours (planning figure: one arm × 2 seeds ≈ 16 GPU-h training plus 2 GPU-h evaluation at the 68 amended per-launch cap of 8; this is a ceiling, not a measurement); (G5) one job at a time, all assigned GPUs idle at launch.
- **Primary endpoint:** paired accuracy on the 9,923 non-synthetic val rows, T against P, per seed. **Pre-registered outcomes:** T − P ≥ +1.0 pp at both seeds → full-set slot readout helps; within ±0.5 pp at both → flat; T on K ≥ 64 rows within chance rank while N holds its accuracy → one-forward scoring is not viable at 0.6B and the lane stops; anything else (mixed sign, +0.5 to +1.0 pp, or T below native on K ≤ 6 rows) → inconclusive, reported as such and not re-run with other settings. Secondary: JevBench order-averaged accuracy with the 68 admission rule, K ≥ 64 rows reported separately, ECE, order agreement.
- **Dropped from the proposal:** `rubric_first`, `code_after` and E-chain (clearly worse frozen), and panel-2 beyond K=304.

## 10. Prioritized next experiments

1. Wait for the 68 stage-1 gates; no change to its run.
2. (one idle GPU, same inference-only scale as this pilot) repeat the shuffled K sweep with n ≥ 100 items and a hard-distractor pool; n=20 cannot resolve the C cell at K=256.
3. The gated LoRA test of section 9.
4. Prefix KV caching for the native scorer (shared system, instruction and query prefix): this does not change accuracy and cuts the 4.6 s at K=512; analysis only, not built.

## Limits

One backbone size; 231 JevBench items (K ≤ 6), so every K above 6 is synthetic with off-topic distractors (as in `research/12`, this measures degradation, not difficulty); K-sweep cells have n=20; deterministic scoring, no seeds to vary; bf16 ties exist (7 on the reversed panel-2 cell); more than 50 uncorrected contrasts in section 5, so p-values below 0.05 outside the clear failures are not claimed. The base-head swap tested one matrix, untied, with the reranker's final norm kept. Candidate-order effects were measured with three orders, not all permutations.

## Provenance

| artifact | note |
|---|---|
| `results/lmhead/inspect.json` | head/tokenizer inspection, CPU, fp32 |
| `results/lmhead/zeroshot_reranker.json`, `zeroshot_base_model.json` | section 5; code `bbd02ca`; 231 items; 56 and 28 configs |
| `results/lmhead/ksweep_canonical.json`, `ksweep_reverse.json`, `ksweep_panel2_cached.json`, `ksweep_shuffle.json`, `limits.json` | section 6; `ea954c6` / `ce8f181` |
| `results/lmhead/interaction.json`, `interaction_fp32.json`, `validate_fp32.json` | sections 7 and 8 |

Hardware: one H100 NVL on the GPU host, GPU 0, idle-gated before every launch. One smoke run of 8 items briefly shared another job's GPU before I noticed; none of its output is used.

SHA-256 of the committed files (home paths in `_provenance` replaced by `<host>`; hashes are of the redacted bytes):

| file | sha256 |
|---|---|
| `results/lmhead/inspect.json` | `4e6652120cea123ed5b326d2b1597c89e0a7cbe750ce227539a8d608c2eee855` |
| `results/lmhead/interaction.json` | `f7633a34cf0a5f39b00be4f1eafe85a7c55efd11d9fc9e5d13adb89f86935020` |
| `results/lmhead/interaction_fp32.json` | `41062720849487579f1097f5dc41ae0b96cf49d02349dfd024489658317dfe8f` |
| `results/lmhead/ksweep_canonical.json` | `ef3d1fe3679c7c628268a961937750f668016fc755c7e90d423a0cc2a8754975` |
| `results/lmhead/ksweep_panel2_cached.json` | `0ac13077b37f7c2508b831b73e2d57c8d5e922f85ffd9066914ee192f348b918` |
| `results/lmhead/ksweep_reverse.json` | `902a90440bcbe5af5bf514adec38236b9bceade7fec1c5ff3eecc5ce276f0e5c` |
| `results/lmhead/ksweep_shuffle.json` | `0f076751957ce73a72d47435d3036eddd144d02dac583d04d78db793a4da0598` |
| `results/lmhead/limits.json` | `197c26577c3238184206155e28989cdbedd51eca42d66b6035d72f6c31160efb` |
| `results/lmhead/validate_fp32.json` | `fc51438fefe6ad5fc87d386406c8ec5859d4f455c5e232f3f26ab0454b48ab43` |
| `results/lmhead/zeroshot_base_model.json` | `ef8050693fc4b3494b8ccc213d2efe20bd68e1e792a9a848497d3ad766ed7a1c` |
| `results/lmhead/zeroshot_reranker.json` | `339f8f92cc112b8e0f2351746aedcf41c9d860f587c8bd7a8b9758bc6da2aafb` |
