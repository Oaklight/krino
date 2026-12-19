# Decision V1 with large option sets (K up to 256 and past it)

Status: forward-pass latency and activation memory measured on one H100 NVL (synthetic token ids). Training memory, backward cost and accuracy at K > 20 for the joint model are **未验证**. Published systems take 255-256 options, so K = 256 is a design point here, not an edge case. Tests run K = 2, 8, 32, 64, 128, 255, 256 and 512.

## 1. Where the caps are

| path | cap | behaviour |
|---|---|---|
| Decision V1 (schema, collator, model, loss, inference) | none | One `[CEND]` position per option. K is limited only by the window. Items that do not fit raise. |
| Collator context | `max_length` | Cuts the **context** from the left. Now recorded per item in `context_tokens_dropped` and in each inference record, and `on_context_overflow="error"` refuses instead of cutting. Candidates and rubric levels are never cut. |
| R1-R3 runner | `max_length` default 1024 | K = 256 options need at least `256 * (len + 1) + 1` tokens, so it raises until `max_length` is raised. It does not truncate. |
| Panel-2 vocabulary codes (`model/evaluation/panel2.py`) | `len(CODES)` = 84 | `codes_for(n)` raises above 84. No silent fallback. |
| Legacy `DecisionModel` | `option_max_tokens` = 64 | **Cuts every option to 64 tokens.** This is the one path that silently shortens option text. It is outside Decision V1 and was not changed here. |
| Some benchmark and eval scripts | 20 options per row (note 49), `max_options` filters | Not Decision V1. Not changed. |

A bug fixed on the way: a context left-cut with a budget of exactly 0 tokens (`context_ids[-0:]`) kept the whole context. It now keeps none.

## 2. Layouts for K options

One item, context C tokens, K options of L tokens each. Counts are in `model/src/option_budget.py`.

| layout | forwards | tokens through the backbone | options see each other? |
|---|---|---|---|
| joint (Decision V1) | 1 | `C + K (L + 1) + 1` | yes, causally, and `[DECIDE]` sees all |
| panel-2 code list | 1 | about the joint count plus a code and punctuation per option | yes, causally |
| pointwise native reranker | K | `K (C + L + 1)` | no |
| pointwise with a shared prefix cache | 1 prefix + K suffixes | `C + K (L + 1)` | no |

Attention pairs grow as the square of the sequence for the joint and panel-2 layouts, so the joint layout stops being cheaper than a prefix cache only when options dominate the tokens. Pointwise pays `C` again for every option.

## 3. Measured Pareto (forward only)

Setup: H100 NVL, bf16, SDPA attention, context 1,024 tokens, random token ids, batch 1, 5 timed reps after 2 warmups (CUDA events). Pointwise layouts run micro-batches of 32 options, so their activation memory is a choice, not a floor. Activation GiB is peak minus resident weights. Files: `model/experiments/option_scaling_qwen3_*_h100.json`. A peer process may have used another GPU of the host; this job ran on one GPU alone.

Qwen3-Reranker-4B (window 40,960), options of 16 tokens, p50 ms / activation GiB:

| K | joint | pointwise (K forwards) | pointwise, shared prefix | joint v0 (CausalLM + all hidden states) |
|---:|---:|---:|---:|---:|
| 8 | 36 / 0.2 | 228 / 0.4 | 61 / 0.5 | 46 / 0.5 |
| 64 | 66 / 0.5 | 1,773 / 7.0 | 192 / 5.3 | 85 / 1.3 |
| 256 | 163 / 1.1 | 7,172 / 7.0 | 665 / 5.3 | 218 / 3.2 |
| 512 | 325 / 2.1 | 14,352 / 7.0 | 1,294 / 5.3 | 413 / 5.8 |

Qwen3-Reranker-4B, options of 64 tokens:

| K | joint | pointwise | pointwise, shared prefix | joint v0 |
|---:|---:|---:|---:|---:|
| 64 | 157 / 1.1 | 1,860 / 7.4 | 275 / 5.6 | 212 / 3.1 |
| 256 | 679 / 3.7 | 7,466 / 7.4 | 1,005 / 5.6 | 835 / 10.5 |
| 512 | 1,690 / 7.3 | 14,903 / 7.4 | 1,969 / 5.6 | 2,000 / 20.5 |

Qwen3-0.6B-Base (window 32,768), options of 16 tokens: joint 45 ms / 0.7 GiB at K = 256 and 91 ms / 1.3 GiB at K = 512, against 1,862 ms for pointwise and 342 ms with a prefix. With 64-token options the joint sequence at K = 512 is 34,305 tokens and does not fit 32,768; the cell is recorded `over_window`, not run.

What this shows:

* One joint pass at K = 256 is about 44 times faster than K pointwise forwards on the 4B reranker (163 vs 7,172 ms) and about 4 times faster than a shared-prefix cache (665 ms), at 16-token options.
* The joint advantage narrows as options get longer. At 64-token options and K = 512 the prefix layout (1,969 ms) is only 16% slower than the joint pass (1,690 ms), and its attention cost is quadratic in all K options. The prefix layout scales linearly in K.
* The v0 `JointDecisionModel` (CausalLM logits at every position and `output_hidden_states`) costs 2.8-3.4 times the activation memory and 1.2-1.4 times the latency of the bare backbone. At K = 512 with 64-token options it needs 20.5 GiB of activations against 7.3 GiB. Use the bare backbone (`JointVariantModel`) for large K.
* Accuracy is not on these axes. The only K = 256 accuracy evidence is the 150M encoder in note 12: pooled readout 0.00 and marker readout 0.66 at K = 256 on synthetic distractors. No accuracy exists for the joint model above its R1-R3 sizes. The Pareto front here is latency against memory only.

## 4. Hard limits

The window is a hard limit, not a latency target. Options that do not fit are refused (`OptionBudgetError`, or the collator's `ValueError`); they are never cut.

Most options that fit, with a 1,024-token context (`max_options`):

| option length | window 32,768 | window 40,960 |
|---:|---:|---:|
| 16 tokens | 1,867 | 2,349 |
| 64 tokens | 488 | 614 |
| 128 tokens | 246 | 309 |
| 256 tokens | 123 | 155 |

K = 256 with a 1,024-token context needs options of at most 122 tokens each at 32,768 and 154 at 40,960. A rubric of 256 level descriptions follows the same rule. Past that, the choices are a longer-window model, the pointwise or prefix layout (options of any length, no mutual awareness), or a shortlist. Another limit is activation memory on the backward pass, which is not measured.

## 5. Option identity, panel-2 codes, shortlists, chunking

* **Identity.** In the joint layout an option is its marker position. K = 256 needs no ID tokens, and two options with the same text stay distinct. Shuffling or reversing moves the target with the option (`permute_item`, tested at K = 64, 256, 512). The output is one probability per option in input order.
* **Panel-2 capacity.** `CODES` holds 84 symbols, which is every ASCII character that is one token in the space form (`model/scripts/probe_option_code_capacity.py`, Qwen3-Reranker-4B tokenizer). Digits are never one token (`" 255"` is 4 tokens). Two-letter uppercase codes such as `" AB"` give 526 one-token codes out of 676, which is enough for 256, but `codes_for` does not generate them and nothing has been trained or measured with them. At K > 84 panel-2 raises today.
* **Hierarchical shortlist.** Not implemented. Exact mode is the only mode. If one is added, it must report recall@M of the gold option against the exact K-way result on the same items, and it must keep exact mode as the default. An approximation without that number is not a result.
* **Chunking and prefix caching.** The shared-prefix layout above is measured and is linear in K, but each option is scored without seeing the others. A chunked joint layout (the list split into groups, each group seeing only itself) gives up full-set awareness for the same reason. The legacy `DecisionModel` has a chunked path with a prefix cache that was not benchmarked here.

## 6. Tests

`tests/test_decision_v1_large_k.py`: K = 2, 8, 32, 64, 128, 255, 256, 512 through the schema, the collator (one unique ascending marker per option), the model (one probability per option), mixed-K batches with padding, shuffle and reverse, an oversized option list that raises, a 5,000-token candidate kept whole between its markers, context truncation recorded and made an error on request, abstention with and without a label at K = 32 and 256, and the exact budget arithmetic and 32k limits. Torch-free tests run on the laptop; the rest ran on the CPU host with torch.

## 7. Not done

* Training memory and backward cost at K = 256.
* Accuracy of the joint model at K > 20, with or without option-order shuffling.
* A longer-context run, a 4,096-token context, batch sizes above 1, and a pinned attention implementation other than SDPA.
* Panel-2 at K > 84, and any shortlist.
