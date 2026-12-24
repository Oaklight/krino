# 90 — Native shared-prefix candidate-local training pilot (2026-12-23)

Status: 已完成 implementation and bounded GPU evidence; 已验证 public
evidence hashes and raw metric recomputation; 未验证 powered quality claims.
Base: `ba9fa55f139ec6b82bbb7af3ef09b2ce0ae47762`. Implementation SHA-256:
`32163d504a3ec00b7d541ab3c42693097105ba1535b2b874efb6b7a848686d04`.

## Scope

The pilot trains the candidate-local scalar head natively on the efficient
shared-prefix representation. The same forward function is used for training,
model-selection, and evaluation. Registered R5 roles were used; production
training-corpus admission remains unaccepted. Results are exploratory and do
not support a quality acceptance claim. No protected split was used.

## Implementation

The shared-prefix path (`candidate_local_shared_prefix_native_v1`) computes the
head once with `use_cache=True`. Each candidate then runs as one suffix row
over that cache, in groups controlled by `candidate_batch`:

- Candidate isolation: each row attends to the shared head and itself only.
  The attention mask sets the head, the row's own suffix, and padding; no row
  sees another candidate.
- Local positions: suffix positions start at the head length. A candidate's
  state does not depend on the length of an earlier candidate.
- Gradient flow: the prefix cache keeps its autograd graph; cache repeat,
  concatenation, and crop are differentiable tensor operations. One backward
  after all orders of an item accumulates into the prefix once.
- Masks and padding: the full-length attention mask covers the cached prefix
  and the row's real suffix tokens; the cache is cropped back to the head
  length after every group.
- Order reuse: all orders of an item share one prefix pass and one cache.
- Gradient checkpointing is disabled for the shared-prefix path because HF
  gradient checkpointing forces `use_cache=False`. The config records the
  request and reason.
- Qwen3 dense full attention is required. Hybrid linear-attention (GDN)
  layers in Qwen3.5/3.8 are rejected by construction.

The dense matched control (`candidate_local_independent_causal_v2`) is the
previous path: each candidate is encoded independently as `head + suffix`.
`control` measures dense/shared differences without a pass/fail gate.

## LSA / V100 kernel inspection

The relevant project is `Oaklight/lsa-sm70` (Latent Sparse Attention for SM70),
pinned at `3a4798093224933988175ee685084d521474da0b`; `Oaklight/sglang-restomod`
registers it as the `lsa_sm70` attention backend.

Architecture and interface:

- LSA replaces full attention with a sparse read. Keys are pooled into 512-key
  cluster blocks and Ward-clustered into buckets in a learned latent index
  space (`[768, 64]` `W_Q_idx`/`W_K_idx` maps); each query scores bucket
  centroids, selects top-p (512) from top-k (2048) plus a 512-key window and
  4 sinks, then attends only to the selected KV slots.
- `LsaSm70Backend(AttentionBackend)` implements `forward_extend` and
  `forward_decode`. It consumes SGLang `ForwardBatch` metadata (request pool
  indices, positions, `out_cache_loc`, extend sequence and prefix lengths),
  writes the KV pool, selects lists with two Triton programs
  (`_scan_top_p`, `_expand`), and reads through
  `sglang.kernels.ops.attention.decode_attention.decode_attention_fwd` with
  `kv_indptr`/`kv_indices` at `page_size=1`.
- Constraints: it needs a per-layer learned D-LSA projection file
  (`SGLANG_RESTOMOD_LSA_MAP`); `page_size=1`; bf16/fp16 KV only; no fp8 KV; no
  CUDA graph; no speculative decoding, data-parallel attention, or context
  parallel. The repository explicitly excludes `src/lsa/training/`: this layer
  only serves. The released map targets the 16 full-attention layers of
  Qwen3.8-27B; it replaces full-attention layers and leaves GDN layers to the
  engine.

Compatibility with this training path:

- Training: not usable. Selection is discrete (Ward clustering, top-k/top-p)
  and host-orchestrated; the sparse read is a forward kernel. There is no
  autograd or backward through either, so the prefix cache could not carry
  gradients and the suffix rows could not be trained. This trainer needs the
  exact dense full-attention KV cache (repeat, crop, positions, masks) with
  autograd.
- Representation: LSA is an approximation, not an exact full-attention kernel.
  Training on dense/shared-prefix attention and serving LSA would break the
  same-representation requirement unless the model and its index maps are
  trained or distilled with LSA, which is the excluded training path. No
  Qwen3-0.6B map is published; producing one requires that excluded training.
- Candidate-local structure: LSA builds an index and selects keys per request.
  If candidates are separate sequences sharing a prefix, each would need its
  own index and selection, and the read is page-size-1 and host-orchestrated.
  Isolation could in principle be preserved (a row selects only its own KV),
  but the scores change and per-row host selection is added. This pilot did
  not integrate or benchmark LSA.
- Qwen3 choice: dense full attention gives an exact, differentiable KV cache
  and is the clean target for candidate-local shared-prefix training.
  Qwen3.5/3.8 hybrid GDN keeps recurrent state that cannot be repeated or
  cropped like a KV cache. LSA can replace their full-attention layers at
  serving time, but it does not make GDN training compatible with this
  shared-prefix path.
- Distinguish the paths: training uses PyTorch/HF SDPA plus DynamicCache
  autograd; LSA is inference-only acceleration (selection plus sparse read).
  They can be paired only after LSA-native training or verified equivalence.

## Training results (Choice)

Training used 128 train rows, 32 model-selection rows, batch 4, `n_perm=2`.
Selected checkpoint is the model-selection macro-NLL minimum.

| Run | Seed | Steps | Arm | Repr | Selected step | Selection macro NLL | Tokens | Train wall s | Peak GiB |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| shared_frozen_s42 | 42 | 12 | frozen | shared | 12 | 1.182375 | 18778 | 100.8 | 1.44 |
| dense_frozen_s42 | 42 | 12 | frozen | dense | 12 | 1.197131 | 118278 | 82.4 | 1.51 |
| shared_lora_s42 | 42 | 12 | lora | shared | 12 | 1.182581 | 18778 | 209.0 | 2.49 |
| dense_lora_s42 | 42 | 12 | lora | dense | 12 | 1.191392 | 118278 | 181.8 | 1.71 |
| shared_full_s42 | 42 | 12 | full | shared | 12 | 1.040089 | 18778 | 176.0 | 11.15 |
| dense_full_s42 | 42 | 12 | full | dense | 12 | 1.136205 | 118278 | 188.9 | 9.41 |
| shared_frozen_s43_b24 | 43 | 24 | frozen | shared | 24 | 0.491789 | 44162 | 161.1 | 1.47 |
| dense_frozen_s43_b24 | 43 | 24 | frozen | dense | 24 | 0.501526 | 282576 | 134.6 | 1.52 |
| shared_lora_s43_b24 | 43 | 24 | lora | shared | 24 | 0.479583 | 44162 | 361.2 | 2.52 |
| dense_lora_s43_b24 | 43 | 24 | lora | dense | 24 | 0.487199 | 282576 | 326.6 | 1.72 |
| shared_full_s43_b24 | 43 | 24 | full | shared | 6 | 0.275300 | 44162 | 299.3 | 10.91 |
| dense_full_s43_b24 | 43 | 24 | full | dense | 6 | 0.269244 | 282576 | 338.3 | 9.41 |

The shared-prefix path processes about 6.3x fewer tokens. On Choice at the
native small K of this schedule it is 15-22% slower in wall time for frozen
and LoRA (seed 42 and 43), 7-12% faster for full, and up to 84% slower on typed
Noul frozen (K=2); the cache setup and per-group attention over the prefix
dominate when K is small.

## Choice evaluation

K32 and K256 cells have 32 rows. The native K4 pool (32 rows) is split into
`choice_K4_native` and `choice_K4_native_subset`: 24/8 rows at seed 42 and
26/6 rows at seed 43. The table reports `choice_K4_native`; its row count is
shown in the last column. For example, `shared_full_s42` has 0.6250 accuracy
on the 8-row subset against 0.2083 on the 24-row native cell.

| Run | K4 native acc (n) | K32 acc / NLL | K256 acc / NLL |
|---|---:|---:|---:|
| shared_frozen_s42 | 0.4167 (24) | 0.4688 / 2.8254 | 0.4375 / 4.9029 |
| dense_frozen_s42 | 0.4583 (24) | 0.4688 / 2.8154 | 0.3750 / 4.9138 |
| shared_lora_s42 | 0.4583 (24) | 0.5000 / 2.8247 | 0.4375 / 4.9142 |
| dense_lora_s42 | 0.4167 (24) | 0.4375 / 2.8017 | 0.4062 / 4.8962 |
| shared_full_s42 | 0.2083 (24) | 0.1250 / 3.8220 | 0.0938 / 6.1163 |
| dense_full_s42 | 0.2917 (24) | 0.2500 / 3.3169 | 0.2500 / 5.4718 |
| shared_frozen_s43_b24 | 0.5000 (26) | 0.3750 / 2.3614 | 0.3750 / 4.3336 |
| dense_frozen_s43_b24 | 0.5000 (26) | 0.4062 / 2.3174 | 0.3750 / 4.2647 |
| shared_lora_s43_b24 | 0.5385 (26) | 0.4062 / 2.3320 | 0.3750 / 4.2971 |
| dense_lora_s43_b24 | 0.5000 (26) | 0.3750 / 2.2971 | 0.3750 / 4.2351 |
| shared_full_s43_b24 | 0.4615 (26) | 0.4062 / 2.5591 | 0.4062 / 3.1587 |
| dense_full_s43_b24 | 0.4615 (26) | 0.4062 / 2.5552 | 0.4062 / 3.0581 |

Seed-43 24-step results are close across representations. Seed-42 full shared
degrades at high K (32 rows per cell, small sample); this is a selection and
budget observation, not a powered difference.

## Typed results (32 rows, seed 42, 12 steps)

| Run | Selected step | Eval metric | Value |
|---|---:|---|---:|
| shared_noul_frozen_s42 | 12 | acc / Bernoulli NLL | 0.4375 / 0.7817 |
| dense_noul_frozen_s42 | 12 | acc / Bernoulli NLL | 0.4375 / 0.7897 |
| shared_noul_full_s42 | 6 | acc / Bernoulli NLL | 0.5313 / 0.7409 |
| dense_noul_full_s42 | 6 | acc / Bernoulli NLL | 0.5625 / 0.7189 |
| shared_score_frozen_s42 | 0 | RPS / level MAE | 0.152225 / 0.7802 |
| dense_score_frozen_s42 | 0 | RPS / level MAE | 0.152185 / 0.7795 |
| shared_score_full_s42 | 0 | RPS / level MAE | 0.152225 / 0.7802 |
| dense_score_full_s42 | 12 | RPS / level MAE | 0.140571 / 0.7245 |

Both shared-prefix Score runs selected step 0 because later checkpoints had
higher selection NLL; dense Score frozen also selected step 0, while dense
Score full selected step 12.

## Order robustness

Across all 96 Choice cells of each eval, shared-prefix canonical, reverse, and
random orders produced exactly equal scores (`max abs diff 0.0`, no prediction
flip). Dense had small bf16 differences: seed-42 frozen max score diff
`0.1332`, full `0.1056`, and 3 prediction flips for full. This equality is
structural: candidate rows are isolated and remapped to natural order. It is
not independent display-order robustness evidence, but it removes the bf16
batching sensitivity seen in the dense path.

## Time and memory across K (control, 6 rows)

| Dtype | K | Dense wall s | Shared wall s | Dense peak GiB | Shared peak GiB |
|---|---:|---:|---:|---:|---:|
| bf16 | 4 | 0.053 | 0.094 | 1.40 | 1.36 |
| bf16 | 32 | 0.250 | 0.255 | 2.07 | 1.58 |
| bf16 | 256 | 2.039 | 1.675 | 2.07 | 1.58 |
| fp32 | 4 | 0.095 | 0.098 | 2.76 | 2.69 |
| fp32 | 32 | 0.979 | 0.258 | 4.32 | 3.13 |
| fp32 | 256 | 8.719 | 1.593 | 4.32 | 3.14 |

At small K the shared setup costs more. At K=32/256, especially in fp32, it
reduces processed tokens and peak memory; the bf16 high-K gain is smaller
because the cached-prefix attention path does not use the same fast kernel as
the dense sequence path.

## BF16 numerical stability and representation control

The control command compares dense and shared states without a bitwise gate:

- bf16: state max abs difference `0.5625-1.25`, logit max abs `0.044-0.158`,
  top-1 identities 6/6, deterministic 6/6.
- fp32: state max abs difference `9.2e-5-2.79e-4`, logit max abs
  `4.1e-6-2.6e-5`, top-1 identities 6/6, deterministic 6/6.

The bf16 non-exactness agrees with PR #442/#446 evidence. Native training and
evaluation use one representation, so the pilot does not gate on dense
equivalence. All 20 runs had finite losses and gradients; no non-finite value
or cache-autograd failure occurred.

## Verification and artifacts

Public evidence: `results/shared_prefix_native_20261223/`. Raw predictions,
checkpoints, logs, and the full PID ledger remain in the private experiment
workspace; the sanitized ledger in `evidence.json` carries the actual PIDs and
return codes and private-workspace-relative log/checkpoint paths.

```bash
python -I results/shared_prefix_native_20261223/verify_evidence.py
python -I -O results/shared_prefix_native_20261223/verify_evidence.py
```

Scoped tests on the GPU host: `45 passed` for
`tests/test_candidate_local_shared_prefix.py` and
`tests/test_candidate_local_matched.py` (offline tiny-model checks for
isolation, positions, order/batch invariance, cache reuse, gradient flow, and
determinism). Raw metric recomputation from all 20 eval prediction files
matched recorded accuracy, reverse accuracy, Choice NLL/Brier, and Score
RPS/level MAE within `1e-12`; the public verifier cross-checks those recorded
recompute values against `metrics_by_cell`, ties the trainer-file SHA-256 to
the evidence implementation hash, and checks summary/evidence agreement.

## Independent review record

One independent local read-only review covered the trainer diff, the new
offline tests, the evidence, the verifier, the README, and this note. No Slack
or external review was used and no experiment was rerun.

Findings and resolution:

1. The prefix-gradient test did not prove gradient reached the cached prefix;
   suffix-token embeddings alone satisfied it. Fixed by retaining the repeated
   prefix K/V tensors and adding a two-order single-backward case. A mutation
   that wraps `begin_shared_prefix` in `no_grad` now fails the test.
2. Several verifier checks were tautological or uncross-checked. Fixed by
   comparing every recorded recompute value against `metrics_by_cell`, tying
   the trainer-file SHA-256 to the evidence implementation hash, matching
   `summary.json` to `evidence.json`, checking Score RPS/level MAE, and
   checking control `by_cell` entries against cases. A mutation that changes a
   Choice accuracy and refreshes `SHA256SUMS` now fails.
3. The report claimed 32 rows for the K4 native column and did not support the
   Score RPS/MAE values with a recomputation. Fixed by reporting the 24/8 and
   26/6 split, adding the subset cell, and recomputing Score RPS/level MAE from
   raw logits and recorded levels.

Nits addressed: the position test now also compares against dense; the control
table is keyed by cell rather than merged `k`; the wall-time range and Score
step-0 wording are corrected; hygiene scanning no longer embeds a hostname
literal. The two unused resource-accounting fields described below were left
unchanged after the runs to preserve the executed implementation hash.

Review limits: the reviewer had no GPU or private-artifact access. The public
verifier cannot recompute raw metrics; it cross-checks the recorded recompute
values and internal arithmetic.

## Known minor accounting inconsistencies

Two resource-accounting fields are unused but inconsistent: later-order
resource records include `prefix_pairs` in `attention_pairs`, and the memory
smoke's `forwards` count omits `prefix_forwards`. They were left unchanged
after the runs to preserve the executed implementation SHA-256 and were not
used in any metric or claim. The earlier-order `processed_tokens`, `tokens`,
and `suffix_forwards` fields are correct.

## Limits

- Bounded exploratory budgets; small eval cells; no powered comparison.
- Score RPS/level MAE are recomputed from raw logits and recorded option
  levels; Score top-1 identity is not separately reported as a metric.
- Selection NLL is exploratory and uses the model-selection role.
- Order equality is structural for the shared-prefix representation.
- LSA/V100 inference kernels were inspected but not integrated, trained, or
  benchmarked in this pilot.
- Typed runs cover frozen and full only; LoRA is covered on Choice.
