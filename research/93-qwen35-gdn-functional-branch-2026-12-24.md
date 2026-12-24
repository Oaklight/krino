# 93 — Functional differentiable GDN branch pilot (Qwen3.5-0.8B, 2026-12-24)

**Status:** implementation `已完成`; tiny-model and real-model differentiability checks `已验证`; bounded gradient/quality/memory pilot `已完成`; artifact arithmetic and hashes `已验证`; targeted CPU tests `已验证` (reference-kernel lane); initial and post-merge in-house reviews `已完成`; post-merge permutation/JS evidence fix `已完成`; historical permutation/JS reproduction `未验证`; no claims.

## Answer

The stock Qwen3.5 GDN cache cannot carry gradients through a forked prefix: its linear-attention layer writes the conv buffer and recurrent matrix in place (`copy_`). On the real 0.8B checkpoint that fails backward with `one of the variables needed for gradient computation has been modified by an inplace operation` on `[4, 16, 128, 128]` (four-row fork), the same failure as the previous inference-only note.

`model/src/functional_hybrid_cache.py` removes that mutation: `FunctionalLinearAttentionLayer` performs the same arithmetic with out-of-place assignment, and `functional_hybrid_cache(config)` builds a `Cache` that keeps `DynamicLayer` for the six full-attention layers. On the real model, the functional branch's prefix forward carries an autograd graph (`recurrent_has_grad_fn`, `conv_has_grad_fn` true; three adapted linear layers in the last four blocks carry recurrent gradients), and the suffix backward completes with finite GDN-projection gradients.

Matched **batched dense** control (every candidate a full `head + suffix` row in groups of four) versus the functional shared-prefix branch:

- **bf16 gradient parity is approximate.** Loss differs by 0.0097–0.0158; GDN-projection gradient cosine is 0.9862–0.9982 and relative L2 0.060–0.165. This is the training-precision kernel path difference.
- **fp32 parity is close, not bit-exact.** Loss differs by `4.1e-5`–`4.8e-4`; GDN cosine is `0.999975`–`0.999995` and relative L2 `0.0030`–`0.0071`. The remaining difference is the prefill-versus-suffix kernel path, not an in-place failure.
- **Quality in a short matched run is close but not identical.** After 12 steps, eval accuracy is equal for Choice (0.2500) and Noul (0.5000) and differs by one of 16 items on Score (0.4375 dense, 0.3750 functional; eval NLL `+0.0117`). Selection NLL deltas are `-0.0097` (Choice), `+0.0140` (Noul), `+0.0084` (Score). With 16 eval rows per task this is exploratory, not a quality claim.
- **Memory and throughput do not favour the branch in this bounded regime.** Forward+backward on one Choice item at `candidate_batch=4` is slower for the functional branch at every tested K: dense/functional wall `0.505x` at K=2, `0.508x` at K=4, `0.658x` at K=8, `0.845x` at K=32. Peak memory is roughly equal at K=2/4 (`1.014x`, `0.985x` functional/dense), lower at K=8 (`0.937x`) and clearly lower at K=32 (`0.646x`). Prefix state is small relative to dense activations only once K is large; at these K the prefix pass and per-group cache forks cost more than they save.

## Scope and data

- R5 train/model-selection/eval roles, exact registered SHA-256 checked for all three plans; registered role counts verified. Deterministic per-type subsets: 24 train, 16 selection, 16 eval items per task. `audit_role_disjoint` passed (zero id/group/state-key/normalized-state overlap).
- Text only; no vision tower loaded or called, no multimodal input, no new data generation (so no `nemochonk-flash` call), no training corpus admission, no claim files.
- The pilot ran on an idle GPU slot after checking GPU processes and the shared host ledger; healthy Qwen3 jobs on other slots were not touched and the slot was released at process exit. Absolute peaks, device identity, PID and log path remain operator-private.

## Implementation

- `model/src/functional_hybrid_cache.py`: `FunctionalLinearAttentionLayer.update_conv_state` pads the first prefill buffer and concatenates later buffers out of place, then stores the trailing kernel window by assignment; `update_recurrent_state` assigns the kernel's returned state. `functional_hybrid_cache(config)` maps `linear_attention` to this layer and `full_attention` to the stock `DynamicLayer`.
- Standard `DynamicCache` and `LinearAttentionLayer` are untouched; inference paths that do not need gradients keep them.
- The executed v1 pilot used the native candidate-local encoder and scalar head with `lam=0.5`. Its natural-index markers made order a row-order permutation, not a candidate-text rewrite. Current v2 code preserves that native semantics and records actual display/natural score vectors plus CE/generalized-JS diagnostics; no v2 model run is claimed in this correction.

## Permutation/JS evidence correction

The post-merge exact-head review at `a22cfe60` found a blocker: v1's orders did
not change candidate text because candidate markers were bound to natural
indices, so the recorded objective was effectively CE and the verifier wrongly
required `loss == mean(CE)`. The v1 public and private records contain no raw
per-order score vectors, so historical JS cannot be reconstructed without a new
model run. No pilot was rerun for this fix.

`results/qwen35_gdn_functional/permutation_review.json` records that limitation,
the executed base `1305e70d`, and the exact executed source hashes. The maximum
recorded `abs(loss - mean(CE))` across the 12 gradient-parity arm cells is
`5.960464477539063e-08`; this is only a residual of the stored aggregates, not
independent evidence that JS was zero or that display-order invariance held.
The summary and this note therefore make no permutation/JS consistency claim.

Current v2 code keeps the native candidate-local semantics, returns display-order
states to the head, remaps the actual display scores to natural order, and records
both orientations plus CE/JS diagnostics. Scaling explicitly disables diagnostic
export so its timing path is not changed by CPU score serialization. The verifier
independently remaps raw display scores, recomputes CE and generalized JS, accepts
nonzero JS, accepts zero JS for distinct orders, and rejects duplicate orders.
`permutation_controls.json` contains the offline synthetic positive and negative
controls; these are verifier tests, not model measurements. The same patch adds
summary quality/scaling/delta key-set checks for the review's second minor finding.

The review's one-token fused-convolution finding is a separate cache issue and is
not changed or claimed fixed here.

## Gradient parity (step 0, matched batch)

| Precision | Task | Loss dense / functional | Loss diff | All cos / rel-L2 | GDN cos / rel-L2 | Head rel-L2 |
|---|---|---:|---:|---:|---:|---:|
| bf16 | choice | 1.5485 / 1.5635 | 0.015033 | 0.995660 / 0.0959 | 0.997517 / 0.0730 | 0.0966 |
| bf16 | noul | 0.7542 / 0.7700 | 0.015785 | 0.983848 / 0.1795 | 0.986224 / 0.1654 | 0.1798 |
| bf16 | score | 1.4716 / 1.4813 | 0.009700 | 0.998204 / 0.0604 | 0.998197 / 0.0604 | 0.0603 |
| fp32 | choice | 1.5363 / 1.5361 | 0.000226 | 0.999997 / 0.0024 | 0.999995 / 0.0030 | 0.0024 |
| fp32 | noul | 0.7628 / 0.7628 | 0.000041 | 0.999992 / 0.0040 | 0.999975 / 0.0070 | 0.0039 |
| fp32 | score | 1.4783 / 1.4778 | 0.000476 | 0.999998 / 0.0022 | 0.999995 / 0.0031 | 0.0022 |

GDN gradient norms are nonzero for every task (`gdn_grad_nonzero` true; dense GDN norm 0.644–2.161 in bf16). The stock-cache backward fails and is reconstructed by the verifier from `cache.stock_backward`.

## Short matched training (12 steps, 2 items/step, 2 orders, LoRA last 4 blocks)

| Task | Arm | Train loss first -> last | Selection acc / NLL | Eval acc / NLL |
|---|---|---:|---:|---:|
| choice | dense_batched | 1.5485 -> 1.6435 | 0.1875 / 1.4365 | 0.2500 / 1.4843 |
| choice | functional_gdn | 1.5635 -> 1.6644 | 0.1250 / 1.4267 | 0.2500 / 1.4828 |
| choice | delta (functional - dense) | - | - | acc +0.0000; NLL -0.0016 |
| noul | dense_batched | 0.7542 -> 1.8031 | 0.6250 / 1.0218 | 0.5000 / 1.0970 |
| noul | functional_gdn | 0.7700 -> 1.8273 | 0.6250 / 1.0357 | 0.5000 / 1.0911 |
| noul | delta (functional - dense) | - | - | acc +0.0000; NLL -0.0059 |
| score | dense_batched | 1.4716 -> 1.1941 | 0.0625 / 1.9186 | 0.4375 / 1.4116 |
| score | functional_gdn | 1.4813 -> 1.1848 | 0.0625 / 1.9270 | 0.3750 / 1.4233 |
| score | delta (functional - dense) | - | - | acc -0.0625; NLL +0.0117 |

Training and eval use the same schedule and initial trainable state for both arms; both are bf16. The loss values are per-step batch losses on different items, not a monotone curve. Deltas are limited by 16-row cells.

## Forward+backward scaling (one Choice item, bf16, candidate_batch 4)

| K | Dense wall s | Functional wall s | Wall ratio dense/functional (<1 = branch slower) | Functional / dense peak memory |
|---:|---:|---:|---:|---:|
| 2 | 0.045 | 0.090 | 0.505x | 1.014x |
| 4 | 0.046 | 0.091 | 0.508x | 0.985x |
| 8 | 0.090 | 0.136 | 0.658x | 0.937x |
| 32 | 0.345 | 0.408 | 0.845x | 0.646x |

Two timed repetitions after a shape warm-up; ratios only. Absolute peak memory and device identity are in the private run record. The public verifier bounds the memory ratios; `--private` recomputes each ratio from the stored peaks. The branch is slower at all four K; lower peak memory at K=32 comes from not materialising full `head + suffix` activations for every candidate.

## Verification

```bash
python -I results/qwen35_gdn_functional/verify_evidence.py results/qwen35_gdn_functional
# PASS: 3 task types, 4 scaling cells; gradients, quality, cache, scaling, summary, and artifact hashes verified
```

For v2 records, the verifier independently recomputes CE and generalized JS from raw display/natural score vectors and rejects duplicate orders. For the historical v1 artifact it checks only the recorded loss/CE residual and the explicit legacy limitation; it does not claim JS recomputation. The verifier also recomputes gradient cosine/relative-L2 from stored dot/norm/diff components, checks the Gram identity `diff_norm^2 = ||dense||^2 + ||functional||^2 - 2 dot`, max-absolute bounds and trainable tensor/element counts; it recomputes selection and eval accuracy/NLL from per-item probability arrays, checks `(id, gold, K)` identity across arms, deltas, summary first/last train losses, wall ratios, the cache failure/state-graph fields, the registered R5 hashes and row counts, and every artifact SHA-256. With `--private` it also recomputes the memory ratios from the private peaks. The hash chain is a self-consistency check, not independent tamper evidence; the tests mutate recorded numeric fields and assert rejection.

Reference-kernel CPU tests:

```bash
python -m pytest tests/test_hybrid_functional_cache.py   tests/test_qwen35_gdn_functional_pilot.py tests/test_qwen35_gdn_functional_scaling.py   tests/test_hybrid_prefix.py   tests/test_marker_hybrid_cache.py tests/test_logit_scorer_hybrid.py   tests/test_qwen35_loading.py tests/test_candidate_local_shared_prefix.py   tests/test_qwen35_hybrid_pilot.py -q
# 105 passed, 1 skipped
```

The tiny-model hybrid tests remain on the reference path; the fused-kernel lane's pre-existing CPU `causal_conv1d` CUDA-only failure is unchanged. The real-model pilot ran in an environment where `fla` and `causal_conv1d` were importable; the artifact records package availability, not a profiled kernel dispatch. `py_compile`, `ruff check` and `ruff format --check` pass on the new and changed files; `results/qwen35_gdn_functional/checks.txt` records those outputs and its SHA-256 is in the summary.

## Matched scaling follow-up (K x candidate batch)

A bounded follow-up reused the same dense and functional forward+backward
paths, one fixed Choice item per K, K={32,64,128}, candidate_batch={4,8,16},
one shape warm-up and two timed repetitions per arm. It ran after the pilot on
an idle GPU slot with the ledger checked; no training or quality evaluation
was run. Public artifacts: `scaling_sweep_public.json`,
`scaling_sweep_summary.json`, `verify_scaling.py`.

| K | Candidate batch | Dense wall s | Functional wall s | Dense/functional wall ratio | Functional/dense peak memory |
|---:|---:|---:|---:|---:|---:|
| 32 | 4 | 0.3856 | 0.4335 | 0.890 | 0.676 |
| 32 | 8 | 0.1743 | 0.2641 | 0.660 | 0.737 |
| 32 | 16 | 0.1465 | 0.1785 | 0.821 | 0.831 |
| 64 | 4 | 0.7509 | 0.7561 | 0.993 | 0.532 |
| 64 | 8 | 0.3716 | 0.4860 | 0.764 | 0.581 |
| 64 | 16 | 0.1896 | 0.2909 | 0.652 | 0.644 |
| 128 | 4 | 1.4217 | 1.6309 | 0.872 | 0.437 |
| 128 | 8 | 0.7147 | 0.9483 | 0.754 | 0.460 |
| 128 | 16 | 0.6088 | 0.4263 | 1.428 | 0.496 |

The only cell with a lower recorded functional wall is K=128/candidate_batch=16;
K=64/candidate_batch=4 is near equal and the other seven cells are slower for
the branch. Peak memory is lower for the functional arm in every cell. This is
an exploratory observation on one item, one seed and two repetitions, not a
speed claim. The follow-up uses a different item and a larger train option
pool (256 per type) than the pilot (24 per type), so its K=32 cells are not a
replication of the pilot table. `verify_scaling.py` recomputes all nine wall
ratios and summary values; `--private` recomputed every memory ratio from the
private peaks and passed. Five mutation tests cover wall ratio, grid
completeness, private memory ratio and artifact hashes.

The single completed in-house review predates this follow-up. The follow-up
reuses the reviewed pilot paths and adds its own verifier and mutation tests;
no additional review round was run under the one-review policy.

## Limits and next action

- The functional branch is mathematically equivalent on the same kernel path and close in fp32, but bf16 predication is not exact and drifts over 12 steps. Do not call it parity-equivalent without a tolerance gate.
- The pilot is bounded: 16 eval rows per task, one seed, one short schedule, one representative item for scaling. No quality, speed, or permutation/JS claim follows. Historical v1 raw per-order scores are unavailable; only a future v2 run can supply them.
- Candidate batching of four leaves the functional branch slower at K up to 32. Before any speed claim, test larger candidate batches and larger K with a pre-registered parity gate, and measure when the saved prefix compute pays for the fork copies.
- The branch graph retains prefix state per forked group; peak memory is lower only when dense activations dominate (K=32 here). Check the group-size trade-off before high-K use.
- Next: extend the shared-prefix representation in `train_candidate_local_matched.py` (currently rejects hybrid) to this functional cache, with a parity gate on states/scores/flips and an explicit tolerance; keep the stock cache for inference.

## In-house review

One independent read-only local review covered the functional cache, pilot
protocol, public artifacts, verifier, note and tests. It raised 15 findings
(four major, seven minor, four nits); all were addressed:

- major: cached conv window kept the full prefill storage through a slice
  view — now cloned, with a storage-size test;
- major: memory ratios were only bounds-checked — `--private` now recomputes
  them from the private peaks, with tamper tests;
- major: verifier lacked the Gram identity and count/bound checks — added,
  including a coordinated-tamper test that preserves cosine and relative L2;
- major: cache-API compatibility — the factory now fails closed outside
  transformers 5.21.x and the layer is marked non-compileable;
- minor: R5 row counts, summary first/last train losses, per-item identity,
  self-attested verification block, missing row/fork/padding/continuation/
  one-token/storage tests, environment wording, bf16 norm range;
- nit: malformed tables, `speedup` renamed to wall ratio, test/check outputs
  now recorded in `checks.txt` with a summary hash, added mutation tests.

## Post-merge review disposition

The exact-head post-merge review reported the permutation/JS blocker, the
one-token fused-path minor, and the summary key-set minor. This correction
addresses the evidence blocker and key-set minor with offline controls and
verifier mutations. It does not rerun the pilot, alter the native encoder, or
claim to fix the separate one-token cache issue.

Artifacts: `results/qwen35_gdn_functional/` (`pilot_public.json`,
`summary.json`, `verify_evidence.py`, `permutation_review.json`,
`permutation_controls.json`, `pilot_executed.py`, `position_bias_executed.py`,
`checks.txt`).
