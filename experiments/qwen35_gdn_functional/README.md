# Differentiable GDN branch pilot (Qwen3.5-0.8B-Base, exploratory)

Functional cache updates for Qwen3.5 linear-attention layers plus a bounded
gradient/quality/memory pilot on `Qwen/Qwen3.5-0.8B-Base` revision
`dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.

## Why

The stock `LinearAttentionLayer` writes conv and recurrent state in place
(`copy_`). Forking a shared prefix cache and updating the fork during a suffix
forward invalidates the autograd-saved recurrent state, so backward fails with
`modified by an inplace operation`. `model/src/functional_hybrid_cache.py`
replaces only those updates with out-of-place assignment. Full-attention
layers already concatenate out of place and keep `DynamicLayer`. Standard
caches are unchanged for inference-only paths.

## Files

- `model/src/functional_hybrid_cache.py` — functional linear-attention layer
  and `functional_hybrid_cache(config)` factory.
- `experiments/qwen35_gdn_functional/pilot.py` — bounded pilot comparing a
  matched **batched dense** control with the functional shared-prefix branch.
- `experiments/qwen35_gdn_functional/scaling_sweep.py` — follow-up matched
  forward+backward grid over K and candidate batch size; no training.
- `results/qwen35_gdn_functional/` — public evidence (`pilot_public.json`,
  `summary.json`, `verify_evidence.py`, `scaling_sweep_public.json`,
  `scaling_sweep_summary.json`, `verify_scaling.py`, `permutation_review.json`,
  `permutation_controls.json`, `pilot_executed.py`, `position_bias_executed.py`,
  `checks.txt`). Absolute peak memory, device name, paths and PID stay in the
  operator-private run record.
- `tests/test_hybrid_functional_cache.py` — gradient parity vs dense, stock
  cache failure, GDN parameter gradients, distinct row suffixes, repeated
  prefix forks, short-prefix padding, multi-step continuation, one-token
  suffixes, conv-storage size and the transformers-version guard (tiny CPU
  model, fp32).
- `tests/test_qwen35_gdn_functional_pilot.py` — helper arithmetic and
  verifier tamper rejection (recorded accuracy, Gram identity, diff norm,
  summary losses, R5 row counts, item identity, scaling, memory ratios,
  self-attestation, role disjointness, artifact hashes).
- `tests/test_qwen35_gdn_functional_scaling.py` — sweep grid, wall-ratio,
  private-memory-ratio and artifact-hash mutation tests.

## Pilot protocol

- R5 plans: exact train/selection/eval role SHA-256 checked; deterministic
  per-type subsets (24 train, 16 selection, 16 eval); role disjointness
  audited (zero id/group/state-key/normalized-state overlap).
- Control: `dense_batched` — each candidate row is a full `head + suffix`
  in groups of `candidate_batch=4`. No per-option sequential control is used.
- Branch: `functional_gdn` — one functional prefix pass, then one forked
  functional cache per candidate group and batched suffix rows.
- Same candidate text, orders, scalar head and loss (`lam=0.5`). Orders use the
  native candidate-local row-order semantics with natural-index markers; they
  do not rewrite candidate text. Current v2 code records actual display and
  natural score vectors plus CE/generalized-JS diagnostics for independent
  recomputation. The merged v1 artifact predates that recording and is explicitly
  CE-only: it does not support a permutation/JS consistency claim.
- LoRA: rank 16, alpha 32, last four blocks, targets `in_proj_qkv,z,a,b`,
  `out_proj`, `q/k/v/o_proj` (19 modules, 920,065 trainable params with head).
- Training: 12 steps, 2 items per step, 2 orders, head LR 1e-3, backbone LR
  1e-5. Text only; no new data, no vision tower, no claim files.
- Gradient parity is measured at step 0 in the bf16 pilot environment and in
  a separate fp32 model load. Scaling is forward+backward on one Choice item
  at K=2,4,8,32. The branch is eager-only (`is_compileable = False`) and
  the factory fails closed on transformers versions other than 5.21.x.

## Commands (operator GPU host)

```bash
# Bounded pilot
python experiments/qwen35_gdn_functional/pilot.py \
  --train-plan <r5_train_plan.jsonl> \
  --selection-plan <r5_model_selection_plan.jsonl> \
  --eval-plan <r5_eval_plan.jsonl> \
  --device cuda:N --out-private <private.json> --out-public <public.json>

# Recompute all public claims from the artifacts
python -I results/qwen35_gdn_functional/verify_evidence.py results/qwen35_gdn_functional

# Also recompute memory ratios from the operator-private peak record
python -I results/qwen35_gdn_functional/verify_evidence.py results/qwen35_gdn_functional \
  --private <private.json>

# Matched scaling follow-up: K x candidate_batch, forward+backward only
python experiments/qwen35_gdn_functional/scaling_sweep.py \
  --train-plan <r5_train_plan.jsonl> --device cuda:N \
  --ks 32,64,128 --candidate-batches 4,8,16 --reps 2 \
  --out-private <private.json> --out-public <public.json> --out-summary <summary.json>

# Recompute the follow-up grid; --private also checks memory ratios
python -I results/qwen35_gdn_functional/verify_scaling.py results/qwen35_gdn_functional \
  --private <sweep-private.json>
```

## Tests

Reference-kernel lane:

```bash
python -m pytest tests/test_hybrid_functional_cache.py \
  tests/test_qwen35_gdn_functional_pilot.py tests/test_qwen35_gdn_functional_scaling.py \
  tests/test_hybrid_prefix.py \
  tests/test_marker_hybrid_cache.py tests/test_logit_scorer_hybrid.py \
  tests/test_qwen35_loading.py tests/test_candidate_local_shared_prefix.py \
  tests/test_qwen35_hybrid_pilot.py -q
# 105 passed, 1 skipped
```

The tiny CPU hybrid tests run in the reference-kernel lane. The pilot ran in
an environment where `fla` and `causal_conv1d` were importable; the
pre-existing CPU `causal_conv1d` CUDA-only limitation is unchanged.

## Scaling follow-up

The follow-up uses one fixed Choice item per K, K={32,64,128} and
candidate_batch={4,8,16}, with one shape warm-up and two timed repetitions per
arm. It reuses the reviewed pilot forward+backward paths and does not train or
evaluate quality. At K=128/candidate_batch=16 the recorded functional wall is
lower than dense (dense/functional wall ratio 1.428); at K=64/candidate_batch=4
they are near equal (0.993), and the other seven cells record a slower branch.
Functional/dense peak-memory ratios are 0.437-0.831. One item, one seed and two
repetitions do not support a speed claim; the follow-up item and larger option
pool also differ from the original pilot, so its K=32 cells are not a
replication of the pilot table.

## Permutation/JS evidence correction

The post-merge exact-head review found that v1's natural-index candidate markers
made its orders text-invariant and that its verifier incorrectly required
`loss == mean(CE)`. This correction does not rerun the pilot or alter the native
encoder. `permutation_review.json` binds the executed v1 source hashes and marks
raw per-order scores as unavailable; `permutation_controls.json` supplies offline
synthetic controls for nonzero JS, distinct-order zero JS, and duplicate-order
rejection. The verifier recomputes CE and generalized JS from raw scores for v2
records, accepts legitimate nonzero JS, and checks summary key sets. The v1
loss-minus-CE residual is reported only as recorded arithmetic, not as JS proof.


## Targeted real-model permutation/JS probe

`permutation_probe.py` adds a bounded real-model check with two explicit
protocols: the established native row-order control and a display-slot marker
challenge. The display mode is opt-in through `display_markers=True`; native
semantics remain the default. Six existing R5 fixture items are evaluated with
one full candidate group per order and one backward per item/arm. Raw display
and natural scores, token hashes, CE/JS diagnostics, and exact executed source
hashes are recorded under `results/qwen35_gdn_permutation/`.

The final full-group probe passed the pre-registered display JS gate in both
arms (6/6 items). Native row-order results are only a control and are not
presented as display-permutation evidence. See
`research/94-qwen35-gdn-permutation-evidence-2026-12-25.md` for the bounded
claims, numerical-zero handling, independent verifier, and unresolved limits.

## Scope

Exploratory, bounded and not a quality, speed, or permutation/JS claim. The functional branch
is differentiable but not bit-exact with the dense batched control (fp32 and
bf16 kernel paths differ); the stock cache remains the inference choice.
