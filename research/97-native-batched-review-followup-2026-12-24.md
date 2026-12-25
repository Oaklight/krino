# Native batched post-merge review follow-up (2026-12-24)

## Scope

A read-only post-merge review of PR455 exact head `8c48b964` returned several
findings after the PR had been merged at the user's direction. This note
records triage and the follow-up scope. The running 1024-step matched jobs were
not stopped or modified.

## Confirmed benchmark findings and fixes

- The public benchmark's per-item training-style path called backward once per
  order. Orders of one item share a prefix graph, so LoRA/full backward could
  attempt to reuse a freed graph. The fixed path sums all order losses for an
  item and calls backward once.
- Item and batched modes used different loss normalization. Both now divide
  each per-order squared-score mean by the total order count.
- The benchmark labeled a train-derived option pool as synthetic content-free.
  It now constructs distractors with `synthetic_distractor_pool(max(ks))`.
- Even repeat counts selected the upper middle time. The benchmark now uses
  `statistics.median`.
- The executed benchmark entry point was not bound by the evidence. The fixed
  public script records its own SHA-256, and the evidence package archives the
  exact script and verifies its hash in both benchmark payloads and summaries.

Regression coverage: `tests/test_candidate_local_batched_bench.py` checks
item/batched gradient equality, one-backward-per-item behavior across shared
orders, even-repeat medians, and synthetic pool provenance. The benchmark
artifacts are regenerated from the fixed public entry point; old artifacts are
not reused.

## Order-metric finding: corrected interpretation

The review interpreted zero `flip_canon_vs_rev` and `order_tv_mean` in dense
cells as contradicting nonzero aggregate order differences. Raw predictions
show that canonical and reverse scores are identical in those cells; the
nonzero differences come from the random order. Zero reverse metrics are
therefore correct, not a defect.

The follow-up evidence makes the distinction explicit. Each recompute check now
records reverse and random flips, flip rate, TV, maximum score difference, and
mean maximum score difference, plus the number of items with any order flip.
The verifier reconciles per-cell reverse metrics with `flip_canon_vs_rev` and
`order_tv_mean`, and recomputes aggregate maxima, means, and flip counts from
those per-order records. Shared runs must be zero for both reverse and random.

## Documentation corrections

- Eval wall reduction is computed as `1 - shared_wall / dense_wall`; the six
  matched pairs give 4.06%-6.65%, replacing the earlier 2.1%-8.7% statement.
- Dense/shared processed-token-rate ratios span 5.35-7.00. Total processed
  token-count ratios span 6.38-6.44. The note names these as different
  metrics instead of giving one token-per-second range.

## Deferred trainer findings

Two findings require changing `train_candidate_local_matched.py` and therefore
its implementation hash:

- `memory` accepts batched execution arguments but still exercises per-item
  scoring, so its PASS does not cover the configured batched path.
- Per-item resource records attribute combined chunk forwards using logical
  per-item counts; actual combined chunk counts are available only in the
  combined resource record.

These are not silently fixed in this follow-up. Changing the trainer would
invalidate the implementation binding of existing checkpoints and of the
currently running 1024-step budget. They are recorded as follow-up work for a
versioned trainer change with checkpoint-loader compatibility and a new memory
smoke run. No claim is made that those two findings are resolved.

## Resource attribution nit

The combined resource records already carry actual prefix/suffix/candidate
forward counts. Per-item records are logical workload attribution, not kernel
launch counts; this distinction must be documented when the trainer is next
versioned.
