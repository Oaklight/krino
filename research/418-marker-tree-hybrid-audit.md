# Marker+Tree hybrid: representation audit and bounded candidate-local pilot

**Date:** 2026-12-23 | **Branch:** test/marker-tree-hybrid | **Status:** audit `已完成`; CPU tests `已验证`; GPU pilot `已完成` for the bounded dense-extraction cells; independent review `部分完成` (note 419)

Scope: V2-derived exploratory rows only. No contamination claim, no Noul/Score
widening, no formal P2 evidence. Existing invalid and repaired P0-C artifacts
are preserved unchanged.

## 0. Answer

The proposed hybrid has two separable claims. The interaction claim is new in
one specific sense: the exact composition `candidate-local marker states +
shared scalar/SetHead` was not trained before. The efficiency claim is not new
as a kernel mechanism: the existing shared-prefix marker path already computes
candidate-local states in one prefix pass plus batched candidate rows. The
new work is to make the representation identity explicit, test end-to-end
equivariance, and measure the dense-mask alternative against the shared-prefix
path.

P0-C did not test this composition. Its `isolated` states are the
`cand_tree` **slot** states, and every slot sees head + all candidates + judge
+ itself. They are therefore not candidate-local. The candidate-local
representation is present in the same `cand_tree` layout at the
**candidate-end** positions, but no P0-C head read those positions.

## 1. Exact distinction from existing paths

| path | token layout | read position | candidate visibility | interaction | status |
|---|---|---|---|---|---|
| `marker_causal` (RQ2) | head, then `cand_i`, question slot_i | last token of question slot | causal: candidate i sees earlier candidates | shared yes/no margin, no set head | trained/evaluated |
| native `DecisionModel` marker | `state + " " + instructions`, then `cand_i`, EOS marker | EOS marker after candidate | prefix + own candidate (chunk=1 or batched rows) | `OptionMarkerHead`; no set stage | trained/evaluated |
| P0-C `causal` (repaired) | list-score head + candidates + judge + slots | slot last token | candidate i sees head + candidates <= i; slot sees all candidates | scalar / SetHead | trained/evaluated (note 416) |
| P0-C `isolated` | list-score head + candidates + judge + slots | slot last token | slot sees head + **all candidates** + judge + itself | scalar / SetHead | trained/evaluated; not candidate-local |
| candidate-wise Tree (RQ2) | same `cand_tree` slot layout | slot last token | slot sees all candidates | shared yes/no margin | trained/evaluated |
| candidate-end marker (this audit) | list-score head + candidate blocks; no judge, no slots | last token of candidate block | head + own candidate only | optional scalar / SetHead | new read position; pilot |
| dense candidate-local reference | same as candidate-end | candidate-end | head + own candidate only | diagnostic only | new correctness/cost reference |
| shared-prefix candidate-end (this audit) | same token ids as candidate-end | candidate-end | head + own candidate only | optional scalar / SetHead | efficient path; pilot |

Position ids: candidate block i starts at `head_len` for every i; its
candidate-end read is at `head_len + len(candidate_i) - 1`. There is no judge
block, and no slot token is added. The candidate-local mask is block diagonal
after the shared head.

Complexity, with prefix `P`, candidate lengths `c_i`, and `K` candidates:

- shared-prefix path: 2 forwards; `P + sum(c_i)` processed tokens; attention
  pairs `P(P+1)/2 + sum_i [(P+c_i)(P+c_i+1)/2 - P(P+1)/2]`. For fixed `P`, the
  suffix term is linear in K.
- dense reference: one forward over `P + sum(c_i)` tokens, but the additive
  mask has `(P + sum(c_i))^2` entries and leaves the fused causal kernel. It
  is not an acceptable K=256 implementation on the measured hardware.
- P0-C slot layout: one dense sequence with all candidates, judge and slots.
  The slot read sees the full list, so it is not a cheaper candidate-local
  representation.

Representation identity, checked on Qwen3-0.6B:

- fp32, first P0-C row: marker-local candidate-end vs `cand_tree`
  candidate-end max abs diff `9.54e-05`; vs the same candidate in a
  one-candidate forward about `1e-4`. This is reduction noise.
- bf16, all 448 cached rows, marker-local vs `cand_tree` candidate-end: 323
  states exact; max abs diff `1.25`, mean-of-per-state-mean `0.0113`, minimum
  per-state cosine `0.9955`. The non-exact cases are shape-dependent bf16
  reduction noise, not a layout difference: at K=8/32/256 the two candidate-end
  reads are exactly equal in the latency probe, and same-call repeats are
  exact. Report the candend control as tolerance-bound, not bit-identical.
- The P0-C `isolated` cache is a different representation. Against the
  marker-local candidate-end cache over all 448 rows: max abs diff `123.25`,
  mean-of-per-state-mean `2.226`, and 0/448 exact. Under per-candidate cosine
  the minimum is `0.0734` and the mean of per-row mean cosine is `0.220`.
  This is the premise correction for the audit.
- The shared-prefix path is not evaluation-parity in bf16. An independent
  review (note 419) found the dense extractor matches the training cache on
  139/139 test rows while the shared-prefix path matches 0/139 (max abs diff
  `1.5`) and changes 25 of 556 head predictions. We reproduce this:
  `results/marker_local_hybrid/cache/fast_vs_dense_verification.json` records
  25 changes and 77 vs 79 correct for seed-42 `local_scalar`. The fast-based
  evals were moved out of the committed evidence and quarantined on the host
  under `invalid_fast_shared_prefix/`; they are not evidence. All reported
  accuracy below uses dense extraction.

## 2. What P0-C actually tested

The repaired 2x2 (notes 416/417) is valid for its registered tree-slot
contrast:

- causal states: `tree` slot states; isolated states: `cand_tree` slot states;
- scalar or SetHead; val-only selection; seeds 42/43; test n=139;
- native correct/139: causal scalar 54/59, causal set 64/62, isolated scalar
  40/40, isolated set 41/42;
- stop rule fired: isolated set did not beat isolated scalar, and
  scalar-isolated did not beat repaired scalar-causal.

That stop rule applies to the **tree-slot vs cand_tree-slot** contrast. It
does not apply to a candidate-end read, because the all-candidate slot states
are a different representation. It also does not apply to the dense-vs-shared
cost question, which P0-C did not measure.

Note 41's SetHead was trained on Panel-2 option-end states from the
`State/Question/Options/Answer:` prompt. Those states come from a different
prompt and read position, so note 41 does not test the candidate-end marker
composition either. Its negative result remains the historical warning:
an equivariant head cannot repair order-sensitive input states.

## 3. Pilot design (bounded)

Hypothesis: if candidate-local states remove the order-dependence of the
representation, then (a) scalar/SetHead become end-to-end permutation
equivariant up to fp32 reduction noise, and (b) SetHead tests learned
comparative interaction on top of local states rather than re-learning
candidate identity from all-candidate slots.

Arms (same frozen Qwen3-0.6B, same rows, same orders, same head budget):

1. `local_scalar`: marker-local candidate-end + shared linear.
2. `local_set`: marker-local candidate-end + existing SetHead.
3. `candend_scalar`: cand_tree candidate-end + shared linear. Expected to be
   representation-identical to arm 1; included as the read-position control.
4. `candend_set`: cand_tree candidate-end + SetHead. Expected to be
   representation-identical to arm 2.
5. Existing repaired P0-C `causal` scalar/set checkpoints (tree slots).
6. Existing P0-C `isolated` scalar/set checkpoints (cand_tree slots).

Training: only the four new heads are fit. Frozen backbone. The cache is
extracted once and reused for both heads and both seeds, exactly as P0-C did.
AdamW 1e-3, weight decay 0.01, batch 64, at most 5 epochs. Epoch selection is
val NLL only; the test split is read once after selection. Same train/val/test
rows as P0-C: `rows_split4.jsonl` sha256
`5bf8ed0ddb015e4d8ca9ae4a8e29be59ef0b8b3987e42a0f442b583e591842ce`, 448
rows, 263/46/139, 0 mixed groups. Seeds 42/43. Same token exposure for all
four new heads; the P0-C baselines are fixed checkpoints.

Evaluation: native K, K=32, K=256, random and hard distractors from the train
pool only (`position_bias.rank_distractors` for hard), canonical/reverse/
random orders, aligned logits. Per-item accuracy, top-1 agreement, flip rate,
order TV, raw NLL/Brier, margins, paired 2,000-resample item bootstrap CIs.
No test-based checkpoint selection.

Stop rules, fixed before the run:

- If `local_set` does not beat `local_scalar` and `local_scalar` does not beat
  the repaired causal baseline within paired CIs at native K, stop before any
  architecture widening. Report the result as negative.
- If `local_*` and `candend_*` disagree beyond fp32/bf16 tolerance, stop:
  the read-position control failed.
- If candidate-end states are not end-to-end equivariant beyond fp32
  tolerance, stop: the representation does not support the hypothesis.
- K=32/256 cells are diagnostic unless native-K accuracy is clearly above
  the existing candidate-local baseline; no broad K sweep.
- A second seed is reported for the four new heads only. No new seed sweep,
  no 4B, no Noul/Score widening, no second training run.
- Candidate-end control tolerance: the two new representations must agree
  within the measured bf16 shape-noise band; a larger disagreement stops the
  interpretation.

Latency: one harness, `bench_latency_matrix.py`, ctx 1024, 64 tokens/option,
K=8/32/256, bf16, 19-20 timed repetitions after a warm run, GPU 0, no
co-tenant at measurement time. Arms are `marker_local` (shared-prefix
candidate-end), `marker_local_dense` (dense reference),
`list_score_cand_tree`, `marker_causal`, and `native_prefixkv`. Reporting
`real_tokens` is computed once per cell outside the timed region; the runner's
own tokenization is the only tokenization in the timed region. Score parity
against the dense arm is checked separately and is bounded by the bf16
shape-noise floor. No latency target is used.

Measured on one H100 NVL, `Qwen/Qwen3-Reranker-0.6B`, code commit
`27884e247e424587eb281c1eff2f47031429b49b`, bf16/SDPA:

| arm | K | p50 ms | p95 ms | peak VRAM GiB | processed tokens | backbone calls |
|---|---:|---:|---:|---:|---:|---:|
| marker_local | 8 | 48.4 | 49.6 | 2.20 | 1,592 | 2 |
| marker_local | 32 | 82.4 | 82.7 | 3.18 | 3,272 | 3 |
| marker_local | 256 | 482.0 | 483.0 | 3.18 | 18,952 | 17 |
| marker_local_dense | 8 | 25.7 | 26.5 | 1.36 | 1,592 | 1 |
| marker_local_dense | 32 | 40.8 | 41.2 | 1.60 | 3,272 | 1 |
| marker_local_dense | 256 | 518.1 | 519.8 | 4.31 | 18,952 | 1 |
| list_score_cand_tree | 8 | 29.0 | 29.7 | 1.38 | 1,666 | 1 |
| list_score_cand_tree | 32 | 59.2 | 59.3 | 1.65 | 3,538 | 1 |
| list_score_cand_tree | 256 | 1,159.9 | 1,162.4 | 5.15 | 21,010 | 1 |
| marker_causal | 8 | 24.3 | 24.5 | 1.38 | 1,688 | 1 |
| marker_causal | 32 | 35.2 | 35.3 | 1.63 | 3,656 | 1 |
| marker_causal | 256 | 304.8 | 306.7 | 4.05 | 22,024 | 1 |
| native_prefixkv | 8 | 48.0 | 48.2 | 2.23 | 1,713 | 2 |
| native_prefixkv | 32 | 89.4 | 89.8 | 3.45 | 3,593 | 3 |
| native_prefixkv | 256 | 548.4 | 549.4 | 3.45 | 21,449 | 17 |

Reading: shared-prefix candidate-local is cheaper than the dense candidate-
local reference at K=256 (482 vs 518 ms; 3.18 vs 4.31 GiB) and much cheaper
than the P0-C `cand_tree` slot layout (1,160 ms; 5.15 GiB). It is not faster
than the existing causal marker layout (305 ms) or the existing native
prefix-KV scorer (548 ms), and it does not establish a latency advantage over
the native shared-prefix scorer. The K=256 dense-vs-shared result is the
resource result for the hybrid claim; small K is launch/tokenization bound.

## 4. Artifacts

Code: `model/evaluation/marker_local.py`,
`model/scripts/marker_local_extract.py`,
`model/scripts/marker_local_eval.py` (shared representation/head utilities),
`model/scripts/marker_local_eval_new.py` (new-arm evaluator),
`model/scripts/marker_local_merge.py` (id/K/gold-matched merge with the
repaired P0-C per-item artifacts),
`model/scripts/marker_local_train.py`,
`model/scripts/bench_latency_matrix.py`,
`tests/test_marker_local.py`, `tests/test_marker_local_scripts.py`.

The new-arm evaluator computes both candidate-end representations with the
dense extractors (`candidate_states` and `candidate_states_from_cand_tree`),
matching the training cache exactly. A first attempt used the shared-prefix
path and is invalid; see the quarantine note above. The four repaired P0-C
arms are not recomputed: the merge takes the original per-item predictions
from `results/p0c_isolated_set/repair/` (causal) and `valselect/`
(isolated), requiring matching id/K/gold and reproducing every paired CI from
the merged rows. A separate P0-C baseline rerun produced no output and is
`失败`; it is not a replication.

The raw per-item evidence is stored as `results/marker_local_hybrid/raw/*.jsonl`
(139 rows per K per seed/distractor cell). Each row has ids/gold/K, the four
new-arm canonical predictions, and per-order predictions. `results/marker_local_hybrid/evals/merged_*.json`
holds the id/K/gold-matched merge with the P0-C controls and all 28 paired
bootstrap contrasts per K. `results/marker_local_hybrid_verify.py` recomputes
accuracy/order metrics from the raw JSONL and every paired CI from the merged
rows; the latest run reports `all metrics and paired CIs match`.

Remote (GPU host, isolated path): `~/scratch/marker_local_hybrid/` with
`cache/`, `runs/`, `evals/`, `latency/`, `logs/`, `pids.log`. The training
caches and checkpoints remain host-only; `cache/*/cache_summary.json` records
row counts and ids/gold digests. Local committed evidence:
`results/marker_local_hybrid/` (raw per-item JSONL, merged metrics,
extraction parity, state-comparison checks, training logs, latency summary)
and `results/marker_local_hybrid_verify.py`.

CPU verification: `pytest tests/test_marker_local.py
tests/test_marker_local_scripts.py` -> 16 passed; feature-guard mutation
re-run fails when `KRINO_DISABLE_MARKER_LOCAL_ISOLATION=1`; adjacent
`test_position_bias.py test_lmhead_readout.py test_p0c_isolated_set.py` -> 124
passed with the new tests. All tracked modules pass `py_compile`.

Evaluation execution notes: the reported evals are the dense extraction
rerun. The earlier shared-prefix evals were stopped and quarantined. One
attempt shared GPU0 with another owner's R5 eval; it was stopped and moved to
GPU2/3. Only the final per-item JSONs are evidence. Eval wall time is not a
metric.

## 5. Results (dense extraction, valid evals)

All cells use the dense candidate-end extractors that match the training
cache. `local_*` and `candend_*` are separately trained heads; they are not
one head evaluated twice. The candend state-dicts differ from the local ones
(reviewer note 419), so small local/candend prediction differences are
seed/optimization differences, not a read-path effect. The comparison that
identifies the representation is local/candend versus the P0-C controls.

Accuracy (test n=139, canonical order, val-selected heads):

| seed / distractors | K | local scalar | local set | candend scalar | candend set | P0-C causal scalar | P0-C causal set | P0-C isolated scalar | P0-C isolated set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 random | native | 0.554 | 0.532 | 0.554 | 0.532 | 0.388 | 0.460 | 0.288 | 0.295 |
| 42 random | 32 | 0.489 | 0.424 | 0.489 | 0.410 | 0.022 | 0.079 | 0.000 | 0.007 |
| 42 random | 256 | 0.446 | 0.338 | 0.446 | 0.338 | 0.007 | 0.072 | 0.000 | 0.000 |
| 43 random | native | 0.540 | 0.540 | 0.540 | 0.568 | 0.424 | 0.446 | 0.288 | 0.302 |
| 43 random | 32 | 0.496 | 0.424 | 0.496 | 0.424 | 0.094 | 0.072 | 0.022 | 0.000 |
| 43 random | 256 | 0.446 | 0.288 | 0.446 | 0.288 | 0.043 | 0.029 | 0.036 | 0.029 |
| 42 hard | native | 0.554 | 0.532 | 0.554 | 0.532 | 0.388 | 0.460 | 0.288 | 0.295 |
| 42 hard | 32 | 0.504 | 0.468 | 0.504 | 0.468 | 0.007 | 0.079 | 0.014 | 0.022 |
| 42 hard | 256 | 0.446 | 0.403 | 0.446 | 0.403 | 0.007 | 0.029 | 0.000 | 0.000 |
| 43 hard | native | 0.540 | 0.540 | 0.540 | 0.568 | 0.424 | 0.446 | 0.288 | 0.302 |
| 43 hard | 32 | 0.532 | 0.432 | 0.532 | 0.446 | 0.050 | 0.058 | 0.000 | 0.000 |
| 43 hard | 256 | 0.453 | 0.374 | 0.453 | 0.374 | 0.029 | 0.014 | 0.007 | 0.000 |

Order metrics for the new arms (canonical accuracy is the table above;
agreement/flip/TV are over canonical/reverse/random):

| seed / distractors | K | arm | agreement | flip | TV | NLL |
|---|---:|---|---:|---:|---:|---:|
| 42 random | native | local scalar | 0.964 | 0.036 | 0.0098 | 0.976 |
| 42 random | native | local set | 0.989 | 0.011 | 0.0148 | 1.298 |
| 42 random | 32 | local scalar | 0.928 | 0.072 | 0.0165 | 1.967 |
| 42 random | 32 | local set | 0.957 | 0.043 | 0.0303 | 2.436 |
| 42 random | 256 | local scalar | 0.928 | 0.072 | 0.0138 | 3.692 |
| 42 random | 256 | local set | 0.953 | 0.047 | 0.0313 | 3.785 |
| 43 random | native | local scalar | 0.957 | 0.043 | 0.0092 | 0.979 |
| 43 random | native | local set | 0.978 | 0.022 | 0.0150 | 1.100 |
| 43 random | 32 | local scalar | 0.957 | 0.043 | 0.0160 | 1.994 |
| 43 random | 32 | local set | 0.971 | 0.029 | 0.0267 | 2.311 |
| 43 random | 256 | local scalar | 0.950 | 0.050 | 0.0145 | 3.689 |
| 43 random | 256 | local set | 0.964 | 0.036 | 0.0264 | 3.912 |
| 42 hard | 32 | local scalar | 0.939 | 0.061 | 0.0155 | 1.953 |
| 42 hard | 32 | local set | 0.953 | 0.047 | 0.0294 | 2.241 |
| 42 hard | 256 | local scalar | 0.924 | 0.076 | 0.0137 | 3.874 |
| 42 hard | 256 | local set | 0.906 | 0.094 | 0.0318 | 3.562 |
| 43 hard | 32 | local scalar | 0.950 | 0.050 | 0.0164 | 1.972 |
| 43 hard | 32 | local set | 0.975 | 0.025 | 0.0272 | 2.250 |
| 43 hard | 256 | local scalar | 0.885 | 0.115 | 0.0146 | 3.936 |
| 43 hard | 256 | local set | 0.906 | 0.094 | 0.0275 | 3.592 |

Paired item bootstrap (2,000 resamples), representative contrasts:

- Native, local scalar minus repaired P0-C causal scalar: seed 42
  `+0.1655 [+0.0647, +0.2734]`, seed 43 `+0.1151 [+0.0144, +0.2158]`.
  Local set minus P0-C isolated scalar: `+0.2446 [+0.1295, +0.3597]` and
  `+0.2518 [+0.1367, +0.3669]`.
- Native, local scalar minus local set: seed 42 `+0.0216 [-0.0504, +0.1007]`;
  seed 43 `0.0000 [-0.0719, +0.0719]`. The set head is not established as
  better than the shared scalar at native K.
- K=256, local scalar minus P0-C causal scalar: seed 42 random
  `+0.4388 [+0.3525, +0.5180]`, seed 43 random `+0.4029 [+0.3094, +0.4892]`;
  hard `+0.4388 [+0.3525, +0.5252]` and `+0.4245 [+0.3381, +0.5036]`.
- K=256, local scalar minus local set: seed 42 random
  `+0.1079 [+0.0504, +0.1727]`, seed 43 random `+0.1583 [+0.0935, +0.2302]`;
  hard seed 42 `+0.0432 [-0.0216, +0.1079]`, hard seed 43
  `+0.0791 [+0.0072, +0.1511]`. The set head does not beat the scalar at
  high K; at K=32/256 the scalar is better in both seeds on random
  distractors and in seed 43 hard.
- Local vs candend scalar is exactly 0 in these runs because the dense
  candidate-end representations match exactly at K=8/32/256 on the latency
  probe and on the checked K=256 rows; their heads were trained on the same
  cached states. Local set vs candend set differs by up to 0.029 at native
  because the two set heads are separately initialized/trained, not because
  the representations differ.

Mechanism checks and limits:

- Candidate-end states are K-invariant up to bf16 shape noise: on all 139
  test rows, 84 have exactly equal candidate-end states for the first four
  candidates at K=4 and K=256; max abs diff is `1.25`. The P0-C slot state
  for the same candidate changes by 13.0-46.5 between K=4 and K=256. This
  explains why a head trained at native K transfers to K=32/256 while the
  P0-C slot heads do not.
- Position control: gold is always one of the first four slots (the base
  options stay at the front). Local scalar accuracy when gold is slot 0 is
  0.543-0.686 versus 0.413-0.510 elsewhere, so a primacy component remains.
  It does not explain the K transfer: the same model scores 0.43-0.45 at
  K=256 under reverse/random orders, where gold is not in the first slots.
- Per-order accuracy at K=256 for local scalar is canonical 0.446,
  reverse 0.432-0.446, random 0.424-0.453 across seeds/distractors; the
  high-K result is not a canonical-position artifact.
- Negative control: on the native cache, label-shuffled accuracy is
  0.266-0.338 against 0.554/0.532 for the true labels, so the heads use the
  candidate states rather than a constant slot prior.
- Limits: one backbone (Qwen3-0.6B), one V2-derived 139-row test split, two
  seeds, Choice only, exploratory. The latency table is a different
  backbone (Qwen3-Reranker-0.6B) and is not a timing of the trained pilot
  backbone. No Noul/Score, clean-data, calibration, or 4B claim.

Stop-rule reading:

- The scalar candidate-local arm beats the repaired causal baseline at native
  K in both seeds, so the first stop rule does not fire. Set interaction does
  not beat the scalar: native CIs include 0, and at K=256 the scalar is
  better in both seeds on random distractors and in seed 43 hard. Do not
  widen the set-interaction architecture on this evidence.
- The read-position control passed after dense extraction: local and candend
  scalar are identical, and local/candend set differences are attributable to
  separately trained heads. The fast shared-prefix control did not pass
  bf16 parity and is quarantined; any future efficient evaluator must first
  match the dense training cache.
