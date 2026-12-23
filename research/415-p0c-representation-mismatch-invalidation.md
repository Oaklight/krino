# P0-C invalidation: causal heads trained and evaluated on different states

**Date:** 2026-12-23 | **Branch:** fix/p0c-representation-mismatch-invalidation
**Status:** P0-C causal arms and the 2x2 factorial `已证伪` for the registered
contrast by a train/evaluation representation mismatch; raw artifacts
preserved; repair `未开始` (SSH and GPU ownership not verified). Invalidates the factorial claims in notes 413 and 414 and in the
evidence index/ledger/registered plan. Does not delete any raw evidence.

## Finding

The P0-C 2x2 compares `{causal, isolated}` states crossed with `{scalar, set}`
heads. Only the isolated arms have the same state representation in training
and evaluation. The causal arms do not.

- **Causal training cache.** `cache2/causal/natural.bin/manifest_rows_split4_natural.json`
  has `template_sha256 = 5055b6f2...`, which is
  `sha256(model.evaluation.panel2.PANEL2_TEMPLATE)`. It was written by
  `model/scripts/extract_panel2_states.py`. The states are the hidden states at
  the last token of each option in the Panel-2 prompt
  (`State/Question/Options/Answer:`).
- **Causal evaluation.** `model/scripts/p0c_equiv_eval.py:slot_states` builds
  `layout_list_score(..., "tree")`, which uses a different prompt
  (`State/Question/Candidates/judge`), reads the slot positions, and applies
  the `tree` mask. The same evaluator also builds `cand_tree` slot states for
  the isolated arms.
- **Isolated arms.** Training uses `extract_p0c_states.py --mask cand_tree`
  (cand_tree slot states) and evaluation uses `cand_tree` slot states. The
  representation matches. Note 414's parity check covered only this cache.
- **Registered design.** Note 412 defines causal states as `tree` slot states.
  No head was trained on those states. The factorial therefore does not
  identify a causal-vs-isolated main effect or a scalar-vs-set interaction.

The two prompts are not a nuisance difference. They change the text, the read
position, and the attention mask. The causal heads are valid heads fitted on
Panel-2 option-end states; they are not the causal cell of the registered
design.

## Independent replay (CPU only)

On the isolated-set host with `CUDA_VISIBLE_DEVICES=''`, the saved
`valselect/runs/*.pt` heads were loaded into `SetHead`/`ScalarHead` and scored
on the 139 test states of each cache. No GPU, no training, no writes.

Correct out of 139 at native K=4:

| Arm | Seed 42, training-type states | Seed 42, committed eval | Seed 43, training-type states | Seed 43, committed eval |
|---|---:|---:|---:|---:|
| scalar-causal | 52 | 29 | 59 | 44 |
| set-causal | 64 | 36 | 58 | 32 |
| scalar-isolated | 40 | 40 | 40 | 40 |
| set-isolated | 41 | 41 | 42 | 42 |

The seed-42 row is visible in committed files: `valselect/epoch_comparison.json`
records causal accuracy 0.374101 (52/139) and 0.460432 (64/139), while
`valselect/eval_s42_hard.json` records 0.208633 (29/139) and 0.258993
(36/139). The isolated arms agree exactly because their caches match. The
seed-43 values are in the same files.

The replay also scored each head on the other cache. Those cross-cache
numbers (for example, 42 scalar-causal on isolated states: 40) are not a model
comparison: prompt, read position and mask all differ. The causal and
isolated test caches have the same ids, mean cosine 0.4964, and mean state
norm 104.5 (causal) versus 124.8 (isolated).

The replay inputs are host-only. `experiments/rq3_p0c_representation_mismatch_invalidation_2026-12-22.json`
records the counts, cache identity, artifact hashes and the committed-anchor
check. `tests/test_rq3_p0c_representation_mismatch.py` reproduces the
committed anchors and includes a mutation check that fails when the evaluator
counts are overwritten with the training-cache counts.

## Why earlier audits missed it

The independent audits verified the evaluator's arithmetic, the 263/46/139
split, val-only epoch selection, and isolated-cache parity. The evaluator is
correct: it computes the stated metrics for the states it constructs. The
mismatch is between the training cache and the evaluator, not inside the
evaluator. Note 414's cache-parity check is scoped to the isolated cache.

## Disposition

- Causal arms: invalid for inference and for any factorial contrast. They
  remain valid as heads fitted on Panel-2 option-end states.
- Isolated arms: descriptive only. Their matched representation supports the
  order-agreement observation, but not a 2x2 main effect or interaction.
- All raw artifacts, including the original test-selected fits and the
  val-only refits, are preserved unchanged. No raw file was deleted or
  rewritten. Invalid status is about the representation mapping, not the
  arithmetic.
- K=32/256 near-chance diagnostics and the V2-derived/UNVERIFIED caveats are
  unchanged.
- Repair: not started. A valid causal cell needs tree slot states extracted
  for the same rows and splits, followed by head re-fitting and re-evaluation.
  No GPU or extraction will run until SSH access and GPU ownership are
  verified. At the time of writing, SSH to the GPU host fails at the proxy
  (`Ncat: Error: general SOCKS server failure`), so no live process or GPU
  ownership was verified.

## P0-A compute caveat (same correction)

P0-A's token-matched natural-long arms do not match optimizer updates. From
the committed `exposure.json` files:

| arm | seed | varK steps | natural-long steps | token ratio (natural-long / varK) |
|---|---:|---:|---:|---:|
| Marker | 42 | 200 | 948 | 0.991 |
| Marker | 43 | 200 | 974 | 1.018 |
| Panel-2 | 42 | 200 | 483 | 0.995 |
| Panel-2 | 43 | 200 | 495 | 1.014 |

The 200-step comparison is step-matched, not token-matched; the natural-long
comparison is token-matched, not step-matched. Note 329's 200-step natural-K
condition supports a training-distribution reading because varK still leads
at K=32 (Marker +19.9 points, Panel-2 +16.2 points), but it does not remove
the step-count confound from the token-matched contrast. The evidence index
and plan now carry this caveat.

## Checks

- `python3 -m pytest tests/test_rq3_p0c_representation_mismatch.py -q` -> `7
  passed`, exit 0. Covers the self-digest and artifact hashes, the committed
  mismatch counts, the isolated matched control, the mutation check, the doc
  quarantine, the P0-A compute caveat, and the registered tree-vs-Panel-2
  representation identity.
- `python3 -m pytest tests/ -q --ignore=tests/test_p0c_isolated_set.py` ->
  `2828 passed, 66 skipped`, exit 0. The ignored file requires torch, which is
  not installed in this environment; it is collected and run on the CPU-capable
  host by the owner lane.
- Targeted P0-C/P0-A/matrix tests -> `18 passed`, exit 0. `ruff check` and
  `ruff format --check` on the changed tests -> clean. `git diff --check` ->
  clean.
- SSH to the GPU host failed at the proxy (`Ncat: Error: general SOCKS server
  failure`) in this session; no host command ran here. The replay described
  above ran in the preceding architecture-review session on the same host with
  `CUDA_VISIBLE_DEVICES=''`.
