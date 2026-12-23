# P0-C invalidation: causal heads trained and evaluated on different states

**Date:** 2026-12-23 | **Branch:** fix/p0c-representation-mismatch-invalidation
**Status:** P0-C causal arms and the 2x2 factorial `已证伪` for the registered
contrast by a train/evaluation representation mismatch; raw artifacts
preserved; the original and val-only factorial artifacts are invalid for
this contrast. The repair is complete and merged (see `research/416`,
`results/p0c_isolated_set/repair/`, krino PR #424). Invalidates the factorial
claims in notes 413 and 414 and in the evidence index/ledger/registered plan.
Does not delete any raw evidence.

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

## A second defect in the proposed repair

The owner found a second defect while preparing the repair:
`extract_p0c_states.py` accepted `--mask {tree,cand_tree}` but called
`cand_tree_hidden(...)` unconditionally. `--mask tree` therefore produced
cand_tree states, and a naive re-extraction would have kept the mismatch in
place. The fix is in `experiment/rq2-isolated-set-head` commit `e98d3740`:
`model/evaluation/state_extraction.py` is now the single definition, both
`extract_p0c_states.py` and `p0c_equiv_eval.py` call `slot_hidden_states`, and
a layout/mask disagreement raises. The owner's note 415 records the same
correction on the experiment branch; this note keeps the reviewer's
invalidation and verification record.

## Independent verification of the code fix

Verified on commit `e98d3740` in an isolated worktree with CPU torch 2.11.0:

- `pytest tests/test_p0c_isolated_set.py` -> 14 passed.
- `pytest tests/test_position_bias.py tests/test_lmhead_readout.py
  tests/test_p0c_isolated_set.py` -> 111 passed.
- Full suite -> 3239 passed, 4 failed, 17 skipped. The four failures are in
  `tests/test_noul_augment.py`; the same four fail on base `7cffd56`, so they
  are pre-existing and not caused by the fix.
- Mutation check: restoring `cand_tree_hidden` in `extract()` makes
  `test_extract_and_eval_states_match_for_both_masks` fail on `('tree',
  'row-a')`; restoring the fix returns 14 passed.
- The fixed files on the GPU host match the commit SHA-256:
  `state_extraction.py` `20cd57a0...`, `extract_p0c_states.py` `51c46f78...`,
  `p0c_equiv_eval.py` `d429d5a2...`.

The owner reports that an initial extraction attempt used the old remote code
and was stopped (PID 633566); that attempt is not counted as evidence here.
The valid extraction is `cache3/tree/states.pt` (448 rows, K=4, 4x1024,
train 263/val 46/test 139; ids, gold and K match `rows_split4.jsonl`; old
`cache2/causal` untouched).
Fresh CPU extraction differs from the GPU cache by bf16-scale numerical
variation (max 0.75-1.5, mean 0.05-0.07, cosine 0.9996+); the old isolated
cache shows the same magnitude (max 0.75-1.5, cosine 0.9995+), so this is
not a representation defect. Same-call repeat is exact. On GPU3, fresh tree
extraction equals the cache exactly and fresh cand_tree extraction equals the
old isolated cache exactly, while tree differs from the old Panel-2 causal
cache by max 41.5-75.5.

The four causal heads were re-fit on the tree cache with val-only selection.
Their test-cache counts are 54/64 and 59/62 (seeds 42/43 scalar/set). The
52/64 and 59/58 counts quoted earlier are the old heads on the Panel-2 cache,
not the registered tree cell.

The matched evaluator completed (owner commit `46632a2f`,
`results/p0c_isolated_set/repair/`). Independent CPU recompute from the raw
per-item rows matches every accuracy and every paired 2,000-resample CI, and
the isolated-arm predictions are byte-identical to the old valselect JSONs.
The preregistered stop rule fires: isolated set does not beat isolated scalar,
and scalar-isolated does not beat the repaired causal baseline. Stop before
widening architecture. The owner's note 416 records the repaired result.

## Why earlier audits missed it

The independent audits verified the evaluator's arithmetic, the 263/46/139
split, val-only epoch selection, and isolated-cache parity. The evaluator is
correct: it computes the stated metrics for the states it constructs. The
mismatch is between the training cache and the evaluator, not inside the
evaluator. Note 414's cache-parity check is scoped to the isolated cache.

## Disposition

- Original and val-only fits: causal arms invalid for inference and for any
  factorial contrast. They remain valid as heads fitted on Panel-2 option-end
  states. The isolated arms in those artifacts are descriptive only: their
  matched representation supports the order-agreement observation, but the
  old 2x2 identifies no main effect or interaction.
- Repaired factorial (`results/p0c_isolated_set/repair/`, `research/416`):
  valid as an exploratory diagnostic. Both state types have matched train and
  evaluation representations, and the 2x2 now identifies the registered
  contrast. Native accuracy favours the causal arms, isolated arms retain
  higher order agreement, and the scalar-causal stop rule fires.
- All raw artifacts, including the original test-selected fits and the
  val-only refits, are preserved unchanged. No raw file was deleted or
  rewritten. Invalid status is about the representation mapping, not the
  arithmetic.
- K=32/256 low-accuracy diagnostics (0 to 0.0935; not uniformly at chance)
  and the V2-derived/UNVERIFIED caveats are unchanged.
- Repair: complete and merged (krino PR #424, merge `a5a75abd`; repaired
  artifacts `results/p0c_isolated_set/repair/`, result note `research/416`).
  The old causal cache and all invalid artifacts are preserved. The repaired
  factorial uses seeds 42/43, val-only selection, and the scalar-causal
  baseline; the preregistered stop rule fires.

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

- `python3 -m pytest tests/test_rq3_p0c_representation_mismatch.py -q` -> `8
  passed`, exit 0. Covers the self-digest and artifact hashes, the committed
  mismatch counts, the isolated matched control, the mutation check, the doc
  quarantine, the P0-A compute caveat, the registered tree-vs-Panel-2
  representation identity, and the shared-extractor code fix.
- `python3 -m pytest tests/ -q --ignore=tests/test_p0c_isolated_set.py` ->
  `2828 passed, 66 skipped`, exit 0. The ignored file requires torch, which is
  not installed in this environment; it is collected and run on the CPU-capable
  host by the owner lane.
- Targeted P0-C/P0-A/matrix tests -> `18 passed`, exit 0. The owner's fix
  `e98d3740` was independently verified in an isolated worktree: 14 P0-C
  tests, 111 adjacent tests, and a full suite of 3239 passed / 4 pre-existing
  `test_noul_augment.py` failures. `ruff check` and `ruff format --check` on
  the changed tests -> clean. `git diff --check` -> clean.
- SSH to the GPU host was initially blocked at the proxy and later verified;
  the replay ran in the preceding architecture-review session, and the repair
  code/cache verification ran in this session with `CUDA_VISIBLE_DEVICES=''`.
