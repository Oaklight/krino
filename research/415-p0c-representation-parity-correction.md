# P0-C correction: causal train/eval state-representation mismatch

**Date:** 2026-12-23 | **Branch:** experiment/rq2-isolated-set-head
**Status:** code fix + CPU regression tests `已验证`; full factorial `阻塞`
(GPU repair not launched). Preserves `research/413`, `research/414` and all
raw artifacts unchanged.

## Finding

Independent architecture review (krino-paper PR #7 review 6467684494) found a
second defect in the P0-C 2x2, separate from the test-NLL selection fixed in
`7cffd56`/`research/414`:

- The causal cache was written by `model/scripts/extract_panel2_states.py`
  (prompt `PANEL2_TEMPLATE`, manifest `template_sha256 5055b6f2...`), i.e.
  panel-2 option-end states.
- `p0c_equiv_eval.py` scored the causal heads on
  `layout_list_score(..., "tree")` slot states.
- The isolated cache was produced by `extract_p0c_states.py --mask cand_tree`,
  which did match the evaluator's `cand_tree` slot states.

So the causal arms measured a train/eval representation mismatch, not a causal
baseline. The isolated arms are unaffected.

## Code trace confirmed it, and found a second bug in the proposed repair

`extract_p0c_states.py` accepted `--mask {tree,cand_tree}` but called
`cand_tree_hidden(...)` unconditionally, so `--mask tree` silently produced
cand_tree states. A naive "re-extract with `--mask tree`" would therefore have
left the mismatch in place. Both defects are fixed here.

## Fix

- New `model/evaluation/state_extraction.py`: one torch-lazy definition of
  additive bias + position ids from `attention_spec`, plus
  `slot_hidden_states(lp, reader, layout, mask)`. It rejects a layout whose
  mask differs from the requested representation.
- `extract_p0c_states.py` now dispatches `tree` and `cand_tree` through that
  shared extractor (`slot_hidden_states`).
- `p0c_equiv_eval.py` now calls the same helper, so train and eval cannot drift
  apart without a test failing. The hard-coded remote `sys.path` insertion was
  removed.
- The old `parity_check.json` remains valid evidence for the isolated cache
  only; it does not cover the causal cache.

## CPU verification

Local CPU torch env (`uv`, torch 2.11.0+cpu, Python 3.12, `CUDA_VISIBLE_DEVICES=""`:

- `pytest tests/test_p0c_isolated_set.py` → `12 passed`.
- `pytest tests/test_position_bias.py tests/test_lmhead_readout.py tests/test_p0c_isolated_set.py`
  → `109 passed`.
- Mutation check: restoring the old `cand_tree_hidden` call inside
  `extract()` makes `test_extract_and_eval_states_match_for_both_masks` fail
  with `('tree', 'row-a')`; restoring the fix returns it to green.
- The parity test uses a deterministic fake reader and compares the actual
  extraction function with the actual evaluator function under both masks.
  `test_tree_and_cand_tree_states_differ_for_multitoken_candidates` proves the
  two representations are not interchangeable.

## What remains invalid / unverified

- All four causal val-selected fits in `results/p0c_isolated_set/valselect/`
  are invalid as causal baselines: they were trained on Panel-2 option states.
  Their eval JSONs are retained unchanged for provenance.
- The paired causal-vs-isolated contrasts in `research/414` are invalid until
  the causal arms are re-extracted from `layout_list_score(..., "tree")`,
  re-fit with val-only selection, and re-evaluated with the same tree states.
- Isolated-arm numbers and the order-agreement observation are unchanged by
  this defect, but no accuracy claim was established for them either.
- `main` still marks the val-selected factorial as a valid exploratory
  diagnostic (`research/350`, the val-select audit record, and the paper plan).
  That status is now stale and needs a correction on `main` by the reviewer.

## Repair plan (not launched)

1. On the GPU host after SSH and GPU2/3 ownership are verified: extract causal
   `--mask tree` states for `rows_split4.jsonl` (sha256
   `5bf8ed0ddb015e4d8ca9ae4a8e29be59ef0b8b3987e42a0f442b583e591842ce`,
   448 rows) into a new cache path; verify cache-vs-eval parity on the same
   rows; do not overwrite the old causal cache.
2. Re-fit only the four causal heads with `--selection-split val
   --final-split test`, identical optimizer/budget/seeds, then re-run
   `p0c_equiv_eval.py` with those heads.
3. Re-run independent per-item/paired-CI verification and replace the causal
   rows in the corrected table; keep the invalid artifacts and this note.

SSH to rbh101 currently fails at the proxy (`Ncat: Error: general SOCKS server
failure`), and no local P0-C GPU process is running. No GPU job was launched.
