# Marker-local hybrid pilot: independent audit review

**Date:** 2026-12-23 | **Branch:** test/marker-tree-hybrid
**Status:** latency `已验证`; new-arm eval `阻塞` (fast path does not match
training cache); P0-C baseline rerun `失败` (no output); no GPU work by this
reviewer.

## Scope

Independent CPU/read-only review of the running marker-local hybrid pilot:
representation parity, matched controls, latency contention, novelty vs P0-C,
and raw prediction IDs. No duplicate GPU jobs were launched. GPU ownership
was coordinated with the owner; GPU2/3 were used for short read-only probes.

## Blocking finding: the new-arm evaluator does not evaluate the trained representation

The new evaluator (`marker_local_eval_new.py`) computes candidate-end states
through `shared_prefix_candidate_states(..., fast=True)`. The heads were
trained on the dense-extracted cache (`marker_local_extract.py` uses
`candidate_states`/`candidate_states_from_cand_tree`). These are not the same
states in bf16.

Independent check on the 139 native-K test rows (Qwen3-0.6B, seed-42 heads):

| comparison | max abs diff | rows exact (of 139) | head prediction mismatches (4 heads × 139) |
|---|---:|---:|---:|
| dense extraction vs training cache | 0.0 | 139 | 0 |
| fast shared-prefix vs training cache | 1.5 | 0 | 25 |
| fast shared-prefix vs dense extraction | 1.5 | 0 | 25 |

The fast path therefore measures a different state distribution. It is not
bf16 noise: dense extraction is exact. The effect is material. For seed 42
random native, `local_scalar` is 79 correct in the new eval but 77 on its own
training cache (0.5683 vs 0.5540); `local_set` is 76 vs 74. K=32/256 are
worse (for example random K=256 `local_set` 0.3669 vs 0.5324). The new-arm
raw JSONs must not be merged or reported.

The cause is the shared-prefix padding/batching path, not the layout identity.
The K=256 control also fails: on the checked row, fast marker-local vs fast
cand_tree candidate-end is not exact (max 1.28, 0/256 candidates exact), so
the evaluator's shared-tensor shortcut for the two control arms is not valid
at K=256. At native K the fast paths are exact.

Required correction:

- Evaluate both candidate-end arms with the dense `candidate_states` and
  `candidate_states_from_cand_tree` paths used by extraction, or add a fast
  path with a proven exact/noise-bounded cache parity check before use.
- Keep `candend_*` as a separately computed control; do not share one tensor
  between control arms at K=256.
- Re-run the four evals and recompute every paired CI from the new raw rows.
- Add a regression test that compares evaluation states with the training
  cache and fails on the current fast path.

## Other findings

- Latency timing fix `已验证`: `real_tokens` is cached outside the timed
  region. In the final matrix, tokenizer p50 is 2.3/4.8/26.5 ms, not the old
  16/55/430 ms artifact. The matrix has 15 arm rows plus 6 panel2 controls
  and meta/meta_end; all arms are `status=ok`.
- Latency result: at K=256 shared-prefix is 482 ms / 3.18 GiB vs dense
  518 ms / 4.31 GiB and cand_tree slot 1,160 ms / 5.15 GiB. It is slower than
  marker_causal (305 ms) and not faster than the native prefix-KV scorer
  (548 ms). At K=8/32 the shared path is slower than dense (1.89x/2.02x).
  The panel2 control drifts from 20.29 to 24.17 ms between the first control
  and the remaining controls, so the first control is not a stable baseline;
  subsequent controls are within 24.06-24.17 ms.
- Model/provenance mismatch: the latency matrix uses
  `Qwen/Qwen3-Reranker-0.6B`, while the heads and evals use `Qwen/Qwen3-0.6B`.
  The note must keep these separate; the latency numbers are not for the
  pilot's training backbone.
- P0-C isolated vs candidate-end: aligned by id, all 448 rows are different
  (0 exact). Max diff 123.25; mean absolute difference 2.22; minimum
  per-candidate cosine 0.077 (0.180 in the note is not reproduced under this
  convention). The premise correction stands.
- Controls: `local_*` and `candend_*` heads are not the same weights. The
  state-dicts differ (scalar max 0.0025-0.0056; set max 0.0135-0.0280), and
  their val NLL differs. The eval therefore compares two separately trained
  heads per representation, not one head evaluated twice. This must be
  disclosed; the prediction mismatches between local and candend cannot be
  attributed to state path alone.
- Duplicate runs: the earlier `local_*` runs are the same cache and
  hyperparameters as `marker_local_*`; they were moved to
  `runs/duplicate_mislabeled_local/` on the host and are not evidence.
- The P0-C baseline rerun started by the owner has no output and no live
  process; it is `失败`, not a replication. The merge should use the
  committed repair/valselect per-item artifacts instead.
- The `marker_local_summary.py` output path and the pre-existing
  `results/marker_local_hybrid/latency/summary.json` have different schemas
  (`evals/latency` vs `meta/meta_end/rows`). Do not overwrite the latter with
  the former; align the schema before committing.
- Correction to my audit artifact: `correct_metrics_s42.json` repeated the
  native K=4 cache accuracy under `K=32`/`K=256` keys. It was not native-only
- Correction to my audit artifact: `correct_metrics_s42.json` repeated the
  native K=4 cache accuracy under `K=32`/`K=256` keys. It was not native-only
  by design; the key labels were wrong. The consolidated #438/#439/#440
  correction keeps the artifact native-only in both `metrics` and `per_item`,
  records the removed keys in `meta`, and binds the valid dense K=32/256
  artifacts by SHA-256. Use `results/marker_local_hybrid/raw/*.jsonl` and the
  merged evals for K=32/256. Native-only cache predictions remain valid for
  the K=4 cache comparison, but they are not K=32/256 evidence.

- Lint: `ruff check` reports 36 errors in the new files and `ruff format
  --check` wants to reformat 10 files. This blocks a clean commit under the
  project's pre-commit workflow.

## Verified items

- `tests/test_marker_local.py tests/test_marker_local_scripts.py` -> 16 passed
  with torch 2.11.0 CPU; `py_compile` clean for all new modules.
- Merge arithmetic: synthetic checks reproduce every merged paired CI from
  the merged rows, and the P0-C source paired CIs reproduce under the
  original four-arm RNG stream. The merge script is usable once the new-arm
  inputs are valid.
- Host code hashes match the local worktree for the new eval/latency files
  that were inspected.
