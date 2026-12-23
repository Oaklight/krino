# Next-prefix parity: BF16 shared cache remains prediction-invalid

**Date:** 2026-12-23 | **Branch:** `experiment/next-prefix-parity` | **Status:** native context fix `已撤销` after review found a multi-option fallback overflow; CPU tests `已验证`; BF16 shared-prefix prediction parity `失败`; baseline diagnostics `已验证`; candidate fixed-path bounded parity `已验证` for non-exact states; review follow-ups `已完成`; independent reviews `已完成` with no remaining blocker/major; final-candidate bounded GPU parity `已验证` for non-exact states; final-candidate timing `未确认`; GPU lane processes `已完成` and assigned GPUs released.

## Answer

The dense candidate-local reference is preserved. HEAD-baseline and exact-final-source bounded BF16 diagnostics show non-exact shared-prefix states on Qwen3-0.6B; the path must remain latency-only. A separate native marker bug used a fixed 64-token reserve to truncate context. A candidate fix was reverted after review found that multi-option no-cache fallback chunks could exceed `max_length`; native source is unchanged in this patch.

No speedup or quality improvement is claimed. In the matched BF16 timing cell, shared-prefix was slower at K=4/32 and faster at K=256, but score parity failed at every K and the K=4 prediction changed.

## Changes

- `model/evaluation/marker_local.py`: shared-prefix extraction accepts an explicit `display_to_natural` order. The default remains natural order for existing callers. `parity_metrics` reports original-dtype exact rows/elements and float32 per-candidate errors; it does not declare an acceptance tolerance.
- `model/scripts/bench_latency_matrix.py`: matched marker-local cells record dense/shared score differences and prediction agreement. `quality_claim_allowed` is false because no tolerance is registered.
- Dense training-cache extraction and dense trained-head evaluators are unchanged.

## Verification

CPU command:

`python -m pytest tests/test_option_marker.py tests/test_marker_local.py tests/test_marker_local_scripts.py tests/test_marker_hybrid_cache.py -q`

Result after review and self-review fixes: **71 passed** with `.venv/bin/python -m pytest tests/test_marker_local.py tests/test_marker_local_scripts.py tests/test_marker_hybrid_cache.py tests/test_option_marker.py -q` on the final working tree. The follow-up full suite passed: **3,507 passed, 17 skipped** with `.venv/bin/python -m pytest tests/ -q` after installing the missing `pytest-asyncio` test dependency in the isolated local environment. The tracked-diff SHA-256 was `d80b9727196d892c3b2463988879e884edeb95678789b3a31908ebc2c565f896` before and after that full-suite run. The tiny real Qwen3 CPU test uses a nonidentity candidate order and float32 tolerance `<1e-5`; it is not a bit-exact or BF16 GPU claim.

Remote experiments used Qwen/Qwen3-0.6B, transformers 5.21.0, torch 2.11.0+cu128, and SDPA. Public artifacts omit operator paths, hostnames, process IDs, device ordinals, hardware identifiers, and memory figures to keep host inventory out of the public repository. Artifacts and hashes are under `results/next_prefix_parity/`; `summary.json` gives compact metrics. `python -I results/next_prefix_parity/verify_evidence.py results/next_prefix_parity` validates ten artifact-to-ledger mappings, complete manifest coverage, and all public hashes. Production, kernel, and native artifacts other than `final_production_bf16.json` are explicitly labeled HEAD-baseline diagnostics; they do not verify the current candidate. The matched timing artifact is a historical candidate-v2 snapshot and binds that snapshot’s source hashes, not the final candidate. Failed setup/diagnostic records are retained in `run_ledger.json` with artifact-local run IDs and are not results. One production setup overlapped on separate assigned slots; its device-mapping failure produced no comparison.

### Final-source real-row parity

The exact final working-tree source was staged remotely and bound by SHA-256: `marker_local.py` `a88eba7d…bb85`, `bench_latency_matrix.py` `ad3932e9…c32`, and unchanged `decision_model.py` `43610645…3220`. Four test rows, the existing seed-42 scalar head, K=4/32/256, chunk=16, BF16/SDPA. Across 12 cells, no dense/shared state matrix was exact. State max differences ranged from 0.59375 to 1.375; scalar-logit max differences ranged from 0.0623 to 0.1724. No argmax changed in these 12 cells, including the explicit permuted-order controls. This verifies non-exact states for the final source in this bounded set; it does not establish a universal tolerance or full quality equivalence.

Evidence: `final_production_bf16.json`, `run-21` in `run_ledger.json`.

### Production real-row matrix

Four test rows, the existing seed-42 scalar head, K=4/32/256, chunk=16. Across 12 cells, no dense/shared state matrix was exact. Maximum state absolute differences ranged from 0.59375 to 1.375. Maximum scalar-logit differences ranged from 0.0623 to 0.1724. No argmax changed in these 12 cells; this does not establish parity. Disabling `allow_bf16_reduced_precision_reduction` produced identical state and logit hashes in every cell.

Evidence: `production_default_bf16.json`, `production_no_reduced_bf16.json`.

### Kernel and repeat controls

For math SDPA with native GQA disabled, four rows at K=4/32/256 gave 12 cells. Same-path dense and shared repeats were bit-exact in every cell; dense versus shared was not exact in any cell. One of 12 trained-head argmax comparisons changed at K=32. Maximum dense/shared state difference reached 1.25. Two K=256 cells had `shared_sequential` max difference 0.0 while dense versus shared remained nonzero. The separate production `shared_vs_independent` controls were nonzero. These comparisons do not establish representation agreement.

The matched FP32 math/no-native-GQA control on two rows at K=4/32 reduced dense/shared state max differences to 4.86e-5–1.30e-4 and preserved argmax in four cells. It remained non-bit-exact. This is tolerance evidence only.

Evidence: `kernel_math_nogqa_bf16.json`, `kernel_math_nogqa_fp32.json`, `kernel_repeat_math_nogqa_bf16.json`.

### Native marker forward/backward smoke

Bounded synthetic native `DecisionModel` cells showed BF16 logit differences and argmax changes at K=4 and K=32 in initial runs. FP32 reduced logit differences to approximately 1e-6 and preserved argmax in the recorded cells, but was not bit-exact. Two bounded backward smoke cells (K=4 and K=32) produced finite losses/gradients on sequential and batched paths; their losses and gradient norms differed. Finite gradients do not establish training parity. These small synthetic runs motivated investigation of the real-context budget; the candidate fix was reverted and no native regression test is included. They are not a training-quality result.

Evidence: `native_sdpa_bf16.json`, `native_sdpa_fp32.json`, `native_gradient_bf16.json`.

### Matched same-backbone timing and score parity

One seeded synthetic item, context 1024, 64 option tokens, BF16/SDPA, Qwen3-0.6B for both arms, 3–5 repetitions after warm-up. Arms ran sequentially with unequal repetition counts, so this is unpaired diagnostic timing, not a latency benchmark replication or a controlled speed comparison. The separate two-row/four-cell kernel file and four-row/12-cell repeat file are distinct runs.

| arm | K | p50 ms | max abs score diff | prediction equal |
|---|---:|---:|---:|---:|---|
| shared | 4 | 46.83 | 0.1875 | no |
| dense | 4 | 24.86 | 0.1875 | no |
| shared | 32 | 82.24 | 0.21875 | yes |
| dense | 32 | 40.98 | 0.21875 | yes |
| shared | 256 | 482.15 | 0.28125 | yes |
| dense | 256 | 517.36 | 0.28125 | yes |

No cell had exact scores. The K=256 timing difference is not promoted to a speed claim because representation/prediction parity failed, arms were unpaired, and the run is one bounded cell. Control p50 moved from 20.33 ms before the shared arm to 23.89/23.97 ms later, so small-K timing is also control-sensitive. Final-candidate timing remains unconfirmed. A separate final-source real-row parity run is recorded above.

Evidence: `matched_qwen3_bf16.jsonl`.

## Limits and next action

- Four real rows and bounded synthetic cells do not replace the prior 139-row audit or a full quality evaluation.
- Padding, batch shape, mask form, positions, and attention kernel were varied in diagnostics, but no single universal cause or safe BF16 tolerance was established.
- Keep dense extraction for trained-head predictions. Any future fast evaluator needs a pre-registered parity gate on representative rows, exact/tolerance state and score metrics, and prediction flips before timing is interpreted.
- Independent review found a native multi-option fallback overflow in the candidate context fix; that change was reverted. Benchmark companion errors now have separate `parity_status`/`parity_error` fields and do not overwrite primary timing status. Non-finite score rejection, resume schema, and evidence labels were corrected afterward.
- Two independent reviews report no remaining blocker/major. Review follow-ups completed: this note was renamed from 420 to 421 to avoid the existing 420 filename, and `test_final_parity_artifact_binds_current_source_hashes` now checks the final artifact against the working-tree source hashes. Final-source timing is not rerun. No native context change is included in the current patch.
