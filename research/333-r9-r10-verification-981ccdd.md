# 333 — R9 / R10 reproducibility and test semantics on 981ccdd

Status: `已验证` on `981ccdd` at review commit `45ce4a5` plus this fixture update; CPU-only, no training/push/merge. Formal 900-step and P2 remain `阻塞`.

Scope: independently reproduce residual R9 (normalized duplicate-option texts) and R10 (near-duplicate threshold upper bound) from research/332 on `981ccdd`, and check that the xfail/control fixtures fail for the intended assertions rather than setup errors. Peer coordinate confirmed the latency lane is fixing R9 (normalized duplicate detection), R10 (pin threshold 0.8), and R5 (prereg minimum 200) on `experiment/contract-eval-wiring`; no conflicting findings on 981ccdd.

## Evidence and test semantics

- **R9 control (`test_r9_exact_duplicate_control_and_normalization_semantics`, pass):** `gate.norm_text("Same") == gate.norm_text(" same ") == "same"`; exact duplicate `["same","same","other"]` is detected and excluded from `apply_calibrators`/`evaluate_calibrated` even with `exclude_duplicate_option_texts=False`; normalized variant `["Same","same","other"]` has 3 exact strings but 2 normalized strings and is not detected (`test_residual_normalized_duplicate_option_texts_excluded`, strict xfail). Root cause: duplicate detection uses `len(set(item["texts"]))` while leakage checks use `norm_text`.
- **R10 control (`test_r10_threshold_control_semantics`, pass; `test_residual_near_dup_threshold_upper_bound_cannot_disable`, strict xfail):** the 30-token state plus one extra token has token-5gram similarity 0.9634; threshold 0.8 and 0.9 refuse it, thresholds 0.79 and 1.01 are refused by policy bounds; threshold 1.0 is accepted by the bounds `[0.8,1.0]` and misses the 0.9634 pair (`rep10["passed"] is True`), and `assert_gate_passed(rep10, cal_bundle=..., forbidden=...)` accepts. Thus R10 is a policy-range semantics issue (raising threshold weakens detection) rather than a setup artifact.
- **Fixture set:** `tests/test_review_4bfb131.py` now has 9 passing tests (including both controls and bundle-required R8 rejection) and 4 strict xfails (R3, R5, R9, R10).

## Commands and exit codes

| command | result | exit |
|---|---|---:|
| `python3 -m pytest tests/test_review_4bfb131.py -q -rx` | 9 passed, 4 xfailed | 0 |
| `python3 -m pytest tests/test_review_4bfb131.py tests/test_review_4bfb131_regressions.py tests/test_review_b135471_regressions.py tests/test_review_0deba7b_regressions.py tests/test_output_semantics.py tests/test_rq2_calibration_gate.py tests/test_rq2_post_calibration_isolation.py tests/test_contract_checks.py tests/test_rq2_contract_eval.py -q -rx` | 67 passed, 4 xfailed | 0 |

No changes to peer files; peer fix commit pending; formal readiness not claimed.
