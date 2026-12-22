# 342 — Independent verification of bound audit and four-role gate PASS

Status: binding and gate PASS verification `已完成` / `已验证`; no fit/apply,
calibration artifact/metric, training, GPU, push or merge. Peer worktree at
`9d91003a554b116d378e492ec138670c219f9304` was clean (separate peer worktree;
not modified).

## Bound artifacts verified

- Copied independent audit
  `results/calibration/v3_four_role_independent_audit.json`: file sha256
  `7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6`, body
  digest `b8ad65379bf56779ce98bc6c7f0d936ddbe1da087b34c59eea1a15e5440a377f`;
  byte-identical to review branch commit `7fb9cc4` artifact.
- Four role manifests bound report branch/commit/path/file hash/body digest;
  all record `leakage_gate: PASS`; plan hashes unchanged from the audited
  materialization (`2c72beef...`, `8e4841d0...`, `149fd178...`, `af6cca9b...`).
  Manifest file sha256:
  - calibration `e67372a6e7e5e16ff57066d013746a06b7f93e6a55525343f555f9b1142f7ba4`
  - eval `9e8008d26bd0e8707b9f18db5dd1ababc05cfcffba640d9dd29a80e1693e0ce8`
  - model_selection `a32af946cc1c724298b46e9de1ccb2f76afa0e8de81d6adc980b173eec9526dc`
  - train `eb8f754c6729356140d6061f55d1ea43957d038e0a0ecf0690df358f0ec596a9`
  Shared CPU-host copies and plan bytes match repo copies exactly.
- Peer recomputed calibration manifest canonical digest
  `f2eae53bc4f654b51fc0ece1a8c9a69dfc105d422eedc3a33ff400fdf15b1382` matches
  the gate report's `calibration.manifest_sha256`.

## Gate PASS report verified

`results/calibration/gate_v3_four_role_pass.json` at commit `9d91003`: file
sha256 `795f83a3096e1ff285d695a5729c9096dc31f76e953a88afe8c0acc7e1268b32`
(879,668 B); canonical report digest
`8e0262a0c7e85d4ab6922475a30d89367afee38c1cd1529cf3dde7248a71a83b` matches;
`status: PASS`, `passed: true`, `reasons: []`; calibration manifest leakage
PASS; eligible ids 13,611; duplicate-option ids 0; masked 0; all forbidden roles
and all three cross-role pairs passed. Plan summary
`results/calibration/v3_four_role_plan_manifest.json` sha256
`0c7a3921d09beae08352cbf9ee7c8601d2ae3e8561fbfb9ccc397d50b27e2368`
matches peer and records the PASS report.

## Residual notes

- Role manifests retain `gate_status: "not_run"` and a note saying gate rerun
  pending, written before the PASS rerun; this is stale metadata only (the
  independent PASS report is recorded in the plan summary and gate report). No
  leakage or integrity effect; owner should refresh if manifests are reused.
- No calibration fit/apply artifact or metric exists. R5
  `min_score_scale_items` and operator-held `KRINO_CALIBRATION_PROVENANCE_KEY`
  remain pending before any fit/apply; no formal calibration or training claim.

Tests: `tests/test_v3_four_role_independent_audit.py` covers the bound
manifest/report hashes and digest; full local suite 2746 passed, 65 skipped
(after this addition) exit 0.
