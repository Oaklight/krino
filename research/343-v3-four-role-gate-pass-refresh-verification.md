# 343 — Independent verification of refreshed four-role manifests and rerun gate PASS

Status: `已完成` / `已验证`; no fit/apply, calibration artifact/metric, training,
GPU, push, or merge. Peer worktree clean at
`5a2da8174c2adb5ee9a75f515ffa0a9012ee56e5`.

Verified:
- Role manifests refreshed: `gate_status: PASS`, post-PASS note, binding to
  independent report unchanged (`file_sha256 7d7a15db...`,
  `report_sha256 b8ad6537...`), plan hashes unchanged (`2c72beef...`,
  `8e4841d0...`, `149fd178...`, `af6cca9b...`). New manifest file sha256:
  calibration `959adb3575ee9c4b73393194296566df638716731fe0a7788b46a4662fab1b68`,
  eval `c9bb163b8e51dad4141e1a5c4643f494d4aad876adaaf82650c176854b97516e`,
  model_selection `455a7b8d50124faf940946e1943f155e314f4bf533e9792e4134ad2c263505c8`,
  train `72031c0095c20fe8db027adcec547aa636160c5b3812185497f80adbd5151988`.
  Shared CPU-host manifest copies match repo bytes.
- Calibration manifest canonical digest
  `b17cc6463d2ac5021ee7d21df2ce35df3d118ad980e5a3bd1c426507e9bd33fd` matches
  the rerun gate report.
- Rerun gate report `results/calibration/gate_v3_four_role_pass.json`: file
  sha256 `b89fe21939eaba992466915fb74eacd4f417f652deea8476e7c609bfdc4c969f`
  (879,668 B), canonical digest
  `0aa6515531e0ad35b75c749837fab12cdbf52f2ec70dedad042af8768b109258` verified;
  `status: PASS`, `passed: true`, `reasons: []`; eligible 13,611; duplicate
  option ids 0; masked 0; all forbidden roles and cross-role pairs passed with
  zero overlaps/near-duplicates/non-role option overlaps. Summary
  `results/calibration/v3_four_role_plan_manifest.json` sha256
  `ce2ee04cb3d3cc45730c7df16d91d3e045835b06baa69533decb7eac1a01fcb8`
  records the new report. Prior PASS report `8e0262a0...` remains at `9d91003`.
- Residual: no fit/apply artifact or metric; R5 `min_score_scale_items` and
  operator provenance key remain pending; formal calibration/training claim
  not made. `tests/test_v3_four_role_independent_audit.py` covers binding and
  refreshed report.

Tests: `ruff check tests/test_v3_four_role_independent_audit.py` exit 0;
combined evidence/matrix tests 24 passed exit 0; full local suite 2747 passed,
65 skipped, exit 0.
