# 353 — R5 Noul/Choice-only task-scoped independent audit and binding

Status: task-scoped leakage/provenance `已验证`; owner binding and task-scoped
gate rerun `已完成`/`已验证` **PASS**; full three-task contract PASS remains the
separate R5 v3 result at `32d6f00`; fit/apply/operator key `阻塞`/`未开始`.
CPU-only; no source evidence modified, no GPU, no score pooling, no threshold
lowering.

## Scope

This audit covers only the Noul/Choice-only candidate. It does not replace the
full `krino.output_semantics/1.0` three-task contract gate, and it does not
claim a calibrated metric. Score rows are excluded by design; the R5
per-rubric-scale floor is a fit/apply rule for Score, not a requirement for a
Noul/Choice-only task-scoped admission.

## Exact artifacts

- Gate implementation: `86962ca6` `model/scripts/rq2_calibration_gate.py`,
  file sha `17eea9ff...`; `audit_task_scoped_split` /
  `assert_task_scoped_gate_passed`; CLI `--task-scope noul,choice
  --scope-reason ...`. The full `assert_gate_passed` and post-calibration path
  reject `gate_scope=task_scoped` reports.
- Plans (host-copy bytes): calibration `0ca64258...` (10,235 rows / 17,503
  records; noul 7,956, choice 2,279; 400 groups), eval `6c1297b9...`
  (10,060 / 17,198; 7,828 / 2,232; 392 groups). Train `af6cca9b...` and
  model_selection `149fd178...` are byte-identical to the preserved old PASS
  roles.
- Candidate manifests audited: cal `a21f555b...`, eval `13c66164...`, both
  truthfully `leakage_gate: UNVERIFIED`, `gate_status: not_run`, no independent
  report at audit time. Train/model_selection manifests are the old
  `72031c00...`/`455a7b8d...`.
- PASS-bound manifests after owner binding: cal `e808b93e...`, eval
  `522e2603...`, both `leakage_gate: PASS`, `gate_status: PASS`, bound to the
  independently merged audit file `cc67e8ff...` and report `9ead829e...`.
- Builder `378d31f9...`; role assignment `9626db09...`; full v3 plans
  `a6d82521...`/`25ea167c...` used for lineage.
- Independent audit artifact
  `experiments/r5_noul_choice_task_scoped_independent_audit_2026-12-22.json`
  (file hash and body digest reported at commit time).

## Independent verification

- NC plans equal the full v3 plan bytes with score records removed:
  calibration excludes 1,199 score rows / 5,995 score records; eval excludes
  1,169 / 5,845. Every retained record is byte-identical; no score row remains.
- Role assignment matches `9626db09...`: cal 400 / eval 392 groups, 0
  cross-role groups. Cross-role ids, canonical ids, state_key,
  normalized-state sha256 and non-role option-text overlaps are all 0.
  Duplicate option ids and masked answerable=false rows are 0.
- Independent exact token-5-gram check: 0 pairs >= 0.80, max 0.7302. Because
  states contain non-ASCII text, the independent task-scoped gate rerun also
  applied the full char5/token/sequence fallbacks: 0 pairs >= 0.80, max
  0.7801 for cal/eval; all forbidden and cross-role fallback checks pass.
- Train/eval/model_selection forbidden checks and all three cross-role pairs
  pass in the independent task-scoped gate report.
- Task-scoped policy: `gate_scope=task_scoped`, `task_scope=[noul,choice]`,
  `required_tasks=[noul,choice]`, `full_contract_required_tasks=[noul,choice,
  score]`, nonempty scope reason, `model_selection_declaration=audited_role`,
  pinned near-dup threshold 0.8, `min_items_per_task` floor 1.
- Independent rerun on the exact NC plan/manifest bytes with the `86962ca6`
  gate code reproduced the committed probe report byte-for-byte: file sha
  `9931efbd...`, report digest `a522d434...`. It was `REFUSED` with exactly one
  reason: `calibration manifest leakage_gate must be PASS, got 'UNVERIFIED'`.
  This was expected before binding and is not a leakage failure.
- After PR #421 merged, the owner set only the NC manifests PASS bound to this
  audit and reran the same task-scoped command. The result is
  `gate_noul_choice_task_scoped_report.json`: file sha `ca726540...`, report
  digest `3981fc09...`, status PASS, reasons `[]`, policy `task_scoped`,
  required tasks `[noul,choice]`, cal per-task eligible noul 7,956 / choice
  2,279; all forbidden/cross-role checks pass. The UNVERIFIED refusal is
  preserved as historical evidence. The PASS report differs from the
  UNVERIFIED report only in the manifest digest/gate state, overall
  PASS/reasons and report digest.
- The full three-task gate still refuses a narrowed `required_tasks`, and
  `assert_gate_passed` rejects a task-scoped report. The post-calibration
  fit/apply path calls `_assert_report_basic` and `assert_gate_passed`, so a
  task-scoped report cannot unlock fit/apply.

## Binding

The independent audit binds the exact plan and manifest hashes above for
**task-scoped admission only**. The owner set the NC calibration/eval manifests
to `leakage_gate: PASS` bound to this audit's file hash and `report_sha256`,
then reran the task-scoped gate with the same scope and reason; the result is
PASS (`ca726540...`/`3981fc09...`). The full three-task R5 v3 PASS at
`32d6f00` (report `fdee29d6...`) is separate and unchanged. Fit/apply, keyed
provenance, and calibrated metrics remain blocked.
