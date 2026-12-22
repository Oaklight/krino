# 355 — R5 Noul/Choice task-scoped PASS integration

Status: owner-bound task-scoped PASS independently checked `已验证`; integration
PR `进行中`; full three-task contract and fit/apply remain separate/`阻塞`.
CPU-only; no plan changes, no GPU, no score pooling, no threshold lowering.

## Owner artifacts

After PR #421 merged (`1c937799`), the latency/R5 owner bound the Noul/Choice
manifests to the independently merged audit and reran the task-scoped gate on
the canonical CPU workspace:

- calibration manifest `e808b93e...`, eval manifest `522e2603...`; both
  `leakage_gate: PASS`, `gate_status: PASS`, bound to audit file `cc67e8ff...`
  and report `9ead829e...`;
- plans unchanged: calibration `0ca64258...`, eval `6c1297b9...`, train
  `af6cca9b...`, model_selection `149fd178...`;
- task-scoped gate report `ca726540...` (705,919 bytes), report digest
  `3981fc09...`, status PASS, reasons `[]`;
- historical UNVERIFIED refusal preserved at `9931efbd...`/`a522d434...`.

The canonical host directory is authoritative for downstream use; the scratch
`out_nc` copy is not. The owner reports the same PASS hashes there.

## Independent checks

- Exact bytes for the two PASS manifests, audit copy, and PASS report were
  obtained from the owner commit `0a58adf8` and compared with the independent
  audit merged in PR #421: audit file hash is identical (`cc67e8ff...`).
- The PASS report's canonical JSON digest recomputes to `3981fc09...`; the
  calibration manifest canonical digest is `eec9d722...`, matching the
  report's bound manifest digest. Manifest plan hashes match the audited NC
  plan hashes.
- Policy is `gate_scope=task_scoped`, `task_scope=[noul,choice]`,
  `required_tasks=[noul,choice]`, `full_contract_required_tasks=[noul,choice,
  score]`, with the same scope reason and `model_selection_declaration=
  audited_role`. Calibration eligible counts are noul 7,956 / choice 2,279.
- All forbidden and cross-role checks pass. Cal/eval token-5 fallback max is
  0.7801 with 0 pairs >= 0.80; non-role option, id, state_key and state sha
  overlaps are 0.
- The PASS report differs from the independently reproduced UNVERIFIED report
  in exactly six fields: calibration manifest digest/gate state, overall
  status/passed/reasons, and report digest. All other report content is
  identical. The owner executed the PASS gate; the reviewer did not execute a
  second PASS run. The reviewer verified the report digest, the calibration
  manifest canonical digest, the exact field diff, and the scope/leakage fields
  against the independently reproduced UNVERIFIED report and audited plan
  hashes.
- The full three-task R5 v3 PASS at `32d6f00` (report `fdee29d6...`) is
  separate and unchanged. The full gate and post-calibration still reject
  task-scoped reports.

## Integration scope

The integration branch carries the owner's PASS manifests and report, updates
the resolution report/evidence matrix/ledger/next-phase note, and adds
`tests/test_r5_noul_choice_task_scoped_pass.py`. The provenance scan allowlists
only the two exact PASS-bound NC manifests; any new PASS literal still fails.

No fit/apply, no operator key, no calibrated metric, no GPU. Task-scoped PASS
is not a full three-task contract PASS and is not fit/apply evidence.
