# 351 — R5 v3 independent exact-plan leakage audit and binding

Status: R5 v3 full-plan leakage/provenance `已验证` **PASS for binding only**;
manifest `leakage_gate` remains `UNVERIFIED`; gate rerun after owner binding
`未开始`; fit/apply/operator key `阻塞`/`未开始`. CPU-only; no source evidence
modified; no score pooling or threshold lowering.

## Exact artifacts

- Candidate commit `a5175585fe2a92e3088e15b1710cfc1d3faefc58`; builder sha
  `378d31f9...`; role assignment sha `9626db09...`.
- Plans (host-copy bytes): calibration `a6d82521...` (11,434 rows / 23,498
  records; choice 2,279, noul 7,956, score 1,199), eval `25ea167c...`
  (11,229 / 23,043; 2,232 / 7,828 / 1,169); train `af6cca9b...`,
  model_selection `149fd178...` byte-identical.
- Manifests: cal `9efbbbf7...`, eval `3a72638b...`; both truthful
  `leakage_gate: UNVERIFIED`, `gate_status: not_run`, no independent report.
- Gate report `gate_r5_v3_report.json`: file sha `6297515c...`, report
  digest `eb1dc8fa...` verified independently from canonical JSON.

## Independent verification

- New cal+eval rows are a subset of the old 27,540-row cal+eval union; 0
  retained-content changes; dropped 3,288 option-conflict choice rows and
  1,589 non-shared-score rows; **no noul rows dropped**.
- 792 groups, 0 cross-role groups; cal 400 / eval 392; all known
  near-duplicate components are co-located in calibration (game-strategy
  0182/0198, 0192/0191, 0179/0195, 0181/0197, 0191/0192/0199;
  education-assessment 0039/0125, 0225/0226).
- Independent exact token-5-gram/near-duplicate check (rare-prefix candidate
  filter, exact Jaccard): **0 pairs >=0.80**, max token-5 0.7302. Because
  states contain non-ASCII text, the gate also applies char-5/token/sequence
  fallbacks; the full gate on the same plan hashes reports **0 fallback pairs
  >=0.80**, max 0.7801. Both must be 0 for binding. Cross-role id, canonical
  id, state_key, state_sha256 and non-role choice/Noul option-text overlaps
  are all **0**.
- Score rubric text overlap is intentional/exempt (20 texts). All four
  score scales meet R5 floor in both roles: cal 300/300/299/300, eval
  294/300/281/294; eval scales are present in calibration. Duplicate option
  ids 0; masked answerable=false 0.
- Forbidden train/eval/model_selection and all three cross-role pairs pass
  in the gate report, matching independent checks. Train/model_selection
  plans and manifests are byte-identical to the old PASS role artifacts.
- Gate status is `REFUSED` with exactly one reason: `calibration manifest
  leakage_gate must be PASS, got 'UNVERIFIED'`. A second independent gate
  run on the exact final plan hashes reproduced the same report file sha
  `6297515c...` and report digest `eb1dc8fa...` (forbidden/cross-role all
  pass). The gate report is not a PASS artifact; the manifest must be bound
  and rerun.
- Noul/Choice-only probe (`r5_noul_choice_v3`) is leakage clean but the
  contract gate refuses missing Score/required_tasks; **not a contract PASS**.

## Binding

`experiments/r5_v3_independent_leakage_audit_2026-12-22.json` binds the exact
plan and manifest hashes above. Owner may bind this audit's file hash and
`report_sha256` (477cad29...) for those hashes, set calibration/eval
manifest `leakage_gate: PASS`, and rerun the gate. The reviewer did not
modify manifests or claim gate PASS. Fit/apply, operator key, and calibrated
metrics remain blocked until the rerun PASS and keyed provenance are present.
