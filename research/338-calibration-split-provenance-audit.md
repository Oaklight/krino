# 338 — Independent calibration-split provenance audit (blocker and required evidence)

Status: audit `已完成`; clean split `阻塞` / not found. Scope: CPU-only,
read-only evidence review on `review/evidence-matrix-20261221`; no GPU,
training, push, merge, cleanup, or RQ2/RQ3-owner relay. Machine-readable
record: `experiments/calibration_split_provenance_2026-12-21.json` (schema
`krino.calibration_split_provenance/1`).

## 1. Question and method

Does any existing split have a verifiable chain:

`source bytes -> bound manifest leakage_gate PASS -> calibration split labels ->
all three tasks (noul/choice/score) -> disjointness from train/eval/test/model_selection`?

Method:
- Enumerated tracked JSON/JSONL files under `data/`, `results/`, `experiments/`
  in the repository; searched for literal `leakage_gate` keys, calibration
  split labels, and committed split values.
- Read and checked committed V3 production manifests, V2 exploratory manifests,
  and legacy JevBench calibration config.
- Checked source row files: V2/V3 row bytes are not committed in the local
  repository; manifests only record hashes. Verified the current-code V2 refusal
  report artifact (file/report digests and policy fields) from peer `2a328e3`.

## 2. Scan results

- 1,538 tracked files; committed JSON/JSONL under `data/`/`results/`/`experiments/`:
  no calibration/calib/cal split label; no literal `leakage_gate: PASS`.
- Literal `leakage_gate` keys found only as `UNVERIFIED` (trained position-bias
  run manifest) and `UNVERIFIED_EXPLORATORY` (V2 exploratory row manifests).
  V3 recipes `v3.1`–`v3.3` record `leakage_gate_status: FAIL` for V2.
- Committed benchmark data split labels are `train`, `test`, `public`,
  `validation`; none is a contract calibration split.
- Current-code V2 refusal artifact (`results/calibration/gate_v2_refused.json`,
  commit `2a328e3`): file sha256
  `e13115d22bd5f9d25bed17d66b30c1758eaf939ec79c80e8f53d38966292fea1`,
  `report_sha256`
  `82a255dd4b93287dacd3ff14ddb7f69338475f3471cf38526c94d3e95d63f26a`;
  `verify_report_digest` True; status REFUSED / passed False; policy records
  `operator_attested_absent`, `min_items_per_task_required=1`, eval task
  coverage; calibration source `cbc3dbda...` (1,500 items), train source
  `cbc3dbda...` (2,400), eval source `86dae18a...` (3,000; per-task eligible
  choice 1,426, noul 872, score 701); 13 refusal reasons. This rejects the
  closest V2 candidate; it is not a clean split.

## 3. Candidates checked

| candidate | manifest/claims | calibration label | three tasks | disjointness / gate | verdict |
|---|---|---|---|---|---|
| V3 `V3_TRAIN_DEV_MANIFEST.v1.json` | `gates.leakage_independent` report hashes, scope leakage only; no literal `leakage_gate` key | no (`train`, `dev` only) | gated train choice 435/noul 282/score 237; gated dev 13/18/13 | bytes not committed; report bytes `gate_v3only_*` not committed; 3 same-state sibling pairs all train; dev 50 rows (13 choice) too small for model-selection gate; terms/licences unconfirmed | not calibration split |
| V3 `v3only_1098_batch_manifest.json` | status says independent leakage PASS on 998/1,098 rows; no top-level `leakage_gate`; reports not committed | no (`train`, `dev`) | same gated counts | known exact-overlap failure on 3 sibling pairs (train); not bound to train batch/registry/dev set; leakage-only scope | not calibration split |
| V3 `integrated_v3gen_only_manifest.json` | producer `v3_migration` gate only; `accepted: false` | no (`train`, `eval`) | has task counts in split | no independent leakage_gate PASS | not calibration split |
| V3+V2 provisional integrated manifest | producer gate only; includes V2 migrated rows | no (`train`, `eval`) | has task counts | V2 quarantine; not independent | rejected |
| V3 `stage100_manifest.json` | n-gram scan only; no leakage_gate PASS | no | selected 100 of 3 tasks | no split labels/gate binding | not calibration split |
| JevBench panel-2 config #338 | fit on dev (`fit_dataset: dev`, `never_fit_on: jevbench`); no leakage_gate field | no (uses dev; split labels train/test/validation) | dev has task counts but not calibration | legacy panel-2 calibration; no independent leakage manifest PASS; not contract split | rejected |
| V2 exploratory row manifests | `leakage_gate: UNVERIFIED_EXPLORATORY` | no (`val`) | choice/noul/score present in rows | V2 gate FAIL; exploratory; cross-split overlaps shown by V2 refusal | rejected |

Source-row check: no `plan_gold_only_teacher_rows`, `plan_indep`,
`train.independently_gated.jsonl`, `dev.independently_gated.jsonl`, or
`gate_v3only_998/1098.json` bytes are present in the local tracked tree or
ignored worktree data; the SHA-256 cycle cannot be independently recomputed
from source bytes here. This is itself a provenance blocker.

## 4. Blocker and required evidence to unblock

No clean calibration split is verified; formal calibration, 900-step study and
P2 remain `阻塞`. Required evidence before any fit/calibration claim:
1. Accessible source bytes (or archived immutable copies) for calibration rows
   and separate train/eval/test/model_selection splits, with SHA-256 computed
   from those bytes.
2. A calibration manifest with literal `leakage_gate: PASS` bound to the
   calibration source digest, plus committed independent leakage report file
   and `report_sha256` (not only a hash in a manifest).
3. Calibration rows labeled `split`/`internal_split` in `calibration|calib|cal`
   covering `noul`, `choice`, `score`; eval/test covering all three tasks after
   normalized duplicate-option exclusion.
4. Pairwise disjointness evidence (id, canonical id, state_key, normalized
   state sha256, token-5gram/char-5/sequence near-duplicates, option overlap,
   cross-role) against train/eval/test/model_selection; V2 quarantine not FAIL
   and no exploratory flag.
5. Explicit `model_selection` role or `operator_attested_absent` declaration;
   operator-held `KRINO_CALIBRATION_PROVENANCE_KEY`; prereg score scales >=200
   items per rubric; sibling-pair issue resolved and dev large enough for
   model-selection gate.

## 5. Reproduction

- `ruff check tests/test_calibration_split_provenance_audit.py` → All checks passed, exit 0.
- `python3 -m pytest tests/test_calibration_split_provenance_audit.py -q -rx` → 4 passed, exit 0.
- `python3 -m pytest tests/test_calibration_split_provenance_audit.py tests/test_evidence_matrix_and_archive.py tests/test_rq2_rq3_artifact_review.py tests/test_experiment_index.py -q -rx` → 17 passed, exit 0.
- `python3 -m pytest tests/ -q -rx` → 2677 passed, 63 skipped, exit 0.
- Machine-readable record: `experiments/calibration_split_provenance_2026-12-21.json`; evidence matrix row updated to cite this audit.
