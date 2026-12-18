# Data storage reconciliation and trainer-eligibility correction — 2026-12-17

**Status:** 已完成 for the metadata, documentation and test corrections below; no data was copied to the workstation, moved, regenerated or deleted, and no GPU job was run. **Issues:** #377 and the data-governance follow-up. **PRs:** none yet.

Machine-readable companions: `research/54-dataset-inventory.json`, `research/55-dataset-lineage.json`, `research/67-coverage-gaps.json`, `research/247-ability-coverage.json`.

This note records the reconciliation of the dataset audit branch
(`docs/dataset-coverage-audit-2026-12-17`, commit `24918c8c11c4a8dfe810b9199c8e575c342398eb`)
with `krino/main` and the live storage on the three machines: the workstation
is not a data-storage host; the CPU host is the designated data machine; the
GPU host reads data from local copies and does not mount the shared `ml_lab`
volume. It also corrects a false claim in the earlier audit that the listwise
trainer drops all noul records.

Host names, hardware details and absolute operator prefixes are omitted from
this public note per `AGENTS.md`; the operator's `machines.md` maps the role
labels below to hosts and absolute roots. Paths below are relative to the
documented roots or use the sanitised prefixes `$HOME/krino-cpu` (CPU host),
`$HOME/projects/krino-v3` and `$HOME/projects/open-decisions` (GPU host),
`$HOME/data/canonical` (GPU host), and `<shared-volume>` for the shared
`ml_lab` mount.

## 1. Repository state and coordination

- The audit branch `docs/dataset-coverage-audit-2026-12-17` has one commit,
  `24918c8c11c4a8dfe810b9199c8e575c342398eb`, on top of `eb57d0c`.
- The workstation checkout's uncommitted audit files (`data/hf.lock`,
  `research/README.md`, `research/54-*`, `research/55-*`, `research/67-coverage-gaps.*`,
  `scripts/check_dataset_inventory.py`, `tests/test_dataset_inventory.py`)
  are byte-identical to the files in `24918c8`. They were left untouched in
  the main worktree.
- Integration work was done in a separate worktree on branch
  `data/storage-audit-reconcile`, which merged `docs/dataset-coverage-audit-2026-12-17`
  and then `main` including the concurrent GPU-agent commits `6578fe8` and
  `4e5da40` (no file overlap).
- Access limitation: the shared `ml_lab` NFS export is mounted on the CPU host
  only. The GPU host can resolve the NFS server but has no mount entry and no
  passwordless root, so the GPU copies were verified through the existing SSH
  path; no mount was created and no remote access was unavailable. No data
  was deleted or modified on any host.

## 2. Storage inventory and mirror status

`data/hf.lock` pins 273 files at `oaklight/krino-data` revision
`c87b59e9eee6e4bfa1f080bca2759f7b74c6a80e`. The lock maps HF
`derived/*` and `teacher_labels/*` entries to flat `data/benchmarks/`
paths, so all 273 local targets resolve on the CPU host even though it has no
`derived/` or `teacher_labels/` subdirectory.

| host role / root | lock entries verified | missing | stale or mismatched | notes |
|---|---:|---:|---:|---|
| workstation (repo checkout) | 0 of 273 | 273 | 0 | 4.7 MB of tracked eval JSON/JSONL; sibling 1.4 MB prediction file; HF cache has only lock files; no source corpora |
| CPU host `$HOME/krino-cpu` | 271 | 0 | 2 synthetic family files | full lock layout via flat paths; extra non-lock historical copies; both roots checked |
| CPU host `<shared-volume>/<home>/krino-cpu` | 271 | 0 | 2 synthetic family files | identical stale files as `$HOME/krino-cpu` |
| GPU host `$HOME/projects/krino-v3` | 236 | 35 | 2 synthetic family files | 35 missing are `derived/*` entries; the 4 `derived/noul_repair/union/*` files are present flat; `teacher_labels/*` and `typed_decisions` match |
| GPU host `$HOME/projects/open-decisions` | 230 | 43 | 0 | missing = all 39 `derived/*` and 4 `teacher_labels/*` |
| HF remote at the locked revision | 273 of 273 agree on size and LFS sha256 | 0 | 0 | 280 remote files; 7 remote files outside the lock |

Stale synthetic files on both hosts and the CPU roots:

- `synthetic/education_assessment_families.jsonl`: actual sha256
  `2cbbdf4d…`, 1,464,812 B; lock expects `7a974a0c…`, 1,464,812 B.
- `synthetic/game_strategy_families.jsonl`: actual 1,585,110 B,
  `2372ad2e…`; lock expects 1,585,108 B, `b86a60c6…`.

HF reconciliation:

- 280 remote files; all 273 lock entries match remote size and LFS sha256
  (10 LFS-tracked files).
- 7 remote files outside the lock: `.gitattributes`, three top-level READMEs,
  `derived/README.md`, `derived/manifest.json`, legacy root `synthetic.jsonl`.
- `derived/manifest.json` (sha256 `d326b6fe…`) lists 26 of 39 locked derived
  files; every entry it lists agrees with `data/hf.lock`; 13 locked derived
  files are absent from it.
- `data/hf.lock` sha256 `e04847cd17645ae060a52c72b8c9beedae29e8503899b3a39b75494ad970694d`
  includes the 4 `teacher_labels/*` entries added by the audit branch.

## 3. Canonical artifact identity and discrepancies

### Canonical v1 (243,366 records)

- Published artifact sha256
  `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6`
  (577,146,639 B) is present at CPU `$HOME/krino-cpu/canonical/`, its shared
  `ml_lab` home copy, CPU `$HOME/krino-cpu/247-run/research/`, and GPU
  `$HOME/data/canonical/`.
- Ability sidecar sha256
  `5933f899a3660d529bdad39d7226a6bad1d7605e0fabfa872db7a8bc1c606670`
  verified on the CPU host and the shared copy on 2026-12-17.
- The rebuilt v1 artifact sha256
  `63b0f62b839330a4ca184db3fb1a078bb11524374d99386d1597411ba0c98cc5`
  was not found under the CPU host, shared home, GPU host, or open-decisions
  host.
- The 591-row diff file (`rebuilt-v1-split-diff.json`, sha256 `8eaaed77…`)
  lists 591 `answerable=false` abstention ids that differ only in `split`
  between the published and rebuilt v1 builds (421 published train → rebuilt
  test; 170 published test → rebuilt train). The CPU-host input
  `abstention_train_30k.jsonl` (sha256 `580f905e…`, 4,694,951 B; not in the
  lock or on HF) matches the published split on all 591 rows. 26 of the 591
  rows were removed by canonical v2; 565 survive.
- 311 of the 591 ids appear in the v3 full plan
  (`judgement_plan_v3_cap6_6388641e.jsonl`); plan rows carry no `split` field
  but `internal_split` differs on 122 of those rows.
- The pre-#260 archive (`krino-canonical-243366.v1-07600293.jsonl`, sha256
  `07600293…`, 574,038,101 B) and an archive file misnamed
  `krino-canonical-243366.v2-8eb3b2a4.jsonl` (same sha256 `8eb3b2a4…`,
  577,146,639 B) are present only in the shared `ml_lab` home copy.

### Canonical v2 (234,285 records)

Both materialisations have the same ids (kept-id hash
`85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2`,
verified by sorted-id sha256 on both hosts) and the same manifest fields except
`artifact_sha256`; per-record hashing shows they differ on exactly 565 rows,
all in `split`:

| host / artifact | artifact sha256 | manifest sha256 | split variant |
|---|---|---|---|
| GPU `$HOME/data/canonical/krino-canonical-234285.jsonl` | `768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7` | `3ca8c3cd6bf4a625898febb286af6ab7ec6e45539cf763f5545dd7b7f30307f7` | rebuilt v1 split |
| CPU `$HOME/krino-cpu/canonical/krino-canonical-234285.jsonl` | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` | `75cf65539063af384e3b52a0a5ea66a418ca728b9dd28a3e684b69edfebc7005` | published v1 split |

The CPU host also holds the v2 ability sidecar (sha256
`18133beb3607cef9a60f42e39e09451c85899de375c2f6d338dd02a688924a9f`) and its
ability-coverage JSON; the GPU host has no v2 ability sidecar. The
`research/48-near-duplicate-remove-manifest.json` records the build-time GPU
artifact hash `768c4e53…`; the CPU manifest was regenerated against its own
file and records `c4c07861…`.

### Held-out and plans

- `heldout_6400.json` sha256
  `b2cde7f4012fa02e0fb186a761f6863b76f4b60ebfba8137b064049efd812628`
  (6,424 ids, 928 clusters) matches on the GPU host and the committed copy; it
  still records the stale `corpus_sha256` `07600293…` (pre-#260). Its ids
  match the v2 copies.
- Two v3 cap-6 plan files under GPU `$HOME/data/canonical/plan_v3_cap6/` were
  hashed: full `6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334`
  and a20k `e191cd4cda93d25f8cb347902995377389decf285106813090be1b29edc1c844`;
  both match `research/50-plans.json`. The CPU host has no `plan_v3_cap6`
  directory.

## 4. Correction: listwise includes noul since #264

The earlier audit documents (`research/54`, `55`, `56`, `247`) claimed that
both `train_listwise.py` and `train_pairwise.py` use
`TRAINED_TYPES = ("choice", "score")` and drop all 113,594 noul records. That
is false for listwise. Verified on current `main`:
`model/scripts/train_listwise.py:67` has
`TRAINED_TYPES = ("noul", "choice", "score")` (introduced by `eaebbbf`,
2026-11-06, #264) and `_options` returns `["no", "yes"]` for noul. Commit
`f3bff30` (#271) also made listwise validation score noul through the readout.
`model/scripts/train_pairwise.py:55` still has
`TRAINED_TYPES = ("choice", "score")` and excludes noul.

Both trainers exclude `answerable is False` rows (listwise in
`training_set()`; pairwise because a withheld-gold choice label is outside the
option keys and `_label_index` returns -1, so the row is skipped); the
residual trainer keeps all rows in the batch and masks `answerable is False`
rows in the loss. Counts recomputed from the published v1 artifact and its
ability sidecar on the CPU host:

| trainer | trained types | eligible v1 rows | excluded v1 rows |
|---|---|---:|---:|
| listwise | noul, choice, score | 237,366 | 6,000 `answerable=false` |
| pairwise | choice, score | 127,772 | 113,594 noul + 2,000 noul and 2,000 choice `answerable=false` |
| residual | noul, choice, score | 237,366 unmasked (243,366 batch rows) | 6,000 masked |

Per-ability v1 listwise eligibility: Classification 148,052; Detection 4,633;
Scoring 29,515; Routing 18,989; Search 412; Verification 29,179; Structured
Data Extraction 6,586. Pairwise eligibility: Classification 67,701; Detection
2,864; Scoring 29,515; Routing 18,087; Search 412; Verification 2,615;
Structured Data Extraction 6,578. Verification is therefore 89.7% of its
records listwise-eligible (12.3% of all v1 records; 19.0% of JevBench demand),
not 2.1%; the 9x pairwise underweight remains real because pairwise excludes
noul.

Changes made:

- `scripts/label_abilities.py`: `gradient_eligible` now models `listwise`,
  `pairwise` and `residual` separately; `Coverage` counts `answerable_records`,
  listwise eligibility (all answerable types) and pairwise eligibility
  (answerable choice+score), excluding `answerable=false`; JSON `trainers`
  entries are `listwise`, `pairwise` and `residual`; demand note 4 is corrected.
- `tests/test_abilities.py`: updated assertions and added a test that
  `answerable=false` rows are not gradient-eligible; 41 tests pass.
- `research/247-ability-coverage.json`: regenerated on the CPU host with the
  corrected labeler from the published v1 artifact and its inputs (sidecar
  sha256 unchanged `5933f899…`; canonical sha256 `8eb3b2a4…`; JevBench
  prediction input sha256 `b12f5c0d…`).
- `research/247-ability-coverage.md`, `research/54-dataset-inventory.md/.json`,
  `research/55-dataset-lineage-reconstruction.md/.json`,
  `research/67-coverage-gaps.md/.json`, `research/09-answerable-head-integration.md`,
  `research/48-near-duplicate-remediation.md`, `research/00-work-history.md`:
  corrected the trainer claims and updated the coverage tables, the v2
  eligibility figures (answerable v2: listwise 228,520 including held-out /
  222,809 training rows; pairwise 120,992 / 117,733), the mirror status and the
  storage findings. `research/67` note 1 still contains the original
  "listwise/pairwise" wording only where it now explicitly distinguishes the
  two trainers.

## 5. Proposed canonical storage and migration plan (not executed)

No directory was created and no data was copied or moved. Every step below
needs owner approval before execution.

1. **Canonical root on the CPU host / shared `ml_lab` volume:**
   `<shared-volume>/projects/ml_lab/<owner>/krino-data/`, owned by the
   operator account with `ml_lab` group read. The current shared home copy
   (`<shared-volume>/homes/<owner>/krino-cpu/`) is a copy, not a source; no
   cache (HF cache, worktree copies, historical run directories) is a source of
   truth.
2. **Snapshot layout:** `hf/<lock-revision>/` populated from the locked HF
   revision and verified against `data/hf.lock`; `canonical/v1-8eb3b2a4/`
   (published v1, ability sidecars); `canonical/v2-768c4e53/` (or another
   version name chosen after the owner decides the split variant);
   `plans/<plan_sha256>/` for the verified v3 cap-6 files; `manifests/` with a
   `SHA256SUMS` file and a provenance JSON per snapshot. Snapshots are
   immutable and written once; a change creates a new versioned directory and
   never overwrites a path in place (the reason is recorded in the
   `model/experiments/residual/manifest.jsonl` path-swap note).
3. **Authority:** `data/hf.lock` for HF files; `data/canonical_corpus.sha256`
   and `research/48-near-duplicate-remove-manifest.json` for canonical
   identity once the owner reconciles the split variant. Record per-file sha256
   in `manifests/` and verify after every copy with an authoritative `sha256sum`
   pass.
4. **GPU access path:** either the operator mounts the shared `ml_lab` export
   on the GPU host (read-only for the training user) or stages a verified rsync
   copy from the CPU snapshot into GPU-local storage with a checksum manifest.
   Until then the GPU mirrors stay as they are; if still used they need the 2
   stale synthetic family files refreshed and the missing derived files added,
   or they should be replaced by the verified read path.
5. **Preservation:** all existing versions (published v1, pre-#260 v1, both v2
   materialisations, the 591-row diff files, both ability sidecars, the two
   verified plans, historical copies) stay in place; deletion or moves of bulk
   data are out of scope and need explicit owner confirmation.
6. **Workstation:** keep only the small eval fixtures and metadata already
   tracked in git; do not copy source datasets or canonical artifacts here.

## 6. Verification (2026-12-17)

- `python scripts/check_dataset_inventory.py --verify-local` -> 0 errors,
  0 warnings; 7 local files verified, 46 skipped (absent).
- `python scripts/check_dataset_inventory.py --derived-manifest <downloaded derived/manifest.json>`
  -> 0 errors, 13 warnings (the 13 locked derived files absent from the
  manifest).
- `python -m pytest tests/test_abilities.py tests/test_dataset_inventory.py tests/test_hf_sync.py -q`
  -> 56 passed.
- `python -m data.hf_sync --check` in the workstation worktree -> 273 missing,
  0 mismatched (expected: no lock files on the workstation).
- `python -m data.hf_sync --list --only 'teacher_labels/*'` lists all 4
  mappings.
- Remote verification ran a repeated `sha256`/size check of all 273 lock
  targets on both CPU roots and both GPU roots, and compared the HF remote
  file index at `c87b59e9…` (280 files) against the lock (273 matched, 7
  outside); temporary verification files on the hosts were removed and no
  dataset was changed.

## 7. Unresolved discrepancies and next approval gates

1. **Owner decision: which canonical v1/v2 split variant is authoritative.**
   The rebuilt v1 file `63b0f62b…` is not present on checked hosts; the only
   evidence for its split is the diff file. Switching the CPU v2 from the
   published split (`c4c07861…`) to the rebuilt split (`768c4e53…`) changes 565
   rows; switching the GPU copy needs the same decision. Until then both
   materialisations remain and are documented as such.
2. **Held-out metadata** still records `07600293…`; updating it needs the
   split decision and an owner-approved metadata edit.
3. **Mirror refresh or replacement:** approve fixing the 2 stale synthetic
   family files on CPU/GPU, adding 35 missing derived files on `krino-v3` (43
   on `open-decisions`), or switching GPU training to a verified read path on
   the shared `ml_lab` volume. No file was refreshed in this audit.
4. **Lock scope:** decide whether the 7 remote files outside `data/hf.lock`
   (especially `derived/manifest.json` and legacy `synthetic.jsonl`) should be
   locked or removed, and whether to replace the 26-entry derived manifest with
   a complete 39-entry manifest generated by the lock tool.
5. **Canonical root creation and bulk migration** of the snapshot layout in
   section 5; owner approval is required before creating `<shared-volume>/projects/ml_lab/<owner>/krino-data/`.
