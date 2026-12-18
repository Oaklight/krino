# 66 — Canonical data freeze, storage authority and two-way sync — 2026-12-18

**Status:** `已完成` for the canonical decision, migration map, heldout hash update,
authoritative store population, verified mirror, stale-file correction, complete
derived manifest generation and the sync tool/tests. The HF remote manifest
publish is `阻塞` on a pull-request permission gate (HTTP 403: the token cannot
commit `main` without `create_pr=1`). The GPU host still does not mount the
shared `ml_lab` export; the verified SSH/rsync mirror is the active path and no
mount or privilege bypass was attempted. **Issues:** #377 and the data-governance
follow-up. **PRs:** none; local commit on `data/storage-audit-reconcile`.

Machine-readable companions: `data/canonical_freeze_manifest.json`,
`data/canonical.freeze.json`, `research/66-canonical-migration-map.json`,
`data/derived.manifest.json`, `data/lock.scope.json`,
`research/66-storage-verification.json`; operations runbook:
`research/66-data-storage-runbook.md`.

## 1. Canonical decision

The owner authorization freezes one authoritative v1 and one authoritative v2.
The decision rests on the recorded artifacts and run provenance, not on a new
rebuild:

| version | authoritative artifact | sha256 | basis |
|---|---|---|---|
| v1 | `krino-canonical-243366.jsonl` | `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6` | `data/canonical_corpus.sha256` pins it; present on the CPU and GPU hosts; `build_canonical_v2.py` pins it as `base_sha256`; published training/eval records consumed `07600293...`, which differs only by the added `label_kind` field and has the same split; the rebuilt file `63b0f62b...` is absent on every checked host |
| v2 | `krino-canonical-234285.jsonl` | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` | preserves the authoritative published v1 split; its manifest records `base_sha256 = 8eb3b2a4...`; ids, labels and the removal set are identical to the alternative |

The non-selected v2 materialisation `768c4e53...` (manifest `3ca8c3cd...`) was
built from the rejected rebuilt v1 split; it is preserved as an immutable archive
with its full 565-row split diff. The pre-#260 v1 `07600293...` is preserved as
an immutable archive. The rebuilt v1 artifact `63b0f62b...` does not exist on
any checked host; only its 591-row diff is retained.

Auxiliary artifacts: v1 ability sidecar `5933f899...` (38,976,565 B); v2 manifest
`75cf6553...`; v2 ability sidecar `18133beb...`; v2 ability coverage
`dc6ada6f...`. The older CPU `v1-ability.jsonl` (`3ce0e089...`) is not the
published sidecar and was not used.

## 2. Split drift and migration map

`research/66-canonical-migration-map.json` holds the exact row maps. All changed
rows differ only in the `split` field; no id, label, question, `answerable` flag
or provenance field changes.

- **v1 drift:** 591 `answerable=false` abstention ids differ between published
  `8eb3b2a4...` and absent rebuilt `63b0f62b...` (`split` only). 26 of those 591
  were removed by v2 and 565 survive.
- **v2 materialisations:** 234,285 rows with identical ids (kept-id hash
  `85096d0e...`); exactly 565 rows differ, all in `split`. The authoritative
  `c4c07861...` has 401 `train` rows where archived `768c4e53...` has `test`,
  and 164 `test` rows where the archive has `train`.

## 3. Held-out metadata update

`model/experiments/canonical/heldout_6400.json` now records
`corpus_sha256 = 8eb3b2a4...` (authoritative v1), keeps
`selection_corpus_sha256 = 07600293...` and a note explaining the pre-#260
selection origin. The 6,424 ids (`ids_sha256 492ee0af...`) and 928 clusters are
unchanged; the file sha256 changed from `b2cde7f4...` to `aeb3c43b...` and
`heldout_6400.sha256` was updated. `select_heldout.py` carries the same explicit
note and constant split.

## 4. Storage authority, mirror and sync protocol

- **Authority:** the CPU host shared `ml_lab` root
  `<shared-volume>/projects/ml_lab/<owner>/krino-data/` is authoritative for
  every namespace and resolves every conflict.
- **Mirror:** the GPU host mirror `$HOME/data/krino-data/` is reached over
  approved SSH/rsync because the shared `ml_lab` export is not mounted there and
  installing the mount needs operator privileges. No sudo, credential or mount
  bypass was used.
- **Store:** immutable objects at `objects/sha256/<sha>`, active manifest
  `manifests/current-<site>.json`, immutable history under `manifests/history/`,
  last common base at `state/base.json`, conflict records under `quarantine/`,
  temporary files under `staging/`. `data/storage_sync.py` implements publish,
  three-way two-way sync, conflict quarantine, dry-run and deep verification.
- **Authority/conflict rules:** new logical paths flow both ways; a one-sided
  update relative to base flows to the other side, except that the mirror may
  update only `incoming/`, `artifacts/`, `runs/` and `results/`; a mirror change
  to any other existing path, or a divergent update on both sides, keeps the
  primary version, preserves the rejected object in the authoritative store and
  writes a quarantine record on both sites; deletions are never propagated and
  objects are never deleted.
- **Atomic publish:** staging file, fsync, verify, rename for local objects and
  manifests; rsync to remote staging, remote hash/size verification, concurrent
  overwrite check and rename for mirror objects.

## 5. HF lock, derived manifest and lock scope verification

- All 273 `data/hf.lock` entries were verified on the CPU host:
  271 matched initially; 2 synthetic family files were stale
  (`education_assessment_families.jsonl`, actual `2cbbdf4d...` vs lock
  `7a974a0c...`; `game_strategy_families.jsonl`, actual `2372ad2e...`, 1,585,110 B
  vs lock `b86a60c6...`, 1,585,108 B). Both were downloaded from the locked HF
  revision, verified against the lock (sha256 and size), archived in the
  authoritative store under `archive/legacy-stale/`, and the legacy copies on
  both CPU roots were refreshed non-destructively. All 273 now match.
- HF remote at locked revision `c87b59e9...`: 280 files; all 273 lock entries
  match remote size and all 10 LFS entries match remote LFS sha256; the two
  corrected family files were downloaded and hash-verified. The 7 remote files
  outside the lock (`.gitattributes`, three top-level READMEs, `derived/README.md`,
  `derived/manifest.json`, legacy `synthetic.jsonl`) were fetched and hashed;
  they are documented in `data/lock.scope.json` and preserved, not locked or
  deleted.
- `data/derived.manifest.json` covers all 39 locked `derived/*` entries with
  sha256, local path and bytes; `data/lock.scope.json` is the separate lock
  scope with 273 entries (`entries_sha256 8f68c6ee...`), by-prefix counts and
  the 7 outside-lock entries. `scripts/build_derived_manifest.py` regenerates
  both; the checker reports 0 errors and 0 warnings for the complete manifest.
- **Metadata publish:** the complete 39-entry remote `derived/manifest.json`
  (with separate `lock_scope`) was built after verification and hashed
  `df186da1...`. Upload to HF was blocked by HTTP 403 (the token must open a PR);
  no remote metadata was changed. This is an explicit remaining approval gate.

## 6. What was actually synchronized

- Authoritative store on the CPU host populated and deep-verified: **309 files**
  (307 unique objects) covering the 273 lock files, canonical v1/v2
  authoritative artifacts and ability sidecars, archived variants (`07600293...`,
  `768c4e53...`, `8eb3b2a4...` archive copy, split diffs), stale legacy archives,
  governance metadata and the frozen `plan_v3_cap6` entries; deep verification
  reported 0 errors.
- GPU mirror synchronized by two-way three-way sync and deep-verified:
  **309 files**, 0 quarantine and 0 warnings; manifest mapping matches the
  authoritative store.
- GPU legacy benchmark copies refreshed from the mirror without deletion:
  `krino-v3` 236 unchanged, 35 added, 2 stale archived then replaced;
  `open-decisions` 230 unchanged, 43 added, 0 replaced. Both roots now verify
  **273/273** lock files against the lock.
- GPU `$HOME/data/canonical/` refreshed to the frozen authority: `krino-canonical-234285.jsonl`
  is now `c4c07861...`, its manifest `75cf6553...`, ability sidecar `18133beb...`
  and coverage `dc6ada6f...` added; the old v2 `768c4e53...` (and manifest) and
  old heldout `b2cde7f4...` were archived locally; `heldout_6400.json` is now
  `aeb3c43b...`.
- CPU legacy synthetic copies on both roots were corrected to the locked hashes;
  old versions are in `archive/legacy-stale/`.
- Frozen v3 plan files were imported from the GPU host into both stores under `plans/<sha256>/`: the full of-record `6388641e...` (2,308,441,767 B), the a20k of-record `e191cd4c...` (382,017,742 B), the older full `f369be84...`, the older a20k `fa83a43f...`, the non-synthetic a20k `e7f52e8b...`, `PROVENANCE.json` `b3a7c463...` and `summary.json` `191f8e93...` (7 logical entries, all hashes matching `research/50-plans.json` and `PROVENANCE.json`; duplicate `a20k.jsonl` shares the `fa83a43f...` object).

## 7. Verification and tests

- `python3 -m pytest tests/test_storage_sync.py tests/test_canonical_freeze.py
  tests/test_dataset_inventory.py tests/test_hf_sync.py -q`: targeted suites pass.
- Full relevant suite (`tests/`, excluding the torch-only files): run at the end
  of this branch; see the commit message/report status for the exact count.
- `scripts/check_dataset_inventory.py --derived-manifest
  data/derived.manifest.json`: 0 errors, 0 warnings for the complete manifest.
- `storage_sync.py verify` on both sites: 309/309 objects checked, 0 errors.
- Lock verification on the mirror and both GPU legacy roots: 273/273 each.

## 8. Remaining gates and notes

1. HF `derived/manifest.json` update needs a human/owner PR or a token with
   commit permission (`create_pr=1` path); no remote write was made.
2. The GPU host has no shared `ml_lab` mount. The verified SSH/rsync mirror is
   operational; a read-only mount remains an operator task.
3. Frozen plan files: all `plan_v3_cap6` files are in both stores; older historical v2 plan files outside that directory remain on the GPU host and are hash-pinned in `research/50-plans.json`, not migrated in this pass.
4. No data was deleted. Workstation keeps only repository metadata; no raw corpus
   or canonical artifact was copied there.
