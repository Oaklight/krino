# 66 — Data storage operations runbook — 2026-12-18

**Status:** 已完成 for the tooling and authoritative-store operations below; mirror
operations are recorded in the evidence companion. **Scope:** the Krino data
authority root, its mirror, conflict handling and metadata-only publication.
Host roles follow `machines.md`; public notes use sanitized placeholders.

## 1. Topology and authority

| role | storage root (sanitized) | authority |
|---|---|---|
| CPU host (data authority) | `<shared-volume>/projects/ml_lab/<owner>/krino-data/` | authoritative for every namespace and for conflict resolution |
| GPU host (mirror) | `$HOME/data/krino-data/` | mirror; may add new artifacts and update `incoming/`, `artifacts/`, `runs/`, `results/` |
| workstation | repo checkouts only | no raw corpus or canonical data |

The shared `ml_lab` export is mounted on the CPU host only. The GPU host has no
mount entry and no passwordless root, so the GPU mirror is synchronized over
approved SSH/rsync. Do not bypass the mount restriction with sudo, credential
requests or a bind mount; if read-only NFS access is desired on the GPU host,
the operator must add the mount.

## 2. Store layout

```text
<root>/
  objects/sha256/<sha256>                 immutable content-addressed objects
  manifests/current-<site>.json           active logical -> {sha256, bytes}
  manifests/history/<stamp>-<site>.json   every manifest version written
  state/base.json                         last synchronized mapping on both sites
  quarantine/<stamp>-<key>.json           conflict records; rejected objects kept
  staging/                                temporary publish area only
```

Manifest schema `krino-storage-manifest/v1`; base state schema
`krino-storage-base/v1`; conflict record schema `krino-storage-conflict/v1`.
Logical paths are repository-relative (`data/benchmarks/...`,
`canonical/v1/<sha-prefix>/...`, `archive/...`, `metadata/...`).

## 3. Publish verified files (register)

Generate a spec JSON whose `files` map logical paths to local source paths and
optional expected `sha256`/`bytes`:

```json
{"files": {"canonical/v1/8eb3b2a4/example.jsonl":
  {"source": "<host-source-path>", "sha256": "<64-hex>", "bytes": 123}}}
```

Run on the host that holds the source bytes, with the storage module copied
there (the module is stdlib-only):

```bash
python3 storage_sync.py register \
  --root <site-root> --site <primary-site> --spec spec.json --dry-run
python3 storage_sync.py register \
  --root <site-root> --site <primary-site> --spec spec.json
```

`register` hashes the source, refuses any mismatch against the expected hash or
size, publishes missing objects atomically (staging file, fsync, verify,
rename), keeps the previous object and writes a new history manifest. An
existing object with different bytes is an error and is never overwritten.

## 4. Two-way sync

Always dry-run first, then sync, then verify both ends.

```bash
# local primary + SSH mirror
python3 storage_sync.py sync \
  --primary-root <authoritative-root> --primary-site <primary-site> \
  --mirror-host <mirror-ssh-alias> --mirror-root <mirror-root> \
  --mirror-site <mirror-site> --dry-run
python3 storage_sync.py sync \
  --primary-root <authoritative-root> --primary-site <primary-site> \
  --mirror-host <mirror-ssh-alias> --mirror-root <mirror-root> \
  --mirror-site <mirror-site>

# local roots (tests or local staging)
python3 storage_sync.py sync-local \
  --primary-root <a> --mirror-root <b> --primary-site <a-site> --mirror-site <b-site>
```

Rules (three-way comparison against `state/base.json`):

- **new logical path** on either side: object copied to the other side and the
  same mapping published in both manifests and the base state;
- **update to one side only** relative to base: propagated to the other side;
- **mirror update** to an existing path is accepted only under `incoming/`,
  `artifacts/`, `runs/`, `results/`; any other existing path is authoritative
  and a mirror change is rejected and quarantined;
- **divergent update** (both sides changed the same path, or both created
  different content without a base): the primary version is kept, the rejected
  object is preserved in the authoritative object store, and a conflict record
  is written on both sites under `quarantine/`;
- **deletion** is never propagated; objects are never deleted. A path absent
  from a live manifest but present in base is kept and logged;
- **atomic publish:** objects and manifests use a temporary sibling file,
  fsync, verify and rename; remote manifests are written to a temp file,
  checksum-verified and renamed; remote objects are rsynced to staging,
  hash-verified and renamed into `objects/sha256/<sha>` with a concurrent
  overwrite check.

## 5. Verification

```bash
# on a host with the module and local root
python3 storage_sync.py verify --root <site-root> --site <site>
```

`verify` re-hashes every object referenced by the active manifest and reports
`errors: []` when the site is clean. For a remote mirror copy the module to
that host over SSH and run the same command; the mirror manifest and base state
must match the primary.

## 6. HF lock and derived manifests

```bash
python3 scripts/build_derived_manifest.py
python3 scripts/check_dataset_inventory.py \
  --derived-manifest data/derived.manifest.json
python3 -m data.hf_sync --check --root <source-root>
```

`data/derived.manifest.json` must list all 39 locked `derived/*` entries with
sha256 and bytes. `data/lock.scope.json` is the separate lock-scope manifest:
273 locked entries with a canonical `entries_sha256`, plus the 7 remote files
outside the lock with verified sizes and hashes. Remote metadata may be
published only after the 39 derived objects verify; never delete remote
entries, and never lock or delete the 7 outside-lock files.

## 7. Canonical freeze and migration

- Authoritative v1: `8eb3b2a4...` (`data/canonical_corpus.sha256`).
- Authoritative v2: `c4c07861...` (manifest `75cf6553...`), built on the
  published v1 split.
- Archived: pre-#260 v1 `07600293...`, rejected rebuilt-split v2
  `768c4e53...` (manifest `3ca8c3cd...`); rejected rebuilt v1 `63b0f62b...` is
  absent and documented by the 591-row split diff.
- `research/66-canonical-migration-map.json` carries the 565 split-only v2 rows
  and the 591-row v1 drift map; no id, label, question or provenance field
  changes.
- `model/experiments/canonical/heldout_6400.json` pins `corpus_sha256` to
  authoritative v1 `8eb3b2a4...`, preserves `selection_corpus_sha256` as
  `07600293...`, and keeps ids `492ee0af...` unchanged.

## 8. Legacy-copy refresh procedure (non-destructive)

Before replacing any legacy mirror file, copy the old file to an archive path
with its sha256 and record the old and new hashes. Copy only missing or
verified-wrong files from the mirror object store; never run `rsync --delete`
or any blanket overwrite. Then re-run `storage_sync.py verify` on both sites.

## 9. Pending operator actions

- Optional: mount the shared `ml_lab` export read-only on the GPU host if a
  direct read path is preferred to the verified SSH/rsync mirror. This needs
  operator privileges and is not bypassed by the agent.
- No bulk data is ever stored on the workstation.

## 10. Plan objects

Frozen v3 plans are stored under `plans/<sha256>/<filename>` with the same
object store and manifest path as other artifacts. The duplicate
`judgement_plan_v3_cap6_a20k.jsonl` shares the `fa83a43f...` object. Older v2
plan files outside `plan_v3_cap6` remain hash-pinned in `research/50-plans.json`
on the GPU host.

## 11. Metadata publication gate

Generate the complete remote manifest with the lock scope fields, verify all 39
derived objects, then publish only through an owner-reviewed pull request or a
token with commit rights. The 2026-12-18 attempt with the available token was
refused with HTTP 403 (main-branch commits require `create_pr=1`); no remote
metadata was changed.

## 12. Clean canonical v3 namespace and storage boundary

Persistent clean v3 outputs live only under the shared `krino-data` root in the
versioned `canonical-v3/` namespace (corpus, bench1 freeze/exclusions, samples,
plans, manifests, audit, and bounded shard directories). The CPU host is compute
only; its local home holds bounded temporary shards and scratch code, never the
sole copy of an authoritative data artifact. Canonical v2 objects, manifests,
and plans stay unchanged. The nested sample ladder and clean-plan manifests are
pinned in `data/canonical_v3_manifest.json`; full manifests and artifacts remain
under the shared namespace and are verified by SHA-256 before use. No push,
merge, or HF publish was performed.
