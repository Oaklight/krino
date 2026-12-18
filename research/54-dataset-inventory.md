# Dataset inventory, lineage and reproducibility — 2026-12-17

**Status:** 已完成 for the audit below (repository-relative; no host names,
hardware or absolute paths are recorded in this public repository).
**Issues:** #229, #234 follow-up. **PRs:** none yet.

Machine-readable copy: `research/54-dataset-inventory.json`. Checker:
`scripts/check_dataset_inventory.py`.

Scope: every data asset the code repo references, the pinned Hugging Face dataset
`oaklight/krino-data` (revision `c87b59e9eee6e4bfa1f080bca2759f7b74c6a80e`, 2026-11-23),
the local lock and manifests, the constructed corpora, and the materialised host
mirrors. Numbers carried from an earlier note cite that note; values measured in
this audit name the command or file that produced them.

## 1. Source-of-truth map

| layer | file / artifact | state at 2026-12-17 |
|---|---|---|
| HF dataset | `oaklight/krino-data` @ `c87b59e9…` | 280 remote files; public; 10 LFS-tracked data files |
| lock | `data/hf.lock` | 273 files pinned to `c87b59e9…` (4 `teacher_labels/*` added by this audit); all 10 remote LFS files match their sha256 |
| lock gap | remote files not in lock | 7 files: legacy `synthetic.jsonl`, `derived/manifest.json`, `derived/README.md`, 3 top-level READMEs, `.gitattributes` |
| derived manifest | `derived/manifest.json` on HF (created 2026-11-04) | 26 entries; all 26 match `data/hf.lock`; 13 locked derived files are missing from it |
| licence manifest | `data/licence_manifest.json` + `research/30-canonical-source-licences.md` | 35 groups; policy = research use only, no exclusion applied |
| provenance | `data/provenance.py` | tiers gold / execution / teacher; no v1 record is teacher-tier |
| canonical v1 | `krino-canonical-243366.jsonl` (off-repo) | 243,366 records; published sha256 `8eb3b2a4…`; a rebuild hashes `63b0f62b…` because 591 abstention rows differ in `split` (issue #377) |
| held-out | `model/experiments/canonical/heldout_6400.json` | 6,424 ids, 928 clusters, ids sha256 `492ee0af…`; recorded `corpus_sha256` is `07600293…` (pre-#260 v1), not the current v1 hash (research/47) |
| canonical v2 | `research/48-near-duplicate-remove-manifest.json` | 234,285 kept records, 227,861 training rows; portable id hash `85096d0e…`; artifact itself off-repo |
| training plans | `research/50-plans.json` | 7 plan sha256 values recorded; plan files and `PROVENANCE.json` live on the run host only |

The first lock row was the load-bearing gap: `data/hf.lock` pinned the HF
revision but did not list the two primary teacher corpora (`teacher_labels/*`),
so `python -m data.hf_sync` could not restore them on a fresh host. This audit
verified the LFS/mirror hashes and added the 4 files (both JSONL and stats) to
the lock. Seven remote files still sit outside the lock: `derived/manifest.json`,
`derived/README.md`, legacy root `synthetic.jsonl`, three top-level READMEs and
`.gitattributes`; their sizes and hashes are in the JSON manifest under
`source_of_truth.hf_lock_remote_files_not_in_lock`.

## 2. Dataset lineage matrix

| lineage stage | records | provenance / licence | split rule | identity / fingerprint | location | status |
|---|---:|---|---|---|---|---|
| raw benchmark conversions (26 loaders) | varies by source | source dataset labels; mixed licence verdicts (research/30) | source split or group | hashes in `research/235-corpus-audit.json:file_hashes` (2 synthetic entries stale) | host mirrors only; rebuilt by `data.pipeline` | excluded from training; inputs to `corpus_full` |
| `corpus_full` parent pool | 195,706 | gold; 10,916 teacher rows (research/25) | n/a | not in lock | host mirror only | excluded parent pool |
| residual base + teacher labels | 20,000 | gold; mixed licence; Jev soft teacher | group-aware | `68af2234…` (33,795,444 B) | HF `teacher_labels/residual_train_20000_jev.jsonl`; GPU-host mirror | training-ready, pinned in `data/hf.lock` |
| target base + teacher labels | 30,000 | gold; mixed licence; Jev soft teacher | group-aware | `731c64c6…` (61,093,727 B) | HF `teacher_labels/label_target_30k_jev.jsonl`; GPU-host mirror | training-ready, pinned in `data/hf.lock` |
| `typed_decisions` | 8,000 | gold; Apache-2.0 (permissive) | source | `3c1aacad…` (9,949,902 B) | GPU-host mirror; rebuilt by `data.pipeline` | training-ready, not in hf.lock |
| synthetic corpus (23 domains) | 154,091 assembled; 151,817 in v1 | gold (model-authored); seeded domains inherit seed terms | near-duplicate family clusters | 230 files in hf.lock; per-file sha256 | HF `synthetic/*`; GPU-host mirror (2 files stale) | training-ready; 1,135 items lack Jev soft label |
| abstention sets | 6,000 (2 x 3,000) | execution (constructed); donor licence | base-id grouped | 20K split `07d12d54…` in lock; 30K has no locked hash | 20K on HF + host; 30K host only | 20K training-ready; 30K **not published** |
| derived abstention splits | 20k: 2,549 train + 885 eval; 30k: 2,550 train + 886 eval | execution | base-id grouped, paired eval | in `data/hf.lock` | HF `derived/abstention/*` | pinned; absent on workstation |
| derived long-context | hotpotqa 423, musique 476, longbench 426, mmlu_pro 9,965, race 498, twowiki 345 | gold | source group; RACE 498 questions over 144 passage ids | in `data/hf.lock` | HF `derived/long_context/*` | pinned; 6 of 12 files absent from derived manifest |
| derived tool-call (apigen) | 16,081: policy 803, action 1,980, argument 6,575, choice 1,937, next_action 4,786 | execution; CC BY-NC 4.0 (restrictive) | first recorded function call / program classification | in `data/hf.lock` | HF `derived/tool_call/apigen/*` | pinned; argument and next_action absent from derived manifest |
| derived noul-repair union | 38,892 / 36,014 | gold; ablation variants | union of 30K + 20K noul | in `data/hf.lock` | HF `derived/noul_repair/union/*` | ablation only; do not use with both primaries |
| canonical v1 | 243,366 | 221,285 gold, 22,081 execution, 0 teacher | id dedup, RACE ids suffixed; split by cluster in downstream plan | published `8eb3b2a4…`; rebuilt `63b0f62b…` (issue #377) | CPU host `$HOME/krino-cpu/canonical/krino-canonical-243366.jsonl`; shared ml_lab home copy; GPU host `$HOME/data/canonical/krino-canonical-243366.jsonl` (all `8eb3b2a4…`); pre-#260 archive `07600293…` on shared ml_lab | reproducible id set and aggregates; **split bytes differ**; the rebuilt file was not found on checked hosts |
| frozen held-out | 6,424 ids / 928 clusters | same | whole (source, group) clusters | ids `492ee0af…`; manifest `b2cde7f4…` | `model/experiments/canonical/heldout_6400.json` | selection reproduces; metadata corpus hash stale |
| canonical v2 | 234,285 (227,861 training) | same | per-row near-dup rule vs held-out; no threshold exposure | kept ids `85096d0e…`; removed `984d0355…`; two materialisations: GPU `768c4e53…`, CPU `c4c07861…` | `research/48-near-duplicate-remove-manifest.json`; artifacts off-repo | same ids, 565 rows differ in `split` between the two hosts; owner decision required |
| training plans | v3 cap-6 full 130,701 rows / 677,369 prompts; v3 a20k 20,000 rows | n/a | length-ordered; option permutation | 7 sha256 values in `research/50-plans.json` | run host only | **not reproducible from main** |

Per-type totals in canonical v1: noul 113,594 / choice 100,257 / score 29,515.
`answerable=false` covers 6,000 constructed abstention rows (4,000 noul, 2,000
choice with withheld gold; canvas issue #377 shows 591 of them changed split
between builds). 1,905 of 29,515 score rows are fractional expected levels.

## 3. Training-ready dataset manifests (hashes and versions)

Verified directly on the CPU-host and GPU-host mirrors and against HF LFS
metadata on 2026-12-17:

| dataset | file | rows | sha256 | bytes | HF status |
|---|---|---:|---|---:|---|
| residual-20K teacher | `data/benchmarks/residual_train_20000_jev.jsonl` | 20,000 | `68af223490b32fedd592d897f888b7ad13a9ec6db24bc61dc9184433d7b42c3b` | 33,795,444 | pinned in `data/hf.lock` |
| target-30K teacher | `data/benchmarks/label_target_30k_jev.jsonl` | 30,000 | `731c64c643eb50ac20f0bf85b3150e338fc51f80072b88555403370ac97c5462` | 61,093,727 | pinned in `data/hf.lock` |
| typed-decisions | `data/benchmarks/typed_decisions.jsonl` | 8,000 | `3c1aacaddc1de5f7f313120c384eea9e255e5205cea281aa0d8a0a181b9c1077` | 9,949,902 | not on HF; rebuild from loader |
| residual base | `data/benchmarks/residual_train_20000.jsonl` | 20,000 | `f2fe77ecd655109872c0976081165c97a2149ed041f79e9c3334e94d1df79f32` | — | host mirror; unlabelled base |
| target base | `data/benchmarks/label_target_30k.jsonl` | 30,000 | `c809ec847768f6116e33db3c8470e05e720ebcaca0b7c44f98fb1a91f2c10037` | — | host mirror; unlabelled base |
| canonical v1 | `krino-canonical-243366.jsonl` | 243,366 | `8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6` | — | off-repo; build from v1 sources |
| canonical v1 ability sidecar | `krino-canonical-243366.ability.jsonl` | 243,366 | `5933f899a3660d529bdad39d7226a6bad1d7605e0fabfa872db7a8bc1c606670` | — | off-repo |
| canonical v2 identity | (id set) | 234,285 | kept ids `85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2` | — | off-repo; GPU artifact `768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7`; CPU artifact `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` |
| canonical v2 ability sidecar | — | 234,285 | `18133beb3607cef9a60f42e39e09451c85899de375c2f6d338dd02a688924a9f` | — | off-repo; verified on CPU host and shared ml_lab copy |
| frozen held-out | `model/experiments/canonical/heldout_6400.json` | 6,424 | file `b2cde7f4012fa02e0fb186a761f6863b76f4b60ebfba8137b064049efd812628`; ids `492ee0af…` | 250,327 | tracked in git |

All 39 `derived/*` files are pinned in `data/hf.lock` with sha256 and bytes;
their per-file hashes are reproduced in the JSON manifest under `datasets[]`
(`abstention_derived_20k`, `abstention_derived_30k`, `long_context_derived`,
`tool_call_derived`, `noul_repair_union`, `abstention_train_20k`). All 22
derived JSONL files and the 17 stats/metadata files are covered there.

Evaluation assets are tracked in git and not in HF; hashes are in the JSON
manifest: `dev_800.jsonl` (828 rows, `3a8af06e…`), `dev_800.json`
(`2db10cf2…`), JevBench `easy` 48 / `hard` 111 / `original` 72 (hashes in JSON),
`openjev/authored144.jsonl` 144 rows, `openjev/authored_holdout.jsonl` 255 rows.

Training plans: the seven recorded hashes are in `research/50-plans.json` and
copied to the JSON manifest. The v3 a20k plan (`fa83a43f…` / equivalent
`e191cd4c…`) covers 20,000 row ids; the v3 cap-6 full plan (`f369be84…` /
`6388641e…`) covers 130,701 rows and 677,369 prompts; the v2 plan
(`6dd503cc…` restricted, parent `e5c8faeb…`) shares the 20,000 ids. Plan files
themselves are not committed.

## 4. Host mirror status and storage reconciliation (2026-12-17)

Every `hf.lock` entry was hashed on both hosts on 2026-12-17. Because the lock
maps `derived/*` and `teacher_labels/*` to flat `data/benchmarks/*.jsonl` local
paths, all 273 entries resolve on the CPU host even though it has no
`derived/` or `teacher_labels/` subdirectory.

- **Workstation (laptop / editing):** 0 of 273 lock files present; tracked eval
  files present (`data/` is 4.7 MB, JSON/JSONL fixtures only); a sibling
  `krino-cpu/255-val-base/` holds a 1.4 MB prediction file. The HF cache has
  only lock files for `oaklight/krino-data`. No source corpora belong here;
  `synthetic.jsonl` is a zero-byte placeholder. Nothing was copied here.
- **CPU host (designated data machine):** both `$HOME/krino-cpu` (local NVMe
  home) and the shared ml_lab home copy resolve 273 of 273 lock entries; 271
  match sha256/bytes and 2 are stale copies of the synthetic family files
  (`education_assessment_families.jsonl` sha256 `2cbbdf4d…` vs lock `7a974a0c…`,
  1,464,812 B; `game_strategy_families.jsonl` 1,585,110 B / `2372ad2e…` vs lock
  1,585,108 B / `b86a60c6…`). Non-lock copies also exist under `$HOME/krino-cpu`
  (e.g. the pre-#260 v1 archive `07600293…` and old `canonical*.jsonl` files in
  historical work directories). The shared `ml_lab` volume is the shared storage mount; its projects share is writable by the account.
- **GPU host (training):** the shared ml_lab mount is not mounted on this host
  (NFS target is reachable but there is no fstab entry and no passwordless
  sudo). Primary mirror `$HOME/projects/krino-v3`: 236 of 273 verified, 35
  missing (all `derived/*` except the 4 `derived/noul_repair/union/*` files
  present flat), 2 stale synthetic files (`education_assessment` old
  `2cbbdf4d…`; `game_strategy` 1,585,110 B / `2372ad2e…`). Secondary mirror
  `$HOME/projects/open-decisions`: 230 of 273 verified, 43 missing (all 39
  `derived/*` and 4 `teacher_labels/*`), 0 stale. `teacher_labels/*` and
  `typed_decisions` match in `krino-v3`. No GPU job was run.
- **HF remote @ `c87b59e9…`:** 280 files; all 273 lock entries agree with the
  remote size and LFS sha256 (10 LFS files matched); 7 remote files are outside
  the lock (`.gitattributes`, 3 top READMEs, `derived/README.md`,
  `derived/manifest.json`, legacy `synthetic.jsonl`). `derived/manifest.json`
  (sha256 `d326b6fe…`) lists 26 of 39 derived files, all matching the lock; 13
  locked derived files are absent from it.

### Canonical v2 materialisation split

Two byte-different canonical v2 files exist, both with the same 234,285 ids and
kept-id hash `85096d0e…`:

| host / path | sha256 | manifest sha256 | split |
|---|---|---|---|
| GPU `$HOME/data/canonical/krino-canonical-234285.jsonl` | `768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7` | `3ca8c3cd6bf4a625898febb286af6ab7ec6e45539cf763f5545dd7b7f30307f7` | rebuilt v1 split |
| CPU `$HOME/krino-cpu/canonical/krino-canonical-234285.jsonl` | `c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5` | `75cf65539063af384e3b52a0a5ea66a418ca728b9dd28a3e684b69edfebc7005` | published v1 split |

The two files differ only in `split` on 565 rows, all among the 591 #377 drift
rows; the other 26 drift rows were removed by v2. The CPU host's
`abstention_train_30k.jsonl` matches the published split on all 591 rows
(`580f905e…`, 4,694,951 B; not in the lock or on HF). The rebuilt v1 file with
sha256 `63b0f62b…` was not found on the CPU host, shared ml_lab home, GPU host,
or open-decisions host. 311 of the 591 drift rows appear in the v3 full plan
(`row_id` has no split field; `internal_split` values differ on 122 rows). The
CPU host canonical directory also holds the v2 ability sidecar (sha256
`18133beb…`) and the ability-coverage JSON; the GPU host has no v2 ability
sidecar.

## 5. Orphaned and untracked assets

1. HF root `synthetic.jsonl` (6,899 rows, sha256
   `83839a1270316aed5d88529bf5b267bdf0dee990f3c40ec3c6f72b4d591d29bf`,
   7,342,470 B) is a legacy flat synthetic file, referenced nowhere and not
   locked; the per-domain synthetic files supersede it.
2. HF `teacher_labels/*` (both primary corpora + stats) were added to
   `data/hf.lock` by this audit. `derived/manifest.json` and `derived/README.md`
   remain outside the lock (no local `data/benchmarks/` mapping).
3. `abstention_train_30k.jsonl` is required by the inventory but has no HF
   object and no locked hash.
4. Local gitignored files: zero-byte `synthetic/synthetic.jsonl`;
   `synthetic/.hf_manifest.json` (stale md5s for 11 of 23 domains);
   `synthetic/.split_clusters.json` (regenerated cache).
5. `data/scripts/` holds 9 one-off scripts outside `data/synthetic.py`; only
   `materialize_benchmarks.py` is referenced by a research note.
6. `research/235-corpus-audit.json:file_hashes` predates commit `9d07cac` for
   two synthetic family files (education_assessment, game_strategy).
7. `model/experiments/canonical/heldout_6400.json` records a stale
   `corpus_sha256` (`07600293…`); `model/experiments/canonical/select_heldout.py`
   pins the same constant. The ids are unchanged.
8. Seven training plan hashes exist but the plan files and their provenance
   records do not.
9. Six published heads on HF were trained on the earlier 20K corpus, which
   included restrictive sources; issue #281 notes the provenance block has no
   licence field.

## 6. Data-side reasons benchmark improvement is not visible

1. **The measurable demand and the represented demand disagree.** v1 records are
   61.9% Classification, while JevBench is 46.8% Classification and 19.0%
   Verification + 16.0% Routing. Ranking and ML Feature Extraction have 0
   training records and 0 benchmark items; Detection and Search have coverage
   the benchmark never exercises; Scoring has 18 benchmark items (±~23 pp at
   95%), so the benchmark cannot resolve score changes (research/247).
2. **Headroom is capped by coverage shape.** Structured Data Extraction is
   99.8% one source (`apigen_tool_argument`), Search is one source
   (`codesearchnet`), and v2 removes 41% of apigen rows and 24.4% of Routing.
   A benchmark gain on those abilities would rest on few sources or few rows.
3. **Pairwise training never sees 46.7% of the corpus; listwise does.** The
   pairwise trainer's `TRAINED_TYPES = ("choice", "score")` drops all 113,594
   noul rows, while `train_listwise.TRAINED_TYPES` includes noul since #264
   (`("noul", "choice", "score")`; two-option no/yes readout). Verified on
   main: listwise has 237,366 answerable eligible rows (109,594 noul, 98,257
   choice, 29,515 score), pairwise 127,772, and Verification has 29,179
   listwise-eligible (2,615 pairwise-eligible) rows of 32,532. The earlier
   claim that listwise excluded noul was false and is corrected in research/247.
4. **Teacher labels are noisy soft targets, not ground truth.** Jev agreement is
   only 74.4% on target-30K (score 54.2% exact, 93.7% within one level) and
   83.6% on residual-20K; 650 residual noul rows carry no `jev` key. Distillation
   inherits that noise; ablations that drop disagreeing noul remove 1,987 rows.
5. **Source corpora carry known label defects.** STS-B's withheld sentinel
   leaves 1,379 eval rows labelled 0.0 (issue #176); typed-decisions has 124/70
   string bools and 85/108 numeric strings; 1,905 fractional score rows have
   undefined integer accuracy; 2,000 choice abstention rows withhold gold by
   design. Rebuilt v1 splits still disagree on 591 abstention rows (issue #377).
6. **The benchmark itself has degenerate items.** 24 of 72 original JevBench
   items are a constant answer for every checkpoint tested (issue #288), and
   the local proxy is 231 items; the admissions note (research/51) records
   noise bands of about 0.5 pp val and 0.5–2 items on the proxy.
7. **Data provenance is not carried into results.** Issue #281: the provenance
   block names no licence; six published checkpoints reflect the pre-policy
   20K corpus. Without a licence field and a manifest hash, a reader cannot
   tell which corpus a number used.

## 7. Validation and reproduction

```bash
# manifest consistency (offline)
python scripts/check_dataset_inventory.py

# optional: compare against a downloaded remote file index / derived manifest
python scripts/check_dataset_inventory.py --derived-manifest path/to/derived_manifest.json

# unit tests
python -m pytest tests/test_dataset_inventory.py -q

# restore pinned data on a host with the HF cache
python -m data.hf_sync
```

The checker validates `data/hf.lock` (unique local paths, hashes, byte sizes,
path prefix), `data/licence_manifest.json` (verdicts, builds, included_in), the
derived manifest against the lock when supplied, and that every sha256 in
`research/54-dataset-inventory.json` that names a lock remote matches the lock.

## 8. Open items before the next training run

- `teacher_labels/*` (4 files) were added to `data/hf.lock` by this audit; each
  LFS sha and the two stats hashes were verified. Remaining lock work: decide
  whether `derived/manifest.json`, `derived/README.md` and legacy `synthetic.jsonl`
  should be locked or removed, and rerun the contamination gate without
  `--allow-missing` once the CI lock is merged.
- Resolve issue #377 (canonical v1 split drift): choose which split variant is
  authoritative, reconcile the two canonical v2 materialisations on CPU and GPU
  hosts, and republish `heldout_6400.json` metadata with the reconciled
  `corpus_sha256`. The rebuilt v1 artifact `63b0f62b…` is not present on checked
  hosts, so choosing that variant would need an owner-approved rebuild.
- Replace `derived/manifest.json` with a complete 39-entry manifest generated
  from the same tool that writes `data/hf.lock`; then drop the duplicated
  manifest format.
- Refresh the two stale synthetic family files on the GPU-host mirrors and add
  the 35 missing derived files in `krino-v3` (43 in `open-decisions`) if those
  mirrors stay in use, or replace them with a verified read path onto the shared
  ml_lab canonical root.
- Proposed canonical root (not created; owner approval needed):
  `<shared-volume>/projects/ml_lab/<owner>/krino-data/` with immutable versioned
  snapshots `hf/<lock-revision>/`, `canonical/v1-8eb3b2a4/` and a v2 snapshot,
  `plans/<plan_sha256>/` and a `manifests/` directory with SHA256SUMS and
  provenance. Owner: operator account on the CPU data host. Write policy: CPU
  data host only, no in-place overwrites, no cache as source of truth. GPU
  access: operator adds the ml_lab NFS mount to the GPU host (or stages a
  verified rsync copy), with a read-only group. No directory was created and no
  data was moved or deleted in this audit.
- Train-side follow-ups (not changed here): row split in `train_residual.py`
  must use the near-duplicate cluster (research/48 residual risk 1), and
  published result provenance needs a licence/version field (issue #281).
