# 87 — Sharded evidence and legacy-ledger follow-up (2026-12-23)

Status: targeted follow-up to merged PR #441. The earlier 36 candidates and the later 23 candidates remain gated candidates with `accepted: false`; this note does not claim registry admission or redistribution.

## Review findings

The first in-house review found two generation-control blockers: merged runs lacked matching prompt/evidence artifacts, and pre-fingerprint ledgers had no migration path. The single in-house review of PR #443 found nine further issues in backfill persistence, per-shard evidence validation, exact shard prompt bytes, merge-output reuse, newline handling, gateway comparison, and CLI documentation. The permitted targeted recheck then found six substantive edge cases: repeated-resume evidence drift, failed/success retry history, exact source-line preservation, precreated empty output directories, tail repair before hash validation, and shard migration metadata copied into merged evidence. All six were reproduced by failing regressions before targeted fixes; no additional broad review round was started.

## Targeted changes

- `scale_cli run` writes the exact selected source lines after shard selection into the run directory, normalizing only line terminators to LF. Direct shard finalization therefore hashes the same bytes that were executed. Empty selections and conflicting existing prompt files are refused.
- `scale.merge_ledgers` requires exactly one prompt file, one ledger, and one evidence file per shard. It verifies each shard's prompt and ledger hashes, pinned owner decision, and gateway content before creating output. Gateway comparison excludes only the operator-local path and includes the listing hash and hosted IDs.
- Merge normalizes JSONL records to LF-terminated lines, hashes those exact bytes, rejects conflicting records, and requires an absent or empty output directory. A staging directory is published only after all three merged artifacts are complete. Absent and precreated empty output directories are supported; nonempty or concurrently modified outputs are refused. Shard-local migration reports are not copied into merged evidence.
- Legacy backfill runs only during an explicitly requested generation resume, under the ledger writer lock. It validates the old evidence hashes, recomputes every successful generation/repair/solve request, and refuses mismatched existing fingerprints or duplicate legacy history. The complete ledger is replaced in place without appending a second copy; failed attempts remain unchanged history, and evidence is rebound afterward. Existing evidence must already bind the same policy, gateway, prompts, and ledger. Finalize is read-only and has no backfill flag.
- The merge usage example includes the required admission manifest and gateway evidence. The unused `--domains` experiment was reverted and is not part of this PR.

## Production evidence while the follow-up remains unmerged

A safe single-shard run on merged `main` completed 30/30 prompts with 27 gold-verified items and 62 unique successful ledger records. Its first finalization failed because the fifth dedup corpus was absent from the hash manifest. A new manifest bound that corpus to the verified prior rows SHA-256 `566a66296750bd13c798790ab87d9f81b816a6c9e2c11ce2c9ab4be35b6695b6`; finalization was rerun without generation calls and exited 0.

The unchanged 62-record ledger has SHA-256 `543989db59bfa0abd812c7b7afff553f75db60b12dff79bd35d3461690bb9578`. Finalization produced 23 gated candidates: Choice 15, Noul 6, Score 2. Seven rows were rejected by quality gates. Corpus dedup checked 298,485 rows with zero rejections. The independent protected gate reported zero cross-pool exact overlap, zero candidate within-pool duplicates, zero near duplicates, and zero protected-item hits. Rows SHA-256 is `c519b2927698dec2177230e9024c5d5763fba7f3214e9175dd3eb92b3d81afa6`; manifest SHA-256 is `7e5eebf42867eb21d66d3ae54a5cfacff8daab7c9949569c6d00e22b2c156ab8`. The manifest remains `accepted: false`. These 23 rows and the earlier 36 rows are not registry-admitted, and their sum is not a claim of independent registry acceptance.

## Verification

- End-to-end regression covers plan → direct filtered shard run → two sharded fake-transport runs → validated merge → finalize evidence validation. The small fixture then fails closed at the independent gate because it has no eval candidates, after the merged evidence and fingerprint checks pass.
- Regressions cover exact direct-shard prompt bytes, missing and stale shard evidence, output-directory reuse, newline normalization, gateway path independence, gateway content mismatch, single-record atomic backfill, append-descriptor reopening, whole-ledger migration without new HTTP calls, idempotent remigration, stale-evidence refusal without writes, and gateway-relabeling refusal during idempotent resume.
- Ruff findings on changed source files are reduced to the pre-existing baseline. The new import-order and exception-type findings were fixed. `ty` retains 16 pre-existing diagnostics; the new optional-gateway diagnostic was fixed. Formatting is not applied wholesale because these files already differ from current Ruff format.
- The first full-suite attempt in the base environment failed during collection because `numpy` is absent: 16 collection errors. This was an environment failure, not a test result for the changes.
- Final full suite after the targeted-recheck fixes: 2,932 passed, 70 skipped in 417.68 s on Python 3.10. Focused result on the same corrected files: 111 passed on each of Python 3.12 and Python 3.10. The six source/test SHA-256 values were rechecked after the run and still match.
- The targeted recheck's six findings were each reproduced by a failing regression before their fixes. The corrected regressions and the full suite pass. No additional broad review round was launched.

Production hold remains for sharded finalize and legacy-ledger reuse until this follow-up is merged. No new production rows are claimed by the code changes in this note. The 20,000-row target remains incomplete.
