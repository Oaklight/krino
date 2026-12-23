# 87 — Sharded evidence and legacy-ledger follow-up (2026-12-23)

Status: targeted follow-up to merged PR #441. The 36 candidates from the unchanged current-ledger path remain gated candidates with `accepted: false`; this note does not claim registry admission or redistribution.

## Review findings

The in-house reviewer confirmed the protected-gate correction, then found two generation-control blockers on the merged head:

1. `scale_cli merge` wrote only `calls.jsonl`. Per-shard evidence could not match the merged ledger or prompt hashes required by finalize, so the documented plan → sharded run → merge → finalize path failed.
2. Pilot and increment1 ledgers predate `request_sha256`. Replay and finalize rejected them without a migration path, contradicting the resumability claim.

## Targeted changes

- Merge now concatenates shard prompt bytes in deterministic input order into `prompts.jsonl`, merges ledgers with fingerprint-conflict checks, validates consistent owner/gateway evidence, and emits `generation_admission_evidence.json` bound to the merged prompt and ledger bytes. The CLI revalidates the pinned owner decision and gateway before writing the final manifest.
- Run evidence hashes the exact prompt bytes used after shard selection, avoiding single-file versus multi-file hash asymmetry.
- Missing legacy fingerprints can be backfilled only with the explicit `--backfill-legacy-fingerprints` flag. Backfill recomputes the complete current generation/repair/solve request, records `fingerprint_provenance: backfilled-from-current-request/v1`, and persists the updated ledger during finalize. Missing or mismatched existing fingerprints still fail closed; no silent legacy acceptance was added.

## Verification

- End-to-end regression covers plan → two sharded fake-transport runs → merge → finalize evidence validation. The small fixture then fails closed at the independent gate because it has no eval candidates, after the merged evidence and fingerprint checks pass.
- Regressions cover merged prompt/ledger/evidence hashes, conflicting shard admission evidence, opt-in legacy backfill, default refusal without backfill, and persistence of backfilled records.
- Focused suite: 201 passed.
- Full local suite before final documentation: 2,920 passed, 69 skipped.

Production hold remains for sharded finalize and legacy-ledger reuse until this follow-up is merged. No new production rows are claimed by this note.
