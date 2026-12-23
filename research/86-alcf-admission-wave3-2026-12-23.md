# 86 — ALCF admission and Wave3 production (2026-12-23)

Status: implementation and bounded production increments; no 20,000-row completion or registry admission is claimed. V2 leakage FAIL, its pinned corpus, protected splits, and R5 roles are unchanged. No legacy V2 row is promoted by this note.

## Owner decision and evidence limits

The owner stated on 2026-12-23 that ALCF-hosted model output has no restrictions for this research, including output research training and distillation. `data/v3/admission.py` records that statement at model/provider or generation-batch level. It does not create a provider document, establish scientific validity, grant redistribution rights, or extend the decision to non-ALCF teachers. Distillation still needs separately confirmed ALCF teacher lineage.

The existing wave2 gateway listing binds the active approved generator and solver IDs to ALCF hosting. `data/v3/admission.py` derives its ALCF set from the existing active generator allowlist; disabled `inkling` is excluded. No per-row LLM admission review is used.

Legacy V2 rows do not carry actual per-row generator identity. The 8,907 rows blocked only by `_generator_terms` therefore remain pending; no ALCF lineage is inferred from a source name or a provisional run. Other source restrictions, conditional verdicts, leakage quarantine, and V2 FAIL remain unchanged.

## Source-specific admission

IANA tz data remains public domain. Unicode data remains usable with its copyright and permission notice. The retrieved notices are committed as `data/v3/evidence/IANA-TZ-LICENSE.txt` and `data/v3/evidence/UNICODE-LICENSE.txt`; their source-response hashes match the existing provenance evidence. Arch `pkg` metadata remains unresolved and is excluded from new plans and eligible wave2 children. Arch terms are not inferred from IANA or Unicode.

`data.v3.admission filter-wave2` creates a child candidate set using deterministic domain, generator, solver, and program-gold fields. It binds input hashes to the parent manifest, preserves row IDs, splits, and cluster IDs, attaches the Unicode notice, and leaves final registry acceptance false pending an independent gate on the child files. Hash-matched gold, quality, dedup, and leakage results are reused; only checks affected by changed files or splits need rerunning.

## Wave3 plan and controls

The target is 20,000 valid rows: Choice 9,000, Noul 6,000, Score 5,000 (45/30/25). These are targets, not a claim that the first increment reaches them. Shortfalls are reported. Generation is incremental and resumes from keyed ledgers.

New ALCF plans exclude `pkg`. The first pilot uses `nemochonk-flash` for generation and solving, 54 prompts, 16 workers, initial per-model concurrency 8, and cap 16. The cap is bounded by the earlier measurements; real-prompt throughput and errors are recorded before scaling. The CLI default per-model cap is now 32, and more than 32 workers requires an explicit HTTP executor.

Choice prompts include matched K=4, K=8, and K=32 cells. Schema verification requires the requested contiguous keys, program evaluation still determines gold, exactly one option must match, and option positions are balanced programmatically. Same-model solving is an explicit pilot constraint, not a claim of solver independence; later increments should use a different confirmed ALCF solver where the routing evidence supports it.

Production generation and finalization require the exact pinned owner-decision JSON. Finalization requires corpus dedup, protected-reference scanning, and admission filtering. Protected n-gram hits stop finalization. Existing exact/near dedup and program-gold checks are unchanged.

## Verification and artifacts

Local full suite after source-exclusion changes: 2,894 passed, 69 skipped. designated CPU host Python 3.10 focused result after the quote-nesting fix: 84 passed; after routing and hash guards: 116 passed. These scopes differ and are not substituted for one another.

Remote code and outputs are in the new designated CPU host `wave3_alcf` directory. Pilot prompts: 54 (Choice 30, Noul 12, Score 12), Unicode 44 and zone 10, no pool reuse. Plan prompt-ID sha256: `4948203941056e3a55b4dab3881da1d2fb4fc8e61e0abd83e19e57ba76403acd`. Owner-decision JSON sha256: `77d23391c14d22d429c141b0756692718d037e60d3df27c69fef13e2d2c56942`. Actual PID, exit status, logs, call ledger, final manifest, and independent-review PR are tracked separately; no result is claimed before those artifacts exist.

## Pilot and increment outcomes

The first 54-prompt pilot initially completed 44 prompts and failed ten K=32 prompts because option keys stopped at 26. Numeric keys fixed K=32. After hash-verified deployment, the resumed run completed 54/54 prompts with zero failed prompts; 40 were gold-verified. The resume made 21 new HTTP calls, all successful, with no retries or breaker trips. Earlier calls were replayed from the ledger. Logs `pilot-resume-fixed.*` record this run; process identifiers remain operator-local.

Deterministic gates accepted 32 rows before corpus dedup. Corpus dedup checked 298,449 rows and rejected zero. The strict protected 8-word scan then rejected all 32 because their source-state wording overlapped earlier V3 batches. Finalization exited 1 and wrote no accepted manifest. The matching n-grams came from `integrated_v3wave2_r1` and `integrated_v3gen_only`; this was not waived. The scan now parses JSON state/instruction fields and binds every reference hash.

The next plan therefore excludes all source records in 5,160 prior prompts and refuses pool wrapping. Expanded Unicode ranges and a recorded zone-year field increase deterministic source capacity. Increment 1 has 162 prompts (Choice 90, Noul 36, Score 36), `nemochonk-flash` generation with explicit `reasoning_effort=high`, and `ergo`/`nemochonk-nano` solvers. Its fresh pools are Unicode 1,722 and zone 312 after exclusions; pool reuse is zero. Plan prompt-ID sha256 is `ff9b0059ed18931e25ee06bc2bd494171f239ebabc9b420e5764d540909091de`.

The first increment launch refused an old decision JSON before making calls. The refreshed owner-decision JSON sha256 is `383964cc05bf26d57206294c547e7e852fc0105cc8465fbc7c164698304feb9a`. Actual increment generation and finalization results remain separate artifacts; no valid-row total is inferred from prompts or gold-verified calls.

R5 protection uses the exact clean corpus and full/task-scoped plan hashes. All seven checked files matched their committed manifests before staging. Role files were copied read-only into the run’s protected-reference directory; no R5 role or plan was changed.
