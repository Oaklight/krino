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

Choice prompts include matched K=4, K=8, and K=32 cells. Schema verification requires the requested keys, program evaluation still determines gold, exactly one option must match, and option positions are balanced programmatically after admission and quota truncation. Same-model solving is an explicit pilot constraint, not a claim of solver independence; later increments should use a different confirmed ALCF solver where the routing evidence supports it.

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

## Independent review correction and gate semantics

The first independent code review found ten issues. Commit `adf5469a` fixes the run-parser attribute error, normalizes two-model routing while preserving the verified-quality threshold, binds ledger replay to a request fingerprint, detects source-record identity reuse, requires exact relative-path hash-manifest entries, applies admission before quota selection, supports both parent-manifest hash layouts, propagates high effort to repair calls, reports Noul shortfalls instead of majority-class filling, and removes internal host/process identifiers from this public note.

The first wave2 child gate attempt incorrectly deduplicated each protected reference pool separately and failed 33 reference-reference exact pairs. Reusing the established driver’s shared external-pool deduplication produced PASS on all seven checks for the same 876 child rows, report sha256 `fae18f6c666dda044123ae357166c238146af85c56b446ee886587f6fe0a160d`, with zero protected-item hits. This is leakage evidence only, not registry acceptance or redistribution clearance.

Increment 1 generated 162/162 prompts with 126 gold-verified items and 339/339 successful calls. Its first finalization rejected all 102 candidates under a new any-8-word scan. Investigation showed the matches were fixed Unicode rendering phrases shared with earlier V3 rows, not reused source-record IDs. That scan is retained as a diagnostic, not used as the acceptance rule. Finalization now applies the established exact/near state comparisons and full-item protected hashes, and fails closed if those checks cannot run. This screens textual overlap, not memorization, and requires the training cluster ID rather than substituting a row ID. The any-8-word template scan is emitted only as `non_gating_template_ngram_diagnostic`. No increment-1 row is claimed as valid or accepted.

Verification after the review fixes: local full suite 2,903 passed, 69 skipped; exact PR head `adf5469a` on Python 3.10 passed 181 focused tests. Current CI and independent reviewer status are tracked on PR #441, not inferred from the earlier head.

## Second independent review corrections

Milo and Clementine reviewed `adf5469a`; neither gave merge sign-off. Their concerns are addressed in the following uncommitted-at-review-time changes: post-quota per-K position balancing, explicit non-gating diagnostic naming, gate scope and cluster documentation, gateway evidence carried from run into finalize, an independent canonical owner-decision pin (`81780e46445204d9105402d4800674d9dcf07b3ae98deeab1c144dcb0da1ce06`), separate cross-pool exact violations from within-pool duplicate diagnostics, Unicode notice verification before attachment, and explicit `accepted:false` plus acceptance scope in finalize manifests. Within-pool exact duplicates are reported separately and do not count as protected intrusion; cross-pool exact pairs, near duplicates, and protected-item hits still fail.

The earlier `adf5469a` CI run passed all lanes. Corrections through `52cd3251` required a new head, CI, and renewed independent review; no approval is inferred from earlier heads.

## Third review and integration hardening

Clementine approved `e6680dd2`; that approval applies only to that head. A subsequent automated review found nine additional issues. The current changes create the output directory before writing run evidence, validate generation request fingerprints during finalize and ledger merge, canonicalize legacy zone identity with a default year, deduplicate Unicode codepoints, pin the Unicode notice file hash, preserve admission metadata through integration, retain candidate within-pool exact duplicates as violations, require run evidence with matching decision/gateway/prompt/ledger hashes, normalize reordered choice options, and normalize rounded routing weights with exact assignment-length checks. The generated-row cluster-ID defect found during hosted review is fixed by computing `VG.cluster_id` from the complete row.

Latest local full suite before the final dead-code cleanup: 2,912 passed, 69 skipped. Focused suite after cleanup: 138 passed. These changes require a new CI run and new independent approvals; the earlier approval is not transferred.

## Inkling-2-small actual probe and final fingerprint correction

The owner asked for an actual Rosetta generation probe before restoring `inkling-2-small`. The ID was already present in both generator allowlists; the disabled ID is the distinct `inkling`, which remains disabled. Four real JSON-task calls to `inkling-2-small` all returned the exact expected `{"answer":"UTC+01:00"}` object. There were zero HTTP errors and zero retries. Latency p50 was 0.759 s, range 0.591–1.224 s; elapsed wall time for the four-call bounded probe was 2.028 s. A separate four-call transport probe also had zero errors/retries, latency 0.837–1.059 s, but empty content and is not used as the usability evidence. Artifact SHA-256 values are `da7408af9bc3cbbccc914030099ed5105ef7aebdc03736e90035b89e5ca521fd` for the JSON probe and `3506d41a81658c0d38e7425213ec49dc41d63ea416c0e95e0c222b95d4b66495` for the transport probe. These are small availability probes, not a quality bakeoff or a capacity measurement; existing bakeoff routing weights are unchanged. Probe artifacts remain operator-local and have not been independently audited; only their measured values and hashes are recorded here.

The latest hosted approval at `41ff6f76` identified that repair/solve fingerprint validation was still only documentary. Commit `52cd3251` recomputes generation, repair, and solve fingerprints and includes solve metadata in the fingerprint payload. A subsequent correction also binds model and phase. Focused result after that correction: 138 passed. It requires a new commit, CI run, and approvals; the approval at `41ff6f76` does not cover it.

## Production run and substantive gate correction

The reviewed 60-prompt production run completed on the designated CPU host with 60/60 prompts done, zero failed prompts, 49 gold-verified items, and 129 unique successful ledger records in 159.4 s. Generation used `nemochonk-flash` and `inkling-2-small`, with `ergo` and `nemochonk-nano` as solvers. `inkling-2-small` had 40/40 successful calls and no errors. `ergo` had ten HTTP 503 responses, all retried, with no breaker trip; it finished with 27 successful calls. Final ledger SHA-256 is `a4a3bfbcfb392cf475628d85fff5b600700e6c79e4fd71771db88afe45ac369a`.

The first finalization checked 36 candidates against 298,449 corpus rows and rejected zero corpus duplicates. It then failed because the protected gate counted 114,760 reference-only exact duplicates as candidate violations. The in-house reviewer reproduced the same defect with a clean candidate and a duplicate-only reference file. The targeted correction separates candidate within-pool exact duplicates from reference-only diagnostics; cross-pool exact overlap, near duplicates, and protected-item hits remain hard failures. Regression coverage includes a clean candidate with duplicate-only references, a true candidate/reference overlap, and a candidate within-pool duplicate. Full local suite after the correction: 2,915 passed, 69 skipped; focused suite: 196 passed. Corrected finalization completed with exit code 0 on the unchanged ledger. It produced 36 gated candidate rows (Choice 20, Noul 12, Score 4) and rejected 24 by quality gates. Corpus dedup checked 298,449 rows with zero rejections. The protected gate reported zero cross-pool exact overlap, zero candidate within-pool duplicates, zero near duplicates, and zero protected-item hits; 114,760 reference-only duplicates remain a separate diagnostic. Rows SHA-256 is `566a66296750bd13c798790ab87d9f81b816a6c9e2c11ce2c9ab4be35b6695b6`; manifest SHA-256 is `5f243214b03ec077e8be1841e82c11836be58ceb2ba3168b0d3e59642f7eac65`. The manifest remains `accepted: false`: these are gated candidates, not registry admission or redistribution. CI on targeted-fix head `46067e18` is fully green.
