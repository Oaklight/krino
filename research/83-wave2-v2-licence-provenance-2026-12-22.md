# 83 — Licence and provenance investigation for wave2 and V2 salvage (2026-12-22)

Status: bounded CPU-only investigation; `accepted: false` everywhere. No generation was run for this note. The only gateway call was a read-only `GET /v1/models`.

## Gateway identity evidence (not terms)

A read-only listing (`data/v3/evidence/forensics/gateway_models.py`, output `results/v3_production/wave2/gateway_models.json` (filtered to the six owner-approved ids; the full listing had 50 models and other routing/account labels are omitted for public-repo hygiene), sha256 `742724ad633cd179911f93d368c59ab9aea8613f193107f136c0073180cd696f`) reports 50 models. For the five generators used in wave2:

| model | gateway `owned_by` | role |
|---|---|---|
| inkling-2-small | alcf-minerva | generator |
| ergo | alcf-minerva | generator |
| nemochonk-flash | alcf-minerva | generator |
| nemochonk-nano | alcf-minerva | generator |
| muse-spark-open | alcf-tara | approved, but below the routing gate for every task; not used in wave2 |

`inkling` is also `alcf-tara`; it is disabled after HTTP 521 and was not used. This identifies the serving endpoints, not the model developers or output terms. The endpoint's evidence limits are recorded in the JSON: it has no licence, price, free flag or provider-ownership semantics. No GPT-family or Qwen3.8 model was called; the allowlist was enforced on every request.

## Source evidence

`data/v3/evidence/wave2_source_provenance.json` (sha256 `055eee73f38732afcccd34a126fb56a9908855074b4a1bde56523920c3da8f8c`) binds source facts to wave2 rows. Counts: wave2 selected 645 (pkg 137, unicode 452, zone 56); the integrated V3-only batch is 1,675 train and 68 dev (1,743 rows). No V2 row is in it.

- `zone`: IANA tz database is public domain (LICENSE sha256 `0613408568889f5739e5ae252b722a2659c02002839ad970a63dc5e9174b27cf`: "Unless specified below, all files in the tz code and data ... are in the public domain"). This covers the offsets used in the prompts. Verdict: permissive public domain, no attribution requirement.
- `unicode`: Unicode data files require the copyright and permission notice to travel with copies or appear in associated documentation (licence sha256 `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96`). Verdict: permissive with notice; any release must carry it.
- `pkg`: Arch package pages carry per-package licence tags (for example pacman GPL-2.0-or-later, page sha256 `02fd327ba8d4390caa0b3be0abdce7936c1b7dbad1f42eb654d7362e83c02b0b`). Each wave2 row records that package's tag, but the package licence governs the package, not Arch's repository metadata as a collection. The fetched Arch legal pages give no collection-level licence for the metadata. Verdict: **unresolved**. This is the largest source in the batch by rows, so it blocks promotion.

Generator output terms stay unresolved. The gateway IDs map to serving endpoints, not the model authors. Provider terms are quoted in `data/intake/research_use_tiers.json` and research/79: Anthropic's "competing AI models" clause, OpenAI's "compete with OpenAI" clause, and Gemini API's "develop models that compete with the Services" clause. None is a blanket training ban and none grants permission either. Whether an independent non-commercial classifier competes is an owner decision. `tests/test_wave2_source_provenance.py` binds the counts to the batch and final manifests and fails if the package verdict is promoted to permissive.

## V2 salvage evidence (unchanged policy result)

- Clean migration (no `--assume-generator-terms`): eligible 0, pending 16,693, `batch_written: false`, `accepted: false`. Every row is ledgered with its reason.
- The provisional run's 8,907 "eligible" rows are all `eligible_pending_license / license_unresolved:_generator_terms` under the clean policy. The other 7,786 pending rows are unchanged, and no non-eligible row changes state or reason. Evidence: `results/v3_production/clean_salvage_audit_manifest.json` (sha256 `166db029bcd45ef0608e157cd20fcbef83a75c93609d96ad6b3582ee8728e5bc`).
- The registry audit independently passes 44 checks, 0 FAIL on S2R4/S4R5. That verifies integrity, not admission. `results/v3_production/registry_verify_all.out` (sha256 `42a42f19d362d25602f379c858b3bbc1bf8cbd87ee7d945ddc93f0555502debb`).

## Throughput and error accounting (wave2, measured from shard status files)

2,400 prompts, 5,200 requests, 859.3 s max shard elapsed, 6.051 req/s overall (5,200/859.3; sum of shard rates 6.694). 27 request errors = 0.52% of requests, all retried, 0 prompt failures, 0 circuit-breaker trips. Per model: `inkling-2-small` 1,456 ok / 0 errors, `ergo` 1,438 / 20, `nemochonk-flash` 1,269 / 7, `nemochonk-nano` 1,010 / 0. The error rate is request-level (retries are separate HTTP attempts), not a quality score. Earlier wave1 ledger rates (`results/v3_scale/ledger_summary.json`) are from a different pipeline and are not mixed into this accounting.

## Promotion decision

No promotion. `integrated_v3wave2_r1` remains `accepted: false` despite the independent leakage PASS (report `7af25318f352ade6c405788503dedfff87f3e2a5c87b42cea41b6aba632949f9`, item audit 0 hits over 1,743 rows) because the pkg metadata licence is unresolved and the generator output terms are unconfirmed. A new generation wave is not justified until those two items clear. Clearing generator output terms alone does not clear the sources: the Unicode notice obligation applies to the unicode source at release, and the Arch package metadata licence is the largest row block (137 of 645 selected; 835 of 1,675 integrated train rows). These are separate release-time blockers, not waived by `accepted: false`.
