# 85 — Eligible-only V3 production pilot: blockers and real-workload accounting (2026-12-22)

Status: **no eligible-only production pilot is permitted, so generation was not run** (`阻塞`). The task was to identify independently licensed V3 sources and generation authorization, run a small bounded eligible-only pilot on the CPU host if permitted, and measure real workload throughput/errors; otherwise document exact actionable blockers. This note records the blockers and a read-only per-domain measurement of the existing wave2 ledgers. No new prompt, no new generation call, no pending V2 promotion, no registry action, no GPU work. Clean V2 salvage remains eligible 0, pending 16,693, `accepted: false`; V2 FAIL and its pin are unchanged.

The registry session independently checked the catalog and evidence and confirmed: no clearance exists for generator output terms, for the Arch package metadata, or for a ready non-LLM eligible source. `data/v3/example/catalog.example.json` is explicitly illustrative; `data/intake/source_inventory.json` is benchmark screening, not an acquisition catalog with cleared raw sources.

## Two separate gates

A V3 generated row needs both source-side and generation-side clearance. The existing evidence separates them:

- `data/generator_allowlist.py` and `data/v3/generators.py` are an owner model allowlist: which model IDs may produce V3 questions. They say nothing about ownership or permitted use of the outputs.
- `data/intake/research_use_tiers.json` classifies generator-provider terms as `d_provider_terms_owner_decision`; the owner has not decided whether an independent non-commercial decision model is "competing" under the Anthropic/OpenAI/Google clauses.
- `data/v3/evidence/wave2_source_provenance.json` records source licences and generator identity separately, and `research/83` states that gateway identity is not terms.

The approved free rotation is therefore authorized for generation experiments, but not for eligible/admitted production rows. No committed owner decision changes this.

## Source-side verdicts (existing evidence)

| source | verdict | consequence |
|---|---|---|
| `zone` | `permissive_public_domain` | IANA tz code and data are public domain (licence sha256 `0613408568889f5739e5ae252b722a2659c02002839ad970a63dc5e9174b27cf`). Source-side cleared. |
| `unicode` | `permissive_with_notice` | Unicode licence permits use and redistribution with the copyright and permission notice carried in copies or associated documentation (licence sha256 `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96`). Source-side cleared with a release-time obligation. |
| `pkg` | `unresolved` | Arch package pages carry per-package licence tags, but no collection-level licence for the repository metadata was found. The tag governs the package, not the metadata excerpt. |

`zone` and `unicode` do not yield eligible generated rows today: the question text is written by the approved generator rotation, whose output terms are unresolved. Source clearance alone does not make a generated row eligible.

## Exact actionable blockers

1. **Generator output terms (blocks all generated rows).** Owner decision needed on whether a released Krino research model "competes" under Anthropic Commercial Terms D.4, OpenAI's output clause, and the Gemini API clause, and on which provider agreement applies through the gateway. Evidence and quoted clauses: `data/intake/research_use_tiers.json` and `research/79`. The gateway `/v1/models` endpoint provides identity only and cannot clear this (`results/v3_production/wave2/gateway_models.json`). Action: record an owner decision or provider evidence; then re-run `data.v3.migrate_v2` and the V3 staging policy with that verdict. Do not set `_generator_terms` to permissive by assumption.
2. **Arch repository metadata collection licence (blocks `pkg`).** Per-package tags are in every row, but the fetched Arch legal pages give no collection-level licence for the metadata. Action: obtain an explicit collection/metadata licence from Arch or replace `pkg` with a source whose terms cover the excerpt. This is the largest wave2 block: 137 of 645 selected rows and 835 of 1,675 integrated train rows.
3. **Unicode notice at release (does not block generation, blocks release without the notice).** Action: carry the Unicode copyright and permission notice in any released rows or associated documentation. The text is in the licence evidence above.
4. **No cleared non-LLM source for an eligible-only pilot.** `zone` and `unicode` are licensed sources, but the current pipeline turns them into questions with the LLM rotation. The intake catalog has no acquired, screened, independently licensed operational/API/documentation source with program-computed gold that could bypass generation. Action: acquire and screen one such source through `data/intake` (benchmark family null, licence verdict permissive, provenance and lineage recorded), then run a pilot that does not use the generator rotation.

Until one of these clears, the eligible-only pilot has zero eligible sources, not a smaller prompt count. Running it would produce more `accepted: false` rows with the same unresolved terms, so no generation was run.

## Real workload accounting from existing wave2 ledgers

No new generation was needed for a real workload measurement: the wave2 production ledgers remain on the CPU host. `data/v3/evidence/forensics/wave2_workload.py` joined all 5,173 ledger records (gen 2,400, repair 816, solve 1,957) to the 2,400 prompts and attributed every record to its source domain. It recomputes attempts, errors, latency and tokens by domain and phase. Output: `results/v3_production/wave2/domain_workload.json` (sha256 `c11edd5909af0415c59af4f22fd0766ceea330559a287d9762b2f5762b667186`). The analyzer and its offline tests are in this branch.

Overall it reproduces the committed wave2 summary exactly: 5,173 logical calls, 5,200 HTTP attempts, 27 errors (0.52%), 859.3 s max shard elapsed, 6.051 HTTP attempts/s. The 27 errors are 15×502, 4×429, 4×500 and 4×503; every one was retried. The artifact records `logical_ok: 5,173` and `logical_failed: 0`; the per-attempt 200 detail is in the host-side ledgers, of which `domain_workload.json` is the aggregate evidence. Per-domain rates below are shares of the shared 8-shard wall clock, not standalone domain rates.

| domain | prompts | logical calls | HTTP attempts | HTTP errors (rate) | attempts/s share | completion tokens | gen latency p50 / p95 (s) |
|---|---:|---:|---:|---|---:|---:|---:|
| pkg | 1,320 | 2,885 | 2,904 | 19 (0.65%) | 3.379 | 4,501,452 | 10.72 / 31.09 |
| unicode | 960 | 2,036 | 2,044 | 8 (0.39%) | 2.379 | 2,386,320 | 7.74 / 26.77 |
| zone | 120 | 252 | 252 | 0 (0%) | 0.293 | 286,004 | 6.20 / 24.87 |
| all (generation phase) | 2,400 | 5,173 | 5,200 | 27 (0.52%) | 6.051 | 7,173,776 | 9.41 / 29.22 |

Phase detail: generation is the slowest and noisiest phase. `pkg` gen 1,320 calls, 15 errors (13×502, 2×503), p50 10.72 s; `unicode` gen 960 calls, 4 errors (1×429, 2×500, 1×502), p50 7.74 s; `zone` gen 120 calls, 0 errors, p50 6.20 s. Solve calls are short (p50 1.17–2.31 s). Repair calls are similar in latency to generation.

This is the real production mix (3,000-token generation/repair calls, 1,500-token solve calls), so it is the production-workload reference next to the short-probe transport rates in `research/84`. It does not change any licence or admission state: the rows these calls produced remain `accepted: false`.

## What would change the answer

- An owner decision or provider evidence on the output-terms question (blocker 1), recorded in the verdict file and a new recipe version if the policy changes.
- An Arch collection-level metadata licence (blocker 2), or removal of `pkg` from the plan.
- A non-LLM, independently licensed, intake-screened source with program-checkable labels (blocker 4). With any one of these, a bounded pilot can be scoped to the cleared source only and measured with the same per-domain accounting.
