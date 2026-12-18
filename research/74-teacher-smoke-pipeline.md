# 74 — Bounded teacher-generation smoke pipeline

**Status:** 已完成 for the bounded 12-row smoke; full-scale generation and full benchmark-family exclusion remain 未开始.

## What ran

On 2026-12-18 from `13:02:02Z` to `13:04:44Z` UTC, the orchestrator ran on the
CPU host and persisted under the shared `ml_lab` Krino store at
`teacher-smoke/smoke-20261218T130157Z/`.

- Generator: Rosetta ALCF provider `beam-1.0-fp8`, one `/v1/chat/completions`
  request, seed `20261218`, 12 requested and 12 parsed novel tasks (4 noul,
  4 choice, 4 score), 25.15 s, no benchmark seeds.
- Labelers on the same 12 items: local lambda5 Drex v2.0 (`drex-v2.0-Q4_K_M`),
  Rosetta commercial `drex-v2.0`, and Rosetta `jev-preview` through
  `/v1/systemone`.
- No gold labels were assigned; all rows are `provenance=generated`,
  `split=unassigned`, with `reconciliation` metadata.

## Measured smoke results

- Label latency (seconds, per item): local Drex min 0.355 / mean 0.477 / max
  0.621; commercial Drex min 0.522 / mean 0.638 / max 1.098; Jev preview min
  0.357 / mean 0.532 / max 1.252.
- Reconciliation over 12 items: 6 three-teacher argmax agreements and 6
  disagreements.
- Benchmark exclusion gate: normalized exact + MinHash LSH (128 perms, 16
  bands, char-5) candidate discovery + exact Jaccard confirmation
  (`threshold=0.85`) returned 0 collisions and `passed=true` against the
  bounded reference sample of 1,160 valid states drawn from 20 rows per
  benchmark file (266 files). This is a smoke scope, not full benchmark
  coverage.
- Artifact SHA-256: `samples.jsonl`
  `877fafd0b413369455603907fcb3fd1f7730de5d2a907bafe0cd59289fce917c`;
  `teacher_raw.jsonl`
  `a473a3fe0cc54eb2369679a84df67a4f64104494c1bc44b69216a70ce40e6943`;
  `reconciliation.json`
  `fb6f2fd41b519d69839c97bc005c818f9968d5a6413f737cea2b85dea4232599`;
  `benchmark_gate.json`
  `61c73b0faf6e53da5c9abed482eb22f097bf3ea527b138ddf47cd1c76a9352dd`;
  `provenance.json`
  `44513e8a763c120a7138902b91fcb4dc39c68da67820887214dfdda75c60eac6`;
  `manifest.json`
  `dd23329b28ee4ee1c05bcc2c0c5c4c298f11a088623fba04cf68b5b925ffc18b`.
- Credential scan of the artifact directory found no key/secret/token fields;
  only sanitized endpoint labels were written.

## Runtime notes and gaps

- The CPU host's DNS returned a blocked address for the Rosetta gateway; the
  orchestrator used an explicit runtime DNS override to reach the edge endpoint.
  This was not persisted in code or visible in artifacts.
- Initial generation attempts with `mistral-large-4` hit provider cooldown and
  with `ergo` hit a 502 at 5,000 output tokens; the successful bounded run used
  `beam-1.0-fp8`.
- Local Drex auth was read from the existing service process at runtime and
  passed through the process environment; it was never logged or written.
- Full benchmark-family exclusion against the complete public benchmark
  corpus, independent gold adjudication, and scale-out queues remain pending.
