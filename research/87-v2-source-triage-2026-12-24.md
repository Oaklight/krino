# 87 — Canonical V2 source triage and internal-research lane (2026-12-24)

Scope: all 234,285 rows in the pinned Canonical V2 corpus. The Canonical V2 leakage gate remains **FAIL (unchanged)**. This triage reuses `clean_salvage/run1/ledger.jsonl` and the existing S2R4/S4R5 audit references; it does not rerun the expensive full near-duplicate audit.

## Result

| class | rows | meaning |
|---|---:|---|
| clean | 8,759 | internal-research salvage only; owner generator-terms authorization recorded separately from provider licence |
| rederive | 9,505 | 9,501 APIGen invalid-label rows plus 4 authored144 invalid-label rows; not admitted |
| quarantine | 216,021 | benchmark family, protected overlap, restrictive/unresolved licence, invalid/duplicate/unknown lineage, or unclassified |

The 8,907 rows historically blocked only by `_generator_terms` reconcile as 8,759 clean internal-research rows plus 148 `typed_decisions` rows that hit the current `TypedDecisions` benchmark family and stay quarantined. Benchmark isolation was not relaxed.

Under recipe v3.3, the remaining pending groups were reclassified by current benchmark lineage: `code_review` → CodeSearchNet, `numerical_reasoning` → DROP, `long_document` → QuALITY, `2wiki_long_choice` → 2Wiki, and `typed_decisions` → TypedDecisions. These are quarantine, not clean.

The clean subset has 0 exact content hashes in two splits and 0 cluster-disjoint violations. Near-duplicate evidence is reused from the existing ledger and S2R4/S4R5 audits. Public release is **not cleared**. No V2 row is imported into the public seed registry.

Machine-readable aggregate: `results/v3_production/v2_source_triage_summary.json`. Artifact hashes are recorded there; row-level artifacts remain operator-local. After in-house review, the tool now enforces known-source/domain allowlists, authorization scope/model checks, strict completion markers, hash-bound artifact reuse, predecessor admission binding, and required audit validation. The hardened rerun kept the same class counts and corrected the missing `label_model` lineage count to 185,168.
