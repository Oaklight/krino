#!/usr/bin/env python3
"""Build the benchmark-family provenance denylist manifest from an audit.

Reads the frozen canonical corpus read-only, classifies every row with the
reusable :mod:`data.family_denylist` rules, and writes the deterministic
manifest plus its sibling ``.sha256`` pin.  The manifest is the source of truth
used by clean-corpus builders, plan builders, and the nested sample ladder.

All full-corpus work is chunked across bounded worker processes; the merge is
deterministic (sums over sorted chunk results).  No raw corpus rows are copied
into the manifest: only counts, hashes, family/source maps, and lineage notes.

Usage:
    python scripts/build_family_denylist.py \
        --corpus /path/to/krino-canonical-234285.jsonl \
        --out data/benchmark_family_denylist.json \
        --workers 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.family_denylist import (  # noqa: E402
    ALLOWED,
    DENIED,
    SCHEMA,
    UNKNOWN,
    classify_record,
    load_manifest,
)

# Synthetic domains seeded from a benchmark loader; each inherits that family.
SEEDED_DOMAINS: dict[str, str] = {
    "medical_triage": "mednli",
    "legal_judgment": "contractnli",
    "code_review": "codesearchnet",
    "financial_analysis": "tabfact",
    "scientific_reasoning": "arc",
    "content_analysis": "fever",
    "academic_reasoning": "mmlu",
    "commonsense_decision": "commonsenseqa",
    "logical_inference": "logiqa",
    "adversarial_inference": "anli",
    "passage_decision": "boolq",
    "long_document": "quality",
    "multi_hop_reasoning": "hotpotqa",
    "numerical_reasoning": "drop",
}

# Pure-generation synthetic domains: ``seed_source is None`` in
# data/synthetic_templates.py; no benchmark state enters the generation prompt.
PURE_DOMAINS: tuple[str, ...] = (
    "education_assessment",
    "game_strategy",
    "multi_agent_coordination",
    "navigation_planning",
    "product_categorization",
    "resource_management",
    "safety_moderation",
    "sequential_action",
    "spatial_reasoning",
)

# Source -> family.  Every benchmark loader in data/pipeline.py and every
# derived/repurposed source is listed so unknown sources fail closed.
SOURCE_FAMILY: dict[str, str] = {
    "2wiki_long_choice": "2wiki",
    "agnews": "agnews",
    "anli": "anli",
    "apigen_policy_compliance": "apigen",
    "apigen_tool_action": "apigen",
    "apigen_tool_argument": "apigen",
    "apigen_tool_choice": "apigen",
    "apigen_tool_next_action": "apigen",
    "arc": "arc",
    "authored_holdout": "authored_holdout",
    "banking77": "banking77",
    "boolq": "boolq",
    "codesearchnet": "codesearchnet",
    "commonsenseqa": "commonsenseqa",
    "contractnli": "contractnli",
    "drop": "drop",
    "fever": "fever",
    "helpsteer": "helpsteer",
    "hellaswag": "hellaswag",
    "hotpotqa_long_choice": "hotpotqa",
    "jevbench": "jevbench",
    "logiqa": "logiqa",
    "longbench_long_choice": "longbench",
    "mednli": "mednli",
    "mmlu": "mmlu",
    "mmlu_pro_short_reasoning_choice": "mmlu_pro",
    "mnli": "mnli",
    "multirc": "multirc",
    "musique_long_choice": "musique",
    "openjev_authored144": "openjev_authored144",
    "piqa": "piqa",
    "quality": "quality",
    "race": "race",
    "race_short_passage_choice": "race",
    "sst2": "sst2",
    "sst5": "sst5",
    "stsb": "stsb",
    "swag": "swag",
    "synthetic": "__synthetic__",
    "tabfact": "tabfact",
    "twowiki_long_choice": "2wiki",
    "typed_decisions": "typed_decisions",
    "ultrafeedback": "ultrafeedback",
    "winogrande": "winogrande",
    "wmt_da": "wmt_da",
    "yelp": "yelp",
}

# Long-context files share one source name but keep the donor dataset in the id
# prefix; both prefixes are denied families.
SOURCE_PREFIX_FAMILY: dict[str, dict[str, str]] = {
    "hotpotqa_long_choice": {"hotpotqa": "hotpotqa", "musique": "musique"},
}

# Family -> licence group in data/licence_manifest.json (when present).
FAMILY_LICENCE_GROUP: dict[str, str] = {
    "mmlu_pro": "mmlu_pro",
    "openjev_authored144": "openjev_authored144",
    "typed_decisions": "typed_decisions",
    "project_synthetic": "project",
}

BENCHMARK_FAMILIES: tuple[str, ...] = tuple(
    sorted(
        {family for family in SOURCE_FAMILY.values() if family != "__synthetic__"}
        | set(SEEDED_DOMAINS.values())
        | {"constructed_abstention", "execution_or_teacher_label"}
    )
)

FAMILY_EVIDENCE: dict[str, list[str]] = {
    "mmlu": [
        "data/pipeline.py:load_mmlu",
        "research/30-canonical-source-licences.md",
        "research/54-dataset-inventory.md",
    ],
    "mmlu_pro": [
        "data/long_context_choice.py (mmlu_pro adapter)",
        "research/30-canonical-source-licences.md",
        "research/54-dataset-inventory.md",
    ],
    "arc": [
        "data/pipeline.py:load_arc",
        "research/30-canonical-source-licences.md",
        "research/48-near-duplicate-remediation.md",
    ],
    "hellaswag": [
        "data/pipeline.py:load_hellaswag",
        "research/30-canonical-source-licences.md",
        "research/16-corpus-leakage-audit.md",
    ],
    "piqa": [
        "data/pipeline.py:load_piqa",
        "research/30-canonical-source-licences.md",
        "research/16-corpus-leakage-audit.md",
    ],
    "typed_decisions": [
        "data/pipeline.py:load_typed_decisions (LocalLLaMA community benchmark)",
        "research/30-canonical-source-licences.md",
        "research/55-dataset-lineage-reconstruction.md",
    ],
    "apigen": [
        "data/tool_call_choice.py (APIGen-MT-5k tool-call dataset)",
        "research/30-canonical-source-licences.md",
        "research/55-dataset-lineage-reconstruction.md",
    ],
    "openjev_authored144": [
        "data/benchmarks/openjev/authored144.jsonl",
        "research/30-canonical-source-licences.md",
        "research/55-dataset-lineage-reconstruction.md",
    ],
    "jevbench": [
        "data/benchmarks/jevbench/*.jsonl",
        "research/13-jevbench-public.md",
        "research/54-dataset-inventory.md",
    ],
    "authored_holdout": [
        "scripts/build_authored_holdout.py",
        "research/54-dataset-inventory.md",
        "research/67-coverage-gaps.md",
    ],
    "constructed_abstention": [
        "model/scripts/build_abstention_sets.py",
        "research/30-canonical-source-licences.md",
        "research/55-dataset-lineage-reconstruction.md",
    ],
    "execution_or_teacher_label": [
        "data/provenance.py",
        "research/30-canonical-source-licences.md",
        "research/55-dataset-lineage-reconstruction.md",
    ],
}

DEFAULT_EVIDENCE = [
    "data/pipeline.py",
    "research/30-canonical-source-licences.md",
    "research/54-dataset-inventory.md",
    "research/55-dataset-lineage-reconstruction.md",
]

AUDIT_METADATA: dict[str, Any] = {
    "canonical_v2": {
        "name": "krino-canonical-234285.jsonl",
        "sha256": "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5",
        "bytes": 520309688,
        "rows": 234285,
        "ids_sha256": "85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2",
    },
    "canonical_v1": {
        "name": "krino-canonical-243366.jsonl",
        "sha256": "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6",
    },
    "related_notes": [
        "research/16-corpus-leakage-audit.md",
        "research/48-near-duplicate-remediation.md",
        "research/54-dataset-inventory.md",
        "research/55-dataset-lineage-reconstruction.md",
        "research/64-decision-model-landscape-2026-12.md",
        "research/66-canonical-freeze-and-data-governance.md",
    ],
}

_MANIFEST: dict[str, Any] | None = None


def _init_worker(manifest: dict[str, Any] | None) -> None:
    global _MANIFEST
    _MANIFEST = manifest


def _chunks(path: Path, workers: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return []
    bounds = [0]
    with path.open("rb") as handle:
        for index in range(1, workers):
            target = size * index // workers
            handle.seek(target)
            if target > 0:
                handle.readline()
            pos = handle.tell()
            if bounds[-1] < pos < size:
                bounds.append(pos)
    bounds.append(size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _audit_chunk(args: tuple[str, int, int, bool]) -> dict[str, Any]:
    path_str, start, end, collect_ids = args
    manifest = _MANIFEST
    assert manifest is not None
    counters: dict[str, Counter[str]] = {
        "status": Counter(),
        "family": Counter(),
        "source": Counter(),
        "type": Counter(),
        "split": Counter(),
        "provenance": Counter(),
        "label_kind": Counter(),
        "reason": Counter(),
        "domain": Counter(),
        "disposition_domain": Counter(),
        "teacher_source": Counter(),
        "teacher_disposition": Counter(),
    }
    rows = 0
    teacher_rows = 0
    answerable_false = 0
    unknown_samples: list[dict[str, str]] = []
    ids: list[str] = []
    with Path(path_str).open("rb") as handle:
        handle.seek(start)
        while handle.tell() < end:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            record = json.loads(line.decode("utf-8"))
            decision = classify_record(record, manifest)
            rows += 1
            counters["status"][decision.status] += 1
            counters["family"][decision.family] += 1
            counters["source"][decision.source] += 1
            question = record.get("question") or {}
            counters["type"][str(question.get("type"))] += 1
            counters["split"][str(record.get("split"))] += 1
            counters["provenance"][str(record.get("provenance"))] += 1
            counters["label_kind"][str(record.get("label_kind"))] += 1
            counters["reason"][decision.reason] += 1
            if decision.domain:
                counters["domain"][decision.domain] += 1
                counters["disposition_domain"][
                    f"{decision.status}:{decision.domain}"
                ] += 1
            if record.get("teacher_probs"):
                teacher_rows += 1
                counters["teacher_source"][decision.source] += 1
                counters["teacher_disposition"][
                    f"{decision.status}:{decision.family}"
                ] += 1
            if record.get("answerable") is False:
                answerable_false += 1
            if collect_ids:
                ids.append(str(record.get("id")))
            if decision.unknown and len(unknown_samples) < 20:
                unknown_samples.append(
                    {
                        "id": str(record.get("id")),
                        "source": decision.source,
                        "reason": decision.reason,
                    }
                )
    return {
        "rows": rows,
        "counters": {key: dict(value) for key, value in counters.items()},
        "teacher_rows": teacher_rows,
        "answerable_false": answerable_false,
        "unknown_samples": unknown_samples,
        "ids": ids,
    }


def _merge(results: list[dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Counter[str]] = {}
    rows = 0
    teacher_rows = 0
    answerable_false = 0
    unknown_samples: list[dict[str, str]] = []
    ids: list[str] = []
    for result in results:
        rows += result["rows"]
        teacher_rows += result["teacher_rows"]
        answerable_false += result["answerable_false"]
        unknown_samples.extend(result["unknown_samples"])
        ids.extend(result["ids"])
        for key, values in result["counters"].items():
            merged.setdefault(key, Counter()).update(values)
    return {
        "rows": rows,
        "counters": {
            key: dict(sorted(value.items())) for key, value in sorted(merged.items())
        },
        "teacher_rows": teacher_rows,
        "answerable_false": answerable_false,
        "unknown_samples": unknown_samples[:20],
        "ids": ids,
    }


def audit_corpus(
    corpus: Path, determine_manifest: dict[str, Any], workers: int
) -> dict[str, Any]:
    """Scan ``corpus`` in bounded chunks and return deterministic counts."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    chunks = _chunks(corpus, workers)
    if not chunks:
        return _merge([])
    payloads = [(str(corpus), start, end, True) for start, end in chunks]
    if workers == 1 or len(chunks) == 1:
        _init_worker(determine_manifest)
        results = [_audit_chunk(payload) for payload in payloads]
    else:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(
            processes=min(workers, len(chunks)),
            initializer=_init_worker,
            initargs=(determine_manifest,),
        ) as pool:
            results = pool.map(_audit_chunk, payloads)
    return _merge(results)


def load_licences() -> dict[str, Any]:
    path = ROOT / "data" / "licence_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def build_manifest(
    corpus: Path, audit: dict[str, Any], *, workers: int, elapsed: float,
    corpus_sha: str,
) -> dict[str, Any]:
    licences = load_licences()
    groups = licences.get("groups", {})
    source_counts = audit["counters"].get("source", {})
    family_counts = audit["counters"].get("family", {})
    status_counts = audit["counters"].get("status", {})

    def licence_for(group: str | None) -> dict[str, Any]:
        entry = groups.get(group) if group else None
        if not isinstance(entry, dict):
            return {
                "verdict": "not_audited",
                "note": "not in data/licence_manifest.json; excluded by benchmark-family mandate",
                "evidence": "research/30-canonical-source-licences.md",
            }
        return {
            "verdict": entry.get("verdict"),
            "note": entry.get("note"),
            "evidence": entry.get("evidence"),
        }

    families: dict[str, Any] = {}
    for family in sorted(set(BENCHMARK_FAMILIES) | {"project_synthetic"}):
        if family == "project_synthetic":
            families[family] = {
                "status": ALLOWED,
                "kind": "project_synthetic",
                "reason": "pure_generation_no_benchmark_seed",
                "canonical_sources": ["synthetic"],
                "synthetic_domains": list(PURE_DOMAINS),
                "audited_v2_rows": family_counts.get(family, 0),
                "licence": licence_for("project"),
                "evidence": [
                    "data/synthetic_templates.py: seed_source is None for these 9 domains",
                    "research/30-canonical-source-licences.md: project row",
                    "research/55-dataset-lineage-reconstruction.md",
                ],
                "uncertainty": (
                    "LLM-generated text has unknown pretraining provenance; "
                    "no benchmark state is seeded into these templates. Kept "
                    "because the policy excludes benchmark families and their "
                    "descendants, not project-authored pure generation."
                ),
            }
            continue
        sources = [
            source for source, mapped in SOURCE_FAMILY.items() if mapped == family
        ]
        domains = sorted(
            domain for domain, seed in SEEDED_DOMAINS.items() if seed == family
        )
        direct_sources = [
            source
            for source in sources
            if source != "synthetic" and source not in SOURCE_PREFIX_FAMILY
        ]
        licence_group = FAMILY_LICENCE_GROUP.get(family, family)
        evidence = FAMILY_EVIDENCE.get(family, DEFAULT_EVIDENCE)
        families[family] = {
            "status": DENIED,
            "kind": (
                "constructed_descendant"
                if family in {"constructed_abstention", "execution_or_teacher_label"}
                else "benchmark_family"
            ),
            "reason": (
                "constructed_from_benchmark_donor_pool"
                if family == "constructed_abstention"
                else "teacher_or_execution_derived"
                if family == "execution_or_teacher_label"
                else "benchmark_family_and_descendants"
            ),
            "canonical_sources": sorted(sources),
            "id_prefix_rules": (SOURCE_PREFIX_FAMILY.get("hotpotqa_long_choice") or {})
            if family in {"hotpotqa", "musique"}
            else {},
            "synthetic_domains": domains,
            "audited_v2_rows": family_counts.get(family, 0),
            "audited_v2_direct_source_rows": sum(
                int(source_counts.get(source, 0)) for source in direct_sources
            ),
            "audited_v2_synthetic_descendant_rows": sum(
                int(audit["counters"].get("domain", {}).get(domain, 0))
                for domain in domains
            ),
            "licence": licence_for(licence_group),
            "evidence": evidence,
        }

    synthetic_domains: dict[str, Any] = {}
    domain_counts = audit["counters"].get("domain", {})
    for domain in sorted(PURE_DOMAINS):
        synthetic_domains[domain] = {
            "family": "project_synthetic",
            "status": ALLOWED,
            "reason": "pure_generation_no_benchmark_seed",
            "seed_source": None,
            "audited_v2_rows": int(domain_counts.get(domain, 0)),
            "evidence": [
                "data/synthetic_templates.py: DOMAIN_TEMPLATES seed_source=None",
                "research/30-canonical-source-licences.md: 9 pure-generation domains",
            ],
        }
    for domain, seed in sorted(SEEDED_DOMAINS.items()):
        synthetic_domains[domain] = {
            "family": seed,
            "status": DENIED,
            "reason": f"seeded_from_benchmark:{seed}",
            "seed_source": seed,
            "audited_v2_rows": int(domain_counts.get(domain, 0)),
            "evidence": [
                "data/synthetic_templates.py: DOMAIN_TEMPLATES seed_source",
                "data/synthetic.py:_load_seed_states",
                "research/30-canonical-source-licences.md: seeded synthetic inherits seed terms",
            ],
        }

    total_rows = audit["rows"]
    assert total_rows == AUDIT_METADATA["canonical_v2"]["rows"], (
        f"canonical v2 row count changed: {total_rows}"
    )
    assert int(status_counts.get(UNKNOWN, 0)) == 0, (
        f"unknown provenance rows in v2: {audit['unknown_samples']}"
    )
    assert corpus_sha == AUDIT_METADATA["canonical_v2"]["sha256"], (
        f"input sha256 {corpus_sha} differs from frozen canonical v2"
    )
    ids = sorted(audit["ids"])
    ids_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    assert len(ids) == total_rows
    # v1/v2 kept-id hash is the portable identity recorded in research/48 and
    # data/canonical.freeze.json; recomputing it proves this audit read the
    # authoritative artifact.
    assert ids_sha == AUDIT_METADATA["canonical_v2"]["ids_sha256"], (
        f"kept ids hash {ids_sha} differs from authoritative v2 identity"
    )

    by_disposition = {
        "allowed": int(status_counts.get(ALLOWED, 0)),
        "denied": int(status_counts.get(DENIED, 0)),
        "unknown": int(status_counts.get(UNKNOWN, 0)),
    }
    return {
        "schema": SCHEMA,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": {
            "id": "benchmark-family-exclusion",
            "date": "2026-12-18",
            "summary": (
                "Exclude entire benchmark families from future training: all "
                "benchmark loader sources, all repurposed choice/noul/score "
                "benchmark datasets, and their seeded-synthetic, teacher, "
                "abstention, and execution descendants. Exclusion is by "
                "provenance family, not near-duplicate similarity to held-out rows."
            ),
            "fail_closed": True,
            "allowed_only_explicit": True,
            "no_production_bypass": True,
            "preserve_v2": True,
        },
        "audited_artifact": {
            "name": AUDIT_METADATA["canonical_v2"]["name"],
            "sha256": corpus_sha,
            "bytes": AUDIT_METADATA["canonical_v2"]["bytes"],
            "rows": total_rows,
            "ids_sha256": ids_sha,
            "audit_workers": workers,
            "audit_elapsed_seconds": round(elapsed, 3),
            "by_disposition": by_disposition,
            "by_source": audit["counters"].get("source", {}),
            "by_family": audit["counters"].get("family", {}),
            "by_reason": audit["counters"].get("reason", {}),
            "by_type": audit["counters"].get("type", {}),
            "by_split": audit["counters"].get("split", {}),
            "by_provenance": audit["counters"].get("provenance", {}),
            "by_label_kind": audit["counters"].get("label_kind", {}),
            "by_synthetic_domain": dict(
                sorted(audit["counters"].get("disposition_domain", {}).items())
            ),
            "teacher_probs_rows": audit["teacher_rows"],
            "teacher_probs_by_source": audit["counters"].get("teacher_source", {}),
            "teacher_probs_by_disposition": audit["counters"].get(
                "teacher_disposition", {}
            ),
            "answerable_false_rows": audit["answerable_false"],
            "unknown_rows": int(status_counts.get(UNKNOWN, 0)),
            "unknown_samples": audit["unknown_samples"],
            "family_attribution": (
                "Each row is attributed to exactly one family. Constructed "
                "abstention rows (answerable=false, -abstain- id, or abstention "
                "reason) take precedence because their donor state source is "
                "unrecorded. Otherwise direct benchmark source or id prefix "
                "attributes the row; synthetic rows inherit their domain's "
                "seed_source family, and pure-generation domains are "
                "project_synthetic. Teacher soft-label fields are counted "
                "separately and do not change family attribution."
            ),
        },
        "families": families,
        "synthetic_domains": synthetic_domains,
        "source_family": SOURCE_FAMILY,
        "source_prefix_family": SOURCE_PREFIX_FAMILY,
        "allowed": {
            "sources": ["synthetic"],
            "synthetic_domains": list(PURE_DOMAINS),
            "families": ["project_synthetic"],
            "note": (
                "Only explicitly allowed pure-generation synthetic domains pass; "
                "all other known sources/families are denied and all unknown "
                "sources/families fail closed."
            ),
        },
        "row_rules": {
            "deny_answerable_false": True,
            "deny_id_contains": ["-abstain-"],
            "deny_reasons": sorted(
                {
                    "insufficient",
                    "out_of_scope",
                    "none_of_these",
                    "no_applicable_tool",
                    "support_removed",
                    "entity_corrupted",
                }
            ),
            "deny_provenance": ["execution", "teacher"],
        },
        "uncertain_candidates": [
            {
                "source": "typed_decisions",
                "decision": DENIED,
                "reason": (
                    "data/pipeline.py calls LocalLLaMA/typed-decisions a "
                    "community benchmark; repurposed into typed questions."
                ),
            },
            {
                "source": "apigen_*",
                "decision": DENIED,
                "reason": (
                    "APIGen-MT-5k tool-call dataset repurposed into "
                    "choice/action/noul items under a research-only licence."
                ),
            },
            {
                "source": "openjev_authored144",
                "decision": DENIED,
                "reason": (
                    "project-authored public benchmark/eval set; 41 rows were "
                    "present in canonical v2."
                ),
            },
            {
                "source": "synthetic pure-generation domains",
                "decision": ALLOWED,
                "reason": (
                    "seed_source is None for these 9 domains and no benchmark "
                    "state seeds them; flagged because LLM pretraining lineage "
                    "is unknown. Kept as project_synthetic."
                ),
            },
            {
                "source": "teacher_probs on pure-generation domains",
                "decision": ALLOWED,
                "reason": (
                    "soft Jev labels attached to project_synthetic rows are not "
                    "descendants of a benchmark family; marked provenance gold "
                    "in canonical v2. Counts are recorded separately."
                ),
            },
        ],
        "related_artifacts": AUDIT_METADATA,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data" / "benchmark_family_denylist.json"
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)

    started = time.monotonic()
    corpus_sha = _sha256_file(args.corpus)
    expected = AUDIT_METADATA["canonical_v2"]["sha256"]
    if corpus_sha != expected:
        raise SystemExit(
            f"refusing to audit: input sha256 {corpus_sha} != expected {expected}"
        )
    # Bootstrap classification metadata without trusting an existing out file.
    bootstrap = {
        "schema": SCHEMA,
        "policy": {"fail_closed": True},
        "audited_artifact": AUDIT_METADATA["canonical_v2"],
        "row_rules": {
            "deny_id_contains": ["-abstain-"],
            "deny_reasons": [
                "insufficient",
                "out_of_scope",
                "none_of_these",
                "no_applicable_tool",
                "support_removed",
                "entity_corrupted",
            ],
            "deny_provenance": ["execution", "teacher"],
        },
        "families": {
            family: {"status": DENIED if family != "project_synthetic" else ALLOWED}
            for family in set(BENCHMARK_FAMILIES) | {"project_synthetic"}
        },
        "synthetic_domains": {
            domain: {
                "family": seed,
                "status": DENIED,
                "reason": f"seeded_from_benchmark:{seed}",
            }
            for domain, seed in SEEDED_DOMAINS.items()
        }
        | {
            domain: {
                "family": "project_synthetic",
                "status": ALLOWED,
                "reason": "pure_generation_no_benchmark_seed",
            }
            for domain in PURE_DOMAINS
        },
        "source_family": SOURCE_FAMILY,
        "source_prefix_family": SOURCE_PREFIX_FAMILY,
        "allowed": {"sources": ["synthetic"], "synthetic_domains": list(PURE_DOMAINS)},
    }
    audit = audit_corpus(args.corpus, bootstrap, args.workers)
    elapsed = time.monotonic() - started
    manifest = build_manifest(
        args.corpus, audit, workers=args.workers, elapsed=elapsed, corpus_sha=corpus_sha
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, args.out)
    os.chmod(args.out, 0o644)
    digest = _sha256_file(args.out)
    sha_path = args.out.with_name(args.out.name + ".sha256")
    sha_path.write_text(f"{digest}  {args.out.name}\n", encoding="utf-8")
    os.chmod(sha_path, 0o644)
    print(
        json.dumps(
            {
                "manifest": str(args.out),
                "sha256": digest,
                "rows": audit["rows"],
                "allowed": manifest["audited_artifact"]["by_disposition"]["allowed"],
                "denied": manifest["audited_artifact"]["by_disposition"]["denied"],
                "unknown": manifest["audited_artifact"]["by_disposition"]["unknown"],
                "workers": args.workers,
                "elapsed_seconds": round(elapsed, 3),
            },
            indent=1,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
