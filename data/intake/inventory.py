"""Source inventory: licence, split policy, and ingest eligibility.

The inventory is data (``source_inventory.json``), not code. A source is
ingestable only when its licence status is ``verified`` and the verdict is in
the permissive set. Claims written from memory carry ``unverified_claim`` and
never unlock ingest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

INVENTORY_PATH = Path(__file__).with_name("source_inventory.json")
PERMISSIVE = frozenset({"permissive"})
LICENCE_STATUSES = ("verified", "unverified_claim", "unknown")
VERDICTS = ("permissive", "restrictive", "unresolved")
SPLIT_POLICIES = ("train_ok", "evaluation_only", "heldout_excluded", "quarantined")
SOURCE_KINDS = ("operational_record", "api_tool_spec", "documentation", "workflow_record", "verified_label_set", "synthetic_derived", "benchmark", "benchmark_derivative", "eval_reference")
TRAINABLE_KINDS = frozenset({"operational_record", "api_tool_spec", "documentation", "workflow_record", "verified_label_set", "synthetic_derived"})
LABEL_BASES_OK = frozenset({"spec_programmatic", "human_annotation_in_source", "independently_verified"})
SMALL_SAMPLE_CAP = 200


@dataclass(frozen=True)
class Source:
    name: str
    task_types: tuple[str, ...]
    licence: str
    verdict: str
    licence_status: str
    evidence: str
    split_policy: str
    family: str
    tool_api: bool = False
    source_kind: str = "operational"
    label_basis: str = "none"
    benchmark_family: str | None = None
    benchmark_screen: dict[str, str] = field(default_factory=dict)
    derived_from: tuple[str, ...] = ()
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ingestable(self) -> bool:
        return (
            self.licence_status == "verified"
            and self.verdict in PERMISSIVE
            and self.split_policy == "train_ok"
            and self.source_kind in TRAINABLE_KINDS
            and self.benchmark_family is None
            and self.benchmark_screen.get("verdict") == "not_benchmark"
            and bool(self.benchmark_screen.get("evidence"))
            and (self.source_kind != "synthetic_derived" or bool(self.derived_from))
            and self.label_basis in LABEL_BASES_OK
        )

    def blockers(self) -> list[str]:
        out = []
        if self.licence_status != "verified":
            out.append(f"licence_status={self.licence_status}")
        if self.verdict not in PERMISSIVE:
            out.append(f"verdict={self.verdict}")
        if self.split_policy != "train_ok":
            out.append(f"split_policy={self.split_policy}")
        if self.source_kind not in TRAINABLE_KINDS or self.benchmark_family:
            out.append(f"source_kind={self.source_kind}")
        if self.benchmark_screen.get("verdict") != "not_benchmark" or not self.benchmark_screen.get("evidence"):
            out.append("benchmark_screen=" + str(self.benchmark_screen.get("verdict", "missing")))
        if self.source_kind == "synthetic_derived" and not self.derived_from:
            out.append("derived_from=missing")
        if self.label_basis not in LABEL_BASES_OK:
            out.append(f"label_basis={self.label_basis}")
        return out


def load_inventory(path: Path | None = None) -> tuple[dict[str, Source], str]:
    """Return ``(sources, sha256)`` for the inventory file."""
    path = path or INVENTORY_PATH
    raw = path.read_bytes()
    doc = json.loads(raw)
    sources: dict[str, Source] = {}
    for name, rec in doc["sources"].items():
        if rec["licence_status"] not in LICENCE_STATUSES:
            raise ValueError(f"{name}: bad licence_status {rec['licence_status']!r}")
        if rec["verdict"] not in VERDICTS:
            raise ValueError(f"{name}: bad verdict {rec['verdict']!r}")
        if rec["source_kind"] not in SOURCE_KINDS:
            raise ValueError(f"{name}: bad source_kind {rec['source_kind']!r}")
        if rec["split_policy"] not in SPLIT_POLICIES:
            raise ValueError(f"{name}: bad split_policy {rec['split_policy']!r}")
        sources[name] = Source(
            name=name,
            task_types=tuple(rec["task_types"]),
            licence=rec["licence"],
            verdict=rec["verdict"],
            licence_status=rec["licence_status"],
            evidence=rec["evidence"],
            split_policy=rec["split_policy"],
            family=rec.get("family", name),
            tool_api=bool(rec.get("tool_api", False)),
            source_kind=rec["source_kind"],
            label_basis=rec.get("label_basis", "none"),
            benchmark_family=rec.get("benchmark_family"),
            benchmark_screen=dict(rec.get("benchmark_screen") or {}),
            derived_from=tuple(rec.get("derived_from", ())),
            note=rec.get("note", ""),
        )
    return sources, hashlib.sha256(raw).hexdigest()


def heldout_families(sources: dict[str, Source]) -> set[str]:
    return {s.family for s in sources.values() if s.split_policy == "heldout_excluded"}


def audit_table(sources: dict[str, Source]) -> list[dict[str, Any]]:
    rows = []
    for s in sorted(sources.values(), key=lambda x: x.name):
        rows.append(
            {
                "source": s.name,
                "task_types": list(s.task_types),
                "licence": s.licence,
                "verdict": s.verdict,
                "licence_status": s.licence_status,
                "split_policy": s.split_policy,
                "family": s.family,
                "tool_api": s.tool_api,
                "source_kind": s.source_kind,
                "benchmark_family": s.benchmark_family,
                "label_basis": s.label_basis,
                "benchmark_screen": s.benchmark_screen.get("verdict", "missing"),
                "ingestable": s.ingestable,
                "blockers": s.blockers(),
            }
        )
    return rows


def raw_entries(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Raw inventory entries, for the benchmark-family gate."""
    return json.loads((path or INVENTORY_PATH).read_text())["sources"]
