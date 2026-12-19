"""Consumer side of the registry-to-evaluation contract (``krino.v3.batch_registry/1``).

The registry agent emits one JSON document that describes every training batch
the experiment may use.  This module validates it and exposes only what the
evaluation needs: token counts by task for budget matching, and the audit
attestations that gate promotion.  The contract is fail-closed: a missing
attestation is a violation, not a pass.

Attestations required for every batch:

* ``benchmark_family_audit.checked`` is true and ``benchmark_family_rows`` is 0;
  no ``source_families`` entry is in the benchmark denylist.  A public train
  split does not make benchmark data usable.
* Every row has lineage; every synthetic row has source lineage.
* ``fabricated_rows`` is 0.  ``eligible_rows`` is the real count; a shortfall
  against the 20k target is reported, never padded.
* No overlap with the ``eval`` or ``protected_eval`` splits, and none between
  batches.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from model.evaluation.v3_batch.common import (
    QUARANTINED_CORPORA,
    SCHEMA_REGISTRY,
    TASKS,
    TOOL_TAG,
    ContractError,
    family_hits,
    sha256_json,
)
from model.evaluation.v3_batch.spec import ExperimentSpec

ROLES = ("base", *TASKS, TOOL_TAG)


@dataclass(frozen=True)
class BatchRecord:
    batch_id: str
    role: str
    content_sha256: str
    eligible_rows: int
    rows: dict[str, int]
    tokens: dict[str, int]
    v2_migrated_rows: int = 0

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens.values())


@dataclass(frozen=True)
class RegistryView:
    """Validated registry manifest, keyed by the registry's batch ids."""

    sha256: str
    tokenizer: dict[str, str]
    batches: dict[str, BatchRecord]


def _nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_batch(
    raw: Mapping[str, Any], denylist: set[str], all_ids: set[str]
) -> list[str]:
    bid = raw.get("batch_id", "?")
    pre = f"batch {bid}"
    errs: list[str] = []
    if raw.get("role") not in ROLES:
        errs.append(f"{pre}: role must be one of {list(ROLES)}")
    if (
        not isinstance(raw.get("content_sha256"), str)
        or len(raw.get("content_sha256", "")) != 64
    ):
        errs.append(f"{pre}: content_sha256 must be a 64-char hex digest")
    if not _nonneg_int(raw.get("eligible_rows")):
        errs.append(f"{pre}: eligible_rows must be a non-negative integer")
    for key in ("rows", "tokens"):
        block = raw.get(key)
        if not isinstance(block, dict) or set(block) != set(TASKS):
            errs.append(f"{pre}: {key} must give exactly {list(TASKS)}")
        elif not all(_nonneg_int(v) for v in block.values()):
            errs.append(f"{pre}: {key} values must be non-negative integers")
    rows = raw.get("rows")
    if (
        isinstance(rows, dict)
        and _nonneg_int(raw.get("eligible_rows"))
        and all(_nonneg_int(v) for v in rows.values())
        and sum(rows.values()) != raw["eligible_rows"]
    ):
        errs.append(
            f"{pre}: rows by task sum to {sum(rows.values())}, eligible_rows is {raw['eligible_rows']}"
        )
    if raw.get("role") == TOOL_TAG and raw.get("tool_api_rows") != raw.get(
        "eligible_rows"
    ):
        errs.append(
            f"{pre}: a tool_api batch must tag every row (tool_api_rows == eligible_rows)"
        )

    families = raw.get("source_families")
    if not isinstance(families, list) or not families:
        errs.append(f"{pre}: source_families must be a non-empty list")
    else:
        hit = sorted({f for f in families if family_hits(f, denylist)})
        if hit:
            errs.append(f"{pre}: benchmark families in training batch: {hit}")
    audit = raw.get("benchmark_family_audit")
    if not isinstance(audit, dict) or audit.get("checked") is not True:
        errs.append(f"{pre}: benchmark_family_audit.checked must be true")
    elif audit.get("benchmark_family_rows") != 0:
        errs.append(f"{pre}: benchmark_family_audit.benchmark_family_rows must be 0")

    quarantine = raw.get("quarantine_audit")
    if not isinstance(quarantine, dict) or quarantine.get("checked") is not True:
        errs.append(f"{pre}: quarantine_audit.checked must be true")
    elif quarantine.get("canonical_v2_rows") != 0:
        errs.append(f"{pre}: quarantine_audit.canonical_v2_rows must be 0")
    elif not _nonneg_int(quarantine.get("v2_migrated_rows", 0)):
        errs.append(
            f"{pre}: quarantine_audit.v2_migrated_rows must be a non-negative integer"
        )
    if isinstance(families, list):
        q = sorted({f for f in families if family_hits(f, set(QUARANTINED_CORPORA))})
        if q:
            errs.append(f"{pre}: quarantined corpus in training batch: {q}")

    lineage = raw.get("lineage")
    if not isinstance(lineage, dict):
        errs.append(f"{pre}: lineage block is required")
    else:
        if lineage.get("rows_without_lineage") != 0:
            errs.append(f"{pre}: lineage.rows_without_lineage must be 0")
        if lineage.get("synthetic_without_source_lineage") != 0:
            errs.append(f"{pre}: lineage.synthetic_without_source_lineage must be 0")
    if raw.get("fabricated_rows") != 0:
        errs.append(f"{pre}: fabricated_rows must be 0")

    overlap = raw.get("overlap")
    if not isinstance(overlap, dict):
        errs.append(f"{pre}: overlap block is required")
    else:
        for key in ("eval_rows", "protected_eval_rows"):
            if overlap.get(key) != 0:
                errs.append(f"{pre}: overlap.{key} must be 0")
        others = overlap.get("other_batches")
        if not isinstance(others, dict) or set(others) != all_ids - {bid}:
            errs.append(
                f"{pre}: overlap.other_batches must give a count for every other batch"
            )
        elif any(v != 0 for v in others.values()):
            errs.append(f"{pre}: batches must be disjoint, got {dict(others)}")
    return errs


def parse_registry(doc: Mapping[str, Any], spec: ExperimentSpec) -> RegistryView:
    """Validate a registry manifest against the spec; raise ``ContractError`` on any problem."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA_REGISTRY:
        errs.append(f"schema must be {SCHEMA_REGISTRY!r}")
    tok = doc.get("tokenizer", {})
    if tok != spec.tokenizer:
        errs.append(f"tokenizer {tok} does not match the spec {spec.tokenizer}")
    raw_batches = doc.get("batches", [])
    all_ids = {str(b.get("batch_id")) for b in raw_batches}
    if len(all_ids) != len(raw_batches):
        errs.append("batch_id values must be unique")
    deny = set(spec.benchmark_denylist)
    for raw in raw_batches:
        errs.extend(_check_batch(raw, deny, all_ids))
    wanted = {spec.base_registry_batch_id: "base"}
    wanted.update({b.registry_batch_id: b.kind for b in spec.batches})
    for reg_id, role in wanted.items():
        found = next((b for b in raw_batches if b.get("batch_id") == reg_id), None)
        if found is None:
            errs.append(f"registry has no batch {reg_id!r} (needed for role {role})")
        elif found.get("role") != role:
            errs.append(
                f"batch {reg_id}: role {found.get('role')!r}, spec needs {role!r}"
            )
    if errs:
        raise ContractError("; ".join(errs))
    records = {
        b["batch_id"]: BatchRecord(
            batch_id=b["batch_id"],
            role=b["role"],
            content_sha256=b["content_sha256"],
            eligible_rows=b["eligible_rows"],
            rows=dict(b["rows"]),
            tokens=dict(b["tokens"]),
            v2_migrated_rows=int(b["quarantine_audit"].get("v2_migrated_rows", 0)),
        )
        for b in raw_batches
    }
    return RegistryView(sha256_json(doc), dict(tok), records)
