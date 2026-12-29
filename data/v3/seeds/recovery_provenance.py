"""Offline public-seed provenance inventory; never an admission decision."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .schema import sha256_json, validate_seed


def inspect_public_seed_copy(data: bytes) -> dict[str, Any]:
    """Inventory an independently supplied JSONL copy without asserting rights.

    Record metadata and hashes are checked for consistency, not authenticity.
    No files, network, reservations, or production state are modified.
    """
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant: {value}")

    rows = []
    seen = set()
    for line in data.splitlines():
        if not line.strip():
            raise ValueError("blank JSONL line")
        item = json.loads(line, object_pairs_hook=unique, parse_constant=reject_constant)
        if not isinstance(item, dict):
            raise ValueError("seed must be an object")
        errors = validate_seed(item)
        if errors:
            raise ValueError("invalid seed: " + "; ".join(errors))
        if item["source_kind"] == "synthetic_derived":
            raise ValueError("derived seed is not a public source record")
        if item["seed_id"] in seen:
            raise ValueError("duplicate seed id")
        seen.add(item["seed_id"])
        rows.append({key: item[key] for key in (
            "seed_id", "record_sha256", "source_name", "source_kind", "source_url",
            "source_revision", "retrieved_at", "license_id", "license_verdict",
            "license_evidence_url",
        )})
    if not rows:
        raise ValueError("empty seed copy")
    payload = {
        "schema": "krino.v3.public_seed_recovery_provenance/v1",
        "input_file_sha256": hashlib.sha256(data).hexdigest(),
        "seed_count": len(rows),
        "claimed_provenance": sorted(rows, key=lambda row: row["seed_id"]),
        "gates_pending": ["source_authenticity", "rights", "fresh_v3_lineage",
                          "cross_component_split_isolation", "exact_and_near_dedup",
                          "independent_review", "owner_authorization"],
        "admission_authorized": False,
        "production_restore_authorized": False,
    }
    return {**payload, "manifest_sha256": sha256_json(payload)}
