"""Offline, non-authorizing fresh V3 recovery planning primitives.

These functions never open files or change operational state. Inputs must be
independently collected from read-only copies and pinned by the caller.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA = "krino.v3.fresh_recovery_plan/v1"
PROVIDERS = frozenset({"ergo", "inkling-2-small", "muse-spark-open", "nemochonk-flash", "nemochonk-nano"})


def _hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def reconcile(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize copied registry evidence without promoting or releasing rows.

    A held receipt takes precedence over any active receipt for the same batch.
    Conflicting non-held receipts and malformed or missing counts fail closed.
    """
    batches: dict[str, list[dict[str, Any]]] = {}
    for raw in records:
        record = dict(raw)
        batch, status, count = record.get("batch"), record.get("status"), record.get("accepted")
        if not isinstance(batch, str) or not batch or status not in {"held", "pass", "fail"}:
            raise ValueError("invalid batch evidence")
        if type(count) is not int or count < 0:
            raise ValueError("invalid accepted count")
        batches.setdefault(batch, []).append(record)
    result = []
    for batch, entries in sorted(batches.items()):
        held = any(entry["status"] == "held" for entry in entries)
        states = {(entry["status"], entry["accepted"]) for entry in entries if entry["status"] != "held"}
        if len(states) > 1 and not held:
            raise ValueError(f"conflicting evidence for {batch}")
        status = "held" if held else next(iter(states))[0]
        # Historical values are evidence, not current registry totals.
        result.append({"batch": batch, "disposition": status, "evidence_sha256": sorted({_hash(e) for e in entries})})
    return result


def build_manifest(*, registry_records: Sequence[Mapping[str, Any]], sources: Sequence[Mapping[str, Any]],
                   reservations: Sequence[Mapping[str, Any]], providers: Sequence[str],
                   available_providers: Sequence[str]) -> dict[str, Any]:
    """Create an offline candidate, never a restoration authorization."""
    if not providers or len(set(providers)) != len(providers) or not set(providers) <= PROVIDERS:
        raise ValueError("provider allowlist invalid")
    if not set(available_providers) <= set(providers):
        raise ValueError("available provider outside allowlist")
    source_ids = set()
    eligible = []
    for source in sources:
        name = source.get("id")
        if not isinstance(name, str) or not name or name in source_ids:
            raise ValueError("invalid or duplicate source")
        source_ids.add(name)
        if source.get("lineage") != "fresh_v3_public_seed" or source.get("rights_cleared") is not True:
            raise ValueError("source lacks fresh V3 public-seed lineage or rights")
        remaining = source.get("remaining")
        if type(remaining) is not int or remaining < 0:
            raise ValueError("invalid source remaining count")
        if remaining:
            eligible.append(name)
    reservation_ids = set()
    for reservation in reservations:
        name = reservation.get("id")
        if not isinstance(name, str) or not name or name in reservation_ids:
            raise ValueError("invalid or duplicate reservation")
        reservation_ids.add(name)
        if reservation.get("checkpointed") is not True:
            raise ValueError("reservation not checkpointed")
    reasons = ["unverified_rights", "unverified_lineage", "unverified_split_isolation", "unverified_dedup"]
    if not eligible:
        reasons.append("sources_exhausted")
    if not available_providers:
        reasons.append("providers_unavailable")
    inputs = {"registry_records": sorted((_hash(x) for x in registry_records)),
              "sources": sorted((_hash(x) for x in sources)),
              "reservations": sorted((_hash(x) for x in reservations)),
              "providers": sorted(providers), "available_providers": sorted(available_providers)}
    payload = {"schema": SCHEMA, "inputs": inputs, "registry": reconcile(registry_records),
               "claimed_nonexhausted_sources": sorted(eligible), "blocked_reasons": reasons,
               "production_restore_authorized": False, "admission_authorized": False,
               "gates_pending": ["input_file_hashes", "lineage_verification", "component_isolation", "deduplication", "independent_review", "owner_authorization"]}
    return {**payload, "manifest_sha256": _hash(payload)}


def inspect_copied_state(registry_bytes: bytes, report_bytes: bytes, ledger_bytes: bytes,
                         producer_bytes: bytes) -> dict[str, Any]:
    """Reconcile four copied JSON artifacts without granting operational rights.

    Registry/report binding and matching reservation checkpoints are checked.
    Rights, lineage, near-dedup and cross-component split isolation remain pending.
    """
    def parse(data: bytes) -> dict[str, Any]:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate JSON key")
                result[key] = value
            return result
        value = json.loads(data, object_pairs_hook=unique,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite JSON")))
        if not isinstance(value, dict):
            raise ValueError("expected JSON object")
        return value

    registry, report, ledger, producer = map(parse, (registry_bytes, report_bytes, ledger_bytes, producer_bytes))
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in
              (("registry", registry_bytes), ("report", report_bytes), ("ledger", ledger_bytes), ("producer", producer_bytes))}
    if report.get("final_manifest_file_sha256") != hashes["registry"]:
        raise ValueError("registry/report file hash mismatch")
    if registry.get("batch_id") != report.get("batch_id") or not registry.get("batch_id"):
        raise ValueError("registry/report batch mismatch")
    rows = registry.get("rows")
    if not isinstance(rows, list) or registry.get("row_count") != len(rows):
        raise ValueError("registry row count mismatch")
    if ledger.get("schema") != "krino.v3.shared_reservation_ledger/v2":
        raise ValueError("unrecognized reservation ledger")
    reservations, batches = ledger.get("reservations"), producer.get("batches")
    if not isinstance(reservations, list) or not isinstance(batches, list):
        raise ValueError("missing reservation or batch list")
    by_round: dict[str, dict[str, Any]] = {}
    for reservation in reservations:
        if not isinstance(reservation, dict) or not isinstance(reservation.get("round"), str) or not reservation["round"]:
            raise ValueError("invalid reservation")
        round_id = reservation["round"]
        if round_id in by_round:
            raise ValueError("duplicate reservation round")
        by_round[round_id] = reservation
    comparisons = []
    seen: set[str] = set()
    for batch in batches:
        if not isinstance(batch, dict) or not isinstance(batch.get("round"), str) or not batch["round"]:
            raise ValueError("invalid producer batch")
        round_id = batch["round"]
        if round_id in seen:
            raise ValueError("duplicate producer round")
        seen.add(round_id)
        reservation = by_round.get(round_id)
        if reservation is None:
            raise ValueError("missing matching reservation")
        for key in ("prompt_ids_sha256", "exclusions_sha256"):
            value = batch.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value) or reservation.get(key) != value:
                raise ValueError("reservation checkpoint mismatch")
        comparisons.append({"round": round_id, "producer_status": batch.get("status"),
                            "reservation_status": reservation.get("status")})
    if set(by_round) != seen:
        raise ValueError("unmatched reservation")
    payload = {"schema": "krino.v3.copied_state_inspection/v1", "file_sha256": hashes,
               "registry_batch": registry["batch_id"], "registry_row_count": len(rows),
               "reservation_comparisons": sorted(comparisons, key=lambda x: x["round"]),
               "gates_pending": ["rights", "fresh_v3_lineage", "cross_component_split_isolation",
                                 "exact_and_near_dedup", "independent_review", "owner_authorization"],
               "admission_authorized": False, "production_restore_authorized": False}
    return {**payload, "inspection_sha256": _hash(payload)}
