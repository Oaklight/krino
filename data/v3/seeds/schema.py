"""Seed-record and derived-question validation (stdlib only)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

PROVENANCE_SCHEMA_VERSION = "krino.v3.seed_scenarios/v1"

SOURCE_KINDS = {"operational_record", "api_tool_spec", "documentation", "verified_label_set", "synthetic_derived"}
LICENSE_VERDICTS = {"permissive", "restrictive", "unresolved", "prohibited"}
TASKS = {"choice", "noul", "score"}
GOLD_KINDS = {"program_gold", "teacher_distill", "hybrid"}


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_seed(seed: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("seed_id", "source_name", "source_kind", "source_url", "retrieved_at",
                "license_id", "license_verdict", "domain", "operation", "facts"):
        if key not in seed or seed[key] in (None, ""):
            errs.append(f"seed missing {key}")
    if seed.get("source_kind") not in SOURCE_KINDS:
        errs.append(f"seed source_kind invalid: {seed.get('source_kind')!r}")
    if seed.get("license_verdict") not in LICENSE_VERDICTS:
        errs.append(f"seed license_verdict invalid: {seed.get('license_verdict')!r}")
    if seed.get("license_verdict") != "permissive":
        errs.append(f"seed licence not permissive: {seed.get('license_verdict')!r}")
    if seed.get("record_sha256") != sha256_json({k: v for k, v in seed.items() if k != "record_sha256"}):
        errs.append("seed record_sha256 mismatch")
    return errs


def validate_question(q: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("prompt_id", "task", "state", "records", "gold", "provenance", "template_id",
                "domain", "operation", "semantic_complexity", "family"):
        if key not in q:
            errs.append(f"question missing {key}")
    if q.get("task") not in TASKS:
        errs.append(f"question task invalid: {q.get('task')!r}")
    gold = q.get("gold") or {}
    if gold.get("kind") not in GOLD_KINDS:
        errs.append(f"gold kind invalid: {gold.get('kind')!r}")
    if gold.get("kind") == "program_gold" and "value" not in gold:
        errs.append("program_gold missing value")
    prov = q.get("provenance") or {}
    if prov.get("schema") != PROVENANCE_SCHEMA_VERSION:
        errs.append("provenance schema missing")
    if prov.get("license_verdict") != "permissive":
        errs.append("question provenance licence not permissive")
    return errs
