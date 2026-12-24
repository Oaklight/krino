"""Strict seed-record and derived-question validation (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

PROVENANCE_SCHEMA_VERSION = "krino.v3.seed_scenarios/v1"
SOURCE_KINDS = {"operational_record", "api_tool_spec", "documentation", "verified_label_set", "synthetic_derived"}
LICENSE_VERDICTS = {"permissive", "restrictive", "unresolved", "prohibited"}
PERMISSIVE_SPDX = {"CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "PSF-2.0"}
TASKS = {"choice", "noul", "score"}
GOLD_KINDS = {"program_gold", "teacher_distill", "hybrid"}


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _https_url(value: Any) -> bool:
    try:
        parts = urlsplit(str(value))
        return parts.scheme == "https" and bool(parts.netloc)
    except ValueError:
        return False


def _timestamp(value: Any) -> bool:
    try:
        datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_provenance(prov: dict[str, Any], prefix: str = "provenance") -> list[str]:
    errs: list[str] = []
    for key in ("seed_id", "record_sha256", "source_name", "source_kind", "source_url",
                "source_revision", "retrieved_at", "license_id", "license_verdict", "license_evidence_url"):
        if not prov.get(key):
            errs.append(f"{prefix} missing {key}")
    if prov.get("license_verdict") != "permissive":
        errs.append(f"{prefix} licence not permissive")
    if prov.get("license_id") not in PERMISSIVE_SPDX:
        errs.append(f"{prefix} licence id not allowlisted: {prov.get('license_id')!r}")
    if not _https_url(prov.get("license_evidence_url")):
        errs.append(f"{prefix} licence evidence must be an HTTPS URL")
    if not _https_url(prov.get("source_url")):
        errs.append(f"{prefix} source_url must be HTTPS")
    if not _timestamp(prov.get("retrieved_at")):
        errs.append(f"{prefix} retrieved_at is not ISO-8601")
    if not re.fullmatch(r"[0-9a-f]{64}", str(prov.get("record_sha256", ""))):
        errs.append(f"{prefix} record_sha256 is not sha256")
    return errs


def validate_seed(seed: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    for key in ("seed_id", "source_name", "source_kind", "source_url", "source_revision", "retrieved_at",
                "license_id", "license_verdict", "license_evidence_url", "domain", "operation", "facts", "attrs", "label"):
        if key not in seed or seed[key] in (None, ""):
            errs.append(f"seed missing {key}")
    if seed.get("source_kind") not in SOURCE_KINDS:
        errs.append(f"seed source_kind invalid: {seed.get('source_kind')!r}")
    if seed.get("license_verdict") not in LICENSE_VERDICTS:
        errs.append(f"seed license_verdict invalid: {seed.get('license_verdict')!r}")
    prov = {k: seed.get(k) for k in ("seed_id", "record_sha256", "source_name", "source_kind", "source_url",
                                     "source_revision", "retrieved_at", "license_id", "license_verdict",
                                     "license_evidence_url")}
    errs += validate_provenance(prov, "seed")
    expected = sha256_json({k: v for k, v in seed.items() if k != "record_sha256"})
    if seed.get("record_sha256") != expected:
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
    if q.get("split") not in (None, "unassigned"):
        errs.append("emitted candidates must remain unassigned until registry split")
    gold = q.get("gold") or {}
    if gold.get("kind") not in GOLD_KINDS:
        errs.append(f"gold kind invalid: {gold.get('kind')!r}")
    if gold.get("kind") == "program_gold":
        if "value" not in gold or not gold.get("check"):
            errs.append("program_gold missing value/check")
    elif gold.get("kind") == "teacher_distill":
        teacher = gold.get("teacher") or {}
        if not teacher.get("model") or not teacher.get("evidence_sha256"):
            errs.append("teacher_distill missing model/evidence_sha256")
        quality = teacher.get("quality") or {}
        if not quality.get("verdict") or not quality.get("evidence_sha256"):
            errs.append("teacher_distill missing quality verdict/evidence_sha256")
    elif gold.get("kind") == "hybrid":
        if not gold.get("program") or not gold.get("teacher") or not gold.get("agreement"):
            errs.append("hybrid missing program/teacher/agreement")
    prov = q.get("provenance") or {}
    if prov.get("schema") != PROVENANCE_SCHEMA_VERSION:
        errs.append("provenance schema missing")
    errs += validate_provenance(prov)
    contributors = prov.get("contributors") or []
    by_label = {c.get("label"): c for c in contributors}
    for record in q.get("records") or []:
        contributor = by_label.get(record.get("label"))
        if not contributor:
            errs.append(f"missing contributor provenance for {record.get('label')!r}")
            continue
        errs += validate_provenance(contributor, f"contributor:{record.get('label')}")
    return errs
