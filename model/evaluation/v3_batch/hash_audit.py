"""Independent audit of V3 item hashes and protected-list coverage.

The protected list is a set of *item* hashes: ``sha256_json([content_key, label])``
as defined by the intake pipeline (``data/intake/normalize.py``, commit 4f7cbc7).
Text is normalised *inside* the hash, so the stored row keeps its original text
and a producer that hashes raw text gets a different, silently non-matching hash.

This module re-implements that definition (stdlib only) so the audit does not
import another worktree.  ``tests/test_v3_hash_audit.py`` pins vectors produced by
the intake function itself; a drift in either implementation fails there.

Nothing here writes to a dataset.  Every function is pure; the CLI only reads
inputs and writes one JSON report.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from .common import sha256_json as _report_sha

INTAKE_DEFINITION = "data/intake/normalize.py@4f7cbc7"
SCHEMA = "krino.v3.hash_audit/1"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200b\u202f\u3000]+")
_BLANKS = re.compile(r"\n{3,}")


def normalise_text(text: Any) -> str:
    """NFKC, drop control chars, unify newlines, collapse spaces, strip."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CONTROL.sub("", s)
    s = _SPACES.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    return _BLANKS.sub("\n\n", s).strip()


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def content_key(rec: Mapping[str, Any], *, normalise: bool = True) -> str:
    """Hash of the decision content (state, type, instructions, options), not the label."""
    q = rec["question"]
    crit = q.get("criteria")
    if isinstance(crit, dict):
        crit = sorted(crit.items())
    if normalise:
        parts = [
            normalise_text(rec["state"]),
            q.get("type"),
            normalise_text(q.get("instructions") or ""),
            crit,
        ]
    else:
        parts = [rec["state"], q.get("type"), q.get("instructions"), crit]
    return _sha256_json(parts)


def item_sha256(rec: Mapping[str, Any], *, normalise: bool = True) -> str:
    """Intake's ``norm_sha256``: the hash the protected list is made of."""
    return _sha256_json([content_key(rec, normalise=normalise), rec["label"]])


def reference_record(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Reduce a reference row to ``state/question/label`` like intake's loader.

    JevBench rows carry ``expected`` instead of ``label``.  Rows without a state,
    a question dict or a label cannot be hashed and return ``None``.
    """
    state = row.get("state", row.get("text"))
    q = row.get("question")
    label = row.get("label", row.get("expected"))
    if state is None or not isinstance(q, dict) or label is None:
        return None
    return {"state": state, "question": q, "label": label}


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_hash_list(path: str | Path) -> set[str]:
    return {x for x in Path(path).read_text(encoding="utf-8").split() if x}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(items: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()


def selfcheck(
    rows: Iterable[Mapping[str, Any]], claimed: Mapping[str, str]
) -> dict[str, Any]:
    """Recompute every row's item hash and compare with the producer's claim.

    ``claimed`` maps row id -> the producer's ``norm_sha256``.  A row missing from
    ``claimed`` or whose hash differs is a mismatch; the audit is only as good as
    this reproduction, so run it first.
    """
    n = ok = missing = 0
    bad: list[str] = []
    for row in rows:
        n += 1
        rid = str(row["id"])
        if rid not in claimed:
            missing += 1
        elif item_sha256(row) == claimed[rid]:
            ok += 1
        else:
            bad.append(rid)
    return {
        "rows": n,
        "reproduced": ok,
        "missing_claim": missing,
        "mismatched": len(bad),
        "mismatched_ids": bad[:20],
    }


def audit_generated(
    rows: Iterable[Mapping[str, Any]],
    protected: set[str],
    other: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Item hashes for generated rows, protected-list hits and normalisation sensitivity.

    ``normalisation_sensitive`` counts rows whose hash changes if text is hashed
    raw: those are the rows a careless producer would mis-hash without any error.
    """
    hashes: dict[str, str] = {}
    sensitive = unhashable = 0
    for row in rows:
        try:
            h = item_sha256(row)
            raw = item_sha256(row, normalise=False)
        except (KeyError, TypeError):
            unhashable += 1
            continue
        hashes[str(row["id"])] = h
        sensitive += h != raw
    values = set(hashes.values())
    hits = sorted(i for i, h in hashes.items() if h in protected)
    out: dict[str, Any] = {
        "rows": len(hashes) + unhashable,
        "hashable": len(hashes),
        "unhashable": unhashable,
        "distinct_hashes": len(values),
        "protected_hit_count": len(hits),
        "protected_hits": hits[:20],
        "normalisation_sensitive": sensitive,
        "hashes_sha256": digest(values),
    }
    for name, hs in (other or {}).items():
        out[f"overlap_with_{name}"] = len(values & hs)
    return out


def attribute_protected(
    protected: set[str], sources: Mapping[str, Iterable[Mapping[str, Any]]]
) -> dict[str, Any]:
    """Say which source files explain each hash on the protected list.

    ``sources`` is ordered; a hash is *first claimed* by the earliest source that
    contains it.  ``residual`` is the part of the list no source explains, and
    ``source_hashes_absent_from_list`` is the part of a source the list fails to
    protect (a coverage gap).
    """
    claimed: set[str] = set()
    report: dict[str, Any] = {}
    for name, recs in sources.items():
        hs: set[str] = set()
        unhashable = 0
        for r in recs:
            ref = reference_record(r)
            if ref is None:
                unhashable += 1
            else:
                hs.add(item_sha256(ref))
        report[name] = {
            "distinct_hashes": len(hs),
            "unhashable_rows": unhashable,
            "in_list": len(hs & protected),
            "first_claimed": len((hs & protected) - claimed),
            "source_hashes_absent_from_list": len(hs - protected),
        }
        claimed |= hs & protected
    residual = protected - claimed
    return {
        "list_size": len(protected),
        "list_sha256": digest(protected),
        "sources": report,
        "explained": len(claimed),
        "residual": len(residual),
        "residual_sha256": digest(residual),
        "residual_sample": sorted(residual)[:3],
    }


def seal(report: dict[str, Any]) -> dict[str, Any]:
    """Attach the schema, the intake definition and a self-hash."""
    body = {"schema": SCHEMA, "intake_definition": INTAKE_DEFINITION, **report}
    body["report_sha256"] = _report_sha(body)
    return body


def _gap_reasons(row: Mapping[str, Any]) -> str:
    """Why intake's migration rejects a protected-by-split row before it protects it."""
    why: list[str] = []
    if (
        row.get("answerable") is False
        or "-abstain-" in str(row.get("id"))
        or row.get("reason")
    ):
        why.append("abstention_constructed")
    q = row.get("question")
    label = row.get("label")
    if (
        isinstance(q, dict)
        and q.get("type") == "score"
        and isinstance(label, (int, float))
        and not float(label).is_integer()
    ):
        why.append("fractional_score")
    if row.get("provenance") not in ("gold", None):
        why.append(f"provenance:{row.get('provenance')}")
    return "+".join(why) or "other"


def protection_gap(
    protected_rows: Iterable[tuple[str, Mapping[str, Any]]],
    protected: set[str],
    candidates: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """V2 rows that must be protected but whose item hash is not on the list.

    ``protected_rows`` yields ``(basis, row)`` for rows protected by heldout id or
    legacy split.  For each candidate set the report gives the overlap with the
    gap rows by item hash, by content key (label-agnostic) and by normalised
    state text, so a gap that touches no candidate is distinguishable from one
    that does.
    """
    gap: list[tuple[str, Mapping[str, Any], dict[str, Any]]] = []
    unhashable = 0
    for basis, row in protected_rows:
        ref = reference_record(row)
        if ref is None:
            unhashable += 1
        elif item_sha256(ref) not in protected:
            gap.append((basis, row, ref))
    by: dict[str, int] = {}
    for basis, row, _ in gap:
        key = f"{basis}|{_gap_reasons(row)}"
        by[key] = by.get(key, 0) + 1
    g_item = {item_sha256(ref) for _, _, ref in gap}
    g_content = {content_key(ref) for _, _, ref in gap}
    g_state = {normalise_text(ref["state"]) for _, _, ref in gap}
    overlaps: dict[str, Any] = {}
    for name, rows in candidates.items():
        item: set[str] = set()
        cont: set[str] = set()
        state: set[str] = set()
        for r in rows:
            ref = reference_record(r)
            if ref is None:
                continue
            item.add(item_sha256(ref))
            cont.add(content_key(ref))
            state.add(normalise_text(ref["state"]))
        overlaps[name] = {
            "item_hash": len(g_item & item),
            "content_key": len(g_content & cont),
            "state_text": len(g_state & state),
        }
    return {
        "gap_rows": len(gap),
        "gap_distinct_item_hashes": len(g_item),
        "unhashable_rows": unhashable,
        "gap_by_basis_and_reason": dict(sorted(by.items())),
        "gap_hashes_sha256": digest(g_item),
        "candidate_overlap": overlaps,
    }
