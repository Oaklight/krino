"""Fail-closed benchmark-family provenance denylist.

The owner's data-policy mandate excludes entire benchmark families from future
training, including every dataset repurposed into typed choice/noul/score rows
and every derived, teacher-labelled, or synthetic descendant.  Exclusion is by
provenance family and source, not by near-duplicate similarity to a held-out
test row.

Design rules:

* ``data/benchmark_family_denylist.json`` is the machine-readable source of
  truth: family definitions, licence/lineage evidence, source and id-prefix
  maps, synthetic-domain inheritance, and the audited canonical v2 counts.
  Its sibling ``.sha256`` file pins the manifest bytes.
* Only explicitly allowed sources/families pass.  An unknown source, malformed
  synthetic id, unknown synthetic domain, or unlisted family fails closed with
  :class:`UnknownProvenanceError` rather than being kept or silently dropped.
* A denied family raises :class:`DeniedFamilyError`.  Profiles, plan builders,
  and sample builders call :func:`assert_allowed_record` before writing or
  consuming a row; there is no production bypass switch.
* Constructed abstention rows (``answerable=False`` / ``-abstain-`` ids /
  abstention reasons) are denied as a family because their states were drawn
  from benchmark and seeded-synthetic donor pools without recording the donor
  lineage.  Execution/teacher provenance tiers are denied fail-closed.

CLI::

    python -m data.family_denylist check-manifest
    python -m data.family_denylist check-corpus data/clean.jsonl
    python -m data.family_denylist check-plan plan.jsonl
    python -m data.family_denylist classify data/clean.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "data" / "benchmark_family_denylist.json"
SCHEMA = "krino-benchmark-family-denylist/v1"
ABSTENTION_REASONS = frozenset(
    {
        "insufficient",
        "out_of_scope",
        "none_of_these",
        "no_applicable_tool",
        "support_removed",
        "entity_corrupted",
    }
)
SYNTHETIC_ID_RE = re.compile(r"^synthetic-(?P<domain>[a-z0-9_]+)-\d{4}(?:-|$)")
SYNTHETIC_GROUP_RE = re.compile(r"^synthetic-(?P<domain>[a-z0-9_]+)-\d{4}$")

DENIED = "denied"
ALLOWED = "allowed"
UNKNOWN = "unknown"


class FamilyDenyError(RuntimeError):
    """Base error for a record rejected by the benchmark-family guard."""


class DeniedFamilyError(FamilyDenyError):
    """A record belongs to a denied benchmark family or descendant."""

    def __init__(self, decision: "Decision", context: str = "") -> None:
        self.decision = decision
        where = f" ({context})" if context else ""
        super().__init__(
            f"denied benchmark family {decision.family!r} for source "
            f"{decision.source!r}{where}: {decision.reason}"
        )


class UnknownProvenanceError(FamilyDenyError):
    """A record's provenance cannot be attributed; fail closed."""

    def __init__(self, decision: "Decision", context: str = "") -> None:
        self.decision = decision
        where = f" ({context})" if context else ""
        super().__init__(
            f"unknown provenance for source {decision.source!r}{where}: "
            f"{decision.reason}; fail closed"
        )


@dataclass(frozen=True)
class Decision:
    """Result of classifying one row against the manifest."""

    status: str
    family: str
    reason: str
    source: str
    domain: str | None = None
    detail: str = ""

    @property
    def allowed(self) -> bool:
        return self.status == ALLOWED

    @property
    def denied(self) -> bool:
        return self.status == DENIED

    @property
    def unknown(self) -> bool:
        return self.status == UNKNOWN


def _get(record: Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_sha_path(manifest_path: Path) -> Path:
    return manifest_path.with_name(manifest_path.name + ".sha256")


def load_manifest(
    path: Path | str | None = None, *, verify_sha256: bool = True
) -> dict[str, Any]:
    """Load and validate the denylist manifest.

    Args:
        path: Manifest JSON path. Defaults to the committed manifest.
        verify_sha256: Verify the sibling ``.sha256`` pin. Defaults to True and
            must stay True in production paths.

    Returns:
        The parsed manifest mapping.

    Raises:
        FamilyDenyError: If the manifest is missing, malformed, unsupported, or
            does not match its SHA-256 pin.
    """
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST
    if not manifest_path.is_file():
        raise FamilyDenyError(f"denylist manifest missing: {manifest_path}")
    if verify_sha256:
        sha_path = manifest_sha_path(manifest_path)
        if not sha_path.is_file():
            raise FamilyDenyError(f"denylist SHA-256 pin missing: {sha_path}")
        pin_text = sha_path.read_text(encoding="utf-8").strip().split()
        if not pin_text:
            raise FamilyDenyError(f"denylist SHA-256 pin empty: {sha_path}")
        actual = _sha256_file(manifest_path)
        if pin_text[0] != actual:
            raise FamilyDenyError(
                f"denylist manifest SHA-256 mismatch: pin {pin_text[0]} != {actual}"
            )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FamilyDenyError(f"denylist manifest invalid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise FamilyDenyError(
            f"denylist manifest schema must be {SCHEMA!r}: {manifest.get('schema')!r}"
        )
    for key in (
        "policy",
        "audited_artifact",
        "families",
        "synthetic_domains",
        "source_family",
        "allowed",
        "row_rules",
    ):
        if key not in manifest:
            raise FamilyDenyError(f"denylist manifest missing {key!r}")
    if manifest["policy"].get("fail_closed") is not True:
        raise FamilyDenyError("denylist policy must set fail_closed=true")
    return manifest


def _clean_id(value: Any) -> str:
    ident = str(value or "")
    if ident.startswith("corpus:"):
        ident = ident[len("corpus:") :]
    return ident


def synthetic_domain(record: Any) -> str | None:
    """Return the synthetic domain for a synthetic row, else ``None``.

    Reads the row id first (``synthetic-<domain>-NNNN-...``), then the plan
    record's ``family`` field, then the ``group`` key.  A malformed synthetic
    row returns ``None`` and the caller fails closed.
    """
    if _get(record, "source") != "synthetic":
        return None
    ident = _clean_id(_get(record, "id") or _get(record, "row_id"))
    if ident:
        match = SYNTHETIC_ID_RE.match(ident)
        return match.group("domain") if match else None
    family = _get(record, "family")
    if isinstance(family, str) and family:
        return family
    group = str(_get(record, "group") or "")
    match = SYNTHETIC_GROUP_RE.match(group)
    if match:
        return match.group("domain")
    return None


def _family_from_source(
    manifest: Mapping[str, Any], source: str, ident: str
) -> tuple[str, str, str] | None:
    """Return ``(family, status, reason)`` or ``None`` when unknown."""
    source_family = manifest.get("source_family") or {}
    if source not in source_family:
        return None
    prefix_rules = (manifest.get("source_prefix_family") or {}).get(source)
    if isinstance(prefix_rules, Mapping):
        prefix = ident.split("-", 1)[0]
        family = prefix_rules.get(prefix)
        if not family:
            return ("unknown", UNKNOWN, f"source_prefix_unmapped:{source}:{prefix}")
    else:
        family = source_family[source]
    if family == "__synthetic__":
        return ("unknown", UNKNOWN, "synthetic_source_requires_domain")
    spec = (manifest.get("families") or {}).get(family)
    if not isinstance(spec, Mapping):
        return ("unknown", UNKNOWN, f"family_not_in_manifest:{family}")
    status = spec.get("status")
    if status not in (DENIED, ALLOWED):
        return ("unknown", UNKNOWN, f"family_status_invalid:{family}")
    reason = spec.get("reason") or (
        "benchmark_family" if status == DENIED else "explicitly_allowed"
    )
    return (family, status, str(reason))


def classify_record(
    record: Any, manifest: Mapping[str, Any] | None = None
) -> Decision:
    """Classify one raw corpus or plan row.

    Never raises for unknown provenance; returns a ``Decision`` whose status is
    ``denied``, ``allowed``, or ``unknown``.  Use :func:`assert_allowed_record`
    for the fail-closed raising interface.
    """
    manifest = manifest if manifest is not None else load_manifest()
    source_raw = _get(record, "source")
    source = str(source_raw) if source_raw is not None else ""
    ident = _clean_id(_get(record, "id") or _get(record, "row_id"))
    row_rules = manifest.get("row_rules") or {}

    # Constructed abstention takes precedence: the row's donor lineage is not
    # recorded and may come from any benchmark family.
    answerable = _get(record, "answerable", None)
    reason_value = _get(record, "reason", None)
    denied_id_tokens = tuple(row_rules.get("deny_id_contains") or ())
    if answerable is False:
        return Decision(
            DENIED, "constructed_abstention", "row_level:answerable_false", source,
            detail=ident,
        )
    if ident and any(token in ident for token in denied_id_tokens):
        return Decision(
            DENIED, "constructed_abstention", "row_level:abstain_id", source,
            detail=ident,
        )
    if reason_value in (row_rules.get("deny_reasons") or ABSTENTION_REASONS):
        return Decision(
            DENIED, "constructed_abstention", f"row_level:reason:{reason_value}",
            source, detail=ident,
        )

    if source == "synthetic":
        domain = synthetic_domain(record)
        if domain is None:
            return Decision(
                UNKNOWN, "unknown", "malformed_synthetic_id_or_domain", source,
                detail=ident,
            )
        domain_spec = (manifest.get("synthetic_domains") or {}).get(domain)
        if not isinstance(domain_spec, Mapping):
            return Decision(
                UNKNOWN, "unknown", f"synthetic_domain_not_in_manifest:{domain}",
                source, domain=domain, detail=ident,
            )
        family = str(domain_spec.get("family") or "unknown")
        status = str(domain_spec.get("status") or UNKNOWN)
        reason = str(
            domain_spec.get("reason")
            or ("synthetic_seeded_benchmark" if status == DENIED else "pure_generation")
        )
        if status not in (DENIED, ALLOWED):
            return Decision(
                UNKNOWN, "unknown", f"synthetic_domain_status_invalid:{domain}",
                source, domain=domain, detail=ident,
            )
        decision = Decision(status, family, reason, source, domain=domain, detail=ident)
    else:
        if not source:
            return Decision(UNKNOWN, "unknown", "missing_source", source, detail=ident)
        found = _family_from_source(manifest, source, ident)
        if found is None:
            return Decision(
                UNKNOWN, "unknown", f"source_not_in_manifest:{source}", source,
                detail=ident,
            )
        family, status, reason = found
        if status == UNKNOWN:
            return Decision(UNKNOWN, "unknown", reason, source, detail=ident)
        decision = Decision(status, family, reason, source, detail=ident)

    # A denied family is final even if the row also carries a derived tier.
    if decision.denied:
        return decision

    provenance = _get(record, "provenance")
    denied_provenance = row_rules.get("deny_provenance") or ()
    if provenance in denied_provenance:
        return Decision(
            DENIED, "execution_or_teacher_label",
            f"row_level:provenance:{provenance}", source,
            domain=decision.domain, detail=ident,
        )
    return decision


def assert_allowed_record(
    record: Any,
    manifest: Mapping[str, Any] | None = None,
    *,
    context: str = "",
) -> Decision:
    """Fail-closed guard: return the allowed decision or raise.

    Raises:
        UnknownProvenanceError: provenance cannot be attributed.
        DeniedFamilyError: provenance is a denied family or descendant.
    """
    decision = classify_record(record, manifest)
    if decision.unknown:
        raise UnknownProvenanceError(decision, context)
    if decision.denied:
        raise DeniedFamilyError(decision, context)
    return decision


def is_allowed_record(record: Any, manifest: Mapping[str, Any] | None = None) -> bool:
    """Whether ``record`` passes the guard (unknown is not allowed)."""
    return classify_record(record, manifest).allowed


def filter_allowed_records(
    records: Iterable[Any],
    manifest: Mapping[str, Any] | None = None,
    *,
    context: str = "",
) -> Iterator[Any]:
    """Yield only explicitly allowed records; raise on denied or unknown."""
    manifest = manifest if manifest is not None else load_manifest()
    for record in records:
        assert_allowed_record(record, manifest, context=context)
        yield record


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _summarise(decisions: Iterable[Decision]) -> dict[str, Any]:
    from collections import Counter

    status = Counter()
    by_family = Counter()
    by_source = Counter()
    by_reason = Counter()
    for decision in decisions:
        status[decision.status] += 1
        by_family[decision.family] += 1
        by_source[decision.source] += 1
        by_reason[decision.reason] += 1
    return {
        "rows": sum(status.values()),
        "status": dict(sorted(status.items())),
        "by_family": dict(sorted(by_family.items())),
        "by_source": dict(sorted(by_source.items())),
        "by_reason": dict(sorted(by_reason.items())),
    }


def _check_file(path: Path, manifest: Mapping[str, Any], *, strict_allowed: bool) -> int:
    decisions = (classify_record(record, manifest) for record in iter_jsonl(path))
    summary = _summarise(decisions)
    print(json.dumps(summary, indent=1, sort_keys=True))
    if summary["status"].get(UNKNOWN, 0):
        return 2
    if strict_allowed and summary["status"].get(DENIED, 0):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_manifest = sub.add_parser(
        "check-manifest", help="validate manifest schema and SHA-256 pin"
    )
    p_manifest.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    for name in ("check-corpus", "check-plan", "classify"):
        p = sub.add_parser(name)
        p.add_argument("path", type=Path)
        p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if name == "classify":
            p.add_argument("--allow-denied", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
    except FamilyDenyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.command == "check-manifest":
        print(
            json.dumps(
                {
                    "schema": manifest["schema"],
                    "manifest": str(args.manifest),
                    "audited_v2_rows": manifest["audited_artifact"]["rows"],
                    "denied_families": sum(
                        1
                        for spec in manifest["families"].values()
                        if spec.get("status") == DENIED
                    ),
                    "allowed_families": sum(
                        1
                        for spec in manifest["families"].values()
                        if spec.get("status") == ALLOWED
                    ),
                },
                indent=1,
                sort_keys=True,
            )
        )
        return 0
    strict = args.command != "classify" or not args.allow_denied
    return _check_file(args.path, manifest, strict_allowed=strict)


if __name__ == "__main__":
    raise SystemExit(main())
