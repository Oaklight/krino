"""Active canonical corpus policy for new runs.

Canonical v2 (``c4c07861...``) is the only active canonical corpus. Canonical
v1 snapshots and the rejected rebuilt-split v2 are immutable historical
archives. This module lets active tools reject archived or unrecognized
canonical snapshots without touching frozen artifacts, manifests, or run
records.

The guard is intentionally narrow. A file is treated as a canonical snapshot
when its SHA-256 is a known archived identity, or when its basename uses the
``krino-canonical-`` prefix. Arbitrary files with other names remain accepted
as fixtures, derived plans, or benchmark inputs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ACTIVE_CANONICAL_SHA256 = (
    "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
)
CANONICAL_NAME_PREFIX = "krino-canonical-"
ARCHIVED_CANONICAL_SHA256S = {
    "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6": "canonical v1 (published)",
    "07600293087d207e1f60537f721a83d157a4f8091d300948aa3e1709bc6f1e53": "canonical v1 (pre-#260)",
    "63b0f62b839330a4ca184db3fb1a078bb11524374d99386d1597411ba0c98cc5": "canonical v1 (rebuilt split)",
    "768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7": "canonical v2 (rejected rebuilt split)",
}


class CanonicalPolicyError(ValueError):
    """Raised when an active tool is pointed at a non-active canonical file."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_canonical_identity(
    sha256: str, name: str, *, allow_archived: bool = False
) -> str:
    """Validate a canonical identity; return the normalized digest.

    Known active v2 always passes. Known archived snapshots fail unless
    ``allow_archived`` is true. An unrecognized ``krino-canonical-*`` basename
    fails because new runs must select the active v2 artifact. Other names
    with arbitrary hashes pass so fixtures and derived inputs keep working.
    """
    digest = sha256.lower()
    if digest == ACTIVE_CANONICAL_SHA256:
        return digest
    archive_label = ARCHIVED_CANONICAL_SHA256S.get(digest)
    if archive_label is not None:
        if allow_archived:
            return digest
        raise CanonicalPolicyError(
            f"{name}: {archive_label} ({digest[:12]}...) is historical archive only; "
            f"new runs require active canonical v2 {ACTIVE_CANONICAL_SHA256[:12]}..."
        )
    if Path(name).name.startswith(CANONICAL_NAME_PREFIX):
        raise CanonicalPolicyError(
            f"{name}: unrecognized canonical snapshot {digest[:12]}...; "
            f"new runs require active canonical v2 {ACTIVE_CANONICAL_SHA256[:12]}..."
        )
    return digest


def require_active_canonical(
    path: str | Path, *, allow_archived: bool = False
) -> str:
    """Hash ``path`` and enforce the active canonical policy."""
    target = Path(path)
    digest = sha256_file(target)
    return validate_canonical_identity(
        digest, target.name, allow_archived=allow_archived
    )
