"""V3 production generator rotation: six approved free models, one disabled.

Owner directive (2026-12): only the free generators below may produce V3 questions.
The GPT family and Qwen3.8 are never allowed.  ``inkling`` is disabled because the
gateway returned HTTP 521 repeatedly; that is an availability status, not a quality
verdict, and it must not be read as one.  Re-enabling needs a new entry here.

Names are gateway model IDs.  The directive spells two of them differently; the
mapping is explicit and never applied silently.
"""

from __future__ import annotations

import re

APPROVED: tuple[str, ...] = (
    "inkling", "inkling-2-small", "ergo", "muse-spark-open",
    "nemochonk-flash", "nemochonk-nano", "beam-1.0",
)

#: model -> (status, reason). Status is availability, never quality.
DISABLED: dict[str, tuple[str, str]] = {
    "inkling": ("unavailable", "HTTP 521 on repeated calls; possibly decommissioned (owner, 2026-12-19)"),
}

DIRECTIVE_SPELLINGS: dict[str, str] = {
    "inking-2-small": "inkling-2-small",
    "nemohonk-flash": "nemochonk-flash",
    "nemohonk-nano": "nemochonk-nano",
}

_FORBIDDEN = ((r"(^|[/_-])gpt", "GPT family"), (r"qwen\s*3\.8", "Qwen3.8"))

ACTIVE: tuple[str, ...] = tuple(m for m in APPROVED if m not in DISABLED)


class GeneratorNotAllowed(ValueError):
    pass


def require_active_generator(model: str) -> str:
    name = model.strip()
    for pattern, label in _FORBIDDEN:
        if re.search(pattern, name, re.I):
            raise GeneratorNotAllowed(f"{name!r}: {label} is excluded by owner directive")
    if name in DIRECTIVE_SPELLINGS:
        raise GeneratorNotAllowed(f"{name!r} is a directive spelling; use gateway id {DIRECTIVE_SPELLINGS[name]!r}")
    if name not in APPROVED:
        raise GeneratorNotAllowed(f"{name!r} is not an approved V3 generator")
    if name in DISABLED:
        status, reason = DISABLED[name]
        raise GeneratorNotAllowed(f"{name!r} is disabled ({status}): {reason}")
    return name


def availability_record(model: str) -> dict[str, str]:
    """Provenance entry for logs/manifests; availability is kept apart from quality."""
    status, reason = DISABLED.get(model, ("active", ""))
    return {"model": model, "availability": status, "reason": reason, "quality_verdict": "not_assessed_by_this_record"}
