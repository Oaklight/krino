"""Fail-closed allowlist of LLM generators permitted for Krino V3 data production.

Owner directive (2026-12): V3 synthetic-data generation may use only six free
generator models; one of them (``inkling``) is currently disabled as unavailable.  The GPT family (including GPT-5.6 Luna) and Qwen3.8-27B are
excluded.  This module is the single place that list lives.  Every generation
entry point calls :func:`require_allowed_generator` before it builds a request, so
a model that is not on the list raises instead of falling through.

The allowlist names gateway model IDs exactly as the gateway reports them in its
model listing.  The directive wrote two of the names with spellings that the
gateway does not carry (``inking-2-small`` and ``nemohonk-*``); those map to
``inkling-2-small`` and ``nemochonk-*``.  The mapping is explicit in
:data:`DIRECTIVE_SPELLINGS` and is *not* applied silently: a caller that passes a
directive spelling gets a :class:`GeneratorNotAllowed` that names the gateway ID.

Stdlib only.
"""

from __future__ import annotations

import re

#: Gateway model IDs approved for V3 generation, in the directive's order.
#: ``inkling`` is not here: see :data:`UNAVAILABLE_GENERATORS`.
ALLOWED_GENERATORS: tuple[str, ...] = (
    "inkling-2-small",
    "ergo",
    "muse-spark-open",
    "nemochonk-flash",
    "nemochonk-nano",
    "beam-1.0",
)

#: Owner-approved models that are currently disabled because the gateway cannot
#: serve them.  This is an availability fact, not a quality verdict: no quality
#: metric is attributed to these models.  Re-enable by moving the ID back into
#: :data:`ALLOWED_GENERATORS` after a successful request.
UNAVAILABLE_GENERATORS: dict[str, str] = {
    "inkling": "HTTP 521 (origin unreachable) on repeated requests, 2026-12-19; possibly decommissioned; "
    "disabled from rotation by owner update",
}

#: Spellings used in the owner directive that differ from the gateway IDs.
DIRECTIVE_SPELLINGS: dict[str, str] = {
    "inking-2-small": "inkling-2-small",
    "nemohonk-flash": "nemochonk-flash",
    "nemohonk-nano": "nemochonk-nano",
}

#: Model-name patterns that are explicitly forbidden.  The allowlist alone is
#: sufficient; this list only makes the error message say *why* for the models the
#: owner named.
FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(^|[/_-])gpt", "GPT family is excluded by owner directive"),
    (r"qwen\s*3\.8", "Qwen3.8 is excluded by owner directive (no quota)"),
)

#: The default Krino used before the directive.  Kept as a record of what old
#: ``*_llm_confounders.jsonl`` rows were generated with; it is never used as a
#: default and :func:`require_allowed_generator` rejects it.
LEGACY_CONFOUNDER_MODEL = "Qwen/Qwen3.8-27B"


class GeneratorNotAllowed(ValueError):
    """Raised when a generator model is not on the V3 allowlist."""


def _normalise(model: str) -> str:
    return model.strip()


def forbidden_reason(model: str) -> str | None:
    """Return why ``model`` is explicitly forbidden, or ``None``."""
    name = _normalise(model).lower()
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, name):
            return reason
    return None


def require_allowed_generator(model: str) -> str:
    """Return ``model`` if it is an allowed generator, otherwise raise.

    The check is exact string equality against :data:`ALLOWED_GENERATORS`.  There
    is no prefix match, no case folding and no alias expansion, so a typo fails
    closed.

    Args:
        model: Gateway model ID requested by the caller.

    Returns:
        The same model ID, unchanged.

    Raises:
        GeneratorNotAllowed: If ``model`` is empty, forbidden, a directive
            spelling, or simply not on the list.
    """
    if not isinstance(model, str) or not model.strip():
        raise GeneratorNotAllowed("generator model is empty")
    if model in ALLOWED_GENERATORS:
        return model
    if model in UNAVAILABLE_GENERATORS:
        raise GeneratorNotAllowed(f"{model!r} is unavailable: {UNAVAILABLE_GENERATORS[model]}")
    if model in DIRECTIVE_SPELLINGS:
        raise GeneratorNotAllowed(
            f"{model!r} is the directive spelling; use the gateway ID "
            f"{DIRECTIVE_SPELLINGS[model]!r}"
        )
    reason = forbidden_reason(model)
    if reason:
        raise GeneratorNotAllowed(f"{model!r} is not allowed: {reason}")
    raise GeneratorNotAllowed(
        f"{model!r} is not on the V3 generator allowlist {list(ALLOWED_GENERATORS)}"
    )
