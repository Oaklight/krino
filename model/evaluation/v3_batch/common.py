"""Shared constants, errors and hashing for the V3 batch evaluation framework.

Vocabulary matches the registry (``data/v3/recipe.py``): three mutually
exclusive task types, ``tool_api`` as an orthogonal capability tag that never
takes task quota, and the split names ``train``, ``eval`` and ``protected_eval``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

TASKS = ("choice", "noul", "score")
TOOL_TAG = "tool_api"
IDENTITY_PERM = "identity"

# The only split this framework reads.  ``dev`` is accepted as a spelling of
# the registry's ``eval`` split for development-set files that predate it.
DEV_SPLITS = frozenset({"eval", "dev"})
# Named so a rejected row says why.  Any split not in DEV_SPLITS is refused
# whether or not it appears here; this list only improves the message.
SEALED_SPLITS = frozenset({"protected_eval", "heldout", "test", "official", "sealed"})

# Benchmark families are evaluation-only.  This is a floor: a spec may add
# families, never remove them.  Names are compared after ``normalize_family``.
BENCHMARK_FAMILY_FLOOR = (
    "arc",
    "mmlu",
    "boolq",
    "race",
    "fever",
    "hellaswag",
    "piqa",
    "commonsenseqa",
    "glue",
    "sst2",
    "stsb",
    "squad",
    "beir",
    "bfcl",
    "jevbench",
    "banking77",
    "clinc",
    "sst",
    "sst5",
    "anli",
    "mnli",
    "winogrande",
    "multirc",
    "logiqa",
    "swag",
    "tabfact",
    "agnews",
    "yelp",
    "hotpotqa",
    "longbench",
    # Seeded-domain sources and their relatives (recipe v3.2/v3.3). Whole-token
    # match, fail closed: an id containing the word "drop" or "quality" hits.
    "mednli",
    "contractnli",
    "codesearchnet",
    "2wikimultihopqa",
    "2wiki",
    "musique",
    "typeddecisions",
    "drop",
    "quality",
)

# Canonical V2 failed the owner's leakage gate and is quarantined: it must not
# appear in V3 train, eval or export, and nothing here may relax that.  Names
# are matched by ``family_hits`` against corpus, family and dev-set ids.  This
# is a floor; the gate's status is not read or changed by this package.
QUARANTINED_CORPORA = (
    "canonicalv2",
    "canonical",
    "krinocanonical",
    "heldout6400",
    "dev800",
    "v2",
)

SCHEMA_SPEC = "krino.v3.batch_eval_spec/1"
SCHEMA_REGISTRY = "krino.v3.batch_registry/1"
SCHEMA_MANIFEST = "krino.v3.batch_eval_manifest/1"
SCHEMA_REPORT = "krino.v3.batch_eval_report/1"


class V3BatchError(ValueError):
    """Base error.  Messages join every problem found so one run shows all."""


class SpecError(V3BatchError):
    """The experiment spec is invalid."""


class ContractError(V3BatchError):
    """A registry manifest violates the registry-to-eval contract."""


class SealedDataError(V3BatchError):
    """A row came from a split this framework must never read."""


class QuarantinedDataError(SealedDataError):
    """A row, batch or dev set derives from a quarantined corpus (canonical V2)."""


class IngestError(V3BatchError):
    """A results file is malformed or internally inconsistent."""


def canonical_json(obj: Any) -> str:
    """Canonical JSON text used for every hash; same form as the registry."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    """sha256 hex digest of ``canonical_json(obj)``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """sha256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def normalize_family(name: str) -> str:
    """Lower-case and strip separators so ``Hella-Swag`` equals ``hellaswag``."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def family_hits(name: str, denylist: set[str] | frozenset[str]) -> bool:
    """True if ``name`` is, or contains as whole tokens, a denylisted family.

    ``mmlu_train``, ``squad-v2``, ``Hella Swag`` and ``HellaSwag`` all hit.
    Tokens are alphanumeric runs; runs of up to three adjacent tokens are also
    joined, so ``common_sense_qa`` matches ``commonsenseqa``.  A substring
    inside a longer word does not hit (``research`` is not ``arc``).
    """
    import re

    tokens = [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]
    for i in range(len(tokens)):
        for width in (1, 2, 3):
            if i + width <= len(tokens) and "".join(tokens[i : i + width]) in denylist:
                return True
    return normalize_family(name) in denylist


def largest_remainder(total: int, weights: dict[str, Any]) -> dict[str, int]:
    """Split integer ``total`` by ``weights`` exactly, ties broken by key order."""
    from fractions import Fraction

    fr = {k: Fraction(str(v)) for k, v in weights.items()}
    weight_sum = sum(fr.values())
    if weight_sum <= 0:
        raise V3BatchError("weights must have a positive sum")
    exact = {k: total * v / weight_sum for k, v in fr.items()}
    out = {k: int(e) for k, e in exact.items()}
    leftover = total - sum(out.values())
    order = sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))
    for key in order[:leftover]:
        out[key] += 1
    return out
