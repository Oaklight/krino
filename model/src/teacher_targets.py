"""Torch-free teacher soft targets aligned to a plan's option order.

A target file is JSONL: ``{"row_id", "probs": [...], "teacher": "jev"}`` with
``probs`` in the plan's option order (the order the trainer's codes use), so
the permutation is already applied and the file is valid for one plan only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

_LEVEL = re.compile(r"^Level\s+(\d+)\s*:")


def option_text(suffix: str) -> str:
    """The option text of a plan record suffix (``Option: <text>\\nDoes...``)."""
    body = suffix
    if "Option:" in body:
        body = body.split("Option:", 1)[1]
    return body.split("\nDoes this option", 1)[0].strip()


def aligned_probs(q_type: str, records: list[dict], question: dict, teacher: dict) -> list[float] | None:
    """Teacher probabilities in the plan's option order, or ``None`` if unmappable.

    ``records`` are the row's plan records sorted by ``option_index``.
    noul rows map to ``[P(no), P(yes)]`` (the trainer's ``texts``); choice rows
    map option text to criteria key; score rows read the ``Level k:`` prefix.
    """
    if not teacher:
        return None
    if q_type == "noul":
        if "true" not in teacher or "false" not in teacher:
            return None
        out = [float(teacher["false"]), float(teacher["true"])]
    elif q_type == "choice":
        criteria = question.get("criteria")
        if not isinstance(criteria, dict):
            return None
        by_text = {}
        for key, text in criteria.items():
            by_text.setdefault(str(text).strip(), key)
        out = []
        for rec in records:
            key = by_text.get(option_text(rec["suffix"]))
            if key is None or key not in teacher:
                return None
            out.append(float(teacher[key]))
    elif q_type == "score":
        out = []
        for rec in records:
            match = _LEVEL.match(option_text(rec["suffix"]))
            if match is None or match.group(1) not in teacher:
                return None
            out.append(float(teacher[match.group(1)]))
    else:
        return None
    total = sum(out)
    if not math.isfinite(total) or total <= 0 or any(p < 0 for p in out):
        return None
    return [p / total for p in out]


def load_targets(data: bytes, expected_sha256: str | None = None) -> tuple[dict, str]:
    """Parse the hashed bytes; returns ``({row_id: probs}, digest)``."""
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 and not digest.startswith(expected_sha256.strip().lower()):
        raise ValueError(f"teacher targets sha256 {digest} != expected {expected_sha256}")
    targets = {}
    for line in data.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        probs = rec["probs"]
        if abs(sum(probs) - 1.0) > 1e-6 or any(p < 0 for p in probs):
            raise ValueError(f"row {rec['row_id']!r}: probs are not a distribution")
        if rec["row_id"] in targets:
            raise ValueError(f"duplicate target row {rec['row_id']!r}")
        targets[rec["row_id"]] = probs
    return targets, digest
