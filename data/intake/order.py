"""Candidate-order safeguards for choice rows.

Public choice datasets often put the gold option first, or in a fixed slot.
A model can learn that slot. This module (1) reports the pre-shuffle gold
position per source, (2) deterministically shuffles each row's options from a
seeded per-row hash, and (3) gates the post-shuffle position distribution.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from typing import Any

SEQ_KEYS = re.compile(r"^[A-Z]$")
MIN_ROWS_FOR_GATE = 40
MAX_POSITION_DEVIATION = 0.10  # absolute, per slot, versus uniform 1/K


def _rng(seed: int, row_id: str) -> random.Random:
    h = hashlib.sha256(f"{seed}:{row_id}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def gold_position(rec: dict[str, Any]) -> int:
    return list(rec["question"]["criteria"]).index(rec["label"])


def shuffle_options(rec: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return a copy with options permuted deterministically.

    When the keys are the contiguous letters A.. the keys are reassigned in
    order after the shuffle, so key order never reveals the permutation.
    """
    crit: dict[str, str] = rec["question"]["criteria"]
    items = list(crit.items())
    _rng(seed, rec["id"]).shuffle(items)
    letters = all(SEQ_KEYS.match(k) for k in crit) and sorted(crit) == [chr(65 + i) for i in range(len(crit))]
    gold_text = crit[rec["label"]]
    if letters:
        new = {chr(65 + i): t for i, (_, t) in enumerate(items)}
        label = next(k for k, t in new.items() if t == gold_text)
    else:
        new = dict(items)
        label = rec["label"]
    out = {**rec, "question": {**rec["question"], "criteria": new}, "label": label}
    return out


def position_report(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Gold-position histogram by option count, with deviation from uniform."""
    by_k: dict[int, Counter] = {}
    for r in recs:
        if r["question"].get("type") != "choice":
            continue
        k = len(r["question"]["criteria"])
        by_k.setdefault(k, Counter())[gold_position(r)] += 1
    rows = {}
    for k, c in sorted(by_k.items()):
        n = sum(c.values())
        shares = [c.get(i, 0) / n for i in range(k)]
        rows[str(k)] = {"n": n, "shares": [round(s, 4) for s in shares], "max_deviation": round(max(abs(s - 1 / k) for s in shares), 4)}
    return rows


def position_gate(recs: list[dict[str, Any]]) -> dict[str, Any]:
    rep = position_report(recs)
    failures = [k for k, v in rep.items() if v["n"] >= MIN_ROWS_FOR_GATE and v["max_deviation"] > MAX_POSITION_DEVIATION]
    return {"passed": not failures, "failing_option_counts": failures, "by_option_count": rep, "min_rows": MIN_ROWS_FOR_GATE, "max_deviation": MAX_POSITION_DEVIATION}
