"""Shared, torch-free semantics for the RQ3 native-readout control.

Contains the plan/order/subset/level helpers used by both the GPU evaluator
and the offline matched analysis.  Keeping them here means the analysis runs
without importing torch, and both sides use one implementation.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ORDERS = ("canonical", "reversed", "rand0", "rand1")
LEVEL_RE = re.compile(r"^(?:Option:\s*)?Level\s+(\d+):")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order_indices(name: str, k: int, item_id: str) -> list[int]:
    """Display order over natural indices, matching the RQ3 study evaluator."""
    base = list(range(k))
    if name == "canonical":
        return base
    if name == "reversed":
        return list(reversed(base))
    if name.startswith("rand"):
        rng = random.Random(f"rq3-order:{name}:{item_id}")
        rng.shuffle(base)
        return base
    raise ValueError(f"unknown order {name}")


def parse_score_levels(texts: Sequence[str]) -> list[int]:
    """Ordinal level of each score option; plan order need not be level order."""
    levels = []
    for text in texts:
        match = LEVEL_RE.match(str(text).strip())
        if not match:
            raise ValueError(f"score option has no Level prefix: {str(text)[:50]!r}")
        levels.append(int(match.group(1)))
    if sorted(levels) != list(range(len(texts))):
        raise ValueError(f"score levels are not 0..{len(texts) - 1}: {levels}")
    return levels


def softmax(values: Sequence[float]) -> list[float]:
    m = max(values)
    ex = [math.exp(v - m) for v in values]
    total = sum(ex)
    return [v / total for v in ex]


def level_distribution(scores: Sequence[float], levels: Sequence[int]) -> list[float]:
    probs = softmax(scores)
    out = [0.0] * len(probs)
    for prob, level in zip(probs, levels):
        out[level] = prob
    return out


def rps_level(prob_by_level: Sequence[float], gold_level: int) -> float:
    k = len(prob_by_level)
    if k < 2:
        return 0.0
    cum = 0.0
    total = 0.0
    for i in range(k - 1):
        cum += prob_by_level[i]
        total += (cum - (1.0 if i >= gold_level else 0.0)) ** 2
    return total / (k - 1)


def expected_level(prob_by_level: Sequence[float]) -> float:
    return sum(i * p for i, p in enumerate(prob_by_level))


def level_mae(prob_by_level: Sequence[float], gold_level: int) -> float:
    return abs(expected_level(prob_by_level) - gold_level)


def subset_spec(
    item: dict[str, Any], k_sub: int, seed: int = 0
) -> dict[str, Any] | None:
    """Same deterministic natural-option subset as the RQ3 study evaluator."""
    if k_sub < 2:
        raise ValueError("k_sub must be at least 2")
    texts = list(item["texts"])
    k = len(texts)
    if k_sub >= k:
        return None
    gold = int(item["gold"])
    rng = random.Random(f"rq2-subset:{seed}:{item['id']}:{k_sub}:{k}")
    others = [i for i in range(k) if i != gold]
    chosen = set(rng.sample(others, k_sub - 1))
    chosen.add(gold)
    indices = sorted(chosen)
    sub = dict(item)
    sub["texts"] = [texts[i] for i in indices]
    sub["gold"] = indices.index(gold)
    sub["k"] = k_sub
    return {"indices": indices, "gold_in_subset": indices.index(gold), "item": sub}


def parse_plan(
    path: Path, sha_prefix: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read plan bytes with the study's ``build_rows(..., noul_gold='role')``."""
    from model.scripts.train_panel2_lora import build_rows

    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if not actual.startswith(sha_prefix):
        raise SystemExit(f"plan sha {actual} does not start with {sha_prefix}")
    rows, split_field, masked = build_rows(raw, noul_gold="role")
    items = [
        {
            "id": r.row_id,
            "state": r.state,
            "instr": r.instructions,
            "texts": list(r.texts),
            "gold": int(r.gold),
            "q_type": r.q_type,
            "source": r.source,
            "split": r.split,
        }
        for r in rows
    ]
    return items, {
        "plan_sha256": actual,
        "split_field": split_field,
        "n_rows": len(items),
        "masked_answerable_false": int(masked),
    }
