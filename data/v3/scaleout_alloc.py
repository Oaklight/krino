"""Deficit-driven batch allocation for V3 production (stdlib only).

Cumulative type targets are fixed by the training recipe.  A new batch is sized
from the remaining deficit of each type after subtracting admitted rows and the
expected accepted yield of in-flight batches, never from raw prompt counts.
Allocation is proportional to the *normalized* deficit (deficit / target), so a
type that is equally far behind in proportion receives an equal share even when
its absolute target differs.  A type with no deficit receives nothing, and no
type is overshot by more than a fixed slack (default 25%).
"""

from __future__ import annotations

from typing import Mapping


def normalized_allocation(deficits: Mapping[str, float], targets: Mapping[str, float],
                          n_prompts: int, slack: float = 0.25, slack_floor: int = 10) -> dict[str, int]:
    """Return per-type prompt counts for ``n_prompts`` given remaining deficits."""
    if n_prompts < 0:
        raise ValueError(f"n_prompts must be non-negative, got {n_prompts!r}")
    if slack < 0:
        raise ValueError(f"slack must be non-negative, got {slack!r}")
    for t, target in targets.items():
        if target <= 0:
            raise ValueError(f"target for {t!r} must be positive, got {target!r}")
    weights = {}
    for t in targets:
        d = max(0.0, float(deficits.get(t, 0.0)))
        weights[t] = d / float(targets[t]) if d > 0 else 0.0
    total_w = sum(weights.values())
    if total_w <= 0 or n_prompts == 0:
        return {t: 0 for t in targets}
    counts = {t: int(round(n_prompts * weights[t] / total_w)) for t in targets}
    for t in counts:
        d = max(0.0, float(deficits.get(t, 0.0)))
        cap = int(d * (1.0 + slack)) + (slack_floor if d > 0 else 0)
        if d <= 0:
            counts[t] = 0
        else:
            counts[t] = min(counts[t], cap)
    # Reconcile rounding on the largest positive weight, never on a zero-deficit type.
    diff = n_prompts - sum(counts.values())
    order = sorted((t for t in targets if weights[t] > 0), key=lambda t: (-weights[t], t))
    i = 0
    while diff != 0 and order:
        t = order[i % len(order)]
        d = max(0.0, float(deficits.get(t, 0.0)))
        cap = int(d * (1.0 + slack)) + slack_floor
        if diff > 0 and counts[t] < cap:
            counts[t] += 1; diff -= 1
        elif diff < 0 and counts[t] > 0:
            counts[t] -= 1; diff += 1
        i += 1
        if i > 10 * n_prompts + 100:
            break
    return counts


def expected_inflight(batches: list[dict], yields: Mapping[str, float]) -> dict[str, float]:
    """Expected accepted rows from batches that are still in flight or handed off."""
    out = {t: 0.0 for t in yields}
    for b in batches:
        if b.get("status") not in ("running", "merged", "complete_handoff"):
            continue
        for t, n in (b.get("by_task") or {}).items():
            if t in out:
                out[t] += float(n) * float(yields[t])
    return out


def remaining_deficits(targets: Mapping[str, float], admitted: Mapping[str, float],
                       inflight: Mapping[str, float]) -> dict[str, float]:
    """Target minus admitted minus expected in-flight, floored at zero."""
    return {t: max(0.0, float(targets[t]) - float(admitted.get(t, 0.0)) - float(inflight.get(t, 0.0)))
            for t in targets}
