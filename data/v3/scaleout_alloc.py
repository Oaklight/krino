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
    """Allocate by normalized deficit with iterative caps and largest-remainder rounding.

    If every remaining type is capped, the unallocatable remainder is returned as a
    shortfall (the counts sum to less than ``n_prompts``); it is never assigned to a
    zero-deficit or capped type.
    """
    if n_prompts < 0:
        raise ValueError(f"n_prompts must be non-negative, got {n_prompts!r}")
    if slack < 0 or slack_floor < 0:
        raise ValueError("slack and slack_floor must be non-negative")
    for task, target in targets.items():
        if target <= 0:
            raise ValueError(f"target for {task!r} must be positive, got {target!r}")
    weights = {task: max(0.0, float(deficits.get(task, 0.0))) / float(target)
               for task, target in targets.items()}
    caps = {task: int(max(0.0, float(deficits.get(task, 0.0))) * (1.0 + slack))
            + (slack_floor if float(deficits.get(task, 0.0)) > 0 else 0)
            for task in targets}
    counts = {task: 0.0 for task in targets}
    active = {task for task in targets if weights[task] > 0 and caps[task] > 0}
    remaining = float(n_prompts)
    while active and remaining > 1e-9:
        total_weight = sum(weights[task] for task in active)
        tentative = {task: remaining * weights[task] / total_weight for task in active}
        over = [task for task in active if counts[task] + tentative[task] > caps[task] + 1e-9]
        if not over:
            for task in active:
                counts[task] += tentative[task]
            remaining = 0.0
            break
        for task in over:
            allocation = max(0.0, caps[task] - counts[task])
            counts[task] = caps[task]
            remaining -= allocation
            active.remove(task)
    integer = {task: int(counts[task] + 1e-9) for task in targets}
    target_total = min(int(n_prompts), sum(caps.values()))
    difference = target_total - sum(integer.values())
    order = sorted(targets, key=lambda task: (-(counts[task] - integer[task]), task))
    while difference > 0:
        changed = False
        for task in order:
            if integer[task] < caps[task]:
                integer[task] += 1; difference -= 1; changed = True
                if difference == 0:
                    break
        if not changed:
            break
    while difference < 0:
        changed = False
        for task in reversed(order):
            if integer[task] > 0:
                integer[task] -= 1; difference += 1; changed = True
                if difference == 0:
                    break
        if not changed:
            break
    return integer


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
