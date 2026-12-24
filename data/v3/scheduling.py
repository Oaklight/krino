"""Automatic hierarchical deficit scheduling for the persistent wave3 worker.

The scheduler is deliberately policy-driven. It subtracts admitted counts and
fractional expected in-flight yield, prioritizes normalized deficits, adapts to
observed acceptance, and never discards valid surplus. Unknown difficulty and
distractor hardness remain monitored strata, not fabricated targets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

TASKS = ("choice", "noul", "score")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def atomic_json(path: str | Path, value: Mapping[str, Any]) -> str:
    """Write one immutable-generation JSON document and return its SHA-256."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode()
    temporary = destination.with_name(destination.name + f".tmp-{os.getpid()}")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return sha256_bytes(data)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def load_policy(path: str | Path) -> dict[str, Any]:
    policy = json.loads(Path(path).read_text())
    if policy.get("schema") != "krino.training_distribution/v1":
        raise ValueError("unsupported training distribution schema")
    if set(policy["tasks"]) != set(TASKS):
        raise ValueError("policy tasks must be exactly choice/noul/score")
    if not math.isclose(
        sum(float(policy["tasks"][task]["share"]) for task in TASKS),
        1.0,
        abs_tol=1e-9,
    ):
        raise ValueError("task shares must sum to one")
    if sum(int(policy["tasks"][task]["target"]) for task in TASKS) != int(
        policy["target_rows"]
    ):
        raise ValueError("task targets must sum to target_rows")
    return policy


def position(row: Mapping[str, Any]) -> int | None:
    """Return the zero-based gold position using the row's original key order."""
    if row["question"]["type"] != "choice":
        return None
    keys = list(row["question"]["criteria"])
    return keys.index(row["label"])


def _canonical_level(value: Any) -> str:
    """Canonical string for numeric score levels (0.0 and 0 must agree)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(number)) if number.is_integer() else str(number)


def strata(
    row: Mapping[str, Any], prompt: Mapping[str, Any] | None = None
) -> dict[str, str]:
    """Deterministic taxonomy; unmeasured difficulty is never inferred."""
    task = row["question"]["type"]
    family = row.get("family") or (prompt or {}).get("family") or "legacy"
    result = {
        "task": task,
        "domain": str(row.get("domain") or "unknown"),
        "family": f"{task}/{family}",
        "difficulty": str(row.get("difficulty") or "unknown"),
        "subdomain": "unknown",
        "reasoning_skill": {
            "shortest_name": "lexicographic_order",
            "numeric_fraction": "proportional_counting",
        }.get(family, "unspecified_legacy"),
        "distractor_hardness": "unknown",
    }
    if task == "choice":
        result["k_bucket"] = str(row.get("option_count") or "unknown")
        pos = position(row)
        result["position"] = str(pos) if pos is not None else "unknown"
    elif task == "noul":
        result["noul_label"] = str(row.get("label")).lower()
    else:
        result["score_level"] = _canonical_level(row.get("label"))
    prompt = prompt or {}
    categories = {
        str(record.get("category", "unknown"))[:1]
        for record in prompt.get("records", [])
    }
    if row.get("domain") == "unicode" and categories:
        result["subdomain"] = "unicode:" + (
            "mixed" if len(categories) > 1 else next(iter(categories))
        )
    elif row.get("domain") == "zone":
        result["subdomain"] = "zone"
    return result


def empty_counts() -> Counter:
    return Counter()


def count_rows(
    rows: Iterable[Mapping[str, Any]],
    prompts: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Counter]:
    """Count actual rows by task and each enabled hierarchical dimension."""
    prompts = prompts or {}
    counts = {
        name: empty_counts()
        for name in (
            "task",
            "domain",
            "family",
            "difficulty",
            "k_bucket",
            "noul_label",
            "score_level",
            "position",
            "subdomain",
            "reasoning_skill",
            "distractor_hardness",
        )
    }
    for row in rows:
        values = strata(row, prompts.get(row.get("group")))
        for name, counter in counts.items():
            value = values.get(name)
            if value is not None:
                counter[f"{values['task']}|{name}|{value}"] += 1
    return counts


def expected_yield(
    plan: Mapping[str, Any], rates: Mapping[str, float], default_rate: float
) -> dict[str, float]:
    """Fractional expected accepted rows; never round in-flight yield to integers."""
    result = {}
    for task in TASKS:
        prompts = int(plan.get("by_task", plan.get("per_task", {})).get(task, 0))
        result[task] = prompts * float(rates.get(task, default_rate))
    return result


def acceptance_rates(
    history: Iterable[Mapping[str, Any]], default_rate: float
) -> dict[str, float]:
    """Observed selected/prompts rates by task, with explicit fallback."""
    selected = Counter()
    prompts = Counter()
    for event in history:
        for task in TASKS:
            prompts[task] += int(event.get("prompt_by_type", {}).get(task, 0))
            selected[task] += int(event.get("selected_by_type", {}).get(task, 0))
    return {
        task: (
            selected[task] / prompts[task]
            if prompts[task] and selected[task]
            else default_rate
        )
        for task in TASKS
    }


def normalized_deficits(
    policy: Mapping[str, Any],
    admitted: Mapping[str, int],
    in_flight: Iterable[Mapping[str, Any]],
    rates: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    default_rate = float(policy["scheduler"]["default_acceptance_rate"])
    expected = {task: 0.0 for task in TASKS}
    for plan in in_flight:
        for task, value in expected_yield(plan, rates, default_rate).items():
            expected[task] += value
    deficit = {
        task: float(policy["tasks"][task]["target"])
        - int(admitted.get(task, 0))
        - expected[task]
        for task in TASKS
    }
    normalized = {
        task: deficit[task] / float(policy["tasks"][task]["target"]) for task in TASKS
    }
    return deficit, normalized


def allocate(
    policy: Mapping[str, Any],
    admitted: Mapping[str, int],
    in_flight: Iterable[Mapping[str, Any]],
    rates: Mapping[str, float],
    *,
    batch_prompts: int | None = None,
    capacity: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Allocate prompt counts by normalized deficit and observed acceptance.

    Surplus strata receive zero new prompts. Required prompts are deficit divided
    by observed acceptance, then scaled to the requested batch and source capacity.
    """
    plans = list(in_flight)
    deficit, normalized = normalized_deficits(policy, admitted, plans, rates)
    default_rate = float(policy["scheduler"]["default_acceptance_rate"])
    required = {
        task: max(0.0, deficit[task]) / max(1e-9, float(rates.get(task, default_rate)))
        for task in TASKS
    }
    total_required = sum(required.values())
    requested = int(
        policy["scheduler"]["default_batch_prompts"]
        if batch_prompts is None
        else batch_prompts
    )
    if requested < 0:
        raise ValueError("batch_prompts must be non-negative")
    capacity = capacity or {}

    def cap_of(task: str) -> int:
        return max(0, int(capacity.get(task, requested))) if capacity else requested

    def useful_limit(task: str) -> int:
        if deficit[task] <= 0:
            return 0
        return min(cap_of(task), max(0, math.ceil(required[task] - 1e-9)))

    target_total = min(requested, sum(useful_limit(task) for task in TASKS))
    if total_required > 0:
        raw = {task: target_total * required[task] / total_required for task in TASKS}
    else:
        raw = {task: 0.0 for task in TASKS}

    if capacity:
        scale = min(
            1.0,
            min(
                (
                    cap_of(task) / max(1.0, raw[task])
                    for task in TASKS
                    if raw[task] > 0 and cap_of(task) > 0
                ),
                default=1.0,
            ),
        )
        raw = {task: value * scale for task, value in raw.items()}
    counts = {task: min(int(round(raw[task])), useful_limit(task)) for task in TASKS}
    # Surplus and zero-capacity strata never receive rounding leftovers.
    for task in TASKS:
        if useful_limit(task) <= 0:
            counts[task] = 0
    # Deterministic largest-remainder correction to the useful total.
    difference = target_total - sum(counts.values())
    while difference > 0:
        eligible = [task for task in TASKS if useful_limit(task) > counts[task]]
        if not eligible:
            break
        task = min(eligible, key=lambda item: (-(raw[item] - counts[item]), item))
        counts[task] += 1
        difference -= 1
    while difference < 0:
        eligible = [task for task in TASKS if counts[task] > 0]
        if not eligible:
            break
        task = min(eligible, key=lambda item: (raw[item] - counts[item], item))
        counts[task] -= 1
        difference += 1
    if any(value < 0 for value in counts.values()):
        raise ValueError("negative allocation after remainder correction")
    return {
        "counts": counts,
        "raw_counts": raw,
        "required_prompts": required,
        "deficit": deficit,
        "normalized_deficit": normalized,
        "expected_in_flight": {
            task: sum(expected_yield(plan, rates, default_rate)[task] for plan in plans)
            for task in TASKS
        },
        "acceptance_rates": dict(rates),
        "capacity": dict(capacity),
        "surplus_throttled": [task for task in TASKS if deficit[task] <= 0],
    }


def _task_total(counts: Mapping[str, Counter], task: str) -> int:
    return int(counts.get("task", Counter()).get(f"{task}|task|{task}", 0))


def _monitor_dimension(
    dimension: str,
    spec: Mapping[str, Any],
    counts: Mapping[str, Counter],
    applies_to: Iterable[str],
) -> dict[str, Any]:
    """Monitor concentration/coverage dimensions that have no value targets."""
    observed_counts = counts.get(dimension, Counter())
    report: dict[str, Any] = {}
    for task in applies_to:
        total = _task_total(counts, task)
        prefix = f"{task}|{dimension}|"
        entries = {
            key[len(prefix) :]: int(value)
            for key, value in observed_counts.items()
            if key.startswith(prefix)
        }
        for value, actual in sorted(entries.items()):
            share = actual / total if total else 0.0
            entry: dict[str, Any] = {"actual": actual, "actual_share": share}
            if "max_share" in spec:
                entry["max_share"] = float(spec["max_share"])
                entry["max_ok"] = share <= float(spec["max_share"]) + 1e-12
            report[f"{task}|{dimension}|{value}"] = entry
        if dimension == "subdomain" and "minimum_coverage" in spec:
            known = sum(
                actual for value, actual in entries.items() if value != "unknown"
            )
            coverage = known / total if total else 0.0
            entry = {
                "actual": known,
                "actual_share": coverage,
                "minimum_coverage": float(spec["minimum_coverage"]),
                "min_ok": coverage + 1e-12 >= float(spec["minimum_coverage"]),
            }
            report[f"{task}|{dimension}|__coverage__"] = entry
    return report


def marginal_report(
    policy: Mapping[str, Any], counts: Mapping[str, Counter]
) -> dict[str, Any]:
    """Report target/actual/deficit and enabled concentration/coverage bounds."""
    report = {}
    for dimension, spec in policy["dimensions"].items():
        applies_to = tuple(spec.get("applies_to") or TASKS)
        if dimension in {
            "position",
            "subdomain",
            "reasoning_skill",
            "distractor_hardness",
        }:
            report[dimension] = _monitor_dimension(dimension, spec, counts, applies_to)
            continue
        values = spec.get("values") or spec.get("values_by_task", {})
        dimension_report = {}
        for task in applies_to:
            task_values = (
                values.get(task, values) if "values_by_task" in spec else values
            )
            task_target = int(policy["tasks"][task]["target"])
            for value, rule in task_values.items():
                if rule.get("share", 0) == 0 and not rule.get("monitor_only"):
                    continue
                key = f"{task}|{dimension}|{value}"
                actual = int(counts.get(dimension, Counter()).get(key, 0))
                target = task_target * float(rule.get("share", 0.0))
                entry = {
                    "target": target,
                    "actual": actual,
                    "deficit": target - actual,
                    "actual_share": actual / task_target if task_target else 0.0,
                }
                if rule.get("monitor_only"):
                    entry["monitor_only"] = True
                else:
                    if "max_share" in rule:
                        entry["max_share"] = float(rule["max_share"])
                        entry["max_ok"] = (
                            entry["actual_share"] <= float(rule["max_share"]) + 1e-12
                        )
                    if "min_share" in rule:
                        entry["min_share"] = float(rule["min_share"])
                        entry["min_ok"] = entry["actual_share"] + 1e-12 >= float(
                            rule["min_share"]
                        )
                dimension_report[key] = entry
        report[dimension] = dimension_report
    return report


def snapshot_status(
    policy: Mapping[str, Any],
    counts: Mapping[str, Counter],
    *,
    reservoir: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if reservoir is not None:
        for task, value in reservoir.items():
            if task not in TASKS:
                raise ValueError(f"unknown reservoir task {task!r}")
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"reservoir count for {task} must be a non-negative int"
                )
    marginals = marginal_report(policy, counts)
    failures = []
    for dimension, entries in marginals.items():
        for key, entry in entries.items():
            if entry.get("max_ok") is False or entry.get("min_ok") is False:
                failures.append(key)
    return {
        "training_ready": not failures,
        "reservoir": dict(reservoir) if reservoir is not None else None,
        "failed_marginal_bounds": failures,
        "marginals": marginals,
        "note": (
            "Unbalanced snapshots are withheld; reservoir counts are caller-supplied "
            "and independently verified only by the caller"
        ),
    }
