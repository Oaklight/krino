import json
from pathlib import Path

import pytest

from data.v3.scheduling import (
    allocate,
    acceptance_rates,
    atomic_json,
    count_rows,
    load_policy,
    normalized_deficits,
    snapshot_status,
    strata,
)

POLICY = Path(__file__).resolve().parents[1] / "data/v3/training_distribution.v1.json"


def test_automatic_correction_over_two_batches():
    policy = load_policy(POLICY)
    rates = {"choice": 0.5, "noul": 0.5, "score": 0.5}
    first = allocate(
        policy, {"choice": 0, "noul": 0, "score": 0}, [], rates, batch_prompts=1000
    )
    assert first["counts"] == {"choice": 450, "noul": 300, "score": 250}

    # Batch A over-produces choice and under-produces Noul. Batch B must move
    # prompts toward Noul without any manual quota edit.
    admitted_a = {"choice": 700, "noul": 100, "score": 200}
    second = allocate(policy, admitted_a, [], rates, batch_prompts=1000)
    assert second["counts"]["noul"] > first["counts"]["noul"]
    assert second["counts"]["choice"] < first["counts"]["choice"]

    # Batch B also over-produces Noul. The next directive throttles that surplus
    # and moves toward the remaining Score deficit.
    admitted_b = {"choice": 700, "noul": 800, "score": 200}
    third = allocate(policy, admitted_b, [], rates, batch_prompts=1000)
    assert third["counts"]["score"] > second["counts"]["score"]
    assert third["counts"]["noul"] < second["counts"]["noul"]


def test_fractional_inflight_yield_and_acceptance_adaptation():
    policy = load_policy(POLICY)
    plan = {"by_task": {"choice": 101, "noul": 101, "score": 101}}
    rates = {"choice": 0.25, "noul": 0.5, "score": 0.75}
    deficit, normalized = normalized_deficits(
        policy, {"choice": 0, "noul": 0, "score": 0}, [plan], rates
    )
    assert deficit["choice"] == pytest.approx(9000 - 25.25)
    assert deficit["noul"] == pytest.approx(6000 - 50.5)
    assert deficit["score"] == pytest.approx(5000 - 75.75)
    assert normalized["choice"] == pytest.approx(deficit["choice"] / 9000)

    history = [
        {
            "prompt_by_type": {"choice": 100, "noul": 100, "score": 100},
            "selected_by_type": {"choice": 25, "noul": 50, "score": 75},
        },
        {
            "prompt_by_type": {"choice": 100, "noul": 100, "score": 100},
            "selected_by_type": {"choice": 75, "noul": 50, "score": 25},
        },
    ]
    assert acceptance_rates(history, 0.5) == {"choice": 0.5, "noul": 0.5, "score": 0.5}


def test_surplus_is_throttled_and_capacity_is_enforced():
    policy = load_policy(POLICY)
    result = allocate(
        policy,
        {"choice": 9000, "noul": 0, "score": 0},
        [],
        {"choice": 0.5, "noul": 0.5, "score": 0.5},
        batch_prompts=5000,
        capacity={"choice": 0, "noul": 100, "score": 100},
    )
    assert result["surplus_throttled"] == ["choice"]
    assert result["counts"]["choice"] == 0
    assert result["counts"]["noul"] <= 100
    assert result["counts"]["score"] <= 100
    assert sum(result["counts"].values()) <= 200


def test_unknown_difficulty_and_snapshot_bounds_are_not_fabricated():
    row = {
        "question": {"type": "score", "criteria": ["a", "b"]},
        "label": 0.0,
        "domain": "unicode",
        "difficulty": None,
        "group": "p1",
    }
    prompt = {"records": [{"category": "Lo"}, {"category": "No"}]}
    values = strata(row, prompt)
    assert values["difficulty"] == "unknown"
    assert values["distractor_hardness"] == "unknown"
    assert values["subdomain"] == "unicode:mixed"
    assert values["reasoning_skill"] == "unspecified_legacy"

    policy = load_policy(POLICY)
    counts = count_rows([row], {"p1": prompt})
    status = snapshot_status(policy, counts)
    assert status["training_ready"] is False
    assert status["reservoir"] is None
    assert status["failed_marginal_bounds"]
    assert status["marginals"]["difficulty"]["score|difficulty|unknown"]["actual"] == 1
    assert status["marginals"]["difficulty"]["score|difficulty|unknown"]["monitor_only"]


def test_atomic_json_and_policy_validation(tmp_path):
    path = tmp_path / "directive.json"
    digest = atomic_json(path, {"counts": {"choice": 1, "noul": 2, "score": 3}})
    assert digest == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.read_text())["counts"]["noul"] == 2
    assert not list(tmp_path.glob("*.tmp-*"))

    policy = load_policy(POLICY)
    policy["tasks"]["choice"]["share"] = 0.5
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="share"):
        load_policy(bad)


def test_capacity_is_never_exceeded_by_remainder_correction():
    policy = load_policy(POLICY)
    result = allocate(
        policy,
        {"choice": 9, "noul": 4851, "score": 3996},
        [
            {"by_task": {"choice": 24, "noul": 332, "score": 176}},
            {"by_task": {"choice": 64, "noul": 451, "score": 916}},
        ],
        {
            "choice": 0.47753619868065394,
            "noul": 0.5539349431350231,
            "score": 0.18421504973376418,
        },
        batch_prompts=19186,
        capacity={"choice": 10034, "noul": 1020, "score": 14905},
    )
    assert result["counts"] == {"choice": 10034, "noul": 1020, "score": 4359}
    assert all(
        result["counts"][task] <= cap
        for task, cap in {"choice": 10034, "noul": 1020, "score": 14905}.items()
    )


def _balanced_counts(policy):
    from collections import Counter

    counts = {
        name: Counter()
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

    def add(task, dimension, value, number):
        counts[dimension][f"{task}|{dimension}|{value}"] += number

    target = {"choice": 9000, "noul": 6000, "score": 5000}
    for task, total in target.items():
        counts["task"][f"{task}|task|{task}"] = total
        add(task, "domain", "unicode", int(total * 0.8))
        add(task, "domain", "zone", total - int(total * 0.8))
        add(task, "difficulty", "easy", total // 2)
        add(task, "difficulty", "hard", total - total // 2)
        add(task, "subdomain", "unicode:Lo", total // 2)
        add(task, "subdomain", "unicode:Lu", total // 4)
        add(task, "subdomain", "zone", total - total // 2 - total // 4)
        add(task, "distractor_hardness", "unknown", total)
    for value, number in (("shortest_name", 7650), ("legacy", 1350)):
        add("choice", "family", value, number)
    add("noul", "family", "legacy", 6000)
    add("score", "family", "numeric_fraction", 2500)
    add("score", "family", "legacy", 2500)
    for value in ("4", "8", "32"):
        add("choice", "k_bucket", value, 3000)
    for value, number in (("true", 3000), ("false", 3000)):
        add("noul", "noul_label", value, number)
    for value, number in enumerate((833, 833, 834, 834, 833, 833)):
        add("score", "score_level", str(value), number)
    add("choice", "reasoning_skill", "lexicographic_order", 7650)
    add("choice", "reasoning_skill", "unspecified_legacy", 1350)
    add("noul", "reasoning_skill", "unspecified_legacy", 6000)
    add("score", "reasoning_skill", "proportional_counting", 2500)
    add("score", "reasoning_skill", "unspecified_legacy", 2500)
    return counts


def test_balanced_snapshot_is_training_ready():
    policy = load_policy(POLICY)
    status = snapshot_status(policy, _balanced_counts(policy), reservoir={"choice": 10})
    assert status["training_ready"] is True, status["failed_marginal_bounds"]
    assert status["reservoir"] == {"choice": 10}
    with pytest.raises(ValueError, match="non-negative"):
        snapshot_status(policy, _balanced_counts(policy), reservoir={"choice": -1})


def test_zero_budget_and_zero_acceptance_are_explicit():
    policy = load_policy(POLICY)
    zero = allocate(
        policy,
        {"choice": 0, "noul": 0, "score": 0},
        [],
        {"choice": 0.5, "noul": 0.5, "score": 0.5},
        batch_prompts=0,
    )
    assert zero["counts"] == {"choice": 0, "noul": 0, "score": 0}
    rates = acceptance_rates(
        [
            {
                "prompt_by_type": {"choice": 100, "noul": 1, "score": 1},
                "selected_by_type": {},
            }
        ],
        0.5,
    )
    assert rates == {"choice": 0.5, "noul": 0.5, "score": 0.5}


def test_zero_capacity_and_partial_capacity_maps_are_consistent():
    policy = load_policy(POLICY)
    zero = allocate(
        policy,
        {"choice": 0, "noul": 0, "score": 0},
        [],
        {"choice": 0.5, "noul": 0.5, "score": 0.5},
        batch_prompts=5,
        capacity={"choice": 0, "noul": 100, "score": 100},
    )
    assert zero["counts"]["choice"] == 0
    assert sum(zero["counts"].values()) <= 5
    partial = allocate(
        policy,
        {"choice": 0, "noul": 0, "score": 0},
        [],
        {"choice": 0.5, "noul": 0.5, "score": 0.5},
        batch_prompts=5,
        capacity={"noul": 100},
    )
    assert sum(partial["counts"].values()) == 5
    assert partial["counts"]["choice"] > 0
    assert partial["counts"]["noul"] <= 100
