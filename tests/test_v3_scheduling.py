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
    assert status["reservoir_preserved"] is True
    assert status["failed_marginal_bounds"]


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
