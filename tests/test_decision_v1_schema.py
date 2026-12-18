"""Validation and serialization tests for the decision-v1 schema."""

from __future__ import annotations

import json

import pytest

from data.decision_v1 import (
    DecisionV1Item,
    DecisionV1ValidationError,
    dump_decision_v1_jsonl,
    load_decision_v1_jsonl,
)


def test_minimal_hard_choice_item_is_valid():
    item = DecisionV1Item(
        id="q1",
        context="pick a color",
        candidates=["red", "blue"],
        target={"type": "hard_choice", "index": 1},
    )
    assert item.abstain is None
    assert item.metadata == {}


def test_soft_distribution_item_is_valid():
    item = DecisionV1Item(
        id="q2",
        context="rate it",
        candidates=["a", "b", "c"],
        target={"type": "soft_distribution", "probs": [0.2, 0.3, 0.5]},
    )
    assert item.target["probs"] == [0.2, 0.3, 0.5]


def test_candidates_need_at_least_two():
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(id="q", context="c", candidates=["only_one"], target={"type": "hard_choice", "index": 0})


def test_hard_choice_index_out_of_range_rejected():
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(
            id="q", context="c", candidates=["a", "b"], target={"type": "hard_choice", "index": 2}
        )


def test_soft_distribution_must_sum_to_one():
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(
            id="q",
            context="c",
            candidates=["a", "b"],
            target={"type": "soft_distribution", "probs": [0.2, 0.2]},
        )


def test_soft_distribution_length_must_match_candidates():
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(
            id="q",
            context="c",
            candidates=["a", "b", "c"],
            target={"type": "soft_distribution", "probs": [0.5, 0.5]},
        )


def test_unknown_target_type_rejected():
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(id="q", context="c", candidates=["a", "b"], target={"type": "mystery"})


@pytest.mark.parametrize("bad_abstain", ["yes", 1, 0])
def test_abstain_must_be_bool_or_none(bad_abstain):
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item(
            id="q",
            context="c",
            candidates=["a", "b"],
            target={"type": "hard_choice", "index": 0},
            abstain=bad_abstain,
        )


def test_abstain_none_is_allowed_and_distinct_from_false():
    unlabeled = DecisionV1Item(
        id="q1", context="c", candidates=["a", "b"], target={"type": "hard_choice", "index": 0}, abstain=None
    )
    not_abstaining = DecisionV1Item(
        id="q2", context="c", candidates=["a", "b"], target={"type": "hard_choice", "index": 0}, abstain=False
    )
    assert unlabeled.abstain is None
    assert not_abstaining.abstain is False
    assert unlabeled.abstain is not not_abstaining.abstain


def test_noul_is_a_two_candidate_hard_choice_special_case():
    item = DecisionV1Item.noul(id="n1", context="is it red", label=True)
    assert item.candidates == ["yes", "no"]
    assert item.target == {"type": "hard_choice", "index": 0}

    item_false = DecisionV1Item.noul(id="n2", context="is it red", label=False)
    assert item_false.target == {"type": "hard_choice", "index": 1}


def test_to_dict_from_dict_round_trip():
    item = DecisionV1Item(
        id="q1",
        context="pick",
        candidates=["a", "b", "c"],
        target={"type": "soft_distribution", "probs": [0.1, 0.1, 0.8]},
        abstain=True,
        metadata={"teacher": "jev", "provenance": "gold"},
    )
    restored = DecisionV1Item.from_dict(item.to_dict())
    assert restored == item


def test_json_round_trip_through_dict():
    item = DecisionV1Item(
        id="q1", context="pick", candidates=["a", "b"], target={"type": "hard_choice", "index": 0}, abstain=None
    )
    blob = json.dumps(item.to_dict())
    restored = DecisionV1Item.from_dict(json.loads(blob))
    assert restored == item
    assert restored.abstain is None


def test_jsonl_round_trip(tmp_path):
    items = [
        DecisionV1Item(id="q1", context="c1", candidates=["a", "b"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(
            id="q2",
            context="c2",
            candidates=["x", "y", "z"],
            target={"type": "soft_distribution", "probs": [0.3, 0.3, 0.4]},
            abstain=False,
            metadata={"teacher": "jev"},
        ),
    ]
    path = tmp_path / "items.jsonl"
    dump_decision_v1_jsonl(items, str(path))
    restored = load_decision_v1_jsonl(str(path))
    assert restored == items
