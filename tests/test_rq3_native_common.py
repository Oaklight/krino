"""Torch-free tests for the shared RQ3 native-control semantics."""

from __future__ import annotations

import pytest

from model.scripts import rq3_native_common as common


def test_order_indices_match_study_definition():
    assert common.order_indices("canonical", 5, "x") == [0, 1, 2, 3, 4]
    assert common.order_indices("reversed", 5, "x") == [4, 3, 2, 1, 0]
    a = common.order_indices("rand0", 5, "x")
    b = common.order_indices("rand0", 5, "x")
    assert a == b and sorted(a) == [0, 1, 2, 3, 4]
    assert a != common.order_indices("rand1", 5, "x")
    with pytest.raises(ValueError):
        common.order_indices("shuffle", 5, "x")


def test_subset_spec_is_deterministic_and_keeps_gold():
    item = {"id": "c1", "texts": ["a", "b", "c", "d"], "gold": 2, "q_type": "choice"}
    first = common.subset_spec(item, 3, seed=0)
    second = common.subset_spec(item, 3, seed=0)
    assert first == second
    assert first["indices"] == sorted(first["indices"])
    assert 2 in first["indices"] and len(first["indices"]) == 3
    assert first["item"]["texts"] == [item["texts"][i] for i in first["indices"]]
    assert first["item"]["gold"] == first["gold_in_subset"]
    assert common.subset_spec(item, 4) is None


def test_score_level_mapping_is_not_option_index():
    levels = common.parse_score_levels(["Level 2: hi", "Level 0: lo", "Level 1: mid"])
    assert levels == [2, 0, 1]
    dist = common.level_distribution([3.0, 0.0, 1.0], levels)
    assert dist[2] > dist[1] > dist[0]
    assert common.rps_level(dist, 2) < 0.05
    assert common.level_mae(dist, 2) < 0.3
    with pytest.raises(ValueError):
        common.parse_score_levels(["Level 0: a", "Level 0: b"])


def test_softmax_normalises():
    p = common.softmax([1.0, 2.0, 3.0])
    assert sum(p) == pytest.approx(1.0)
    assert p[2] > p[1] > p[0]
