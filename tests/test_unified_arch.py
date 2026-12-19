"""Torch-free tests for the unified architecture spec, task transform and factorial API."""

from __future__ import annotations

import math

import pytest

from model.evaluation import lmhead_readout as lh
from model.src import unified_arch as ua
from model.src.option_budget import OptionBudgetError

BUDGET = ua.MatchedBudget("abc", 1_000_000, 500, 8, "adamw", 1e-4, 0, "head+markers")


def test_readout_table_matches_the_layout_library_arms():
    for name, spec in ua.READOUTS.items():
        if spec.lmhead_arm is not None:
            assert spec.lmhead_arm in lh.ARMS, name
    assert set(ua.PRIMARY_READOUTS) == {
        "pointwise",
        "panel2",
        "chain",
        "tree",
        "joint_marker",
    }
    assert (
        not ua.READOUTS["pairwise"].primary and not ua.READOUTS["pairwise"].single_joint
    )


@pytest.mark.parametrize("k", [2, 8, 64, 256, 512])
def test_forward_and_sequence_counts(k):
    assert ua.READOUTS["pointwise"].n_forwards(k) == k
    assert ua.READOUTS["pointwise"].n_sequences(k) == k
    for name in ("panel2", "chain", "tree", "joint_marker"):
        assert ua.READOUTS[name].n_forwards(k) == 1
        assert ua.READOUTS[name].n_sequences(k) == 1
    assert ua.READOUTS["pairwise"].n_forwards(k, shortlist=3) == 7


def test_visibility_declarations():
    assert ua.candidate_visibility("pointwise", 4) == [1, 1, 1, 1]
    assert ua.candidate_visibility("tree", 4) == [4, 4, 4, 4]
    assert ua.candidate_visibility("panel2", 4) == [4, 4, 4, 4]
    assert ua.candidate_visibility("joint_marker", 4) == [1, 2, 3, 4]
    assert ua.READOUTS["joint_marker"].visibility == ua.VIS_FULL_VIA_DECIDE


def test_declared_visibility_agrees_with_the_layout_library():
    texts = [f"option {i}" for i in range(6)]
    ids = lh.stable_ids(6)
    d2n = list(range(6))
    tree = lh.set_awareness(lh.layout_list_score("s", "q", texts, ids, d2n, "tree"))
    chain = lh.set_awareness(lh.layout_list_score("s", "q", texts, ids, d2n, "causal"))
    assert tree["min"] == 1.0 and chain["min"] == 1.0  # slots follow the whole list
    marker = lh.set_awareness(lh.layout_marker_causal("s", "q", texts, ids, d2n))
    assert marker["min"] == pytest.approx(1 / 6)  # the first marker sees one candidate


def test_budget_error_is_both_legacy_classes():
    with pytest.raises(ua.ContextBudgetError) as exc:
        ua.check_window(101, 100, "joint")
    assert isinstance(exc.value, lh.PromptTooLong) and isinstance(
        exc.value, OptionBudgetError
    )
    assert "refusing to truncate" in str(exc.value)
    ua.check_window(100, 100, "joint")


def test_to_outputs_per_task():
    c = ua.to_outputs("choice", [0.0, 1.0, 2.0])
    assert (
        sum(c["cand_probs"]) == pytest.approx(1.0)
        and c["cand_probs"][2] > c["cand_probs"][0]
    )
    n = ua.to_outputs("noul", [0.0, 2.0])
    assert n["p_yes"] == pytest.approx(1 / (1 + math.exp(-2.0)))
    s = ua.to_outputs("score", [0.0, 0.0, 0.0, 0.0])
    assert s["expected_level"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        ua.to_outputs("noul", [0.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        ua.to_outputs("choice", [0.0, float("nan")])
    with pytest.raises(ValueError):
        ua.to_outputs("choice", [])


def test_plan_is_a_full_grid_and_refuses_diagnostics_by_default():
    cells = ua.build_plan(
        ["base", "reranker"], ["pointwise", "tree", "joint_marker"], BUDGET
    )
    assert len(cells) == 6 and all(c.primary for c in cells)
    ua.assert_matched(cells)
    with pytest.raises(ValueError, match="diagnostic"):
        ua.build_plan(["base"], ["pairwise"], BUDGET)
    assert not ua.build_plan(["base"], ["pairwise"], BUDGET, include_diagnostic=True)[
        0
    ].primary
    with pytest.raises(ValueError, match="unknown family"):
        ua.build_plan(["qwen"], ["tree"], BUDGET)


@pytest.mark.parametrize(
    "field,value",
    [
        ("steps", 501),
        ("train_tokens", 1),
        ("learning_rate", 3e-4),
        ("data_sha256", "x"),
        ("optimizer", "sgd"),
    ],
)
def test_matched_budget_names_the_field_that_differs(field, value):
    from dataclasses import replace

    cells = ua.build_plan(["base"], ["tree"], BUDGET) + ua.build_plan(
        ["reranker"], ["tree"], replace(BUDGET, **{field: value})
    )
    with pytest.raises(ua.BudgetMismatch, match=field):
        ua.assert_matched(cells)


def test_factorial_effects_and_interaction():
    acc = {
        ("base", "pointwise"): 0.40,
        ("reranker", "pointwise"): 0.50,
        ("base", "tree"): 0.45,
        ("reranker", "tree"): 0.46,
    }
    eff = ua.factorial_effects(acc, "pointwise")
    assert eff["family_effect"]["pointwise"] == pytest.approx(0.10)
    assert eff["interaction"]["tree"] == pytest.approx(0.01 - 0.10)
    assert eff["readout_effect"]["base"]["tree"] == pytest.approx(0.05)
    del acc[("base", "tree")]
    with pytest.raises(ValueError, match="missing cell"):
        ua.factorial_effects(acc, "pointwise")


def test_paired_counts_requires_same_items():
    r = ua.paired_counts([True, True, False, False], [True, False, True, False])
    assert (r["a_only"], r["b_only"], r["n"]) == (1, 1, 4) and r["mcnemar_p"] == 1.0
    with pytest.raises(ValueError):
        ua.paired_counts([True], [True, False])
