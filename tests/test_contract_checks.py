"""Tests for the companion contract checks (krino.output_semantics/1.0)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from model.scripts import contract_checks as cc


def test_order_invariance_noul_choice_score():
    inv = cc.order_invariance(
        "noul",
        [{"p_yes": 0.8}, {"p_yes": 0.2}],
        [{"p_yes": 0.7}, {"p_yes": 0.6}],
    )
    assert inv["mean_abs_dp_yes"] == pytest.approx(0.25)
    assert inv["top1_flip"] == pytest.approx(0.5)
    ch = cc.order_invariance(
        "choice", [{"probs": [0.7, 0.2, 0.1]}], [{"probs": [0.1, 0.2, 0.7]}]
    )
    assert ch["mean_total_variation"] == pytest.approx(0.6)
    assert ch["top1_flip"] == pytest.approx(1.0)
    sc = cc.order_invariance(
        "score",
        [{"probs_by_level": [0.1, 0.7, 0.2], "levels": [0, 1, 2]}],
        [{"probs_by_level": [0.1, 0.2, 0.7], "levels": [0, 1, 2]}],
    )
    assert sc["mean_total_variation"] == pytest.approx(0.5)
    assert sc["mean_abs_expected_level_shift"] == pytest.approx(0.5)


def test_candidate_subset_invariance():
    sub = cc.candidate_subset_invariance(
        full_probs=[0.5, 0.25, 0.25],
        subset_probs=[0.5, 0.5],
        subset_indices=[0, 1],
        gold_in_subset=0,
    )
    # full restricted to subset [0,1] is [2/3, 1/3]; subset is [1/2, 1/2]
    assert sub["total_variation"] == pytest.approx(1 / 6)
    assert sub["delta_nll"] == pytest.approx(math.log((2 / 3) / 0.5))
    with pytest.raises(ValueError):
        cc.candidate_subset_invariance([1.0], [1.0], [0], 1)


def test_risk_coverage_and_aurc():
    rc = cc.risk_coverage(
        confidences=[0.99, 0.95, 0.6, 0.55, 0.4],
        losses=[0, 1, 0, 1, 1],
        coverages=[0.4, 0.8, 1.0],
    )
    assert [p["coverage"] for p in rc["points"]] == [0.4, 0.8, 1.0]
    assert [p["risk"] for p in rc["points"]] == pytest.approx([0.5, 0.5, 0.6])
    assert 0.0 <= rc["aurc"] <= 1.0
    # perfect confidence ordering gives monotone non-decreasing risk
    rc2 = cc.risk_coverage([0.9, 0.8, 0.2], [0, 0, 1], coverages=[0.3, 0.6, 1.0])
    assert [p["risk"] for p in rc2["points"]] == pytest.approx([0.0, 0.0, 1 / 3])
    with pytest.raises(ValueError):
        cc.risk_coverage([0.5], [-0.1])


def test_ordinal_threshold_and_expected_level_reliability():
    probs = [[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.2, 0.6, 0.2]]
    golds = [2, 0, 1]
    tr = cc.ordinal_threshold_reliability(probs, golds, bins=10)
    # threshold t=0: F(0) = [0.1, 0.6, 0.2] vs 1[gold<=0] = [0, 1, 0]
    assert set(tr["per_threshold"]) == {0, 1}
    assert tr["threshold_avg_ece"] >= 0.0
    er = cc.expected_level_reliability(probs, golds)
    # E[L] = 1.6, 0.4, 1.0; nearest bins: 2 (n=1, gold 2), 0 (n=1, gold 0), 1 (n=1, gold 1)
    assert er["mean_expected_level"] == pytest.approx((1.6 + 0.4 + 1.0) / 3)
    # the bins each hold one non-degenerate item, so the bias is |E[L] - gold|
    assert er["max_abs_bias"] == pytest.approx(0.4)
    # calibrated (perfect) probabilities give zero ECE and zero expected-level bias
    perfect = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert cc.ordinal_threshold_reliability(perfect, golds, bins=10)["threshold_avg_ece"] == pytest.approx(0.0)
    assert cc.expected_level_reliability(perfect, golds)["max_abs_bias"] == pytest.approx(0.0)
