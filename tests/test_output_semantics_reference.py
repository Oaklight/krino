"""Contract tests for the independent reference output_semantics_reference.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from model.scripts import output_semantics_reference as os_


def test_contract_version_is_pinned():
    assert os_.CONTRACT_VERSION == "krino.output_semantics/1.0"


def test_noul_is_independent_bernoulli():
    p1 = os_.noul_p_yes([0.0, 2.0], ["no", "yes"])
    p2 = os_.noul_p_yes([1.0, -1.0], ["no", "yes"])
    assert p1 == pytest.approx(1 / (1 + math.exp(-2)))
    assert p2 == pytest.approx(1 / (1 + math.exp(2)))
    # no cross-item normalisation: each item keeps its own p_yes
    m = os_.noul_metrics([p1, p2], [1, 0])
    assert m["n"] == 2
    assert m["acc"] == 1.0
    assert m["brier"] == pytest.approx(((p1 - 1) ** 2 + (p2 - 0) ** 2) / 2)


def test_noul_text_order_is_enforced():
    with pytest.raises(ValueError):
        os_.noul_p_yes([0.0, 1.0], ["yes", "no"])


def test_score_levels_must_be_contiguous_and_unique():
    assert os_.parse_score_levels(["Level 2: b", "Level 0: a", "Level 1: c"]) == [2, 0, 1]
    with pytest.raises(ValueError):
        os_.parse_score_levels(["Level 0: a", "Level 2: c"])
    with pytest.raises(ValueError):
        os_.parse_score_levels(["Level 1: a", "Level 1: b"])
    with pytest.raises(ValueError):
        os_.parse_score_level("no marker here")


def test_score_probs_are_mapped_to_ordinal_levels():
    texts = ["Level 2: high", "Level 0: low", "Level 1: mid"]
    logits = [0.0, 2.0, 1.0]
    probs, levels = os_.score_probs_by_level(logits, texts)
    assert levels.tolist() == [0, 1, 2]
    raw = os_.softmax(logits)
    assert probs.tolist() == pytest.approx([raw[1], raw[2], raw[0]])
    assert probs.sum() == pytest.approx(1.0)


def test_score_metrics_ignore_option_permutation():
    texts = ["Level 0: a", "Level 1: b", "Level 2: c", "Level 3: d"]
    logits = [0.5, -1.0, 2.0, 0.2]
    gold_index = 2  # the Level 2 option
    perm = [2, 0, 3, 1]
    p, lv = os_.score_probs_by_level(logits, texts)
    p_perm, lv_perm = os_.score_probs_by_level([logits[i] for i in perm], [texts[i] for i in perm])
    assert lv.tolist() == lv_perm.tolist() == [0, 1, 2, 3]
    assert p.tolist() == pytest.approx(p_perm.tolist())
    gold_perm = perm.index(gold_index)
    m1 = os_.score_metrics([p], [lv.tolist()], [2])
    m2 = os_.score_metrics([p_perm], [lv_perm.tolist()], [2])
    assert m1["rps"] == pytest.approx(m2["rps"])
    assert m1["expected_level_mae"] == pytest.approx(m2["expected_level_mae"])
    assert m1["nll"] == pytest.approx(m2["nll"])
    # expected level uses Level N, not option position
    expected = float(np.dot(np.arange(4), p))
    assert m1["expected_level_mae"] == pytest.approx(abs(expected - 2))
    assert m1["rps"] == pytest.approx(
        ((p[0] - 0) ** 2 + (p[0] + p[1] - 0) ** 2 + (p[0] + p[1] + p[2] - 1) ** 2) / 3
    )
    assert gold_perm is not None


def test_choice_metrics_conditional_on_set():
    p = [0.1, 0.6, 0.3]
    m = os_.choice_metrics([p], [1])
    assert m["acc"] == 1.0
    assert m["nll"] == pytest.approx(-math.log(0.6))
    y = np.array([0.0, 1.0, 0.0])
    assert m["brier_multiclass"] == pytest.approx(float(np.sum((np.array(p) - y) ** 2)))
    # renormalised rows are accepted, and a smaller candidate set is a
    # different conditioning event
    m2 = os_.choice_metrics([[0.25, 0.75]], [1])
    assert m2["nll"] == pytest.approx(-math.log(0.75))
    # a smaller candidate set is a different conditioning event
    small = os_.choice_metrics([[2 / 3, 1 / 3]], [0])
    assert small["nll"] == pytest.approx(-math.log(2 / 3))


def test_reliability_bins_and_ece():
    curve = os_.reliability_probability([0.05, 0.15, 0.95, 0.99], [0, 0, 1, 1], bins=10)
    assert curve["n"] == 4
    assert curve["ece"] == pytest.approx(0.065)
    top = os_.reliability_top1([0.9, 0.9, 0.2], [1, 0, 0], bins=10)
    assert top["ece"] == pytest.approx((2 / 3) * abs(0.9 - 0.5) + (1 / 3) * abs(0.2 - 0.0))


def test_temperature_fit_minimises_nll_and_is_permutation_equivariant():
    rng = np.random.default_rng(3)
    n, k = 120, 4
    gold = rng.integers(0, k, n)
    z = rng.normal(0, 0.2, (n, k))
    for i in range(n):
        z[i, gold[i]] += 0.6  # gold mass is spread out; model is under-confident
    par = os_.fit_temperature(z, gold.tolist())
    assert par["T"] < 1.0  # sharpening lowers NLL here
    raw_nll = os_.score_metrics(
        [os_.softmax(z[i]) for i in range(n)], [list(range(k))] * n, gold.tolist()
    )["nll"]
    cal = os_.score_metrics(
        [os_.apply_temperature(z[i], par) for i in range(n)],
        [list(range(k))] * n,
        gold.tolist(),
    )["nll"]
    assert cal < raw_nll
    # permuting option order of every item leaves temperature NLL unchanged
    perm = [2, 0, 3, 1]
    z_perm = [z[i][perm].tolist() for i in range(n)]
    gold_perm = [perm.index(int(g)) for g in gold]
    par2 = os_.fit_temperature(z_perm, gold_perm)
    assert par2["T"] == pytest.approx(par["T"], rel=1e-6)


def test_score_calibrators_to_be_used_on_holdout_improve_nll_and_keep_terms():
    rng = np.random.default_rng(7)
    n, L = 500, 5
    true = np.clip(rng.normal(2.0, 1.1, n).round().astype(int), 0, L - 1)
    z = np.array([-np.abs(np.arange(L) - true[i]) + rng.normal(0, 0.25, L) for i in range(n)]) * 3.0
    texts = [f"Level {j}: r{j}" for j in range(L)]
    fit_ex = [{"logits": z[i].tolist(), "texts": texts, "gold": int(true[i])} for i in range(n // 2)]
    ev_idx = range(n // 2, n)
    ev_ex = [{"logits": z[i].tolist(), "texts": texts, "gold": int(true[i])} for i in ev_idx]
    golds = [int(true[i]) for i in ev_idx]

    def nll_of(method, params=None):
        ps = []
        for e in ev_ex:
            if method == "none":
                pr = os_.apply_calibrator("score", "none", {}, e["logits"], e["texts"])
            else:
                pr = os_.apply_calibrator("score", method, params, e["logits"], e["texts"])
            assert float(np.sum(pr["probs_by_level"])) == pytest.approx(1.0)
            assert float(np.min(pr["probs_by_level"])) >= 0.0
            ps.append(pr["probs_by_level"])
        return os_.score_metrics(ps, [list(range(L))] * len(ps), golds)

    raw = nll_of("none")
    for method in ("temperature", "vector", "ordinal"):
        par = os_.fit_calibrator("score", method, fit_ex)
        m = nll_of(method, par)
        assert m["nll"] < raw["nll"]
    # ordinal calibration is monotone in level and respects permutation order
    ord_par = os_.fit_calibrator("score", "ordinal", fit_ex)
    th = np.asarray(ord_par["thresholds"])
    assert np.all(np.diff(th) > 0)
    assert ord_par["slope"] > 0
    e = ev_ex[0]
    perm = [4, 1, 3, 0, 2]
    a = os_.apply_calibrator("score", "ordinal", ord_par, e["logits"], e["texts"])
    b = os_.apply_calibrator(
        "score", "ordinal", ord_par, [e["logits"][j] for j in perm], [e["texts"][j] for j in perm]
    )
    assert a["probs_by_level"].tolist() == pytest.approx(b["probs_by_level"].tolist(), abs=1e-12)


def test_choice_rejects_vector_and_ordinal_calibration():
    ex = [{"logits": [0.0, 1.0, 2.0], "texts": ["a", "b", "c"], "gold": 1}]
    for method in ("vector", "ordinal"):
        with pytest.raises(ValueError):
            os_.fit_calibrator("choice", method, ex)


def test_noul_calibrators_improve_overconfident_predictions():
    rng = np.random.default_rng(11)
    n = 600
    p_true = rng.uniform(0.05, 0.95, n)
    y = (rng.uniform(size=n) < p_true).astype(int)
    margin = np.log(p_true / (1 - p_true)) * 3.0
    z = np.stack([np.zeros(n), margin], axis=1)
    fit_ex = [{"logits": z[i].tolist(), "texts": ["no", "yes"], "gold": int(y[i])} for i in range(n // 2)]
    ev = range(n // 2, n)
    p_raw = [os_.noul_p_yes(z[i], ["no", "yes"]) for i in ev]
    raw = os_.noul_metrics(p_raw, [int(y[i]) for i in ev])
    for method in ("temperature", "platt"):
        par = os_.fit_calibrator("noul", method, fit_ex)
        p_cal = [os_.apply_calibrator("noul", method, par, z[i].tolist(), ["no", "yes"])["p_yes"] for i in ev]
        m = os_.noul_metrics(p_cal, [int(y[i]) for i in ev])
        assert m["nll"] < raw["nll"]
        assert m["brier"] < raw["brier"]


def test_order_invariance_and_subset_invariance():
    a = [{"p_yes": 0.8}, {"p_yes": 0.2}]
    b = [{"p_yes": 0.7}, {"p_yes": 0.6}]
    inv = os_.order_invariance("noul", a, b)
    assert inv["mean_abs_dp_yes"] == pytest.approx(0.25)
    assert inv["top1_flip"] == pytest.approx(0.5)
    ch = os_.order_invariance(
        "choice",
        [{"probs": [0.7, 0.2, 0.1]}],
        [{"probs": [0.1, 0.2, 0.7]}],
    )
    assert ch["mean_total_variation"] == pytest.approx(0.6)
    assert ch["top1_flip"] == pytest.approx(1.0)
    sub = os_.candidate_subset_invariance(
        full_probs=[0.5, 0.25, 0.25],
        subset_probs=[0.5, 0.5],
        subset_indices=[0, 1],
        gold_in_subset=0,
    )
    # full restricted to subset [0,1] is [2/3, 1/3]; subset is [1/2, 1/2]
    assert sub["total_variation"] == pytest.approx(1 / 6)
    assert sub["delta_nll"] == pytest.approx(math.log((2 / 3) / 0.5))


def test_risk_coverage_curve():
    rc = os_.risk_coverage(
        confidences=[0.99, 0.95, 0.6, 0.55, 0.4],
        losses=[0, 1, 0, 1, 1],
        coverages=[0.4, 0.8, 1.0],
    )
    assert [p["coverage"] for p in rc["points"]] == [0.4, 0.8, 1.0]
    assert [p["risk"] for p in rc["points"]] == pytest.approx([0.5, 0.5, 0.6])
    assert 0.0 <= rc["aurc"] <= 1.0
    with pytest.raises(ValueError):
        os_.risk_coverage([0.5], [-1.0])
