"""Contract v1.0 output semantics: level parsing, task-specific metrics, calibrators (torch-free)."""

import math
import random

import pytest

from model.evaluation import output_semantics as osem


def test_parse_score_levels_permuted_and_invalid():
    texts = ["Level 2: high", "Level 0: low", "Level 1: mid"]
    assert osem.parse_score_levels(texts) == [2, 0, 1]
    with pytest.raises(ValueError):
        osem.parse_score_levels(["Level 0: a", "Level 0: b"])
    with pytest.raises(ValueError):
        osem.parse_score_levels(["no level prefix", "Level 1: b"])


def test_level_distribution_maps_by_level_not_option_index():
    levels = [2, 0, 1]
    scores = [3.0, 0.0, 1.0]  # strongest option is level 2, second is level 1
    p = osem.level_distribution(scores, levels)
    assert abs(sum(p) - 1.0) < 1e-12
    assert p[2] > p[1] > p[0]
    assert abs(osem.expected_level(p) - (p[1] + 2 * p[2])) < 1e-12
    # wrong index-based RPS differs from the ordinal one on this permuted item
    assert osem.rps_level(p, 2) < 0.05
    assert osem.level_mae(p, 2) < 0.3


def test_binary_and_categorical_proper_metrics():
    assert osem.brier_binary(0.9, 1) == pytest.approx(0.01)
    assert osem.brier_binary(0.9, 0) == pytest.approx(0.81)
    assert osem.brier_categorical([1.0, 0.0], 0) == 0.0
    assert osem.brier_categorical([0.5, 0.5], 0) == pytest.approx(0.5)
    assert osem.nll_binary([0.5, 0.5], [0, 1]) == pytest.approx(math.log(2))


def test_ece_binary_and_reliability_bins_sum_to_one():
    p = [0.9] * 50 + [0.1] * 50
    y = [1] * 45 + [0] * 5 + [0] * 50
    rb = osem.reliability_bins(p, y, bins=10)
    assert sum(b["n"] for b in rb) == 100
    assert osem.ece_from_bins(rb) == pytest.approx(0.05, abs=1e-9)


def test_fit_temperature_reduces_nll_on_overconfident_data():
    rng = random.Random(0)
    logits, golds = [], []
    for _ in range(400):
        z = [rng.gauss(0, 3) for _ in range(5)]
        g = (
            max(range(5), key=lambda i: z[i])
            if rng.random() < 0.55
            else rng.randrange(5)
        )
        logits.append(z)
        golds.append(g)
    t = osem.fit_temperature(logits, golds)
    assert t > 0
    before = osem._nll_scale(logits, golds, 1.0)
    after = osem._nll_scale(logits, golds, 1.0 / t)
    assert after < before


def test_binary_affine_and_ordinal_and_vector_calibrators():
    rng = random.Random(1)
    m = [rng.gauss(0, 2) for _ in range(400)]
    y = [1 if (1 / (1 + math.exp(-(1.5 * x + 0.2)))) > rng.random() else 0 for x in m]
    a, b = osem.fit_binary_affine(m, y)
    assert 1.0 < a < 2.0
    probs, golds = [], []
    for _ in range(300):
        z = [rng.gauss(0, 2) for _ in range(5)]
        probs.append(osem.softmax(z))
        golds.append(
            rng.randrange(5)
            if rng.random() < 0.5
            else max(range(5), key=lambda i: z[i])
        )
    par = osem.fit_ordinal_cumulative(probs, golds)
    cal = osem.apply_ordinal_cumulative(probs[0], par)
    assert abs(sum(cal) - 1.0) < 1e-9 and all(x >= 0 for x in cal)
    logits = [[rng.gauss(0, 2) for _ in range(5)] for _ in range(200)]
    gs = [
        rng.randrange(5) if rng.random() < 0.5 else max(range(5), key=lambda i: z[i])
        for z in logits
    ]
    vp = osem.fit_vector_choice(logits, gs)
    assert osem.apply_vector_choice(logits[0], vp) != []


def test_evaluate_predictions_per_task_no_mixed_all():
    plan = {
        "c1": {"texts": ["a", "b", "c"], "gold": 1},
        "n1": {"texts": ["no", "yes"], "gold": 1},
        "s1": {"texts": ["Level 2: hi", "Level 0: lo", "Level 1: mid"], "gold": 0},
    }
    preds = [
        {
            "id": "c1",
            "q_type": "choice",
            "gold": 1,
            "k": 3,
            "scores": [0.0, 2.0, 1.0],
            "scores_rev": [0.0, 2.0, 1.0],
        },
        {
            "id": "n1",
            "q_type": "noul",
            "gold": 1,
            "k": 2,
            "scores": [0.0, 1.0],
            "scores_rev": [0.0, 1.0],
        },
        {
            "id": "s1",
            "q_type": "score",
            "gold": 0,
            "k": 3,
            "scores": [3.0, 0.0, 1.0],
            "scores_rev": [3.0, 0.0, 1.0],
        },
    ]
    out = osem.evaluate_predictions(preds, plan)
    assert "all" not in out
    assert set(out["per_task"]) == {"choice", "noul", "score"}
    assert out["per_task"]["score"]["level_mae"] < 0.2
    assert out["per_task"]["noul"]["brier_bernoulli"] == pytest.approx(
        osem.brier_binary(1 / (1 + math.exp(-1)), 1)
    )
    assert "reliability_level" in out["per_task"]["score"]


def test_calibration_refuses_overlapping_ids():
    from model.scripts.rq2_post_calibration import calibrate_and_evaluate

    plan = {"n1": {"texts": ["no", "yes"], "gold": 1}}
    p = [
        {
            "id": "n1",
            "q_type": "noul",
            "gold": 1,
            "k": 2,
            "scores": [0.0, 1.0],
            "scores_rev": [1.0, 0.0],
        }
    ]
    with pytest.raises(ValueError):
        calibrate_and_evaluate(p, p, plan)


def test_noul_vector_affine_has_single_margin_factor():
    from model.scripts.rq2_post_calibration import apply_noul_vector_affine

    z = [0.3, -0.4]
    a, b = 1.7, -0.2
    m = z[1] - z[0]
    p_yes = osem.softmax(apply_noul_vector_affine(z, a, b))[1]
    expect = 1.0 / (1.0 + math.exp(-(a * m + b)))
    assert p_yes == pytest.approx(expect, abs=1e-12)
    # the double-margin form would give sigmoid(2*(a*m+b)); guard against it
    assert p_yes != pytest.approx(1.0 / (1.0 + math.exp(-2 * (a * m + b))), abs=1e-6)


def test_calibration_choice_uses_temperature_only_and_score_reports_scales():
    from model.scripts.rq2_post_calibration import calibrate_and_evaluate

    rng = random.Random(3)
    plan, cal, tst = {}, [], []
    for i in range(60):
        k = 4
        z = [rng.gauss(0, 2) for _ in range(k)]
        g = (
            max(range(k), key=lambda j: z[j])
            if rng.random() < 0.5
            else rng.randrange(k)
        )
        rid = f"c{i}"
        plan[rid] = {"texts": [f"opt{j}" for j in range(k)], "gold": g}
        (cal if i < 40 else tst).append(
            {
                "id": rid,
                "q_type": "choice",
                "gold": g,
                "k": k,
                "scores": z,
                "scores_rev": z,
            }
        )
    for i in range(60):
        # score with levels intentionally permuted relative to option slots
        levels = [2, 0, 1, 3]
        texts = [f"Level {lv}: text" for lv in levels]
        # logits aligned to option slots; expected level distribution
        z = [rng.gauss(0, 2) for _ in range(4)]
        gopt = rng.randrange(4)
        rid = f"s{i}"
        plan[rid] = {"texts": texts, "gold": gopt}
        (cal if i < 40 else tst).append(
            {
                "id": rid,
                "q_type": "score",
                "gold": gopt,
                "k": 4,
                "scores": z,
                "scores_rev": z,
            }
        )
    out = calibrate_and_evaluate(cal, tst, plan)
    assert set(out["per_task"]["choice"]) == {"pre", "temperature"}
    score = out["per_task"]["score"]
    assert "temperature" in score and "ordinal_cumulative" in score
    metrics = score["pre"]
    assert set(metrics["ece_level_by_level_count"]) == {"4"}
    assert "order_tv_mean" in metrics and "order_expected_level_shift_mean" in metrics
