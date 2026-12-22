"""Tests for the RQ3 multi-order/cross-K analysis helpers."""

import math

from model.scripts import rq3_orders_k_analysis as ok


def test_tv_and_rps_basics():
    assert ok.tv([1.0, 0.0], [0.0, 1.0]) == 1.0
    assert ok.tv([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert ok.rps([10.0, 0.0], 0) < 1e-6
    assert ok.rps([0.0, 10.0], 0) > 0.9


def test_arm_metrics_order_agreement_and_cross_k(tmp_path):
    d = tmp_path / "arm"
    d.mkdir()
    base = {"id": "c1", "q_type": "choice", "source": "s", "gold": 0, "k": 2, "dup_option_text": False}
    for name, scores in (("canonical", [1.0, 0.0]), ("reversed", [1.0, 0.0]), ("rand0", [1.0, 0.0]), ("rand1", [0.0, 1.0])):
        (d / f"predictions.{name}.jsonl").write_text(__import__("json").dumps({**base, "scores": scores}) + "\n")
    (d / "cross_k.jsonl").write_text(__import__("json").dumps({"id": "c1", "k_sub": 2, "k_natural": 4, "gold_natural": 0, "indices": [0, 1], "gold_in_subset": 0, "scores": [1.0, 0.0]}) + "\n")
    m = ok.arm_metrics(d)
    assert m["n_primary"] == 1 and abs(m["acc_mean_across_orders"] - 0.75) < 1e-9
    assert m["order_prediction_agreement"] == 0.0
    assert m["cross_k"]["2"]["mean_tv"] == 0.0 and m["cross_k"]["2"]["acc_subset"] == 1.0
