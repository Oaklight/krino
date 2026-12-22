"""Tests for the paired orders/cross-K contrast helpers."""

from model.scripts import rq3_orders_k_paired as pk


def test_parse_tag_variants():
    assert pk.parse_tag("marker_causal_lora_s43") == {"tag": "marker_causal_lora_s43", "readout": "marker_causal", "strategy": "lora", "seed": 43, "budget": 900}
    assert pk.parse_tag("ext1800_panel2_joint_s42")["budget"] == 1800 and pk.parse_tag("ext1800_panel2_joint_s42")["strategy"] == "joint"


def test_paired_and_paired_ck_deltas():
    a = {"items": {"1": {"order_acc_mean": 1.0, "order_tv_mean": 0.1}, "2": {"order_acc_mean": 0.5, "order_tv_mean": 0.3}},
         "cross_k": {"1": {"2": {"tv": 0.1, "acc_subset": 1.0}}, "2": {"2": {"tv": 0.2, "acc_subset": 0.0}}}}
    b = {"items": {"1": {"order_acc_mean": 0.5, "order_tv_mean": 0.2}, "2": {"order_acc_mean": 0.5, "order_tv_mean": 0.4}},
         "cross_k": {"1": {"2": {"tv": 0.3, "acc_subset": 0.0}}, "2": {"2": {"tv": 0.2, "acc_subset": 0.0}}}}
    pb = pk.paired(a, b, ["1", "2"], "order_acc_mean", 100.0)
    assert pb["n"] == 2 and abs(pb["delta"] - 25.0) < 1e-9 and pb["n_pos_items"] == 1
    ck = pk.paired_ck(a, b, ["1", "2"], "2", "tv")
    assert ck["n"] == 2 and abs(ck["delta"] + 0.1) < 1e-9
