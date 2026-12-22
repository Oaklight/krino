"""Tests for the independent paired-effect recomputation (RQ3)."""

import numpy as np

from model.scripts import rq3_paired_analysis as pa


def test_score_rps_zero_for_confident_correct_and_large_for_wrong():
    assert pa.score_rps([10.0, 0.0, 0.0], 0) < 1e-6
    assert pa.score_rps([0.0, 0.0, 10.0], 0) > 0.5


def test_paired_block_counts_discordant_items_and_bootstrap_ci():
    a = {"1": {"correct": 1.0, "rps": 0.1, "q_type": "choice"}, "2": {"correct": 1.0, "rps": 0.2, "q_type": "choice"}, "3": {"correct": 0.0, "rps": 0.3, "q_type": "choice"}}
    b = {"1": {"correct": 0.0, "rps": 0.1, "q_type": "choice"}, "2": {"correct": 1.0, "rps": 0.2, "q_type": "choice"}, "3": {"correct": 0.0, "rps": 0.3, "q_type": "choice"}}
    pb = pa.paired_block(a, b, None)
    assert pb["n"] == 3 and abs(pb["delta_acc_pp"] - 100.0 / 3) < 1e-9
    assert pb["n_pos_items"] == 1 and pb["n_neg_items"] == 0 and "delta_rps" not in pb
    assert pb["delta_acc_ci95_pp"][0] <= pb["delta_acc_pp"] <= pb["delta_acc_ci95_pp"][1]


def test_paired_block_score_subset_reports_rps():
    a = {"s": {"correct": 0.0, "rps": 0.1, "q_type": "score"}}
    b = {"s": {"correct": 0.0, "rps": 0.3, "q_type": "score"}}
    pb = pa.paired_block(a, b, "score")
    assert pb["n"] == 1 and abs(pb["delta_rps"] + 0.2) < 1e-12
