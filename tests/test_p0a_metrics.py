"""Torch-free paired metrics for the P0-A curriculum pilot."""
from model.scripts import position_bias_probe as probe  # noqa: F401  (torch-free import)
from experiments.rq2_scale_20261221 import p0a_metrics as pm


def _row(sid, k, run, family, top1, slot, correct, gold=0):
    return {"sample_id": sid, "item_k": k, "k": k, "run_index": run,
            "order_family": family, "top1": top1, "top1_slot": slot,
            "correct": correct, "gold": gold,
            "scores": [0.0, 1.0]}


def test_item_metrics_accuracy_flip_and_slot_tv():
    rows = [
        _row("a", 2, 0, "canonical", 0, 0, True),
        _row("a", 2, 1, "reverse", 1, 0, False),
    ]
    m = pm.item_metrics(rows)
    assert m["acc"] == 0.5
    assert m["flip"] == 1.0
    assert m["slot_tv_item"] == 0.5  # both top-1s land in slot 0
    assert m["canonical_correct"] is True


def test_paired_contrast_uses_same_items_and_mcnemar():
    a = {"x": {"acc": 1.0, "flip": 0.0, "slot_tv_item": 0.1, "margin_mean": 0.2,
               "canonical_correct": True},
         "y": {"acc": 0.0, "flip": 0.2, "slot_tv_item": 0.3, "margin_mean": 0.1,
               "canonical_correct": False}}
    b = {"x": {"acc": 0.5, "flip": 0.1, "slot_tv_item": 0.2, "margin_mean": 0.1,
               "canonical_correct": True},
         "y": {"acc": 0.0, "flip": 0.0, "slot_tv_item": 0.1, "margin_mean": 0.2,
               "canonical_correct": False}}
    rng = __import__("random").Random(0)
    out = pm.contrast(a, b, ["x", "y"], rng, n_boot=50)
    assert out["n_items"] == 2
    assert out["delta_acc"] == 0.25
    assert out["canonical_a_only"] == 0 and out["canonical_b_only"] == 0
