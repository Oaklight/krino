"""Unit tests for the RQ3 full-study summary: pooled accuracy, gate checks and paired contrasts."""

import json

from model.scripts import rq3_learning_full_summary as fs


def _arm(root, name, seed, acc_ch, acc_noul, acc_score, flip=0.6, steps=900, loss_last=1.0):
    d = root / f"{name}_s{seed}"
    (d / "eval").mkdir(parents=True, exist_ok=True)
    logs = [{"loss": 1.5 if i < steps // 4 else loss_last, "ce": 1.0, "js": 0.01, "grad_norm": 1.0} for i in range(steps)]
    (d / "train_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in logs))
    summary = {
        "readout": "panel2" if name.startswith("panel2") else "marker_causal",
        "strategy": name.replace("marker_causal_", "").replace("panel2_", ""),
        "seed": seed, "steps": steps, "eval_stride": 1, "n_items": 3, "n_primary_items": 3, "peak_gb": 1.0, "wall_s": 1.0,
        "per_task": {
            "choice": {"n": 1, "acc": acc_ch, "acc_reverse": acc_ch, "flip_canon_vs_rev": flip, "nll_categorical": 1.0, "ece_top1": 0.1},
            "noul": {"n": 1, "acc": acc_noul, "acc_reverse": acc_noul, "nll_bernoulli": 1.0, "ece_bernoulli": 0.1},
            "score": {"n": 1, "rps": 0.2, "level_mae": 1.0, "top1_level_acc_secondary": acc_score, "nll_level": 1.0, "ece_level": 0.1},
        },
    }
    (d / "eval/summary.json").write_text(json.dumps(summary))
    preds = [
        {"id": "c", "q_type": "choice", "gold": 0, "k": 2, "scores": [float(acc_ch), 1 - float(acc_ch)]},
        {"id": "n", "q_type": "noul", "gold": 0, "k": 2, "scores": [float(acc_noul), 1 - float(acc_noul)]},
        {"id": "s", "q_type": "score", "gold": 0, "k": 3, "scores": [float(acc_score), 0.2, 0.1]},
    ]
    (d / "eval/predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds))


def test_pooled_acc_weights_tasks_by_n():
    s = {"per_task": {"choice": {"n": 2, "acc": 1.0}, "noul": {"n": 1, "acc": 0.0}, "score": {"n": 1, "top1_level_acc_secondary": 0.0}}}
    assert fs.pooled_acc(s) == 0.5


def test_summarize_seed_gate_and_paired_contrast(tmp_path):
    for st, acc in (("frozen_head", 0.0), ("joint", 1.0), ("lora", 0.2)):
        _arm(tmp_path, f"marker_causal_{st}", 42, acc, acc, acc)
    out = fs.summarize_seed(tmp_path, 42)
    assert out["gate"]["all_complete"] is False and out["gate"]["pass"] is False  # panel2 arms missing
    arms = out["arms"]
    assert arms["marker_causal_joint_s42"]["strategy"] == "joint"
    assert abs(arms["marker_causal_joint_s42"]["acc"] - 1.0) < 1e-9
    pr = [p for p in out["paired"] if p["a"] == "marker_causal_frozen_head_s42" and p["b"] == "marker_causal_joint_s42" and p["subset"] == "all"][0]
    assert pr["delta_acc_pp"] == -100.0 and pr["n"] == 3
    assert out["hypotheses"]["H_LS1_order_holds_both"] is False


def test_summarize_seed_passes_when_six_arms_meet_budget(tmp_path):
    for ro in ("marker_causal", "panel2"):
        for st in ("frozen_head", "joint", "lora"):
            _arm(tmp_path, f"{ro}_{st}", 42, 0.3, 0.5, 0.2)
    out = fs.summarize_seed(tmp_path, 42)
    assert out["gate"]["pass"] is True and out["gate"]["steps_ok"] is True
    _arm(tmp_path, "marker_causal_joint", 42, 0.3, 0.5, 0.2, loss_last=2.0)
    out = fs.summarize_seed(tmp_path, 42)
    assert out["gate"]["loss_drops"] is False and out["gate"]["pass"] is False
