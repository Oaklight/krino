"""Tests for the RQ3 native-control semantics and matched analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model.scripts import rq3_native_common as common
from model.scripts import rq3_native_control_analysis as nc


def _item(rid, q_type, texts, gold):
    return {"id": rid, "q_type": q_type, "texts": list(texts), "gold": gold}


def _write_order(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


ORDERS = ("canonical", "reversed", "rand0", "rand1")


def _arm_dir(tmp_path, name="native_marker_causal_s42", n=4, duplicate=False):
    d = tmp_path / name
    d.mkdir()
    plan = {
        "c1": _item("c1", "choice", ["a", "b", "c"], 1),
        "n1": _item("n1", "noul", ["no", "yes"], 1),
        "s1": _item("s1", "score", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0),
        "cdup": _item("cdup", "choice", ["same", "same"], 0),
    }
    base = {
        "c1": {
            "q_type": "choice",
            "source": "synthetic",
            "gold": 1,
            "k": 3,
            "dup_option_text": False,
        },
        "n1": {
            "q_type": "noul",
            "source": "synthetic",
            "gold": 1,
            "k": 2,
            "dup_option_text": False,
        },
        "s1": {
            "q_type": "score",
            "source": "synthetic",
            "gold": 0,
            "k": 3,
            "dup_option_text": False,
        },
        "cdup": {
            "q_type": "choice",
            "source": "synthetic",
            "gold": 0,
            "k": 2,
            "dup_option_text": True,
        },
    }
    scores = {
        "c1": [0.0, 2.0, 1.0],
        "n1": [0.0, 2.0],
        "s1": [3.0, 0.0, 1.0],
        "cdup": [1.0, 0.0],
    }
    orders = {}
    for order in ORDERS:
        rows = []
        for iid, meta in base.items():
            rec = {"id": iid, **meta, "scores": scores[iid]}
            rows.append(rec)
        _write_order(d / f"predictions.{order}.jsonl", rows)
        orders[order] = rows
    # Cross-K rows for both choice items; the primary one is c1.
    cross = [
        {
            "id": "c1",
            "k_sub": 2,
            "k_natural": 3,
            "gold_natural": 1,
            "indices": [0, 1],
            "gold_in_subset": 1,
            "scores": [0.0, 2.0],
        }
    ]
    (d / "cross_k.jsonl").write_text("\n".join(json.dumps(r) for r in cross) + "\n")
    meta = {
        "schema": "krino.rq3_native_control/v1",
        "tag": name,
        "arm": {
            "tag": name,
            "readout": "marker_causal",
            "strategy": "native_pretrained",
            "seed": 42,
            "budget": 0,
        },
        "checkpoint_sha256": "b" * 64,
        "eval_plan_sha256": "p" * 64,
        "orders": list(ORDERS),
        "n_items": len(base),
        "n_cross_k_rows": 1,
        "file_sha256": {
            p.name: nc.sha256_file(p)
            for p in d.iterdir()
            if p.name.startswith("predictions.") or p.name == "cross_k.jsonl"
        },
        "control_init": {"kind": "pretrained_native_lm_head"},
        "source_arm": {
            "tag": "marker_causal_frozen_head_s42",
            "strategy": "frozen_head",
        },
    }
    (d / "meta.json").write_text(json.dumps(meta))
    return d, plan


def test_order_indices_are_shared_with_existing_instrument():
    pytest.importorskip("torch")
    from model.scripts import rq3_eval_orders_k as eo

    assert eo.order_indices("canonical", 4, "x") == [0, 1, 2, 3]
    assert eo.order_indices("reversed", 4, "x") == [3, 2, 1, 0]
    assert eo.order_indices("rand0", 4, "x") == eo.order_indices("rand0", 4, "x")


def test_task_metrics_use_levels_and_exclude_duplicate_rows(tmp_path):
    arm_dir, plan = _arm_dir(tmp_path)
    metrics, check = nc.task_item_metrics(arm_dir, plan)
    assert check["n_primary"] == 3
    assert check["duplicate_option_rows_excluded"] == 1
    assert metrics["choice"]["c1"]["canonical_acc"] == 1.0
    assert metrics["noul"]["n1"]["canonical_acc"] == 1.0
    # Strongest score option is Level 2, so the gold level is 2, not index 0.
    assert metrics["score"]["s1"]["gold_level"] == 2.0
    assert metrics["score"]["s1"]["rps"] == pytest.approx(
        common.rps_level(common.level_distribution([3.0, 0.0, 1.0], [2, 0, 1]), 2)
    )
    # The index-based alternative is wrong here; the test must not pass if
    # level mapping is dropped.
    assert metrics["score"]["s1"]["rps"] != pytest.approx(
        common.rps_level(common.softmax([3.0, 0.0, 1.0]), 2)
    )
    assert metrics["score"]["s1"]["level_top1_acc"] == 1.0


def test_verify_arm_dir_and_mutation(tmp_path):
    arm_dir, _ = _arm_dir(tmp_path)
    meta, problems = nc.verify_arm_dir(
        arm_dir, "p" * 64, expected_items=4, expected_cross_k=1
    )
    assert problems == []
    assert meta["source_arm"]["strategy"] == "frozen_head"
    # Mutation 1: wrong plan.
    meta["eval_plan_sha256"] = "x" * 64
    (arm_dir / "meta.json").write_text(json.dumps(meta))
    _, problems = nc.verify_arm_dir(
        arm_dir, "p" * 64, expected_items=4, expected_cross_k=1
    )
    assert any("plan sha mismatch" in p for p in problems)
    # Mutation 2: pointwise source is not the frozen-head control.
    meta["eval_plan_sha256"] = "p" * 64
    meta["source_arm"]["strategy"] = "lora"
    (arm_dir / "meta.json").write_text(json.dumps(meta))
    _, problems = nc.verify_arm_dir(
        arm_dir, "p" * 64, expected_items=4, expected_cross_k=1
    )
    assert any("source strategy" in p for p in problems)


def test_discover_native_dirs_reports_duplicate_tags(tmp_path):
    """Two runs with one tag must not silently pick one directory."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    for d in (first, second):
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"tag": "native_marker_causal_s42"}))
    found, problems = nc.discover_native_dirs(tmp_path)
    assert found == {"native_marker_causal_s42": first}
    assert len(problems) == 1 and "duplicate native tag" in problems[0]


def test_discover_native_dirs_glob_separates_repro_from_full(tmp_path):
    full = tmp_path / "full_marker_causal_frozen_head_s42"
    repro = tmp_path / "repro_marker_causal"
    for d in (full, repro):
        d.mkdir()
        (d / "meta.json").write_text(json.dumps({"tag": "native_marker_causal_s42"}))
    found, problems = nc.discover_native_dirs(tmp_path, "full_*")
    assert found == {"native_marker_causal_s42": full}
    assert problems == []
    _found_all, problems_all = nc.discover_native_dirs(tmp_path, "*")
    assert problems_all and "duplicate native tag" in problems_all[0]


def test_paired_metric_and_cross_k_direction():
    a = {"i1": {"x": 1.0}, "i2": {"x": 0.0}}
    b = {"i1": {"x": 0.0}, "i2": {"x": 0.0}}
    got = nc.paired_metric(a, b, ["i1", "i2"], "x")
    assert got["n"] == 2 and got["delta"] == pytest.approx(0.5)
    assert got["n_pos_items"] == 1 and got["n_neg_items"] == 0
    cka = {"i1": {"2": {"tv": 0.1, "acc_subset": 1.0, "acc_full_restricted": 1.0}}}
    ckb = {"i1": {"2": {"tv": 0.2, "acc_subset": 0.0, "acc_full_restricted": 1.0}}}
    rows = nc.paired_cross_k(cka, ckb, ["i1"])
    tv = next(r for r in rows if r["metric"] == "tv")
    assert tv["n"] == 1 and tv["delta"] == pytest.approx(-0.1)


def test_native_pretrained_is_not_pointwise_native_doc():
    """Guard the readout definition in the evaluator's help/source contract."""
    source = Path(nc.__file__).read_text()
    assert "native LM-head readout" in source
    assert "no head, no LoRA state" in source
