"""Paired per-item log tests (torch-free)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from model.evaluation import position_bias as pb
from model.scripts import paired_per_item as ppi


def _write(path: Path, meta: dict, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in [meta, *rows]))


def _meta(**over):
    m = {"record": "meta", "config_sha256": "cfg", "probe_seed": 0,
         "data": {"rows_sha256": "r", "exploratory": False},
         "adapter_sha256": "ad", "head": "retained", "battery": {"n_random": 1}}
    m.update(over)
    return m


def _rows(sample_id, arm, scores_by_order, gold=0, config="cfg"):
    rows = []
    for i, (fam, d2n, scores) in enumerate(scores_by_order):
        rows.append({"record": "item", "config_sha256": config, "sample_id": sample_id,
                     "head": "retained", "arm": arm, "k": 2, "item_k": 2,
                     "distractors": "random", "long_factor": 1, "group": {"tier": "choice"},
                     "run_index": i, "order_family": fam, "display_to_natural": d2n,
                     "gold": gold, "top1": 0, "correct": True, "scores": scores,
                     "code_of_slot": None})
    return rows


def test_records_and_exact_mcnemar():
    rows_a = []
    rows_b = []
    for i in range(10):
        # arm a always picks gold 0; arm b picks gold on even items only
        rows_a += _rows(f"i{i}", "a", [("canonical", [0, 1], [2.0, 0.0]),
                                        ("reverse", [1, 0], [0.0, 2.0])], gold=0)
        if i % 2 == 0:
            rows_b += _rows(f"i{i}", "b", [("canonical", [0, 1], [2.0, 0.0]),
                                            ("reverse", [1, 0], [0.0, 2.0])], gold=0)
        else:
            rows_b += _rows(f"i{i}", "b", [("canonical", [0, 1], [0.0, 2.0]),
                                            ("reverse", [1, 0], [2.0, 0.0])], gold=0)
    a = {"meta": {"arm": "a", "adapter_sha256": "aaaa", "k": "2", "distractors": "random",
                  "long_factor": 1, "probe_seed": 0, "data": {"rows_sha256": "r"}, "tier": "choice"},
         "recs": ppi.records_from_rows(rows_a), "path": "a.per_item.jsonl"}
    b = {"meta": {"arm": "b", "adapter_sha256": "bbbb", "k": "2", "distractors": "random",
                  "long_factor": 1, "probe_seed": 0, "data": {"rows_sha256": "r"}, "tier": "choice"},
         "recs": ppi.records_from_rows(rows_b), "path": "b.per_item.jsonl"}
    comp = ppi.paired_compare(a, b, n_boot=200)
    assert comp["n_items"] == 10
    assert comp["acc_a"] == 1.0 and comp["acc_b"] == 0.5
    assert comp["a_only"] == 5 and comp["b_only"] == 0
    assert comp["mcnemar_p"] == pytest.approx(2 / 32)
    assert comp["delta_acc"] == 0.5


def test_exact_mcnemar_basic():
    assert ppi.exact_mcnemar(0, 0) == 1.0
    assert ppi.exact_mcnemar(5, 0) == pytest.approx(2 / 32)
    assert ppi.exact_mcnemar(1, 1) == 1.0


def test_truncate_records_keeps_non_random_and_first_random():
    runs = [pb.Run("canonical", [0, 1], [1.0, 0.0]), pb.Run("rand", [0, 1], [1.0, 0.0]),
            pb.Run("rand", [1, 0], [0.0, 1.0])]
    rec = pb.ItemRecord("x", 2, 0, runs)
    cut = ppi.truncate_records([rec], 1)[0]
    assert [r.family for r in cut.runs] == ["canonical", "rand"]
    assert len(cut.runs) == 2


def test_read_per_item_rejects_config_mismatch(tmp_path):
    path = tmp_path / "x.per_item.jsonl"
    rows = _rows("i0", "a", [("canonical", [0, 1], [2.0, 0.0])])
    rows[0]["config_sha256"] = "other"
    _write(path, _meta(), rows)
    with pytest.raises(ValueError):
        ppi.read_per_item(path)


def test_cell_and_stratum_summary(tmp_path):
    fa, fb = tmp_path / "a.per_item.jsonl", tmp_path / "b.per_item.jsonl"
    ma = _meta(config_sha256="cfgA", args_digest="x")
    mb = _meta(config_sha256="cfgB", adapter_sha256="ad2")
    rows_a = _rows("i0", "a", [("canonical", [0, 1], [2.0, 0.0]), ("reverse", [1, 0], [2.0, 0.0])], config="cfgA") + \
        _rows("i1", "a", [("canonical", [0, 1], [0.0, 2.0]), ("reverse", [1, 0], [0.0, 2.0])], gold=1, config="cfgA")
    rows_b = _rows("i0", "b", [("canonical", [0, 1], [2.0, 0.0]), ("reverse", [1, 0], [2.0, 0.0])], config="cfgB") + \
        _rows("i1", "b", [("canonical", [0, 1], [0.0, 2.0]), ("reverse", [1, 0], [0.0, 2.0])], gold=1, config="cfgB")
    _write(fa, ma, rows_a)
    _write(fb, mb, rows_b)
    ca, cb = ppi.cell_from_file(fa), ppi.cell_from_file(fb)
    assert ca["n_items"] == 2 and ca["point"]["accuracy"] == 1.0
    summary = ppi.summarize_cells([ca, cb], n_boot=50, boot_seed=0, by_tier=True)
    assert len(summary["strata"]) == 1
    assert len(summary["strata"][0]["comparisons"]) == 1
    assert summary["cells"][0]["by_tier"]["choice"]["n_items"] == 2
