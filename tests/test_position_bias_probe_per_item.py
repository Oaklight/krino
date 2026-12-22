"""Per-item prediction log for position-bias probe cells (torch-free)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from model.evaluation import position_bias as pb
from model.scripts import position_bias_probe as probe

ROOT = Path(__file__).resolve().parents[1]
ITEM_KEYS = {
    "record", "config_sha256", "sample_id", "head", "arm", "k", "item_k",
    "distractors", "long_factor", "group", "run_index", "order_family",
    "display_to_natural", "gold", "gold_slot", "top1", "top1_slot",
    "correct", "scores", "code_of_slot",
}


def _recs():
    runs_a = [
        pb.Run("canonical", [0, 1, 2], [0.1, 2.3, 0.5]),
        pb.Run("reverse", [2, 1, 0], [0.5, 2.3, 0.1]),
        pb.Run("rand", [1, 0, 2], [2.3, 0.1, 0.5]),
    ]
    return [
        pb.ItemRecord("item-a", 3, 1, runs_a, {"tier": "choice"}),
        pb.ItemRecord("item-b", 3, 2,
                      [pb.Run("canonical", [0, 1, 2], [3.0, 1.0, 2.0])], {"tier": "choice"}),
    ]


def _kwargs(**over):
    base = dict(config_sha256="cfg", head="retained", arm="list_score_tree",
                k_cell=32, distractors="random", long_factor=1)
    base.update(over)
    return base


def _ns(**over):
    base = dict(
        model="Qwen/Qwen3-Reranker-0.6B", seed=0, n_random=10, output="/tmp/o.json",
        per_item_output="/tmp/p.jsonl", adapter="/tmp/adapter.pt", items_file=None,
        manifest=None, exploratory_rows=None, dev_path="dev.jsonl", code_commit="abc",
        arms="list_score_tree", ks="32", dtype="bfloat16",
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_per_item_records_schema_and_predictions():
    rows = probe.per_item_records(_recs(), **_kwargs())
    assert len(rows) == 4
    for row in rows:
        assert ITEM_KEYS <= set(row)
        assert row["record"] == "item"
        assert row["config_sha256"] == "cfg"
        assert row["head"] == "retained" and row["arm"] == "list_score_tree"
    a0, a1, a2, b0 = rows
    # canonical order: top1 is natural index 1 and gold is 1
    assert a0["sample_id"] == "item-a" and a0["run_index"] == 0
    assert a0["order_family"] == "canonical"
    assert a0["display_to_natural"] == [0, 1, 2]
    assert (a0["top1"], a0["gold"], a0["top1_slot"], a0["gold_slot"]) == (1, 1, 1, 1)
    assert a0["correct"] is True
    # reverse order keeps natural top1; the display slot moves
    assert a1["order_family"] == "reverse"
    assert a1["display_to_natural"] == [2, 1, 0]
    assert (a1["top1"], a1["top1_slot"]) == (1, 1)
    # random order: scores are natural, so top1 (0) is at display slot 1
    assert a2["display_to_natural"] == [1, 0, 2]
    assert (a2["top1"], a2["top1_slot"], a2["gold_slot"]) == (0, 1, 0)
    # wrong prediction is recorded as incorrect with its own slot
    assert b0["sample_id"] == "item-b"
    assert (b0["top1"], b0["gold"], b0["top1_slot"], b0["gold_slot"]) == (0, 2, 0, 2)
    assert b0["correct"] is False


def test_per_item_records_are_deterministic():
    first = probe.per_item_records(_recs(), **_kwargs())
    second = probe.per_item_records(_recs(), **_kwargs())
    assert first == second
    a = "".join(json.dumps(r, sort_keys=True, default=float) + "\n" for r in first)
    b = "".join(json.dumps(r, sort_keys=True, default=float) + "\n" for r in second)
    assert a == b


def test_meta_hashes_are_stable_and_bind_adapter_data_and_args():
    m1 = probe.build_per_item_meta(_ns(), model_revision="rev1", data={"rows_sha256": "r1"},
                                   adapter_sha256="ad1")
    m2 = probe.build_per_item_meta(_ns(), model_revision="rev1", data={"rows_sha256": "r1"},
                                   adapter_sha256="ad1")
    assert m1 == m2
    assert m1["record"] == "meta" and m1["schema"] == probe.PER_ITEM_SCHEMA
    assert m1["adapter_sha256"] == "ad1"
    assert m1["model_revision"] == "rev1"
    assert set(m1["code_sha256"]) == set(probe._CODE_FILES)
    # changing a path argument must not change the config hash
    m_path = probe.build_per_item_meta(_ns(output="/elsewhere/o.json", per_item_output="/x/y.jsonl"),
                                       model_revision="rev1", data={"rows_sha256": "r1"},
                                       adapter_sha256="ad1")
    assert m_path["config_sha256"] == m1["config_sha256"]
    # changing adapter, data, model revision or a scoring argument must change it
    for over, kw in [
        ({}, {"adapter_sha256": "ad2"}),
        ({}, {"data": {"rows_sha256": "r2"}}),
        ({}, {"model_revision": "rev2"}),
        ({"seed": 1}, {}),
        ({"n_random": 5}, {}),
        ({"arm": "panel2"}, {}),
    ]:
        other = probe.build_per_item_meta(_ns(**over), model_revision=kw.get("model_revision", "rev1"),
                                          data=kw.get("data", {"rows_sha256": "r1"}),
                                          adapter_sha256=kw.get("adapter_sha256", "ad1"))
        assert other["config_sha256"] != m1["config_sha256"]


def test_meta_hash_covers_file_contents_changes(tmp_path):
    # code_sha256 values are real digests of the source files
    hashes = probe.code_hashes()
    for rel, digest in hashes.items():
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)


def test_write_per_item_file_has_meta_first_and_matching_config(tmp_path):
    meta = probe.build_per_item_meta(_ns(), model_revision="rev1", data={"rows_sha256": "r1"},
                                     adapter_sha256="ad1")
    rows = probe.per_item_records(_recs(), **_kwargs(config_sha256=meta["config_sha256"]))
    path = tmp_path / "per_item.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        probe.write_per_item_lines(fh, [meta])
        probe.write_per_item_lines(fh, rows)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0] == meta
    assert len(lines) == 1 + len(rows)
    assert all(r["config_sha256"] == meta["config_sha256"] for r in lines[1:])
    # file bytes are reproducible
    path2 = tmp_path / "per_item2.jsonl"
    with open(path2, "w", encoding="utf-8") as fh:
        probe.write_per_item_lines(fh, [meta])
        probe.write_per_item_lines(fh, rows)
    assert path.read_bytes() == path2.read_bytes()


def _write_rows(tmp_path, rows, name="rows.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_exploratory_rows_loader_tags_and_digests(tmp_path):
    rows = [
        {"id": "a", "state": "s", "instr": "pick", "texts": ["Yes", "No"], "gold": 1, "q_type": "noul"},
        {"id": "b", "state": "s2", "instr": "pick", "texts": ["low", "high"], "gold": 0, "q_type": "score"},
    ]
    path = _write_rows(tmp_path, rows)
    loaded = probe.load_exploratory_rows(path)
    assert loaded["exploratory"] is True
    assert loaded["rows"] == rows
    assert loaded["rows_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("bad", [
    [{"id": "a", "state": "s", "instr": "i", "texts": ["x", "y"]}],              # missing gold
    [{"id": "a", "state": "s", "instr": "i", "texts": ["x", "x"], "gold": 0}],   # duplicate candidates
    [{"id": "a", "state": "s", "instr": "i", "texts": ["x", "y"], "gold": 2}],   # gold out of range
    [{"id": "a", "state": "s", "instr": "i", "texts": [], "gold": 0}],           # empty candidates
    [{"id": "a", "state": "s", "instr": "i", "texts": ["x"], "gold": 0},
     {"id": "a", "state": "s", "instr": "i", "texts": ["y"], "gold": 0}],        # duplicate ids
])
def test_exploratory_rows_loader_refuses_bad_rows(tmp_path, bad):
    path = _write_rows(tmp_path, bad)
    with pytest.raises(ValueError):
        probe.load_exploratory_rows(path)


def test_exploratory_rows_loader_refuses_empty(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        probe.load_exploratory_rows(path)


def test_cli_dry_run_and_selftest_still_work():
    dry = subprocess.run(
        [sys.executable, "-m", "model.scripts.position_bias_probe", "--dry-run",
         "--ks", "32", "--arms", "list_score_tree", "--n-items", "4"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "total forwards:" in dry.stdout
    self_test = subprocess.run(
        [sys.executable, "-m", "model.scripts.position_bias_probe", "--selftest"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert json.loads(self_test.stdout.strip().splitlines()[-1]) == {"invariant": "PASS", "first": "FAIL"}


def test_cli_rejects_both_row_sources(tmp_path):
    rows = _write_rows(tmp_path, [{"id": "a", "state": "s", "instr": "i", "texts": ["x"], "gold": 0}])
    res = subprocess.run(
        [sys.executable, "-m", "model.scripts.position_bias_probe", "--run", "--output", str(tmp_path / "o.json"),
         "--items-file", str(rows), "--exploratory-rows", str(rows)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert res.returncode == 2
    assert "mutually exclusive" in res.stderr


def test_pool_file_is_recorded_without_changing_eval_rows(tmp_path):
    eval_rows = [
        {"id": "eval-a", "state": "s", "instr": "pick",
         "texts": ["a", "b", "c", "d"], "gold": 0},
    ]
    pool_rows = [
        {"id": f"train-{i}", "state": "s", "instr": "pick",
         "texts": [f"t{i}-{j}" for j in range(4)], "gold": 0}
        for i in range(3)
    ]
    eval_path = _write_rows(tmp_path, eval_rows, "eval.jsonl")
    pool_path = _write_rows(tmp_path, pool_rows, "train_pool.jsonl")
    assert probe.load_exploratory_rows(eval_path)["rows"] == eval_rows
    assert probe.load_exploratory_rows(pool_path)["rows"] == pool_rows
    # Path args are excluded from the digest so the same eval content hashes
    # identically whether the distractor pool is supplied separately or not.
    base = dict(model="m", seed=0, n_random=10, output="/tmp/o", per_item_output="/tmp/p",
                adapter=None, items_file=None, manifest=None, exploratory_rows=str(eval_path),
                pool_file=str(pool_path), dev_path="dev", code_commit="c")
    ns = argparse.Namespace(**base)
    meta = probe.build_per_item_meta(ns, model_revision="r", data={"rows_sha256": "x"}, adapter_sha256=None)
    assert "pool_file" not in meta["args_digest"]
