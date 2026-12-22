"""Regression test for the wave2 split repair: moved eval rows must land in train."""

import json

from data.v3.evidence.forensics.repair_wave2_split import repair


def test_moves_eval_side_clusters_to_train_and_keeps_totals(tmp_path):
    src = tmp_path / "batch"
    src.mkdir()
    train = [{"id": "t1", "split": "train", "cluster_id": "c1", "state": "a"}, {"id": "t2", "split": "train", "cluster_id": "c2", "state": "b"}]
    dev = [{"id": "d1", "split": "eval", "cluster_id": "c3", "state": "c"}, {"id": "d2", "split": "eval", "cluster_id": "c4", "state": "d"}]
    (src / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (src / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    (src / "rejected.jsonl").write_text("")
    gate = {"checks": {"near_duplicate": {"examples": ["d2~t2:0.8"]}}}
    gp = tmp_path / "gate.json"
    gp.write_text(json.dumps(gate))
    man = repair(src, gp, tmp_path / "out")
    out_train = [json.loads(l) for l in (tmp_path / "out/train.jsonl").read_text().splitlines()]
    out_dev = [json.loads(l) for l in (tmp_path / "out/dev.jsonl").read_text().splitlines()]
    assert man["rows_moved"] == 1 and len(out_train) == 3 and len(out_dev) == 1
    assert {r["id"] for r in out_train} == {"t1", "t2", "d2"} and out_dev[0]["id"] == "d1"
    assert man["train"]["rows"] == 3 and man["dev"]["rows"] == 1
    # canonical row-level split namespace is train/eval even though files are train/dev
    assert all(r["split"] == "train" for r in out_train) and all(r["split"] == "eval" for r in out_dev)
