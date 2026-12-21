"""Regression tests for the independent near-duplicate audit script.

The first version skipped every other-pool state that equalled a train state,
so a near pair between that state and a *different* train state was lost (77
pairs on R1 against the V2-derived pools). These tests build tiny fixtures in
which that exact shape occurs.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "independent_near_audit",
    ROOT / "model/scripts/v3_salvage_audit/independent_near_audit.py",
)
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit  # the worker pool pickles functions by module name
SPEC.loader.exec_module(audit)

# A and B differ by one word, so their 5-gram Jaccard is above 0.7 but they are
# not equal. C shares nothing with them.
A = "the quick brown fox jumps over the lazy dog near the river bank today"
B = "the quick brown fox jumps over the lazy dog near the river bank later"
C = "completely unrelated sentence about quarterly budget forecasts and audits"


def jaccard(x: str, y: str) -> float:
    a, b = audit.shingles(audit.norm(x), 5), audit.shingles(audit.norm(y), 5)
    return len(a & b) / len(a | b)


def states(*texts: str) -> dict[str, str]:
    return {audit.norm(t): f"id{i}" for i, t in enumerate(texts)}


def test_fixture_assumptions_hold():
    assert audit.norm(A) != audit.norm(B)
    assert jaccard(A, B) >= 0.7
    assert jaccard(A, C) < 0.7


def test_an_other_state_equal_to_one_train_state_is_still_near_another():
    """The 77-pair bug: X equals train A and is near train B."""
    train = states(A, B)
    other = {audit.norm(A): "X"}
    exact, near = audit.pairs(train, other, 0.7, 5)
    assert exact == [("id0", "X")]
    assert [(t, o) for t, o, _ in near] == [("id1", "X")]


def test_the_equal_text_pair_is_never_reported_as_near():
    exact, near = audit.pairs(states(A), {audit.norm(A): "X"}, 0.7, 5)
    assert len(exact) == 1
    assert near == []


def test_a_clean_other_state_has_no_pairs():
    assert audit.pairs(states(A, B), {audit.norm(C): "X"}, 0.7, 5) == ([], [])


def test_a_near_state_that_is_not_equal_to_any_train_state_is_found():
    third = A.replace("today", "tomorrow")
    exact, near = audit.pairs(states(A), {audit.norm(third): "X"}, 0.7, 5)
    assert exact == []
    assert len(near) == 1 and near[0][1] == "X"


def test_length_window_keeps_pairs_at_the_threshold_edge():
    # 8 vs 5 shingles with 5 shared: Jaccard 5/8 = 0.625 < 0.7, so no pair;
    # 7 vs 5 shingles with 5 shared: 5/7 ~ 0.714 >= 0.7, so a pair.
    long7, short5 = "abcdefghijk", "abcdefghi"
    assert len(audit.shingles(long7, 5)) == 7
    assert len(audit.shingles(short5, 5)) == 5
    _, near = audit.pairs({short5: "t"}, {long7: "o"}, 0.7, 5)
    assert len(near) == 1
    _, none = audit.pairs({short5: "t"}, {"abcdefghijkl": "o"}, 0.7, 5)
    assert none == []


def write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_run_case_reports_exact_and_near_from_files(tmp_path):
    train = write(
        tmp_path / "train.jsonl",
        [
            {"id": "t0", "state": A, "cluster_id": "c0"},
            {"id": "t1", "state": B, "cluster_id": "c1"},
        ],
    )
    pool = write(tmp_path / "pool.jsonl", [{"id": "p0", "state": A}])
    case = {"name": "tiny", "train": train, "others": {"pool": pool}}
    res = audit.run_case(case, 0.7, 5)
    assert res["result"] == "FAIL"
    assert res["exact_total"] == 1
    assert res["near_total"] == 1
    assert res["train_sha256"] == audit.sha256_file(train)


def test_run_case_passes_on_disjoint_pools(tmp_path):
    train = write(tmp_path / "train.jsonl", [{"id": "t0", "state": A}])
    pool = write(tmp_path / "pool.jsonl", [{"id": "p0", "state": C}])
    res = audit.run_case({"name": "x", "train": train, "others": {"p": pool}}, 0.7, 5)
    assert res["result"] == "PASS"


def test_within_train_splits_same_cluster_from_cross_cluster(tmp_path):
    rows = [
        {"id": "a", "state": A, "cluster_id": "g1"},
        {"id": "b", "state": B, "cluster_id": "g1"},  # same cluster as a
        {"id": "c", "state": A.replace("today", "soon"), "cluster_id": "g2"},
        {"id": "d", "state": C, "cluster_id": "g3"},
    ]
    train = write(tmp_path / "train.jsonl", rows)
    res = audit.within_train({"name": "t", "train": train}, 0.7, 5, workers=2)
    assert res["distinct_states"] == 4
    # pairs: a-b (same cluster), a-c and b-c (cross cluster); d is isolated.
    assert res["near_pairs_total"] == 3
    assert res["near_pairs_same_cluster"] == 1
    assert res["near_pairs_cross_cluster"] == 2


def test_seal_audit_flags_a_changed_file(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one")
    (tmp_path / "SEAL").write_text(f"{audit.sha256_file(f)}  a.txt\n")
    cfg = {"dir": str(tmp_path), "file": "SEAL"}
    assert audit.seal_audit(cfg)["result"] == "PASS"
    f.write_text("two")
    res = audit.seal_audit(cfg)
    assert res["result"] == "FAIL" and res["not_ok"] == 1


@pytest.mark.parametrize("missing", ["gone.txt"])
def test_seal_audit_flags_a_missing_file(tmp_path, missing):
    (tmp_path / "SEAL").write_text(f"{'0' * 64}  {missing}\n")
    res = audit.seal_audit({"dir": str(tmp_path), "file": "SEAL"})
    assert res["result"] == "FAIL" and res["entries"][0]["status"] == "MISSING"


def test_cli_prints_every_section_and_writes_the_report(tmp_path, capsys):
    train = write(
        tmp_path / "train.jsonl",
        [
            {"old_id": "t0", "state": A, "cluster_id": "c0", "merged_cluster_id": "m0"},
            {"old_id": "t1", "state": B, "cluster_id": "c1", "merged_cluster_id": "m1"},
        ],
    )
    evalf = write(
        tmp_path / "eval.jsonl",
        [{"old_id": "e0", "state": C, "cluster_id": "c9", "merged_cluster_id": "m9"}],
    )
    pool = write(tmp_path / "pool.jsonl", [{"id": "p0", "state": A}])
    held = tmp_path / "held.json"
    held.write_text(json.dumps({"ids": ["zz"]}))
    refs = tmp_path / "refs"
    refs.mkdir()
    write(refs / "dev.jsonl", [{"id": "d0", "state": C}])
    seal_target = tmp_path / "f.txt"
    seal_target.write_text("one")
    (tmp_path / "SEAL").write_text(f"{audit.sha256_file(seal_target)}  f.txt\n")
    cfg = {
        "cases": [{"name": "tiny", "train": train, "others": {"pool": pool}}],
        "within_train": [{"name": "tiny_train", "train": train}],
        "workers": 2,
        "r1": {
            "train": train,
            "eval": evalf,
            "parent_train": train,
            "parent_eval": evalf,
            "heldout_ids_json": str(held),
            "refs_dir": str(refs),
        },
        "seal": {"dir": str(tmp_path), "file": "SEAL"},
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    out_path = tmp_path / "out.json"
    assert audit.main(["x", str(cfg_path), str(out_path)]) == 0
    printed = capsys.readouterr().out
    assert "tiny FAIL exact 1 near 1" in printed
    assert "within_train tiny_train 1 same_cluster 0 cross_cluster 1" in printed
    assert "seal PASS 0 of 1" in printed
    report = json.loads(out_path.read_text())
    assert report["r1"]["train_eval_state_overlap"] == 0
