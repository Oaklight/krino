"""Offline tests for teacher-target alignment and the arm plan builder."""

from __future__ import annotations

import json

import pytest

from model.scripts import build_teacher_arm_plans as bp
from model.src import teacher_targets as tt


def rec(i, q_type, suffix, label, row="corpus:x-1", pol=None, split="train"):
    return {"row_id": row, "q_type": q_type, "option_index": i, "suffix": suffix,
            "label": label, "polarity": pol, "internal_split": split}


def opt(text):
    return f"Option: {text}\nDoes this option correctly answer the question? Answer:"


def test_choice_alignment_follows_permuted_order():
    question = {"criteria": {"A": "red", "B": "green", "C": "blue"}}
    records = [rec(0, "choice", opt("blue"), 0), rec(1, "choice", opt("red"), 1), rec(2, "choice", opt("green"), 0)]
    probs = tt.aligned_probs("choice", records, question, {"A": 0.6, "B": 0.1, "C": 0.3})
    assert probs == pytest.approx([0.3, 0.6, 0.1])


def test_score_alignment_reads_level_prefix():
    records = [rec(0, "score", opt("Level 2: Neutral"), 0), rec(1, "score", opt("Level 0: Bad"), 1), rec(2, "score", opt("Level 1: Meh"), 0)]
    probs = tt.aligned_probs("score", records, {}, {"0": 0.7, "1": 0.2, "2": 0.1})
    assert probs == pytest.approx([0.1, 0.7, 0.2])


def test_noul_alignment_is_no_then_yes():
    probs = tt.aligned_probs("noul", [rec(0, "noul", "Answer:", 1)], {}, {"true": 0.85, "false": 0.15})
    assert probs == pytest.approx([0.15, 0.85])


def test_unmappable_returns_none():
    question = {"criteria": {"A": "red"}}
    assert tt.aligned_probs("choice", [rec(0, "choice", opt("zzz"), 1)], question, {"A": 1.0}) is None
    assert tt.aligned_probs("noul", [], {}, {"true": 1.0}) is None
    assert tt.aligned_probs("choice", [rec(0, "choice", opt("red"), 1)], question, {"A": 0.0}) is None


def test_load_targets_rejects_bad_distribution_and_hash():
    good = json.dumps({"row_id": "r", "probs": [0.5, 0.5]}).encode()
    targets, digest = tt.load_targets(good)
    assert targets == {"r": [0.5, 0.5]}
    with pytest.raises(ValueError):
        tt.load_targets(good, "deadbeef")
    with pytest.raises(ValueError):
        tt.load_targets(json.dumps({"row_id": "r", "probs": [0.9, 0.5]}).encode())
    with pytest.raises(ValueError):
        tt.load_targets(good + b"\n" + good)


def test_build_copies_records_and_reassigns_split(tmp_path):
    plan = tmp_path / "plan.jsonl"
    lines = []
    for n in (1, 2, 3):
        for i, text in enumerate(("blue", "red")):
            lines.append(rec(i, "choice", opt(text), int(text == "red"), row=f"corpus:c-{n}", split="train"))
    plan.write_text("".join(json.dumps(r) + "\n" for r in lines))
    canon = tmp_path / "c.jsonl"
    canon.write_text("".join(json.dumps({"id": f"c-{n}", "question": {"criteria": {"A": "red", "B": "blue"}},
                                         "teacher_probs": {"jev": {"A": 0.8, "B": 0.2}}}) + "\n" for n in (1, 2, 3)))
    (tmp_path / "tr.ids").write_text("c-1\nc-2\n")
    (tmp_path / "dv.ids").write_text("c-3\n")
    import sys
    argv = ["x", "build", "--plan", str(plan), "--canonical", str(canon), "--train-ids", str(tmp_path / "tr.ids"),
            "--dev-ids", str(tmp_path / "dv.ids"), "--out", str(tmp_path / "o")]
    old = sys.argv
    sys.argv = argv
    try:
        assert bp.main() == 0
    finally:
        sys.argv = old
    out = [json.loads(x) for x in (tmp_path / "o/plan.jsonl").read_text().splitlines()]
    assert {r["row_id"]: r["internal_split"] for r in out} == {"corpus:c-1": "train", "corpus:c-2": "train", "corpus:c-3": "val"}
    assert [r["option_index"] for r in out[:2]] == [0, 1]  # pinned order untouched
    targets, _ = tt.load_targets((tmp_path / "o/teacher_targets.jsonl").read_bytes())
    assert targets["corpus:c-1"] == pytest.approx([0.2, 0.8])  # blue, red order
    m = json.loads((tmp_path / "o/manifest.json").read_text())
    assert m["teacher_agreement"]["train"]["choice:teacher_argmax_eq_gold"] == 2
