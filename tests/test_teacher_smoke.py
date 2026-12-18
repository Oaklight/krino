from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.teacher_smoke import (
    SmokeError,
    benchmark_gate,
    normalize_text,
    parse_generated_items,
    persist_run,
    reconcile_items,
)


def _item(state="A novel situation with an invented object.", qtype="noul"):
    q = {"type": "noul", "instructions": "Is the statement supported?"}
    if qtype == "choice":
        q = {"type": "choice", "instructions": "Pick one.", "criteria": {"a": "A", "b": "B"}}
    if qtype == "score":
        q = {"type": "score", "instructions": "Rate it.", "criteria": ["low", "mid", "high"]}
    return {"id": "novel-000", "state": state, "question": q, "source": "novel_generated", "split": "unassigned", "group": "novel-000", "provenance": "generated"}


def test_parse_generated_items_validates_count_and_types():
    response = {"choices": [{"message": {"content": "```json\n" + json.dumps({"items": [_item()]}) + "\n```"}}]}
    items = parse_generated_items(response, 1)
    assert items[0]["question"]["type"] == "noul"
    assert "label" not in items[0]


def test_parse_generated_items_rejects_duplicate_state():
    response = {"choices": [{"message": {"content": json.dumps({"items": [_item(), _item()]})}}]}
    with pytest.raises(SmokeError, match="duplicate"):
        parse_generated_items(response, 2)


def test_reconcile_marks_agreement_and_disagreement():
    labeled = [
        {"id": "a", "state": "x", "question": {"type": "noul", "instructions": "q"},
         "teacher_probs": {"t1": {"true": 0.9, "false": 0.1}, "t2": {"true": 0.8, "false": 0.2}}},
        {"id": "b", "state": "y", "question": {"type": "noul", "instructions": "q"},
         "teacher_probs": {"t1": {"true": 0.9, "false": 0.1}, "t2": {"true": 0.2, "false": 0.8}}},
    ]
    result = reconcile_items(labeled)
    assert result["counts"] == {"total": 2, "agree": 1, "disagree": 1}
    assert result["disagreements"][0]["id"] == "b"


def test_benchmark_gate_rejects_exact_and_near_duplicates(tmp_path: Path):
    ref = tmp_path / "ref.jsonl"
    ref.write_text(json.dumps({"id": "r1", "source": "mmlu", "state": "A novel situation with an invented object."}) + "\n", encoding="utf-8")
    exact = _item("A novel situation with an invented object!")
    gate = benchmark_gate([exact], [ref], threshold=0.8)
    assert gate["passed"] is False
    assert gate["exact_collisions"] == 1
    near = _item("A novel situation with an invented object!!")
    gate2 = benchmark_gate([near], [ref], threshold=0.5)
    assert gate2["passed"] is False
    assert gate2["near_collisions"] == 1


def test_benchmark_gate_passes_novel_items(tmp_path: Path):
    ref = tmp_path / "ref.jsonl"
    ref.write_text(json.dumps({"id": "r1", "source": "mmlu", "state": "Completely unrelated reference sentence about chemistry."}) + "\n", encoding="utf-8")
    gate = benchmark_gate([_item()], [ref], threshold=0.85)
    assert gate["passed"] is True


def test_persist_run_writes_manifest_hashes(tmp_path: Path):
    items = [_item()]
    digests = persist_run(tmp_path, items, [{"id": "novel-000"}], {"counts": {"total": 1}}, {"passed": True, "reference_rows": 1, "near_threshold": 0.85}, {"count": 1})
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["files"]["samples.jsonl"] == digests["samples.jsonl"]
    assert (tmp_path / "SHA256SUMS").exists()
