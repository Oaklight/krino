"""Integration tests for contract_checks wiring in rq2_learning_study (needs torch)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from model.scripts import rq2_contract_eval as ce  # noqa: E402
from model.scripts import rq2_learning_study as rls  # noqa: E402


def _item(rid, q_type, texts, gold, source="synthetic"):
    return {
        "id": rid,
        "state": "State text",
        "instr": "Question?",
        "texts": list(texts),
        "gold": gold,
        "q_type": q_type,
        "source": source,
        "split": "val",
    }


class _FakeStudy:
    def set_mode(self, train):
        self.train = train

    def scores(self, item, order, grad=False):
        # natural-order logits: text length scaled by candidate count
        k = len(item["texts"])
        return torch.tensor([float(len(t) * k) for t in item["texts"]])


def test_parse_plan_report_counts_masked_and_duplicates(tmp_path, monkeypatch):
    p = tmp_path / "plan.jsonl"
    p.write_text("{}\n")
    rows = [
        SimpleNamespace(row_id="n1", state="s", instructions="q", texts=["no", "yes"], gold=1,
                        q_type="noul", source="synthetic", split="val"),
        SimpleNamespace(row_id="c1", state="s", instructions="q", texts=["a", "b"], gold=0,
                        q_type="choice", source="synthetic", split="train"),
        SimpleNamespace(row_id="cdup", state="s", instructions="q", texts=["x", "x"], gold=1,
                        q_type="choice", source="synthetic", split="val"),
    ]
    monkeypatch.setattr(rls, "build_rows", lambda raw, noul_gold="role": (rows, "internal_split", 3))
    items, report = rls.parse_plan_report(p, hashlib.sha256(p.read_bytes()).hexdigest()[:12])
    assert len(items) == 3
    assert report["masked_answerable_false"] == 3
    assert report["split_field"] == "internal_split"
    assert report["per_split_q_type"] == {"val": {"noul": 1, "choice": 1}, "train": {"choice": 1}}
    assert report["duplicate_option_text_ids"] == ["cdup"]
    assert rls.parse_plan(p, hashlib.sha256(p.read_bytes()).hexdigest()[:12]) == items


def test_evaluate_items_wires_checks_counts_and_cross_k(tmp_path, monkeypatch):
    monkeypatch.setattr(rls.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(rls.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(rls.torch.cuda, "max_memory_allocated", lambda: 0)
    items = [
        _item("n1", "noul", ["no", "yes"], 1),
        _item("c1", "choice", ["a", "bb", "ccc", "dddd"], 1),
        _item("c2", "choice", ["a", "bb", "ccc"], 0),
        _item("cdup", "choice", ["same", "same", "other"], 0),
        _item("s1", "score", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0),
    ]
    plan_counts = {"plan_sha256": "x", "split_field": "internal_split", "n_rows": 5,
                   "masked_answerable_false": 2, "per_split_q_type": {}, "duplicate_option_text_ids": ["cdup"]}
    out_dir = tmp_path / "eval"
    summary = rls.evaluate_items(
        _FakeStudy(),
        items,
        out_dir,
        plan_counts=plan_counts,
        extra_excluded_ids=["c2"],
        cross_k_subsets=[2, 4],
        cross_k_seed=0,
    )
    assert (out_dir / "predictions.jsonl").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "cross_k_invariance.json").exists()
    assert summary["counts"]["masked_answerable_false"] == 2
    assert summary["counts"]["excluded_ids"] == ["c2", "cdup"]
    assert summary["n_primary_items"] == 3
    assert set(summary["contract_checks"]["risk_coverage"]) == {"noul", "choice", "score"}
    assert summary["contract_checks"]["score_ordinal_reliability"]["n"] == 1
    ck = summary["contract_checks"]["choice_cross_k_invariance"]
    # only primary choices (c1, K=4); c2 (explicit) and cdup (duplicate) are out
    assert ck["n_choice_items"] == 1
    assert ck["subsets"]["2"]["n_compared"] == 1
    assert ck["subsets"]["2"]["n_skipped_natural_k_le_subset"] == 0
    assert ck["subsets"]["4"]["n_compared"] == 0
    assert ck["subsets"]["4"]["n_skipped_natural_k_le_subset"] == 1
    assert summary["cross_k_invariance_sha256"] == hashlib.sha256(
        (out_dir / "cross_k_invariance.json").read_bytes()
    ).hexdigest()
    assert "excluded_sensitivity" in summary
    saved = json.loads((out_dir / "summary.json").read_text())
    assert saved["counts"]["masked_answerable_false"] == 2
    assert saved["counts"]["plan"]["masked_answerable_false"] == 2


def test_summarize_delegates_to_contract_eval():
    plan = {"n1": _item("n1", "noul", ["no", "yes"], 1)}
    recs = [{"id": "n1", "q_type": "noul", "source": "synthetic", "gold": 1, "k": 2,
             "scores": [0.0, 2.0], "scores_rev": [0.0, 2.0], "levels": None}]
    got = rls.summarize(recs, plan, plan_counts={"masked_answerable_false": 1})
    want = ce.summarize_evaluation(
        recs, plan, scope=rls.SCOPE, contract_version=rls.osem.CONTRACT_VERSION,
        plan_counts={"masked_answerable_false": 1},
    )
    assert got == want
    assert got["counts"]["masked_answerable_false"] == 1
    assert "risk_coverage" in got["contract_checks"]


def test_parse_plan_report_masked_by_split_and_eval_scope(tmp_path, monkeypatch):
    p = tmp_path / "plan.jsonl"
    raw_records = [
        {"row_id": "t-masked", "split": "train", "option_index": 0, "answerable": False},
        {"row_id": "v-masked", "split": "val", "option_index": 0, "answerable": False},
        {"row_id": "v-n", "internal_split": "val", "option_index": 0, "answerable": True},
    ]
    # internal_split field must be consistent across all records for scan? parse scan only reads split fallback;
    # build_rows is monkeypatched, so keep one split field per record check in parse_plan_report scan.
    p.write_text("\n".join(json.dumps(r) for r in raw_records) + "\n")
    rows = [
        SimpleNamespace(row_id="v-n", state="s", instructions="q", texts=["no", "yes"], gold=1,
                        q_type="noul", source="synthetic", split="val"),
    ]
    monkeypatch.setattr(rls, "build_rows", lambda raw, noul_gold="role": (rows, "internal_split", 2))
    items, report = rls.parse_plan_report(p, hashlib.sha256(p.read_bytes()).hexdigest()[:12])
    assert report["masked_answerable_false"] == 2
    assert report["masked_answerable_false_by_split"] == {"train": 1, "val": 1}
    assert report["masked_scope"] == "plan"
    monkeypatch.setattr(rls.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(rls.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(rls.torch.cuda, "max_memory_allocated", lambda: 0)
    summary = rls.evaluate_items(_FakeStudy(), items, tmp_path / "eval", plan_counts=report)
    assert summary["counts"]["masked_answerable_false"] == 1
    assert summary["counts"]["plan"]["masked_scope"] == "eval_split:val"
    assert summary["counts"]["plan"]["masked_answerable_false_plan_total"] == 2
