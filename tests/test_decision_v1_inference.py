"""Batched inference / JSON adapter tests."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN
from model.src.decision_v1_inference import predict_batch, predict_jsonl
from model.src.joint_decision_model import JointDecisionModel
from tests._decision_v1_stub import CallCountingBackbone, StubTokenizer


def _tokenizer():
    tok = StubTokenizer()
    tok.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return tok


def _model():
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    return JointDecisionModel(backbone, hidden_size=8), backbone


def test_predict_batch_accepts_items_and_plain_dicts_without_target():
    tok = _tokenizer()
    model, _ = _model()
    items = [
        DecisionV1Item(id="a", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        {"id": "b", "context": "c2", "candidates": ["p", "q", "r"]},  # no target needed for inference
    ]
    results = predict_batch(model, tok, items)
    assert [r["id"] for r in results] == ["a", "b"]
    assert len(results[0]["candidate_probs"]) == 2
    assert len(results[1]["candidate_probs"]) == 3
    for r in results:
        assert pytest.approx(sum(r["candidate_probs"]), abs=1e-5) == 1.0
        assert 0.0 <= r["abstain_prob"] <= 1.0


def test_predict_batch_restores_eval_train_mode():
    tok = _tokenizer()
    model, _ = _model()
    model.train()
    items = [{"id": "a", "context": "c", "candidates": ["x", "y"]}]
    predict_batch(model, tok, items)
    assert model.training is True  # restored, not left in eval()


def test_predict_batch_does_not_require_grad():
    tok = _tokenizer()
    model, _ = _model()
    items = [{"id": "a", "context": "c", "candidates": ["x", "y"]}]
    results = predict_batch(model, tok, items)
    assert isinstance(results[0]["candidate_probs"][0], float)


def test_predict_jsonl_round_trip(tmp_path):
    tok = _tokenizer()
    model, _ = _model()
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    records = [
        {"id": "a", "context": "c", "candidates": ["x", "y"]},
        {"id": "b", "context": "c2", "candidates": ["p", "q", "r"]},
    ]
    with open(in_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    predict_jsonl(model, tok, str(in_path), str(out_path))

    with open(out_path) as f:
        out_records = [json.loads(line) for line in f]
    assert [r["id"] for r in out_records] == ["a", "b"]
    assert len(out_records[0]["candidate_probs"]) == 2
