"""Batched inference / JSON adapter for the joint decision-v1 model.

Each input record is either a ``DecisionV1Item`` or the equivalent dict
(``id``, ``context``, ``candidates``, optionally ``target``/``abstain``/
``metadata``). A ``target`` is not required for inference, so a placeholder
one is substituted when missing -- the model never reads ``target`` at
inference, only the collator's shape-building code touches it.
"""

from __future__ import annotations

import json
from typing import Any

import torch

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import (
    DEFAULT_CEND_TOKEN,
    DEFAULT_DECIDE_TOKEN,
    collate_decision_v1,
)


def _as_item(record: Any) -> DecisionV1Item:
    if isinstance(record, DecisionV1Item):
        return record
    payload = dict(record)
    # ``"task": "score"`` marks a rubric item; the placeholder target is never read.
    is_score = payload.pop("task", None) == "score"
    payload.setdefault("target", {"type": "score", "value": 0.0} if is_score else {"type": "hard_choice", "index": 0})
    return DecisionV1Item.from_dict(payload)


def predict_batch(
    model,
    tokenizer,
    items: list[Any],
    cend_token: str = DEFAULT_CEND_TOKEN,
    decide_token: str = DEFAULT_DECIDE_TOKEN,
    max_length: int | None = None,
    device: str | torch.device | None = None,
    on_context_overflow: str = "left",
) -> list[dict[str, Any]]:
    """Run one batched forward and return one JSON-serializable record per item."""
    parsed = [_as_item(r) for r in items]
    batch = collate_decision_v1(
        parsed, tokenizer, cend_token, decide_token, max_length, on_context_overflow=on_context_overflow
    )
    if device is not None:
        batch = batch.to(device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            outputs = model(
                batch.input_ids,
                batch.attention_mask,
                batch.candidate_positions,
                batch.candidate_mask,
                batch.decision_positions,
            )
    finally:
        model.train(was_training)

    results = []
    for i, item in enumerate(parsed):
        n = int(batch.candidate_mask[i].sum().item())
        record: dict[str, Any] = {
            "id": item.id,
            "n_candidates": n,
            "candidate_probs": [float(p) for p in outputs["cand_probs"][i, :n].tolist()],
            "context_tokens_dropped": int(batch.context_tokens_dropped[i]),
        }
        if item.is_score:
            record["task"] = "score"
            record["level_probs"] = record["candidate_probs"]
            record["expected_level"] = float(outputs["expected_level"][i])
        if "abstain_prob" in outputs:
            record["abstain_prob"] = float(outputs["abstain_prob"][i])
            record["joint_candidate_probs"] = [
                float(p) for p in outputs["joint_candidate_probs"][i, :n].tolist()
            ]
        results.append(record)
    return results


def predict_jsonl(model, tokenizer, in_path: str, out_path: str, **kwargs) -> None:
    """JSON adapter: one decision-v1 record per line in, one prediction record per line out."""
    with open(in_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    results = predict_batch(model, tokenizer, records, **kwargs)
    with open(out_path, "w", encoding="utf-8") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")
