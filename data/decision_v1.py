"""decision-v1: the joint multi-candidate decision data schema.

One item holds a context, a variable-length list of candidate texts (N >= 2),
a target over those candidates (a hard index or a soft distribution), and an
optional abstention label. This is the input format for the single-forward
joint decision model in ``model.src.joint_decision_model`` -- distinct from
``data.format.TypedQuestion``, which is the per-type (noul/choice/score)
format the existing per-item ``DecisionModel`` trains on.

NoUL is not a separate format here: a two-candidate item (e.g. ["yes", "no"])
with a ``hard_choice`` target is the NoUL case, so no separate score/bool head
is needed in the joint model.

Field meaning:
  id: stable item identifier.
  context: the shared text every candidate is judged against.
  candidates: >= 2 candidate texts, each scored at its own [CEND] position.
  target: either
    {"type": "hard_choice", "index": <int in range(len(candidates))>}
    {"type": "soft_distribution", "probs": <list[float], len == len(candidates), sums to 1>}
    {"type": "score", "value": <float in [0, len(candidates) - 1]>}
        The ordered-rubric case: candidates are rubric LEVEL DESCRIPTIONS in
        ascending level order (position i is level i) and ``value`` is the
        gold expected level. An integer value is a hard level; a non-integer
        value is a fractional expected level (a mean, not a distribution).
        Order is meaningful for score items and must never be permuted.
        Level i is simply the i-th description; the rubric, not the schema,
        says whether a higher level is good ("quality") or bad ("risk"). An
        optional ``metadata["score_polarity"]`` in SCORE_POLARITIES records
        that for reporting. It is never read by the collator, loss or model,
        and nothing ever flips or negates a level because of it.
  abstain: True, False, or None. None means "no abstention label" and must
    never be treated as a negative (not-abstain) label downstream -- the
    collator and loss both carry a separate mask for this.
  metadata: free-form dict, e.g. {"teacher": "jev", "provenance": "gold"}.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

TARGET_HARD_CHOICE = "hard_choice"
TARGET_SOFT = "soft_distribution"
TARGET_SCORE = "score"
SCORE_POLARITIES = ("higher_is_better", "higher_is_worse", "unspecified")
_VALID_TARGET_TYPES = (TARGET_HARD_CHOICE, TARGET_SOFT, TARGET_SCORE)
_PROB_SUM_TOL = 1e-3


class DecisionV1ValidationError(ValueError):
    """Raised when a decision-v1 item or target fails validation."""


@dataclass
class DecisionV1Item:
    id: str
    context: str
    candidates: list[str]
    target: dict[str, Any]
    abstain: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_decision_v1(self)

    @staticmethod
    def noul(
        id: str,
        context: str,
        true_text: str = "yes",
        false_text: str = "no",
        label: bool = True,
        abstain: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "DecisionV1Item":
        """NoUL as the two-candidate special case: no separate bool head."""
        return DecisionV1Item(
            id=id,
            context=context,
            candidates=[true_text, false_text],
            target={"type": "hard_choice", "index": 0 if label else 1},
            abstain=abstain,
            metadata=metadata or {},
        )

    @staticmethod
    def score(
        id: str,
        context: str,
        levels: list[str],
        value: float,
        abstain: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "DecisionV1Item":
        """Ordered rubric: ``levels[i]`` describes level i; ``value`` is the gold (maybe fractional) level."""
        return DecisionV1Item(
            id=id,
            context=context,
            candidates=list(levels),
            target={"type": TARGET_SCORE, "value": value},
            abstain=abstain,
            metadata=metadata or {},
        )

    @property
    def is_score(self) -> bool:
        return self.target.get("type") == TARGET_SCORE

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "context": self.context,
            "candidates": list(self.candidates),
            "target": dict(self.target),
            "abstain": self.abstain,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(payload: dict[str, Any]) -> "DecisionV1Item":
        return DecisionV1Item(
            id=payload["id"],
            context=payload["context"],
            candidates=list(payload["candidates"]),
            target=dict(payload["target"]),
            abstain=payload.get("abstain"),
            metadata=dict(payload.get("metadata") or {}),
        )


def validate_decision_v1(item: DecisionV1Item) -> None:
    if not isinstance(item.id, str) or not item.id:
        raise DecisionV1ValidationError("id must be a non-empty string")
    if not isinstance(item.context, str):
        raise DecisionV1ValidationError("context must be a string")
    if not isinstance(item.candidates, list) or len(item.candidates) < 2:
        raise DecisionV1ValidationError("candidates must be a list with length >= 2")
    for i, c in enumerate(item.candidates):
        if not isinstance(c, str) or not c:
            raise DecisionV1ValidationError(f"candidate {i} must be a non-empty string")

    n = len(item.candidates)
    target = item.target
    if not isinstance(target, dict) or target.get("type") not in _VALID_TARGET_TYPES:
        raise DecisionV1ValidationError(
            f"target.type must be one of {_VALID_TARGET_TYPES}"
        )
    if target["type"] == TARGET_SCORE:
        value = target.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise DecisionV1ValidationError(f"target.value must be a finite number, got {value!r}")
        if not 0.0 <= value <= float(n - 1):
            raise DecisionV1ValidationError(
                f"target.value must be within [0, {n - 1}] (level index range), got {value!r}"
            )
    elif target["type"] == TARGET_HARD_CHOICE:
        index = target.get("index")
        if not isinstance(index, int) or not (0 <= index < n):
            raise DecisionV1ValidationError(
                f"target.index must be an int in [0, {n}), got {index!r}"
            )
    else:
        probs = target.get("probs")
        if not isinstance(probs, list) or len(probs) != n:
            raise DecisionV1ValidationError(
                f"target.probs must be a list of length {n}, got {probs!r}"
            )
        if any((not isinstance(p, (int, float))) or p < 0 for p in probs):
            raise DecisionV1ValidationError("target.probs entries must be non-negative numbers")
        total = sum(probs)
        if abs(total - 1.0) > _PROB_SUM_TOL:
            raise DecisionV1ValidationError(
                f"target.probs must sum to 1 (+/- {_PROB_SUM_TOL}), got sum={total}"
            )

    polarity = item.metadata.get("score_polarity") if isinstance(item.metadata, dict) else None
    if polarity is not None and polarity not in SCORE_POLARITIES:
        raise DecisionV1ValidationError(f"metadata.score_polarity must be one of {SCORE_POLARITIES}, got {polarity!r}")
    if item.abstain is not None and not isinstance(item.abstain, bool):
        raise DecisionV1ValidationError("abstain must be true, false, or null")
    if not isinstance(item.metadata, dict):
        raise DecisionV1ValidationError("metadata must be a dict")


def load_decision_v1_jsonl(path: str) -> list[DecisionV1Item]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(DecisionV1Item.from_dict(json.loads(line)))
    return items


def dump_decision_v1_jsonl(items: list[DecisionV1Item], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item.to_dict()) + "\n")


def score_label_kind(item: DecisionV1Item) -> str:
    """``"level"`` for an integer score target, ``"fractional"`` otherwise (same cut as ``data.labels``)."""
    if not item.is_score:
        raise ValueError(f"item {item.id!r} is not a score item")
    value = float(item.target["value"])
    return "level" if abs(value - round(value)) < 1e-9 else "fractional"
