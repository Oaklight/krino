"""Convert canonical corpus rows (``TypedQuestion`` JSON) to decision-v1 items.

Torch-free and stdlib-only so the build runs on the CPU host.

Mapping (one rule per question type, no fallbacks):

* ``choice``: candidates are ``question.criteria`` values in file order; gold is
  the criteria key named by ``label``.
* ``noul``: two candidates ``["yes", "no"]``; ``label`` True (or the exact string ``"true"``) is index 0.
* ``score``: converted only when ``include_score`` is set (default off, so the pinned
  R1-R3 pool is unchanged). Candidates are the rubric level descriptions in level order
  and the target is ``{"type": "score", "value": label}``; ``data.labels.label_kind``
  decides ``level`` vs ``fractional`` and rejects a non-numeric or out-of-range label.
  A fractional label stays a single expected level. Score rows carry no teacher vector.
  Score rows are evaluated by RPS / expected-level error, not by the accuracy this
  matrix reports.

Teacher: ``teacher_probs["jev"]`` is the recorded Jev prediction. It is kept only
when its keys match the option keys exactly, every value is a finite number >= 0
and the sum is within ``PROB_SUM_TOL`` of 1. Otherwise the item has no teacher
(``teacher_probs`` absent from metadata); it is never filled in from the gold.

The context is ``state`` then ``instructions`` last, because the collator
left-truncates the context (it keeps the most recent tokens) so the question
survives truncation.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from data.decision_v1 import SCORE_POLARITIES, DecisionV1Item
from data.labels import LabelError, label_kind

TEACHER = "jev"
PROB_SUM_TOL = 5e-3
NOUL_CANDIDATES = ["yes", "no"]
NOUL_KEYS = ["true", "false"]

REASON_SCORE = "score_type_not_converted"
REASON_TYPE = "unsupported_type"
REASON_LABEL = "label_not_in_options"
REASON_DUP = "duplicate_candidate_text"
REASON_FEW = "fewer_than_two_options"
REASON_EMPTY = "empty_candidate_text"
REASON_NO_TEACHER = "no_teacher_probs"
REASON_BAD_TEACHER = "malformed_teacher_probs"
REASON_POLARITY = "invalid_score_polarity"


def _teacher_vector(row: dict[str, Any], keys: list[str]) -> tuple[list[float] | None, str | None]:
    """Return (probs in ``keys`` order, reason). Exactly one of the two is None."""
    tp = (row.get("teacher_probs") or {}).get(TEACHER)
    if tp is None:
        return None, REASON_NO_TEACHER
    if not isinstance(tp, dict) or set(tp) != set(keys):
        return None, REASON_BAD_TEACHER
    vec = []
    for k in keys:
        v = tp[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            return None, REASON_BAD_TEACHER
        vec.append(float(v))
    total = sum(vec)
    if abs(total - 1.0) > PROB_SUM_TOL:
        return None, REASON_BAD_TEACHER
    return [v / total for v in vec], None


def _convert_score(row: dict[str, Any], q: dict[str, Any]):
    criteria = q.get("criteria")
    if not isinstance(criteria, list) or len(criteria) < 2:
        return None, REASON_FEW, None
    levels = [str(c) for c in criteria]
    if any(not c.strip() for c in levels):
        return None, REASON_EMPTY, None
    try:
        kind = label_kind(row)
    except LabelError:
        return None, REASON_LABEL, None
    # Polarity is carried only when the row states it; it is never inferred from the rubric wording.
    polarity = row.get("score_polarity", q.get("score_polarity"))
    if polarity is not None and polarity not in SCORE_POLARITIES:
        return None, REASON_POLARITY, None
    instructions = (q.get("instructions") or "").strip()
    state = str(row.get("state") or "")
    context = f"{state}\n\n{instructions}" if instructions else state
    metadata = {
        "source": row.get("source"),
        "group": row.get("group"),
        "corpus_type": "score",
        "label_provenance": row.get("provenance"),
        "label_kind": kind,
    }
    if polarity is not None:
        metadata["score_polarity"] = polarity
    item = DecisionV1Item.score(
        id=str(row["id"]),
        context=context,
        levels=levels,
        value=float(row["label"]),
        metadata=metadata,
    )
    return item, None, REASON_NO_TEACHER


def convert_row(
    row: dict[str, Any], *, include_score: bool = False
) -> tuple[DecisionV1Item | None, str | None, str | None]:
    """Return ``(item, skip_reason, teacher_reason)``.

    ``item`` is None iff ``skip_reason`` is set. ``teacher_reason`` is set when the
    item converts but carries no usable teacher vector.
    """
    q = row.get("question") or {}
    qtype = q.get("type")
    if qtype == "score":
        if include_score:
            return _convert_score(row, q)
        return None, REASON_SCORE, None
    if qtype not in ("choice", "noul"):
        return None, REASON_TYPE, None

    if qtype == "choice":
        criteria = q.get("criteria") or {}
        keys = [str(k) for k in criteria]
        candidates = [str(v) for v in criteria.values()]
        if len(candidates) < 2:
            return None, REASON_FEW, None
        if any(not c.strip() for c in candidates):
            return None, REASON_EMPTY, None
        if len(set(candidates)) != len(candidates):
            return None, REASON_DUP, None
        label = str(row.get("label"))
        if label not in keys:
            return None, REASON_LABEL, None
        gold = keys.index(label)
    else:
        keys = NOUL_KEYS
        candidates = list(NOUL_CANDIDATES)
        label = row.get("label")
        if isinstance(label, str) and label in ("true", "false"):  # typed_decisions stores the label as a string
            label = label == "true"
        if not isinstance(label, bool):
            return None, REASON_LABEL, None
        gold = 0 if label else 1

    teacher, teacher_reason = _teacher_vector(row, keys)
    instructions = (q.get("instructions") or "").strip()
    state = str(row.get("state") or "")
    context = f"{state}\n\n{instructions}" if instructions else state
    metadata: dict[str, Any] = {
        "source": row.get("source"),
        "group": row.get("group"),
        "corpus_type": qtype,
        "label_provenance": row.get("provenance"),
        "option_keys": keys,
    }
    if teacher is not None:
        metadata["teacher"] = TEACHER
        metadata["teacher_probs"] = teacher
    item = DecisionV1Item(
        id=str(row["id"]),
        context=context,
        candidates=candidates,
        target={"type": "hard_choice", "index": gold},
        abstain=None,
        metadata=metadata,
    )
    return item, None, teacher_reason


def convert_rows(rows, *, require_teacher: bool, include_score: bool = False) -> tuple[list[DecisionV1Item], dict[str, Any]]:
    """Convert an iterable of corpus rows; report what was dropped and why."""
    items: list[DecisionV1Item] = []
    dropped: Counter[str] = Counter()
    by_type: Counter[str] = Counter()
    agree: Counter[str] = Counter()
    teacher_n: Counter[str] = Counter()
    kept_source: Counter[str] = Counter()
    no_teacher_source: Counter[str] = Counter()
    for row in rows:
        item, skip, treason = convert_row(row, include_score=include_score)
        if item is None:
            dropped[skip] += 1
            continue
        qtype = item.metadata["corpus_type"]
        if treason is not None:
            no_teacher_source[str(item.metadata["source"])] += 1
            if require_teacher:
                dropped[treason] += 1
                continue
        by_type[qtype] += 1
        kept_source[str(item.metadata["source"])] += 1
        probs = item.metadata.get("teacher_probs")
        if probs is not None:
            teacher_n[qtype] += 1
            if max(range(len(probs)), key=probs.__getitem__) == item.target["index"]:
                agree[qtype] += 1
        items.append(item)
    stats = {
        "kept": len(items),
        "kept_by_type": dict(by_type),
        "dropped": dict(dropped),
        "with_teacher_by_type": dict(teacher_n),
        "teacher_argmax_equals_gold_by_type": dict(agree),
        "kept_by_source": dict(sorted(kept_source.items())),
        "no_teacher_by_source_among_convertible": dict(sorted(no_teacher_source.items())),
    }
    return items, stats


def split_by_token_fit(items, tokenizer, max_length: int, min_context_tokens: int):
    """Partition items into (fits, dropped_ids). Content-only, so identical for every arm.

    An item is dropped when its candidates plus ``[DECIDE]`` leave fewer than
    ``min_context_tokens`` of the ``max_length`` for the context, so truncation
    never removes the whole question. ``truncated`` counts kept items whose context
    is still cut.
    """
    fits, dropped, truncated = [], [], 0
    for it in items:
        tail = sum(len(tokenizer(c, add_special_tokens=False)["input_ids"]) + 1 for c in it.candidates) + 1
        if max_length - tail < min_context_tokens:
            dropped.append(it.id)
            continue
        ctx = len(tokenizer(it.context, add_special_tokens=False)["input_ids"])
        truncated += ctx > max_length - tail
        fits.append(it)
    return fits, dropped, truncated
