"""Pinned splits, order permutation and the clean-heldout gate for decision-v1.

This module serves the R1-R3 controlled matrix (``model/docs/decision-v1-r1r3.md``).
It does four jobs, each small:

* ``load_items_pinned`` reads a JSONL file once, hashes those bytes and parses
  the same bytes, so the recorded digest identifies exactly the content used.
* ``hash_split`` splits items by a stable hash of the item id, so the split does
  not depend on file order, and ``build_split_manifest`` records it.
* ``permute_item`` reorders candidates and remaps the gold index and teacher
  distribution, which the order-sensitivity checks rely on.
* ``gate_eval_data`` decides whether scored evaluation may be used for
  comparative conclusions. Only a split declared ``smoke_fixture`` (synthetic
  ids, ``fx-`` prefix) or an eval set restricted to a verified clean-heldout
  whitelist passes; anything else is blocked.

The whitelist interface is an assumption made by this module: a JSON file
``{"ids": [...]}`` or a text file with one id per line. The leakage audit owns
the real file; adapt ``load_clean_whitelist`` if its format differs.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from data.decision_v1 import DecisionV1Item

FIXTURE_ID_PREFIX = "fx-"
STATUS_SMOKE = "smoke_fixture"
STATUS_UNVERIFIED = "unverified"

_COLORS = [
    "red", "blue", "green", "yellow", "purple", "orange", "black", "white",
    "pink", "brown", "grey", "teal",
]  # fmt: skip


class SplitGateError(ValueError):
    """Raised when a split or eval set may not be used as requested."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_items_pinned(path: str, expect_sha256: str | None = None) -> tuple[list[DecisionV1Item], str]:
    """Read ``path`` once, digest those bytes, and parse the same bytes."""
    with open(path, "rb") as f:
        raw = f.read()
    digest = sha256_bytes(raw)
    if expect_sha256 is not None and digest != expect_sha256:
        raise SplitGateError(f"{path}: sha256 {digest} does not match pinned {expect_sha256}")
    items = []
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(DecisionV1Item.from_dict(json.loads(line)))
    return items, digest


def _teacher_probs(item: DecisionV1Item) -> list[float] | None:
    probs = item.metadata.get("teacher_probs")
    return list(probs) if probs is not None else None


def gold_index(item: DecisionV1Item) -> int:
    """Hard gold index; the matrix evaluates every arm against it."""
    if item.target["type"] != "hard_choice":
        raise ValueError(f"item {item.id!r} has no hard gold (target type {item.target['type']!r})")
    return int(item.target["index"])


def with_teacher_target(item: DecisionV1Item) -> DecisionV1Item:
    """Training view for the soft-KL arm: target becomes the teacher distribution."""
    probs = _teacher_probs(item)
    if probs is None:
        raise ValueError(f"item {item.id!r} has no metadata.teacher_probs")
    total = sum(probs)
    return DecisionV1Item(
        id=item.id,
        context=item.context,
        candidates=list(item.candidates),
        target={"type": "soft_distribution", "probs": [p / total for p in probs]},
        abstain=item.abstain,
        metadata=dict(item.metadata),
    )


def permute_item(item: DecisionV1Item, perm: list[int]) -> DecisionV1Item:
    """New candidate ``j`` is old candidate ``perm[j]``; target and teacher follow."""
    n = len(item.candidates)
    if sorted(perm) != list(range(n)):
        raise ValueError(f"perm {perm} is not a permutation of range({n})")
    if item.target["type"] == "hard_choice":
        target = {"type": "hard_choice", "index": perm.index(item.target["index"])}
    else:
        target = {
            "type": "soft_distribution",
            "probs": [item.target["probs"][p] for p in perm],
        }
    metadata = dict(item.metadata)
    teacher = _teacher_probs(item)
    if teacher is not None:
        metadata["teacher_probs"] = [teacher[p] for p in perm]
    return DecisionV1Item(
        id=item.id,
        context=item.context,
        candidates=[item.candidates[p] for p in perm],
        target=target,
        abstain=item.abstain,
        metadata=metadata,
    )


def build_fixture(n_items: int, seed: int, min_candidates: int = 2, max_candidates: int = 5) -> list[DecisionV1Item]:
    """Deterministic synthetic items with a teacher distribution; smoke use only."""
    rng = random.Random(seed)
    items = []
    for i in range(n_items):
        n = rng.randint(min_candidates, max_candidates)
        colors = rng.sample(_COLORS, n)
        gold = rng.randrange(n)
        context = f"Record {i}: person {i} owns {rng.randint(1, 9)} items. Their favourite colour is {colors[gold]}."
        # Teacher: peaked on gold for most items, on another candidate for ~15%.
        peak = gold if rng.random() > 0.15 else rng.randrange(n)
        raw = [rng.uniform(0.05, 0.2) for _ in range(n)]
        raw[peak] += 0.8
        total = sum(raw)
        items.append(
            DecisionV1Item(
                id=f"{FIXTURE_ID_PREFIX}{seed}-{i:05d}",
                context=context,
                candidates=colors,
                target={"type": "hard_choice", "index": gold},
                metadata={
                    "teacher_probs": [p / total for p in raw],
                    "provenance": "synthetic_fixture",
                },
            )
        )
    return items


def hash_split(
    items: list[DecisionV1Item], val_fraction: float, salt: str
) -> tuple[list[DecisionV1Item], list[DecisionV1Item]]:
    """Stable split by id hash; independent of input order. Output keeps id order."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1)")
    train, val = [], []
    for item in sorted(items, key=lambda it: it.id):
        bucket = int(hashlib.sha256(f"{salt}|{item.id}".encode()).hexdigest()[:8], 16) / 0x100000000
        (val if bucket < val_fraction else train).append(item)
    return train, val


def _fingerprint(item: DecisionV1Item) -> str:
    text = "\x1f".join(
        [
            " ".join(item.context.split()).lower(),
            *sorted(" ".join(c.split()).lower() for c in item.candidates),
        ]
    )
    return hashlib.sha256(text.encode()).hexdigest()


def check_split_integrity(train: list[DecisionV1Item], val: list[DecisionV1Item]) -> dict:
    """Fail on shared ids or shared normalised (context, candidate set) content."""
    if len({i.id for i in train}) != len(train) or len({i.id for i in val}) != len(val):
        raise SplitGateError("duplicate ids inside a split")
    shared_ids = {i.id for i in train} & {i.id for i in val}
    shared_content = {_fingerprint(i) for i in train} & {_fingerprint(i) for i in val}
    if shared_ids or shared_content:
        raise SplitGateError(f"train/val overlap: {len(shared_ids)} shared ids, {len(shared_content)} shared contents")
    return {"shared_ids": 0, "shared_contents": 0}


def _ids_digest(items: list[DecisionV1Item]) -> str:
    return sha256_bytes("\n".join(sorted(i.id for i in items)).encode())


def build_split_manifest(
    train: list[DecisionV1Item],
    val: list[DecisionV1Item],
    *,
    status: str,
    salt: str,
    val_fraction: float,
    source_sha256: dict[str, str],
) -> dict:
    """Record the pinned split. ``status`` is ``smoke_fixture`` or ``unverified``."""
    if status not in (STATUS_SMOKE, STATUS_UNVERIFIED):
        raise ValueError(f"status must be {STATUS_SMOKE!r} or {STATUS_UNVERIFIED!r}")
    check_split_integrity(train, val)
    if status == STATUS_SMOKE and not all(i.id.startswith(FIXTURE_ID_PREFIX) for i in train + val):
        raise SplitGateError(f"status {STATUS_SMOKE!r} requires every id to start with {FIXTURE_ID_PREFIX!r}")
    return {
        "status": status,
        "salt": salt,
        "val_fraction": val_fraction,
        "n_train": len(train),
        "n_val": len(val),
        "train_ids_sha256": _ids_digest(train),
        "val_ids_sha256": _ids_digest(val),
        "source_sha256": dict(source_sha256),
    }


def load_clean_whitelist(path: str) -> tuple[set[str], str]:
    """Read the clean-heldout id whitelist; returns ``(ids, sha256_of_file_bytes)``."""
    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        ids = json.loads(text)["ids"]
    else:
        ids = [line.strip() for line in text.splitlines() if line.strip()]
    return set(ids), sha256_bytes(raw)


@dataclass
class EvalGate:
    """Outcome of ``gate_eval_data``; ``comparative_conclusions_allowed`` is the one that matters."""

    scored_eval_allowed: bool
    comparative_conclusions_allowed: bool
    reason: str
    whitelist_sha256: str | None = None

    def to_dict(self) -> dict:
        return {
            "scored_eval_allowed": self.scored_eval_allowed,
            "comparative_conclusions_allowed": self.comparative_conclusions_allowed,
            "reason": self.reason,
            "whitelist_sha256": self.whitelist_sha256,
        }


def gate_eval_data(
    manifest: dict,
    train: list[DecisionV1Item],
    val: list[DecisionV1Item],
    whitelist: tuple[set[str], str] | None,
) -> EvalGate:
    """Decide how far the val split may be trusted.

    * smoke fixture: scored eval runs for functional checks only; comparative
      conclusions are never allowed from synthetic data.
    * anything else: scored eval and comparisons require a whitelist that
      contains every val id and no train id. Without one, scored eval is blocked.
    """
    if manifest["status"] == STATUS_SMOKE:
        return EvalGate(
            True,
            False,
            "smoke fixture: functional checks only, no comparative conclusions",
        )
    if whitelist is None:
        return EvalGate(False, False, "no verified clean-heldout whitelist: scored eval blocked")
    ids, digest = whitelist
    missing = [i.id for i in val if i.id not in ids]
    if missing:
        raise SplitGateError(f"{len(missing)} val ids are not in the clean whitelist, e.g. {missing[:3]}")
    leaked = [i.id for i in train if i.id in ids]
    if leaked:
        raise SplitGateError(f"{len(leaked)} train ids are in the clean whitelist, e.g. {leaked[:3]}")
    return EvalGate(
        True,
        True,
        "val restricted to verified clean whitelist",
        whitelist_sha256=digest,
    )
