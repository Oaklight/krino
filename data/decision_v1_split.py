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

import gzip
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import NamedTuple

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
    if item.is_score:
        raise ValueError(f"item {item.id!r} is a score item: rubric level order is meaningful and cannot be permuted")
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


WHITELIST_SCHEMA = "krino-clean-eval-whitelist/v1"
SCOPE_SMOKE = "smoke_fixture"
SCOPE_EXPLORATORY = "exploratory_clean_subset"
SCOPE_UNVERIFIED_LIST = "unverified_id_list"


class CleanWhitelist(NamedTuple):
    """Ids plus the evidence needed to say what they are allowed to support."""

    ids: frozenset
    sha256: str  # of the decompressed file bytes
    meta: dict


def _ids_digest_sorted(ids: list[str]) -> str:
    return sha256_bytes("\n".join(sorted(ids)).encode("utf-8"))


def load_clean_whitelist(
    path: str,
    *,
    set_name: str | None = None,
    expect_sha256: str | None = None,
    require_cluster_disjoint: bool = False,
) -> CleanWhitelist:
    """Read a clean-heldout whitelist; verify it before trusting any id.

    A ``krino-clean-eval-whitelist/v1`` file (optionally gzipped) must name a
    ``set_name`` and pass: pinned digest of the decompressed bytes (when
    ``expect_sha256`` is given), unique ids, ``clean_rows == len(clean_ids)``
    and the recorded ``clean_ids_sha256``. The file's ``status`` and
    ``use`` are carried in ``meta`` and decide the evidence scope. A bare JSON
    ``{"ids": [...]}`` or one-id-per-line file is accepted as an *unverified*
    list (scope ``unverified_id_list``) and never supports comparisons.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    digest = sha256_bytes(raw)
    if expect_sha256 is not None and digest != expect_sha256:
        raise SplitGateError(f"{path}: sha256 {digest} does not match pinned {expect_sha256}")
    text = raw.decode("utf-8")
    if not text.lstrip().startswith("{"):
        ids = [line.strip() for line in text.splitlines() if line.strip()]
        return CleanWhitelist(frozenset(ids), digest, {"schema": None, "scope": SCOPE_UNVERIFIED_LIST})
    payload = json.loads(text)
    if payload.get("schema") != WHITELIST_SCHEMA:
        if "ids" in payload:
            return CleanWhitelist(frozenset(payload["ids"]), digest, {"schema": None, "scope": SCOPE_UNVERIFIED_LIST})
        raise SplitGateError(f"{path}: unknown whitelist schema {payload.get('schema')!r}")
    if payload.get("status") != "exploratory":
        raise SplitGateError(f"{path}: status {payload.get('status')!r}; only 'exploratory' whitelists are understood")
    if set_name is None or set_name not in payload["sets"]:
        raise SplitGateError(f"set_name must be one of {sorted(payload['sets'])[:6]}..., got {set_name!r}")
    entry = payload["sets"][set_name]
    ids = entry["clean_ids"]
    if len(set(ids)) != len(ids) or len(ids) != entry["clean_rows"]:
        raise SplitGateError(f"{set_name}: id list is not unique or disagrees with clean_rows={entry['clean_rows']}")
    if _ids_digest_sorted(ids) != entry["clean_ids_sha256"]:
        raise SplitGateError(f"{set_name}: clean_ids_sha256 does not match the listed ids")
    if require_cluster_disjoint and not payload["cluster_disjoint_from_training"]:
        raise SplitGateError(f"{path}: cluster_disjoint_from_training is false but the caller requires it")
    meta = {
        "schema": payload["schema"],
        "scope": SCOPE_EXPLORATORY,
        "set_name": set_name,
        "set_rows_total": entry["rows"],
        "clean_ids_sha256": entry["clean_ids_sha256"],
        "cluster_disjoint_from_training": bool(payload["cluster_disjoint_from_training"]),
        "source_gate_verdict": payload.get("gate_verdict_of_source_run"),
        "near_dup_basis": payload.get("gate_near_dup_basis"),
        "use": payload.get("use"),
    }
    return CleanWhitelist(frozenset(ids), digest, meta)


@dataclass
class EvalGate:
    """Outcome of ``gate_eval_data``.

    ``comparative_conclusions_allowed`` means arms may be compared *inside this
    eval population* and only with the label in ``scope``; it never means a
    formal P2 result.
    """

    scored_eval_allowed: bool
    comparative_conclusions_allowed: bool
    reason: str
    scope: str = "blocked"
    whitelist_sha256: str | None = None
    whitelist: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "scored_eval_allowed": self.scored_eval_allowed,
            "comparative_conclusions_allowed": self.comparative_conclusions_allowed,
            "reason": self.reason,
            "scope": self.scope,
            "whitelist_sha256": self.whitelist_sha256,
            "whitelist": dict(self.whitelist),
        }


def gate_eval_data(
    manifest: dict,
    train: list[DecisionV1Item],
    val: list[DecisionV1Item],
    whitelist: CleanWhitelist | None,
) -> EvalGate:
    """Decide how far the val split may be trusted.

    * smoke fixture: scored eval runs for functional checks only; comparative
      conclusions are never allowed from synthetic data.
    * otherwise a whitelist is required, every val id must be in it and no
      train id may be. A verified v1 whitelist gives scope ``exploratory_clean_subset``
      (comparison inside that population only); a bare id list gives scored
      numbers but no comparison.
    """
    if manifest["status"] == STATUS_SMOKE:
        return EvalGate(True, False, "smoke fixture: functional checks only, no comparative conclusions", SCOPE_SMOKE)
    if whitelist is None:
        return EvalGate(False, False, "no verified clean-heldout whitelist: scored eval blocked")
    missing = [i.id for i in val if i.id not in whitelist.ids]
    if missing:
        raise SplitGateError(f"{len(missing)} val ids are not in the clean whitelist, e.g. {missing[:3]}")
    leaked = [i.id for i in train if i.id in whitelist.ids]
    if leaked:
        raise SplitGateError(f"{len(leaked)} train ids are in the clean whitelist, e.g. {leaked[:3]}")
    info = {**whitelist.meta, "ids_in_whitelist": len(whitelist.ids), "val_rows": len(val)}
    if whitelist.meta.get("scope") != SCOPE_EXPLORATORY:
        return EvalGate(
            True,
            False,
            "unverified id list: scored numbers only, no comparison",
            SCOPE_UNVERIFIED_LIST,
            whitelist.sha256,
            info,
        )
    return EvalGate(
        True,
        True,
        "EXPLORATORY comparison inside one post-hoc clean whitelist subset; not a formal P2 result",
        SCOPE_EXPLORATORY,
        whitelist.sha256,
        info,
    )


def build_whitelist_split(
    train_pool: list[DecisionV1Item],
    eval_items: list[DecisionV1Item],
    whitelist: CleanWhitelist,
) -> tuple[list[DecisionV1Item], list[DecisionV1Item], dict]:
    """Train on ``train_pool``; evaluate on the eval rows that are whitelisted.

    Eval rows the whitelist does not list (the audit's flagged or cluster-dropped
    rows) are neither evaluated nor trained on, and the training pool may not
    share any id with the *whole* eval file, not only its whitelisted part.
    """
    eval_ids = {i.id for i in eval_items}
    shared = sorted(eval_ids & {i.id for i in train_pool})
    if shared:
        raise SplitGateError(f"{len(shared)} train-pool ids also appear in the eval file, e.g. {shared[:3]}")
    val = [i for i in eval_items if i.id in whitelist.ids]
    info = {
        "eval_rows_in_file": len(eval_items),
        "eval_rows_whitelisted": len(val),
        "eval_rows_dropped": len(eval_items) - len(val),
        "whitelist_ids": len(whitelist.ids),
        "whitelist_ids_absent_from_eval_file": len(whitelist.ids - eval_ids),
    }
    return list(train_pool), val, info
