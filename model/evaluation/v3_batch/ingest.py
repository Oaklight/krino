"""Ingest per-item predictions and per-run cost records.

Everything fails closed.  A row from any split other than the development
split raises ``SealedDataError`` and nothing is returned, so a results file
that mixes in heldout or test rows is refused whole rather than filtered.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from model.evaluation.gate import Prediction
from model.evaluation.v3_batch.common import (
    DEV_SPLITS,
    IDENTITY_PERM,
    QUARANTINED_CORPORA,
    SEALED_SPLITS,
    TASKS,
    TOOL_TAG,
    IngestError,
    QuarantinedDataError,
    SealedDataError,
    family_hits,
)


@dataclass(frozen=True)
class EvalRow:
    arm_id: str
    seed: int
    perm_id: str
    capability: str | None
    prediction: Prediction


@dataclass
class RunEval:
    """All rows of one training run: ``perms[perm_id][item_id]``."""

    arm_id: str
    seed: int
    perms: dict[str, dict[str, EvalRow]] = field(default_factory=dict)


@dataclass
class EvalTable:
    runs: dict[tuple[str, int], RunEval] = field(default_factory=dict)
    item_task: dict[str, str] = field(default_factory=dict)
    item_capability: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class RunRecord:
    arm_id: str
    seed: int
    tokens_seen: int
    optimizer_steps: int
    gpu_seconds: float
    manifest_sha256: str
    peak_mem_gb: float | None = None


def _read_jsonl(lines: Iterable[str]) -> Iterator[tuple[int, dict[str, Any]]]:
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            yield number, json.loads(line)
        except json.JSONDecodeError as exc:
            raise IngestError(f"line {number}: invalid JSON: {exc}") from exc


def parse_predictions(
    lines: Iterable[str], forbidden_ids: frozenset[str] = frozenset()
) -> EvalTable:
    """Parse prediction rows into an ``EvalTable``.

    Args:
        lines: JSONL text lines.  Each row needs ``arm_id``, ``seed``,
            ``item_id``, ``task``, ``split``, ``keys``, ``probs``, ``label``;
            ``perm_id`` defaults to ``identity`` and ``capability`` to null.
        forbidden_ids: Item ids that must never appear (for example the sealed
            id list from intake).  Any hit raises ``SealedDataError``.

    Raises:
        SealedDataError: a row has a non-development split or a forbidden id.
        IngestError: any other malformed or inconsistent row; all are reported.
    """
    table = EvalTable()
    errs: list[str] = []
    sealed: list[str] = []
    quarantined: list[str] = []
    for number, row in _read_jsonl(lines):
        where = f"line {number}"
        split = row.get("split")
        if split not in DEV_SPLITS:
            tag = "sealed" if split in SEALED_SPLITS else "unknown"
            sealed.append(f"{where}: {tag} split {split!r}")
            continue
        corpus = row.get("corpus")
        if not isinstance(corpus, str) or not corpus:
            errs.append(
                f"{where}: corpus is required (every eval row names its source corpus)"
            )
            continue
        if family_hits(corpus, set(QUARANTINED_CORPORA)):
            quarantined.append(f"{where}: corpus {corpus!r} is quarantined")
            continue
        item_id = row.get("item_id")
        if item_id in forbidden_ids:
            sealed.append(f"{where}: item {item_id!r} is on the sealed id list")
            continue
        try:
            arm_id, seed = str(row["arm_id"]), row["seed"]
            task, keys, probs = (
                row["task"],
                tuple(map(str, row["keys"])),
                tuple(row["probs"]),
            )
        except (KeyError, TypeError) as exc:
            errs.append(f"{where}: missing field {exc}")
            continue
        perm_id = str(row.get("perm_id", IDENTITY_PERM))
        capability = row.get("capability")
        if not isinstance(seed, int) or isinstance(seed, bool):
            errs.append(f"{where}: seed must be an integer")
            continue
        if task not in TASKS:
            errs.append(f"{where}: task {task!r} not in {list(TASKS)}")
            continue
        if capability not in (None, TOOL_TAG):
            errs.append(f"{where}: capability must be null or {TOOL_TAG!r}")
            continue
        if len(keys) < 2 or len(keys) != len(probs) or len(set(keys)) != len(keys):
            errs.append(
                f"{where}: keys and probs must align, be unique and have >= 2 entries"
            )
            continue
        if any(
            not isinstance(p, (int, float)) or p < 0 or not math.isfinite(p)
            for p in probs
        ):
            errs.append(f"{where}: probs must be finite and non-negative")
            continue
        if abs(sum(probs) - 1.0) > 1e-3:
            errs.append(f"{where}: probs sum to {sum(probs):.6f}, not 1")
            continue
        pred = Prediction(
            item_id=str(item_id),
            q_type=task,
            label=row.get("label"),
            probs=tuple(float(p) for p in probs),
            keys=keys,
        )
        if pred.label_index is None:
            errs.append(
                f"{where}: gold label {row.get('label')!r} does not map to keys"
            )
            continue
        if task == "noul" and keys != ("no", "yes"):
            errs.append(f"{where}: noul keys must be ['no', 'yes']")
            continue
        prior_task = table.item_task.setdefault(pred.item_id, task)
        prior_cap = table.item_capability.setdefault(pred.item_id, capability)
        if prior_task != task or prior_cap != capability:
            errs.append(
                f"{where}: item {pred.item_id!r} changes task or capability between rows"
            )
            continue
        run = table.runs.setdefault((arm_id, seed), RunEval(arm_id, seed))
        bucket = run.perms.setdefault(perm_id, {})
        if pred.item_id in bucket:
            errs.append(
                f"{where}: duplicate ({arm_id}, {seed}, {perm_id}, {pred.item_id})"
            )
            continue
        bucket[pred.item_id] = EvalRow(arm_id, seed, perm_id, capability, pred)
    if quarantined:
        raise QuarantinedDataError(
            f"{len(quarantined)} row(s) from a quarantined corpus, nothing ingested: "
            + "; ".join(quarantined[:5])
        )
    if sealed:
        raise SealedDataError(
            f"{len(sealed)} row(s) refused, nothing ingested: " + "; ".join(sealed[:5])
        )
    if errs:
        raise IngestError(f"{len(errs)} problem(s): " + "; ".join(errs[:10]))
    return table


def load_predictions(
    path: str | Path, forbidden_ids: frozenset[str] = frozenset()
) -> EvalTable:
    with Path(path).open(encoding="utf-8") as handle:
        return parse_predictions(handle, forbidden_ids)


def load_forbidden_ids(path: str | Path) -> frozenset[str]:
    """One item id per line (blank lines ignored)."""
    text = Path(path).read_text(encoding="utf-8")
    return frozenset(line.strip() for line in text.splitlines() if line.strip())


def parse_run_records(lines: Iterable[str]) -> dict[tuple[str, int], RunRecord]:
    out: dict[tuple[str, int], RunRecord] = {}
    for number, row in _read_jsonl(lines):
        try:
            rec = RunRecord(
                arm_id=str(row["arm_id"]),
                seed=int(row["seed"]),
                tokens_seen=int(row["tokens_seen"]),
                optimizer_steps=int(row["optimizer_steps"]),
                gpu_seconds=float(row["gpu_seconds"]),
                manifest_sha256=str(row["manifest_sha256"]),
                peak_mem_gb=None
                if row.get("peak_mem_gb") is None
                else float(row["peak_mem_gb"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise IngestError(f"line {number}: bad run record: {exc!r}") from exc
        key = (rec.arm_id, rec.seed)
        if key in out:
            raise IngestError(f"line {number}: duplicate run record {key}")
        out[key] = rec
    return out


def load_run_records(path: str | Path) -> dict[tuple[str, int], RunRecord]:
    with Path(path).open(encoding="utf-8") as handle:
        return parse_run_records(handle)
