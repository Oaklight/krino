"""Synthetic fixtures for the V3 batch evaluation tests.  No model, no data files."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from model.evaluation.v3_batch.common import TASKS, TOOL_TAG
from model.evaluation.v3_batch.design import build_design
from model.evaluation.v3_batch.leakage_gate import (
    batch_content_sha256,
    parse_rows,
    run_gate,
)
from model.evaluation.v3_batch.manifest import build_manifest
from model.evaluation.v3_batch.registry_contract import parse_registry
from model.evaluation.v3_batch.spec import parse_spec

_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "model/configs/v3_batch_eval.example.json"
)
SPEC_DOC: dict[str, Any] = json.loads(_EXAMPLE.read_text(encoding="utf-8"))
SPEC_DOC = {**SPEC_DOC, "tokenizer": {"id": "tok", "revision": "r1"}}
SPEC_DOC["evaluation"] = {**SPEC_DOC["evaluation"], "bootstrap": {"n": 300, "seed": 0}}


def spec_doc(**over: Any) -> dict[str, Any]:
    doc = copy.deepcopy(SPEC_DOC)
    doc.update(over)
    return doc


def _digest(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _train_rows_for(bid: str, n: int = 4) -> list[tuple[str, str]]:
    return [(f"{bid}-row{i}", _digest(f"{bid}-item{i}")) for i in range(n)]


def registry_doc(spec_batches=("B1", "B2", "B3", "B4"), **tweak: Any) -> dict[str, Any]:
    ids = ["B0", *spec_batches]
    roles = {"B0": "base", "B1": "choice", "B2": "noul", "B3": "score", "B4": TOOL_TAG}
    batches = []
    for bid in ids:
        rows = (
            {"choice": 9000, "noul": 6000, "score": 5000}
            if bid == "B0"
            else {t: 0 for t in TASKS}
        )
        if bid in ("B1", "B2", "B3"):
            rows[roles[bid]] = 4000
        if bid == "B4":
            rows = {"choice": 900, "noul": 600, "score": 500}
        toks = {t: n * 400 for t, n in rows.items()}
        batches.append(
            {
                "batch_id": bid,
                "role": roles[bid],
                "content_sha256": batch_content_sha256(_train_rows_for(bid)),
                "eligible_rows": sum(rows.values()),
                "rows": rows,
                "tokens": toks,
                **({"tool_api_rows": sum(rows.values())} if bid == "B4" else {}),
                "source_families": ["vendor_api_docs", "ops_runbooks"],
                "quarantine_audit": {"checked": True, "canonical_v2_rows": 0},
                "benchmark_family_audit": {"checked": True, "benchmark_family_rows": 0},
                "lineage": {
                    "rows_without_lineage": 0,
                    "synthetic_without_source_lineage": 0,
                },
                "fabricated_rows": 0,
                "overlap": {
                    "eval_rows": 0,
                    "protected_eval_rows": 0,
                    "other_batches": {o: 0 for o in ids if o != bid},
                },
            }
        )
    doc = {
        "schema": "krino.v3.batch_registry/1",
        "tokenizer": {"id": "tok", "revision": "r1"},
        "batches": batches,
    }
    doc.update(tweak)
    return doc


def make_manifest(bound: bool = True, doc: dict[str, Any] | None = None):
    spec = parse_spec(doc or spec_doc())
    reg = parse_registry(registry_doc(), spec) if bound else None
    design = build_design(spec, reg)
    return spec, design, build_manifest(spec, design, reg, "abc1234")


def prediction_rows(
    arm_id: str,
    seed: int,
    *,
    acc: dict[str, float],
    n_items: int = 60,
    n_tool: int = 30,
    conf: float = 0.8,
    perm_acc: float | None = None,
    perms=("reverse", "rotate1", "seeded0"),
) -> list[dict[str, Any]]:
    """Rows whose correctness is a fixed deterministic function of item index.

    ``acc`` maps task (or ``tool_api``) to accuracy.  Item ``i`` of a task is
    correct iff ``i / n < acc``, so arms differing only in ``acc`` are paired.
    A small seed-dependent flip keeps replicates from being identical.
    """
    rows: list[dict[str, Any]] = []
    rng = random.Random(seed * 7919 + 13)  # paired across arms: only ``acc`` differs
    flips = {t: set(rng.sample(range(n_items), 2)) for t in (*TASKS, TOOL_TAG)}

    def one(task: str, i: int, correct: bool, perm: str, capability=None):
        if task == "noul":
            keys, label = ["no", "yes"], True
            probs = [1 - conf, conf] if correct else [conf, 1 - conf]
        elif task == "choice":
            keys, label = ["a", "b", "c", "d"], "a"
            rest = (1 - conf) / 3
            probs = [conf, rest, rest, rest] if correct else [rest, conf, rest, rest]
        else:
            keys, label = ["0", "1", "2", "3", "4"], 2
            rest = (1 - conf) / 4
            probs = (
                [rest, rest, conf, rest, rest]
                if correct
                else [conf, rest, rest, rest, rest]
            )
        return {
            "arm_id": arm_id,
            "seed": seed,
            "item_id": f"{task}-{i}" if not capability else f"tool-{task}-{i}",
            "task": task,
            "split": "eval",
            "corpus": "v3_dev_pool",
            "perm_id": perm,
            "capability": capability,
            "keys": keys,
            "probs": probs,
            "label": label,
        }

    for task in TASKS:
        for i in range(n_items):
            correct = (i / n_items < acc[task]) ^ (i in flips[task])
            rows.append(one(task, i, correct, "identity"))
            if task == "choice":
                pa = acc[task] if perm_acc is None else perm_acc
                for p in perms:
                    pc = (i / n_items < pa) ^ (i in flips[task])
                    rows.append(one(task, i, pc, p))
    for i in range(n_tool):
        correct = (i / n_tool < acc[TOOL_TAG]) ^ (i in {1, 2})
        rows.append(one("choice", i, correct, "identity", TOOL_TAG))
    return rows


def run_rows(manifest: dict[str, Any], arm_id: str, seeds, *, gpu: float = 100.0):
    plan = next(a for a in manifest["arms"] if a["arm_id"] == arm_id)
    return [
        {
            "arm_id": arm_id,
            "seed": s,
            "tokens_seen": plan["total_tokens"],
            "optimizer_steps": plan["optimizer_steps"],
            "gpu_seconds": gpu,
            "manifest_sha256": manifest["manifest_sha256"],
        }
        for s in seeds
    ]


def leakage_rows(
    registry_batches=("B0", "B1", "B2", "B3", "B4"),
) -> list[dict[str, Any]]:
    """Clean krino.v3.leakage_rows/1 records consistent with ``registry_doc``."""
    rows: list[dict[str, Any]] = []
    for bid in registry_batches:
        for rid, item in _train_rows_for(bid):
            body = " ".join(
                f"{rid}w{k}z{int(_digest(rid + str(k))[:4], 16)}" for k in range(14)
            )
            rows.append(
                {
                    "row_id": rid,
                    "pool": "train",
                    "batch": bid,
                    "split": "train",
                    "cluster_id": f"c-{rid}",
                    "source_id": "ops_src",
                    "source_family": "ops_runbooks",
                    "origin_split": "n/a",
                    "label": 1,
                    "text": body,
                    "item_sha256": item,
                }
            )
    for i in range(6):
        body = " ".join(
            f"dev{i}w{k}z{int(_digest(f'dev{i}{k}')[:4], 16)}" for k in range(14)
        )
        rows.append(
            {
                "row_id": f"dev-{i}",
                "pool": "eval",
                "split": "eval",
                "cluster_id": f"c-dev-{i}",
                "source_id": "v3_dev_src",
                "source_family": "ops_runbooks",
                "origin_split": "n/a",
                "label": 1,
                "text": body,
            }
        )
    return rows


def leakage_report(manifest: dict[str, Any], rows=None, **kw: Any) -> dict[str, Any]:
    """A gate report bound to ``manifest`` (PASS on the clean rows unless ``rows`` is dirty)."""
    spec = parse_spec(manifest["spec"])
    parsed = parse_rows(
        json.dumps(r) for r in (rows if rows is not None else leakage_rows())
    )
    args: dict[str, Any] = {
        "denylist": spec.benchmark_denylist,
        "protected_state_hashes": {_digest("some protected reference state")},
        "jevbench_reference": [
            (
                "jev-1",
                "an unrelated reference question about something else entirely in the bench",
            )
        ],
        "binding": {
            "registry_sha256": manifest["registry"]["sha256"],
            "dev_set_sha256": spec.dev_set_sha256,
        },
    }
    args.update(kw)
    return run_gate(parsed, **args)
