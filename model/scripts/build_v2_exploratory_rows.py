#!/usr/bin/env python3
"""Build exploratory flat probe rows from a canonical corpus and an item plan.

This is for INTERNAL exploratory probes only (for example V2-derived rows).
It reads a canonical corpus, selects the items named by a plan file for one
``internal_split``, renders each item with the repository's panel-2 option
rendering (:func:`model.evaluation.panel2.options_for`: noul -> no/yes, score ->
``Level i: ...``) and writes a flat rows JSONL with ``id, state, instr, texts,
gold, q_type``.

The manifest it writes is marked ``exploratory: true`` and
``leakage_gate: "UNVERIFIED_EXPLORATORY"``; nothing built here is a held-out
claim.  The script also runs independent content overlap checks (normalised
state text and id hashes) against an optional training plan and an optional
flat rows file, and writes the result to the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from model.evaluation.panel2 import options_for


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_WS = re.compile(r"\s+")


def norm_text(text: str) -> str:
    return _WS.sub(" ", str(text)).strip().lower()


def load_canonical(path: str | Path, wanted: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """One pass over the canonical JSONL, keeping wanted ids (all if None)."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if wanted is not None and row.get("id") not in wanted:
                continue
            out[row["id"]] = row
    return out


def plan_item_ids(plan_path: str | Path, split: str | None = None) -> dict[str, str]:
    """Item id (without the ``corpus:`` prefix) -> q_type for a plan file."""
    out: dict[str, str] = {}
    with open(plan_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if split is not None and r.get("internal_split") != split:
                continue
            rid = str(r["row_id"])
            cid = rid.split(":", 1)[1] if rid.startswith("corpus:") else rid
            out[cid] = str(r.get("q_type"))
    return out


def row_from_canonical(cid: str, canon: dict[str, Any]) -> dict[str, Any]:
    question = canon["question"]
    item = SimpleNamespace(id=cid, state=canon["state"], question=question, label=canon.get("label"))
    opts = options_for(item)
    if opts is None:
        raise ValueError(f"canonical item {cid!r} cannot be rendered by options_for")
    texts, gold = opts
    texts = [str(t) for t in texts]
    if len(set(texts)) != len(texts):
        raise ValueError(f"canonical item {cid!r} has duplicate option texts")
    src = str(canon.get("source", ""))
    return {
        "id": cid,
        "state": str(canon["state"]),
        "instr": str(question.get("instructions", "")),
        "texts": texts,
        "gold": int(gold),
        "q_type": str(question.get("type")),
        "source": src,
        "group": {"source": src, "corpus": "canonical_v2_exploratory"},
        "origin_split": "exploratory",
    }


def overlap(a: set[str], b: set[str]) -> dict[str, Any]:
    common = sorted(a & b)
    return {"n_a": len(a), "n_b": len(b), "n_overlap": len(common), "examples": common[:20]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canonical", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest-out")
    p.add_argument("--train-plan", default=None, help="plan file of training items for overlap checks")
    p.add_argument("--v3-rows", action="append", default=[], help="flat rows file for overlap checks (repeatable)")
    p.add_argument("--limit-per-type", type=int, default=0, help="0 = all items")
    args = p.parse_args()

    ids = plan_item_ids(args.plan, args.split)
    canon = load_canonical(args.canonical, wanted=set(ids))
    missing = sorted(set(ids) - set(canon))
    if missing:
        raise SystemExit(f"{len(missing)} plan ids missing from canonical, e.g. {missing[:5]}")
    rows, skipped = [], []
    for cid in sorted(ids):
        try:
            rows.append(row_from_canonical(cid, canon[cid]))
        except ValueError as exc:
            skipped.append({"id": cid, "reason": str(exc)[:160]})
    # Round-robin across question types so an even slice (probe --n-items)
    # samples every type in proportion to its count.
    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(r["q_type"], []).append(r)
    for q in by_q:
        by_q[q].sort(key=lambda r: r["id"])
    order = sorted(by_q)
    rows = []
    while any(by_q[q] for q in order):
        for q in order:
            if by_q[q]:
                rows.append(by_q[q].pop(0))
    if args.limit_per_type:
        kept, counts = [], {}
        for r in rows:
            q = r["q_type"]
            if counts.get(q, 0) < args.limit_per_type:
                kept.append(r)
                counts[q] = counts.get(q, 0) + 1
        rows = kept

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    out_path.write_bytes(raw)
    rows_sha = hashlib.sha256(raw).hexdigest()
    by_type: dict[str, int] = {}
    for r in rows:
        by_type[r["q_type"]] = by_type.get(r["q_type"], 0) + 1

    # Independent overlap checks, computed from content hashes, not plan flags.
    eval_ids = {r["id"] for r in rows}
    eval_states = {_sha(norm_text(r["state"])) for r in rows}
    eval_state_q = {_sha(norm_text(r["state"] + "\n" + r["instr"])) for r in rows}
    checks: dict[str, Any] = {}
    if args.train_plan:
        train_ids = set(plan_item_ids(args.train_plan).keys())
        train_canon = load_canonical(args.canonical, wanted=train_ids)
        train_states = {_sha(norm_text(str(c["state"]))) for c in train_canon.values()}
        checks["train_plan"] = {
            "plan_sha256": hashlib.sha256(Path(args.train_plan).read_bytes()).hexdigest(),
            "ids": overlap(eval_ids, train_ids),
            "state_sha256": overlap(eval_states, train_states),
        }
    for v3 in args.v3_rows:
        v3_raw = Path(v3).read_bytes()
        v3_rows = [json.loads(line) for line in v3_raw.decode("utf-8").splitlines() if line.strip()]
        v3_ids = {str(r["id"]) for r in v3_rows}
        v3_states = {_sha(norm_text(str(r["state"]))) for r in v3_rows}
        checks.setdefault("flat_rows", []).append({
            "path_sha256": hashlib.sha256(v3_raw).hexdigest(),
            "ids": overlap(eval_ids, v3_ids),
            "state_sha256": overlap(eval_states, v3_states),
        })
    dup_states = len(rows) - len(eval_states)
    manifest = {
        "schema": "krino.position_bias.exploratory_rows/1",
        "exploratory": True,
        "leakage_gate": "UNVERIFIED_EXPLORATORY",
        "note": "V2-derived internal exploratory rows; not a held-out claim",
        "rows_sha256": rows_sha,
        "canonical_sha256": hashlib.sha256(Path(args.canonical).read_bytes()).hexdigest(),
        "plan_sha256": hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),
        "split": args.split,
        "n_rows": len(rows),
        "n_skipped": len(skipped),
        "skipped": skipped[:50],
        "by_type": by_type,
        "duplicate_state_texts": dup_states,
        "overlap": checks,
    }
    if args.manifest_out:
        Path(args.manifest_out).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(json.dumps({"rows_sha256": rows_sha, "n_rows": len(rows), "by_type": by_type,
                      "n_skipped": len(skipped), "duplicate_state_texts": dup_states,
                      "overlap_n": {k: (v.get("ids", v).get("n_overlap") if isinstance(v, dict) else None)
                                    for k, v in checks.items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
