#!/usr/bin/env python3
"""Build flat probe rows from a V2 item plan in the plan's own option order.

INTERNAL exploratory use only (V2-derived, not a held-out claim).  Reads a
plan JSONL with :func:`model.scripts.train_panel2_lora.build_rows`
(``noul_gold="role"``), keeps one ``internal_split``, and writes flat rows
``{id, state, instr, texts, gold, q_type, source, group}`` whose candidate
order is the plan's per-row option order (the same rows the V2 gold-plan
evaluation scored).  Rows are interleaved round-robin across question types so
an even probe slice covers every type.  Items with duplicate option texts are
skipped and listed in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from model.scripts.train_panel2_lora import build_rows


def rows_from_plan(plan_bytes: bytes, split: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows, split_field, masked = build_rows(plan_bytes, noul_gold="role")
    if masked:
        raise ValueError(f"{masked} answerable-false rows were masked; refusing a partial split")
    sel = [r for r in rows if r.split == split]
    by_q: dict[str, list[dict[str, Any]]] = {}
    skipped: list[dict[str, str]] = []
    for r in sel:
        cid = r.row_id.split(":", 1)[1] if r.row_id.startswith("corpus:") else r.row_id
        texts = [str(t) for t in r.texts]
        if len(set(texts)) != len(texts):
            skipped.append({"id": cid, "reason": "duplicate option texts"})
            continue
        if not 0 <= int(r.gold) < len(texts):
            skipped.append({"id": cid, "reason": "gold out of range"})
            continue
        rec = {
            "id": cid, "state": str(r.state), "instr": str(r.instructions), "texts": texts,
            "gold": int(r.gold), "q_type": str(r.q_type), "source": str(r.source),
            "group": {"source": str(r.source), "tier": str(r.q_type),
                      "corpus": "canonical_v2_exploratory"},
            "origin_split": "exploratory",
        }
        by_q.setdefault(rec["q_type"], []).append(rec)
    order = sorted(by_q)
    for q in order:
        by_q[q].sort(key=lambda x: x["id"])
    out: list[dict[str, Any]] = []
    while any(by_q[q] for q in order):
        for q in order:
            if by_q[q]:
                out.append(by_q[q].pop(0))
    return out, skipped


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest-out", default=None)
    args = p.parse_args()

    raw = Path(args.plan).read_bytes()
    rows, skipped = rows_from_plan(raw, args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode()
    out_path.write_bytes(payload)
    by_type: dict[str, int] = {}
    for r in rows:
        by_type[r["q_type"]] = by_type.get(r["q_type"], 0) + 1
    manifest = {
        "schema": "krino.position_bias.exploratory_rows/1",
        "exploratory": True,
        "leakage_gate": "UNVERIFIED_EXPLORATORY",
        "note": "V2-derived internal exploratory rows in plan option order; not a held-out claim",
        "rows_sha256": hashlib.sha256(payload).hexdigest(),
        "plan_sha256": hashlib.sha256(raw).hexdigest(),
        "split": args.split,
        "construction": "build_rows(plan, noul_gold='role'); plan option order; round-robin across q_type",
        "n_rows": len(rows),
        "by_type": by_type,
        "n_skipped": len(skipped),
        "skipped": skipped[:50],
    }
    if args.manifest_out:
        Path(args.manifest_out).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(json.dumps({k: manifest[k] for k in ("rows_sha256", "plan_sha256", "n_rows", "by_type", "n_skipped")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
