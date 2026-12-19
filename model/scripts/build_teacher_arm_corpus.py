#!/usr/bin/env python3
"""Corpus for the matched gold-only vs teacher-supervised arms.

Applies the gold-only converter's gates (``data.gold_only``: teacher-tier rows,
abstention-unsafe rows, protected clusters/ids/content, duplicates) and then
keeps only rows that carry a valid saved ``teacher_probs["jev"]``.  Every arm
trains on exactly this row set; arms differ only in the loss target.

The output is a TypedQuestion JSONL for ``build_judgement_plan.py --corpus``
(which draws the cluster-disjoint train/val split and the balanced option
permutation), plus a manifest keyed by sha256 of every input.  Nothing here
edits a pinned plan, the canonical corpus or the held-out file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data import gold_only  # noqa: E402

TEACHER = "jev"


def option_keys(question: dict) -> list[str]:
    kind = question["type"]
    if kind == "noul":
        return ["false", "true"]
    if kind == "choice":
        return [str(k) for k in question["criteria"]]
    return [str(i) for i in range(len(question["criteria"]))]


def valid_teacher(rec: dict, name: str = TEACHER) -> bool:
    """Namespaced teacher dict whose keys are exactly the option keys and sum to ~1."""
    teacher = (rec.get("teacher_probs") or {}).get(name)
    if not isinstance(teacher, dict):
        return False
    keys = option_keys(rec["question"])
    if set(map(str, teacher)) != set(keys):
        return False
    try:
        values = [float(teacher[k]) for k in keys]
    except (TypeError, ValueError):
        return False
    if any(not math.isfinite(v) or v < 0 for v in values):
        return False
    return abs(sum(values) - 1.0) <= 0.03


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--abstention", type=Path, required=True)
    parser.add_argument("--protect-jsonl", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--score-policy", choices=gold_only.SCORE_POLICIES, default="integer_levels")
    parser.add_argument("--teacher", default=TEACHER)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)

    protected = gold_only.Protected()
    inputs: dict = {"canonical": {"sha256": gold_only.sha256_file(args.canonical)}}
    held = json.loads(args.heldout.read_text())
    protected.add_clusters("heldout", held["clusters"])
    protected.add_ids("heldout", held["ids"])
    inputs["heldout"] = {"sha256": gold_only.sha256_file(args.heldout), "ids": len(held["ids"])}
    sel = json.loads(args.abstention.read_text())
    protected.add_clusters("abstention_eval", sel["clusters"])
    protected.add_ids("abstention_eval", sel["ids"])
    inputs["abstention"] = {"sha256": gold_only.sha256_file(args.abstention), "ids": len(sel["ids"])}
    for spec in args.protect_jsonl:
        name, _, path = spec.partition("=")
        protected.add_records(name, gold_only.load_jsonl(Path(path)))
        inputs[name] = {"sha256": gold_only.sha256_file(Path(path))}

    eligible, audit = gold_only.build_eligible(
        gold_only.load_jsonl(args.canonical), protected, args.score_policy)
    kept = [r for r in eligible if valid_teacher(r, args.teacher)]
    for rec in kept:
        # One teacher namespace only; the trainer picks it by name.
        rec["teacher_probs"] = {args.teacher: rec["teacher_probs"][args.teacher]}
        rec["teacher_name"] = args.teacher
    kept.sort(key=lambda r: r["id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for rec in kept:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "teacher-arm-corpus/v1",
        "teacher": args.teacher,
        "score_policy": args.score_policy,
        "inputs": inputs,
        "audit": audit,
        "eligible_rows": len(eligible),
        "teacher_valid_rows": len(kept),
        "by_type": dict(Counter(r["question"]["type"] for r in kept)),
        "by_source": dict(sorted(Counter(r["source"] for r in kept).items())),
        "by_provenance": dict(Counter(r.get("provenance") for r in kept)),
        "ids_sha256": gold_only.ids_digest(r["id"] for r in kept),
        "corpus_sha256": gold_only.sha256_file(args.out),
    }
    args.manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: manifest[k] for k in ("eligible_rows", "teacher_valid_rows", "by_type")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
