#!/usr/bin/env python3
"""Add ``teacher_target`` to a judgement plan, in each row's PRESENTED option order.

The plan permutes options per row (``permute_options``), so a teacher
distribution keyed by option name must be re-ordered to match.  Options are
matched by suffix text against the unpermuted prompts of the same item; a row
whose option texts are not unique is skipped and counted, never guessed.

``noul`` rows are always scored as the fixed pair ``["no", "yes"]``, so their
target is ``[P(false), P(true)]`` whatever the plan's option order.  ``score``
targets are over level indices ``0..K-1`` in the order the plan presents them.
The teacher name is explicit (``--teacher``) and recorded on every record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.pipeline import load_jsonl  # noqa: E402
from model.src.judgement_objective import build_prompts  # noqa: E402


def option_keys(question: dict) -> list[str]:
    kind = question["type"]
    if kind == "noul":
        return ["false", "true"]
    if kind == "choice":
        return [str(k) for k in question["criteria"]]
    return [str(i) for i in range(len(question["criteria"]))]


def teacher_vector(item, name: str) -> list[float] | None:
    probs = (getattr(item, "teacher_probs", None) or {}).get(name)
    if not isinstance(probs, dict):
        return None
    keys = option_keys(item.question)
    if set(map(str, probs)) != set(keys):
        return None
    values = [float(probs[k]) for k in keys]
    total = sum(values)
    if total <= 0 or min(values) < 0:
        return None
    return [v / total for v in values]


def row_target(item, records: list[dict], name: str, row_id: str, source: str, stats: Counter):
    vec = teacher_vector(item, name)
    if vec is None:
        stats["no_teacher"] += 1
        return None
    kind = item.question["type"]
    if kind == "noul":
        return vec
    built = build_prompts(item, row_id=row_id, source=source, split="train", answerable=True)
    suffixes = [p.suffix for p in built]
    if len(set(suffixes)) != len(suffixes) or len(built) != len(vec):
        stats["ambiguous_options"] += 1
        return None
    by_suffix = {suffix: vec[i] for i, suffix in enumerate(suffixes)}
    ordered = sorted(records, key=lambda r: r["option_index"])
    if any(r["suffix"] not in by_suffix for r in ordered):
        stats["suffix_mismatch"] += 1
        return None
    return [by_suffix[r["suffix"]] for r in ordered]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)

    items = {str(item.id): item for item in load_jsonl(args.corpus)}
    grouped: dict[str, list[dict]] = defaultdict(list)
    lines: list[dict] = []
    for line in args.plan.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            lines.append(rec)
            grouped[rec["row_id"]].append(rec)
    stats: Counter = Counter()
    targets: dict[str, list[float] | None] = {}
    for row_id, records in grouped.items():
        item = items.get(row_id.split(":", 1)[-1])
        if item is None:
            stats["row_not_in_corpus"] += 1
            targets[row_id] = None
            continue
        targets[row_id] = row_target(item, records, args.teacher, row_id,
                                     records[0]["source"], stats)
        stats["annotated" if targets[row_id] is not None else "skipped"] += 1
    with args.out.open("w", encoding="utf-8") as handle:
        for rec in lines:
            target = targets[rec["row_id"]]
            if target is not None:
                rec["teacher_target"] = [round(v, 6) for v in target]
                rec["teacher_name"] = args.teacher
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    report = {
        "teacher": args.teacher,
        "plan_in_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "plan_out_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "rows": len(grouped),
        "stats": dict(stats),
    }
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
