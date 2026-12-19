"""Derive paired-arm plans and teacher targets from a pinned plan.

``scan``  streams the pinned plan and writes the ids it holds plus the ids
          whose Jev target maps onto the plan's (permuted) option order.
``build`` writes one derived plan (arm train rows as ``internal_split=train``,
          dev rows as ``val``) and the aligned teacher targets.  Plan records
          are copied unchanged, so each row keeps the pinned option
          permutation and gold slot.  The pinned plan is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.src.teacher_targets import aligned_probs  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_rows(path: Path):
    """Yield ``(row_id, records)``; the plan keeps one row's records together."""
    closed: set[str] = set()
    current, records = None, []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["row_id"] != current:
                if current is not None:
                    closed.add(current)
                    yield current, sorted(records, key=lambda r: r["option_index"])
                if rec["row_id"] in closed:
                    raise ValueError(f"plan rows are not contiguous at {rec['row_id']!r}")
                current, records = rec["row_id"], []
            records.append(rec)
    if current is not None:
        yield current, sorted(records, key=lambda r: r["option_index"])


def canonical_teacher(path: Path, ids: set[str] | None = None) -> dict:
    out = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if ids is not None and rec["id"] not in ids:
                continue
            probs = rec.get("teacher_probs")
            if isinstance(probs, dict) and probs.get("jev"):
                out[rec["id"]] = (rec["question"], probs["jev"], rec)
    return out


def teacher_for(records, teacher_entry):
    question, probs, _ = teacher_entry
    return aligned_probs(records[0]["q_type"], records, question, probs)


def cmd_scan(args) -> int:
    teachers = canonical_teacher(args.canonical)
    plan_ids, aligned = [], []
    failed = Counter()
    for row_id, records in iter_rows(args.plan):
        cid = row_id.split(":", 1)[1]
        plan_ids.append(cid)
        entry = teachers.get(cid)
        if entry is None:
            continue
        if teacher_for(records, entry) is None:
            failed[records[0]["q_type"]] += 1
        else:
            aligned.append(cid)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan_ids.txt").write_text("\n".join(sorted(plan_ids)) + "\n")
    (args.out / "teacher_aligned_ids.txt").write_text("\n".join(sorted(aligned)) + "\n")
    print(json.dumps({"plan_rows": len(plan_ids), "teacher_aligned": len(aligned),
                      "teacher_unalignable_by_type": dict(failed)}))
    return 0


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in open(path, encoding="utf-8") if line.strip()]


def cmd_build(args) -> int:
    train_ids = read_ids(args.train_ids)
    dev_ids = read_ids(args.dev_ids)
    if set(train_ids) & set(dev_ids):
        raise SystemExit("train and dev ids overlap")
    wanted = {f"corpus:{i}": "train" for i in train_ids}
    wanted.update({f"corpus:{i}": "val" for i in dev_ids})
    teachers = canonical_teacher(args.canonical, set(train_ids) | set(dev_ids))
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.jsonl"
    targets_path = args.out / "teacher_targets.jsonl"
    seen = Counter()
    agree = {"train": Counter(), "val": Counter()}
    n_teacher = Counter()
    with open(plan_path, "w", encoding="utf-8") as plan_out, open(
        targets_path, "w", encoding="utf-8"
    ) as tgt_out:
        for row_id, records in iter_rows(args.plan):
            split = wanted.get(row_id)
            if split is None:
                continue
            seen[split] += 1
            for rec in records:
                rec = dict(rec)
                rec["internal_split"] = split
                plan_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            entry = teachers.get(row_id.split(":", 1)[1])
            if entry is None:
                continue
            probs = teacher_for(records, entry)
            if probs is None:
                continue
            tgt_out.write(json.dumps({"row_id": row_id, "probs": probs, "teacher": "jev"}) + "\n")
            n_teacher[split] += 1
            gold = [i for i, r in enumerate(records) if r["label"] == 1]
            if records[0]["q_type"] == "noul":
                gold_idx = 1 if records[0]["label"] == 1 else 0
                if len(records) > 1:
                    pol = [r.get("polarity") for r in records if r["label"] == 1]
                    gold_idx = 1 if pol and pol[0] == "true" else 0
            else:
                gold_idx = gold[0]
            key = records[0]["q_type"]
            agree[split][key + ":n"] += 1
            agree[split][key + ":teacher_argmax_eq_gold"] += int(
                max(range(len(probs)), key=probs.__getitem__) == gold_idx
            )
    missing = (len(train_ids) - seen["train"], len(dev_ids) - seen["val"])
    if any(missing):
        raise SystemExit(f"ids not found in the pinned plan: train {missing[0]}, dev {missing[1]}")
    manifest = {
        "parent_plan": str(args.plan.name),
        "parent_plan_sha256": args.plan_sha256 or sha256_file(args.plan),
        "plan_sha256": sha256_file(plan_path),
        "teacher_targets_sha256": sha256_file(targets_path),
        "train_ids_sha256": sha256_file(args.train_ids),
        "dev_ids_sha256": sha256_file(args.dev_ids),
        "rows": dict(seen),
        "teacher_rows": dict(n_teacher),
        "teacher_agreement": {k: dict(v) for k, v in agree.items()},
        "option_order": "copied from the pinned plan (per-row permutation, balanced gold slot)",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    scan = sub.add_parser("scan")
    scan.add_argument("--plan", type=Path, required=True)
    scan.add_argument("--canonical", type=Path, required=True)
    scan.add_argument("--out", type=Path, required=True)
    build = sub.add_parser("build")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--plan-sha256")
    build.add_argument("--canonical", type=Path, required=True)
    build.add_argument("--train-ids", type=Path, required=True)
    build.add_argument("--dev-ids", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return cmd_scan(args) if args.cmd == "scan" else cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
