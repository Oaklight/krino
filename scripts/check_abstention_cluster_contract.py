#!/usr/bin/env python3
"""Count how many active-plan rows violate the abstention instrument's training-exclusion contract.

``research/237-abstention-eval-selection.json`` states that every record of every listed
(source, group) cluster is excluded from training. This reads canonical v2 and the active
plans (gate config schema) and reports, per plan split, the usable rows that sit in an excluded
cluster and the usable rows whose id is an evaluation id. Read-only; standard library only.

Usage:
    python scripts/check_abstention_cluster_contract.py --config <gate-config.json> \
        --selection research/237-abstention-eval-selection.json --out contract.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def usable_rows(path: Path):
    seen = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("answerable") is False:
                continue
            seen[(row["row_id"].split(":", 1)[-1], row.get("internal_split", row.get("split", "train")))] = True
    return seen


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    sel = json.loads(a.selection.read_text())
    excluded = {(c["source"], c["group"]) for c in sel["clusters"]}
    eval_ids = set(sel["ids"])
    canon = {}
    with Path(cfg["canonical"]["path"]).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                canon[r["id"]] = (r.get("source"), r.get("group"), r.get("split"))
    result = {"schema": "krino-abstention-cluster-contract/v1",
              "selection_clusters": len(excluded), "selection_ids": len(eval_ids),
              "selection_ids_in_canonical_v2": sum(i in canon for i in eval_ids),
              "selection_ids_by_canonical_v2_split": {
                  split: sum(1 for i in eval_ids if (canon.get(i) or (0, 0, "absent"))[2] == split)
                  for split in ("train", "test", "validation", "absent")},
              "canonical_v2_rows": len(canon),
              "canonical_v2_rows_in_excluded_clusters": sum(1 for v in canon.values() if (v[0], v[1]) in excluded),
              "plans": {}}
    paths = {p["name"]: Path(p["path"]) for p in cfg.get("plans", [])}
    if cfg.get("eval_plan"):
        paths["eval_plan"] = Path(cfg["eval_plan"]["path"])
    for name, path in paths.items():
        by: dict[str, dict[str, int]] = {}
        for cid, split in usable_rows(path):
            entry = by.setdefault(split, {"usable": 0, "in_excluded_clusters": 0, "eval_id_hits": 0})
            entry["usable"] += 1
            entry["in_excluded_clusters"] += canon[cid][:2] in excluded
            entry["eval_id_hits"] += cid in eval_ids
        result["plans"][name] = by
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["plans"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
