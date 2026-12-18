#!/usr/bin/env python3
"""Quantify the two ways to resolve the abstention instrument's training-exclusion contract.

Option A (exclusion): drop active-plan training rows that the contract forbids, either only the
evaluation ids (A0) or every row of the instrument's clusters (A1).
Option B (reselection): keep the plans and re-run the instrument's own pair selection with the
plans' training clusters added to the held-out clusters, so no selected cluster holds a training row.

Read-only. Uses ``scripts/build_abstention_eval.py`` for pairing and ordering, so B reproduces what
a rebuild would pick. The gate-config schema supplies canonical v2 and the plans.

Usage:
    python scripts/abstention_contract_options.py --config <gate-config.json> \
        --selection research/237-abstention-eval-selection.json --heldout <heldout_6400.json> \
        --out options.json [--emit-rows B1=rows_b1.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_abstention_eval import (  # noqa: E402
    cluster_key, constructible, existing_pairs, ordered_pairs)


def usable_plan_rows(path: Path) -> tuple[set[str], int]:
    """Usable canonical ids of a plan file and its prompt count for those ids."""
    ids: set[str] = set()
    prompts: collections.Counter = collections.Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("answerable") is False:
                continue
            if row.get("internal_split", row.get("split", "train")) != "train":
                continue
            cid = row["row_id"].split(":", 1)[-1]
            ids.add(cid)
            prompts[cid] += 1
    return ids, sum(prompts.values())


def composition(ids: set[str], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    qtype: collections.Counter = collections.Counter()
    source: collections.Counter = collections.Counter()
    abstain = 0
    for i in ids:
        r = rows[i]
        qtype[(r.get("question") or {}).get("type")] += 1
        source[r.get("source")] += 1
        abstain += "-abstain-" in i or "-unans-" in i
    return {"rows": len(ids), "by_qtype": dict(qtype),
            "synthetic_rows": source.get("synthetic", 0), "abstention_variant_rows": abstain,
            "by_source_top10": dict(source.most_common(10)), "sources": len(source)}


def option_a(plan_ids: set[str], prompts_of: int, rows: dict[str, dict[str, Any]],
             eval_ids: set[str], excluded: set[tuple]) -> dict[str, Any]:
    a0 = {i for i in plan_ids if i in eval_ids}
    a1 = {i for i in plan_ids if cluster_key(rows[i]) in excluded}
    out = {"usable_rows": len(plan_ids), "prompts": prompts_of}
    for name, drop in (("A0_drop_eval_ids", a0), ("A1_drop_instrument_clusters", a1)):
        keep = plan_ids - drop
        out[name] = {"dropped_rows": len(drop), "retained_rows": len(keep),
                     "retained_fraction": round(len(keep) / len(plan_ids), 4),
                     "dropped": composition(drop, rows), "retained": composition(keep, rows)}
    return out


def option_b(rows: dict[str, dict[str, Any]], heldout_clusters: set, heldout_ids: set[str],
             train_clusters: set, target_pairs: int, rows_floor: int) -> dict[str, Any]:
    pairs, _ = existing_pairs(rows)
    eligible = ordered_pairs(pairs, heldout_clusters | train_clusters, heldout_ids)
    chosen = eligible[:target_pairs]
    ids = {str(p["donor"]["id"]) for p in chosen} | {str(p["variant"]["id"]) for p in chosen}
    clusters = {cluster_key(p["variant"]) for p in eligible}
    # donors in eligible clusters that the pair builder could turn into a constructed pair
    constructible_donors = sum(
        1 for r in rows.values()
        if cluster_key(r) not in heldout_clusters | train_clusters
        and r["id"] not in heldout_ids and constructible(r))
    return {"eligible_existing_pairs": len(eligible), "eligible_clusters": len(clusters),
            "selected_pairs": len(chosen), "selected_rows": len(ids),
            "target_pairs": target_pairs, "rows_floor": rows_floor,
            "meets_target_with_existing_pairs": len(chosen) >= target_pairs,
            "meets_row_floor_with_existing_pairs": len(ids) >= rows_floor,
            "constructible_donor_rows_upper_bound": constructible_donors,
            "selected_by_reason": dict(collections.Counter(str(p["reason"]) for p in chosen)),
            "selected_by_qtype": dict(collections.Counter(
                str((p["variant"].get("question") or {}).get("type")) for p in chosen)),
            "selected_sources": len({str(p["variant"].get("source")) for p in chosen})}, ids, chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--emit-rows", action="append", default=[], help="NAME=PATH for B1/B2 selected rows")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    sel = json.loads(a.selection.read_text())
    held = json.loads(a.heldout.read_text())
    rows: dict[str, dict[str, Any]] = {}
    with Path(cfg["canonical"]["path"]).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    eval_ids = set(sel["ids"])
    excluded = {(c["source"], c["group"]) for c in sel["clusters"]}
    heldout_clusters = {(str(c["source"]), c.get("group")) for c in held["clusters"]}
    heldout_ids = {str(i) for i in held["ids"]}
    plan_ids, plan_prompts = usable_plan_rows(Path(cfg["plans"][0]["path"]))
    ep_ids, ep_prompts = usable_plan_rows(Path(cfg["eval_plan"]["path"]))
    result: dict[str, Any] = {"schema": "krino-abstention-contract-options/v1",
                              "instrument": {"pairs": sel["counts"]["pairs"], "rows": sel["counts"]["rows"],
                                             "clusters": len(excluded)},
                              "option_a": {"plan_a20k": option_a(plan_ids, plan_prompts, rows, eval_ids, excluded),
                                           "evalplan_train": option_a(ep_ids, ep_prompts, rows, eval_ids, excluded)},
                              "option_b": {}}
    emit = dict(item.split("=", 1) for item in a.emit_rows)
    scenarios = {"B0_heldout_only": set(),
                 "B1_avoid_plan_a20k_clusters": {cluster_key(rows[i]) for i in plan_ids},
                 "B2_avoid_both_plans_clusters": {cluster_key(rows[i]) for i in plan_ids | ep_ids}}
    cur = set(sel["ids"])
    for name, clusters in scenarios.items():
        res, ids, chosen = option_b(rows, heldout_clusters, heldout_ids, clusters,
                                    sel["target_pairs"], sel["rows_floor"])
        res["overlap_with_current_instrument_rows"] = len(ids & cur)
        res["training_rows_in_selected_clusters_plan_a20k"] = sum(
            1 for i in plan_ids if cluster_key(rows[i]) in {cluster_key(p["variant"]) for p in chosen})
        res["training_rows_in_selected_clusters_evalplan_train"] = sum(
            1 for i in ep_ids if cluster_key(rows[i]) in {cluster_key(p["variant"]) for p in chosen})
        result["option_b"][name] = res
        key = name.split("_")[0]
        if key in emit:
            with Path(emit[key]).open("w", encoding="utf-8") as out:
                done: set[str] = set()
                for p in chosen:
                    for r in (p["donor"], p["variant"]):
                        if r["id"] not in done:
                            done.add(r["id"])
                            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result["option_b"].items()}, indent=0)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
