"""Contract v1.0 gap audit for a learning-study pilot root (V2-derived exploratory).

Reads <pilot-root>/<arm>/eval/predictions.jsonl and the eval plan, computes the
contract per-task metrics with model.evaluation.output_semantics, and records
the differences against the pilot summary's index-based score metrics and
mixed-task ``all`` values.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from model.evaluation import output_semantics as osem

LEVEL_RE = re.compile(r"^Option: Level (\d+):")


def plan_items(path: Path, split: str = "val") -> tuple[list[dict], int]:
    g: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r.get("internal_split") != split:
            continue
        g.setdefault(r["row_id"], []).append(r)
    out = []
    masked = 0
    for rid, recs in g.items():
        recs = sorted(recs, key=lambda r: r["option_index"])
        first = recs[0]
        if first.get("answerable") is False:
            masked += 1
            continue
        qt = first["q_type"]
        if qt == "noul":
            texts, gold = ["no", "yes"], 1 if first["label"] == 1 else 0
        else:
            texts = [
                r["suffix"].split("\nDoes this option", 1)[0].replace("Option: ", "", 1)
                for r in recs
            ]
            label = [i for i, r in enumerate(recs) if r["label"] == 1]
            gold = label[0]
        out.append(
            {
                "id": rid,
                "q_type": qt,
                "texts": texts,
                "gold": gold,
                "source": first.get("source"),
                "raw": recs,
            }
        )
    return out, masked


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-root", type=Path, required=True)
    p.add_argument("--eval-plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude-ids", nargs="*", default=[])
    a = p.parse_args()
    raw_items, masked = plan_items(a.eval_plan)
    dup_ids = sorted(
        it["id"] for it in raw_items if len(set(it["texts"])) < len(it["texts"])
    )
    excluded = set(a.exclude_ids)
    arm_dirs = sorted(
        q
        for q in a.pilot_root.iterdir()
        if q.is_dir() and (q / "eval/predictions.jsonl").exists()
    )
    eval_ids: set[str] = set()
    for arm_dir in arm_dirs:
        for line in (arm_dir / "eval/predictions.jsonl").read_text().splitlines():
            if line.strip():
                eval_ids.add(json.loads(line)["id"])
    items = {
        it["id"]: it
        for it in raw_items
        if it["id"] not in excluded and it["id"] in eval_ids
    }
    # data checks
    n_sc = perm = n_noul = pol_bad = 0
    for it in items.values():
        if it["q_type"] == "score":
            n_sc += 1
            lv = [
                int(LEVEL_RE.match(r["suffix"]).group(1))
                for r in it["raw"]
                if LEVEL_RE.match(r["suffix"])
            ]
            if lv != list(range(len(it["raw"]))):
                perm += 1
        elif it["q_type"] == "noul":
            n_noul += 1
            r = it["raw"][0]
            if (r.get("polarity") == "true") != (r.get("label") == 1):
                pol_bad += 1
    audit = {
        "contract_version": osem.CONTRACT_VERSION,
        "scope": "V2-derived exploratory; pilot audit only",
        "data_checks": {
            "eval_items_included": len(items),
            "masked_answerable_false_excluded": masked,
            "duplicate_option_text_item_ids_plan": dup_ids,
            "duplicate_option_text_item_ids_eval_sample": sorted(
                i for i in dup_ids if i in eval_ids
            ),
            "explicitly_excluded_ids": sorted(excluded),
            "score_items": n_sc,
            "score_items_option_order_permuted_vs_level": perm,
            "noul_items": n_noul,
            "noul_polarity_label_disagreements": pol_bad,
        },
        "arms": {},
    }
    for arm_dir in arm_dirs:
        preds = []
        for line in (arm_dir / "eval/predictions.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["id"] in items:
                    preds.append(r)
        contract = osem.evaluate_predictions(preds, items)
        pilot = None
        if (arm_dir / "eval/summary.json").exists():
            sm = json.loads((arm_dir / "eval/summary.json").read_text())
            pilot = {
                "pilot_reported_score_rps_index_based": sm.get("per_task", {})
                .get("score", {})
                .get("rps"),
                "pilot_reported_score_level_mae_index_based": sm.get("per_task", {})
                .get("score", {})
                .get("level_mae"),
                "pilot_reported_all_acc": sm.get("all", {}).get("acc"),
                "pilot_reported_all_nll": sm.get("all", {}).get("nll_order_avg"),
                "pilot_reported_all_ece": sm.get("all", {}).get("ece"),
            }
        audit["arms"][arm_dir.name] = {
            "pilot_reported": pilot,
            "contract_per_task": contract["per_task"],
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(audit, indent=1, default=float))
    print(
        json.dumps(
            {"data_checks": audit["data_checks"], "arms": list(audit["arms"])}, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
