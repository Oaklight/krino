"""Order-sensitivity metrics from existing LM-head pilot artifacts (no model).

Reads ``results/lmhead/zeroshot_*.json``.  Each (head, arm, template) cell was
scored on the same items under canonical, reverse and (for some arms) shuffle
orders; the shuffle order is rebuilt from the item id exactly as the pilot did.
The score vectors are already in natural (canonical-id) order.

This is a **low-power diagnostic**, not a gate: 2-3 orders per item, K <= 6,
231 JevBench items.  The hard gates need the battery in
``position_bias_probe.py``.  Cells therefore report as INSUFFICIENT.
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb


def build_records(config_rows: dict[str, dict]) -> list[pb.ItemRecord]:
    """``config_rows`` maps order name to ``{item_id: row}`` for one cell."""
    ids = sorted(set.intersection(*[set(rows) for rows in config_rows.values()]))
    records = []
    for item_id in ids:
        first = next(iter(config_rows.values()))[item_id]
        k, gold = first["k"], first["gold"]
        runs = []
        for order, rows in config_rows.items():
            row = rows[item_id]
            d2n = lh.display_order(order, k, zlib.crc32(item_id.encode()))
            runs.append(pb.Run(order, d2n, row["scores"]))
        records.append(pb.ItemRecord(item_id, k, gold, runs, {"tier": first["tier"], "type": first["type"]}))
    return records


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--boot", type=int, default=200)
    args = p.parse_args()
    cells = []
    for path in args.inputs:
        data = json.loads(Path(path).read_text())
        grouped: dict[tuple, dict[str, dict]] = {}
        for cfg in data["configs"]:
            key = (cfg["head"], cfg["arm"], cfg["template"])
            grouped.setdefault(key, {})[cfg["order"]] = {r["id"]: r for r in cfg["rows"]}
        for (head, arm, template), by_order in sorted(grouped.items()):
            if len(by_order) < 2:
                continue  # native has one order: it is the control, not a cell
            recs = build_records(by_order)
            rep = pb.analyze(recs, n_boot=args.boot)
            stats = rep.pop("_stats")
            del stats
            cells.append(
                {
                    "source": Path(path).name,
                    "head": head,
                    "arm": arm,
                    "template": template,
                    "orders": sorted(by_order),
                    "report": rep,
                }
            )
            pt = rep["point"]
            print(
                f"{Path(path).stem[8:20]:13s} {head:8s} {arm:17s} {template:15s} {'+'.join(sorted(by_order)):22s} "
                f"acc={pt['accuracy']:.3f} flip={pt['top1_flip']:.3f} tv={pt['slot_tv']:.3f} "
                f"bias={pt['logit_bias_max']:.2f} prim={pt['primacy_gap']:+.3f} "
                f"spear={pt['spearman']:.3f}",
                flush=True,
            )
    Path(args.output).write_text(json.dumps({"cells": cells}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
