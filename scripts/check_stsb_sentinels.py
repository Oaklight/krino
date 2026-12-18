#!/usr/bin/env python3
"""Count zero-label STS-B rows in the raw source test split and in canonical v2.

The raw ``stsb`` source file marks its test split with ids ``stsb-test-*`` whose labels are
all 0.0 (a sentinel for a withheld label). Reads the gate config schema. Read-only.

Usage:
    python scripts/check_stsb_sentinels.py --config <gate-config.json> --out stsb.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def is_zero(label) -> bool:
    try:
        return float(label) == 0.0
    except (TypeError, ValueError):
        return False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    rows: collections.Counter = collections.Counter()
    zeros: collections.Counter = collections.Counter()
    with (Path(cfg["source_benchmarks"]["path"]) / "stsb.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r.get("split") != "test":
                continue
            prefix = r["id"].split("-")[1]
            rows[prefix] += 1
            zeros[prefix] += is_zero(r["label"])
    canon_rows = 0
    canon_zero: collections.Counter = collections.Counter()
    with Path(cfg["canonical"]["path"]).open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r.get("source") == "stsb":
                canon_rows += 1
                canon_zero[r["split"]] += is_zero(r["label"])
    result = {"schema": "krino-stsb-sentinels/v1",
              "source_test_rows_by_id_prefix": dict(rows),
              "source_test_zero_labels_by_id_prefix": dict(zeros),
              "canonical_v2_stsb_rows": canon_rows,
              "canonical_v2_zero_labels_by_split": dict(canon_zero),
              "canonical_v2_zero_labels_total": sum(canon_zero.values())}
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
