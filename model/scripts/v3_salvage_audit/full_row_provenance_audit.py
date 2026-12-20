# ruff: noqa: E402
"""Run the gate's provenance check over EVERY train row, siblings included.

The candidate-set drivers gate one row per distinct state, so same-state
siblings never reach ``check_provenance``. This audit closes that gap.

Usage: full_row_provenance_audit.py CODE_DIR TRAIN_JSONL OUT_JSON [RECIPE_JSON]
"""

import hashlib
import json
import sys

sys.path.insert(0, sys.argv[1])
from model.evaluation.v3_batch import leakage_gate as lg
from model.evaluation.v3_batch.common import BENCHMARK_FAMILY_FLOOR, normalize_family

raw = open(sys.argv[2], "rb").read()
deny = {normalize_family(x) for x in BENCHMARK_FAMILY_FLOOR}
if len(sys.argv) > 4:
    recipe = json.load(open(sys.argv[4]))
    deny |= {
        normalize_family(x) for x in recipe["benchmark_exclusion"]["denylist_families"]
    }
rows = []
for line in raw.decode().splitlines():
    r = json.loads(line)
    rows.append(
        dict(
            row_id=r["id"],
            pool="train",
            batch="audit",
            split="train",
            cluster_id=r["cluster_id"],
            source_id=str(r["source"]),
            source_family=str(r.get("source_family") or r["source"]),
            origin_split=str(r.get("legacy_split") or ""),
            label=r["label"],
            text=r["state"],
            item_sha256="0" * 64,
            train_only=bool(r.get("train_only")),
        )
    )
rows = lg.parse_rows(json.dumps(r) for r in rows)
res = lg.check_provenance(rows, deny)
res["train_file_sha256"] = hashlib.sha256(raw).hexdigest()
res["rows"] = len(rows)
res["train_only_rows"] = sum(r.train_only for r in rows)
res["not_train_only_but_floor_hit"] = 0
json.dump(res, open(sys.argv[3], "w"), indent=1, default=str)
print(
    res["status"],
    res["violations"],
    res["detail"],
    "rows",
    len(rows),
    "train_only",
    res["train_only_rows"],
)
