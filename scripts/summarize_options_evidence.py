#!/usr/bin/env python3
"""Merge the abstention-options, flagged-row-review and reselection-check outputs into one evidence file.

Usage:
    python scripts/summarize_options_evidence.py --options O.json --review R.json \
        --gate-b G.json --indep-b I.json --out evidence.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SCHEMA = "krino-abstention-options-evidence/v1"


def pin(path: Path) -> dict:
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def exact_near(gate: dict, indep: dict) -> dict:
    out = {"gate_verdict": gate["verdict"], "near_basis": gate["near_dup"]["basis"], "sets": {}}
    for name, by_train in gate["exact"].items():
        entry = {}
        for tname, res in by_train.items():
            n = gate["near_dup"]["results"][name][tname]
            pt = indep["sets"][name]["per_train"][tname]
            entry[tname] = {"rows": res["rows"], "id_hits": res["id_hits"], "state_hits": res["state_hits"],
                            "group_hits": res["group_hits"], "near_char5_rows_exposed": n["eval_rows_exposed"],
                            "independent_exact_state": pt["exact"]["state"]["count"],
                            "independent_near_word_rows": pt["near_word"]["count"]}
        out["sets"][name] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--options", type=Path, required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--gate-b", type=Path, required=True)
    ap.add_argument("--indep-b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    review = json.loads(a.review.read_text())
    result = {"schema": SCHEMA,
              "abstention_options": json.loads(a.options.read_text()),
              "flagged_review": review,
              "reselection_check": exact_near(json.loads(a.gate_b.read_text()), json.loads(a.indep_b.read_text())),
              "artifacts": {"options": pin(a.options), "review": pin(a.review),
                            "gate_b": pin(a.gate_b), "indep_b": pin(a.indep_b)}}
    a.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
