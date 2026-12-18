#!/usr/bin/env python3
"""Reduce the large gate / independent-check / whitelist outputs to a committed evidence summary.

No row ids are copied except the ids the report cites; every input artifact is pinned by
sha256 and byte size so the summary can be tied back to the host outputs.

Usage:
    python scripts/summarize_leakage_evidence.py --gate G.json --independent I.json \
        [--whitelist NAME=W.json ...] [--recheck NAME=R.json ...] [--pool-gate P.json] \
        [--pool-independent Q.json] [--extra NAME=E.json ...] --out evidence.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA = "krino-leakage-remediation-evidence/v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pin(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def summarize_gate(gate: dict[str, Any]) -> dict[str, Any]:
    near = (gate.get("near_dup") or {})
    out: dict[str, Any] = {
        "verdict": gate.get("verdict"), "n_failures": len(gate.get("failures", [])),
        "near_dup_basis": near.get("basis"), "elapsed_seconds": gate.get("elapsed_seconds"),
        "sets": {}, "jevbench": {},
    }
    for ename, by_train in (gate.get("exact") or {}).items():
        entry: dict[str, Any] = {}
        for tname, res in by_train.items():
            n = (near.get("results") or {}).get(ename, {}).get(tname, {})
            entry[tname] = {
                "rows": res["rows"], "id_hits": res["id_hits"], "identical_items": res["identical_items"],
                "label_conflicts": res["label_conflicts"], "state_hits": res["state_hits"],
                "state_repeat_rate": res["state_repeat_rate"], "group_hits": res["group_hits"],
                "template_hits": res["template_hits"],
                "near_estimate_pairs": n.get("minhash_estimate_ge_threshold_pairs"),
                "near_verified_pairs": n.get("verified_near_dup_state_pairs"),
                "near_answer_exposed_pairs": n.get("answer_exposed_pairs"),
                "near_eval_rows_exposed": n.get("eval_rows_exposed"),
            }
        out["sets"][ename] = entry
    for jname, by_train in (gate.get("jevbench_shingle") or {}).items():
        out["jevbench"][jname] = {t: {k: r.get(k) for k in (
            "contaminated_items", "contaminated_ids", "max_shared_shingles",
            "max_shared_shingle_occurrences", "min_shared")} for t, r in by_train.items()}
        for t, r in by_train.items():
            if r.get("item_details"):
                out["jevbench"][jname][t]["item_details"] = r["item_details"]
    return out


def summarize_independent(check: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"method": check.get("method"), "near_n": check.get("near_n"),
                           "near_threshold": check.get("near_threshold"),
                           "train_sets": check.get("train_sets"), "sets": {}}
    for ename, s in check.get("sets", {}).items():
        out["sets"][ename] = {"rows": s["rows"], "flagged_rows": s["flagged_rows"], "per_train": {
            t: {"id": v["exact"]["id"]["count"], "identical": v["exact"]["identical"]["count"],
                "conflict": v["exact"]["conflict"]["count"], "state": v["exact"]["state"]["count"],
                "near_word_rows": v["near_word"]["count"],
                "near_word_max_jaccard": v["near_word"]["max_jaccard"]}
            for t, v in s["per_train"].items()}}
    totals: dict[str, dict[str, int]] = {}
    for ename, s in out["sets"].items():
        if not ename.startswith("source:"):
            continue
        for t, v in s["per_train"].items():
            acc = totals.setdefault(t, {"rows": 0, "id": 0, "identical": 0, "conflict": 0,
                                        "state": 0, "near_word_rows": 0})
            acc["rows"] += s["rows"]
            for key in ("id", "identical", "conflict", "state", "near_word_rows"):
                acc[key] += v[key]
    out["source_totals"] = totals
    return out


def summarize_whitelist(wl: dict[str, Any]) -> dict[str, Any]:
    src = {"rows": 0, "clean_rows": 0}
    for n, spec in wl["sets"].items():
        if n.startswith("source:"):
            src["rows"] += spec["rows"]
            src["clean_rows"] += spec["clean_rows"]
    return {"status": wl.get("status"), "use": wl.get("use"), "source_totals": src,
            "cluster_disjoint_from_training": wl.get("cluster_disjoint_from_training"),
            "gate_verdict_of_source_run": wl.get("gate_verdict_of_source_run"),
            "gate_near_dup_basis": wl.get("gate_near_dup_basis"),
            "sets": {n: {k: s[k] for k in ("rows", "clean_rows", "dropped", "clean_ids_sha256")}
                     for n, s in wl["sets"].items() if not n.startswith("source:")}}


def summarize_recheck(rc: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": rc.get("verdict"), "residual_flagged_by_set": rc.get("residual_flagged_by_set"),
            "rows_rechecked": {n: s["rows"] for n, s in rc.get("sets", {}).items()}}


def kv(items: list[str]) -> list[tuple[str, Path]]:
    pairs = []
    for item in items:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected NAME=PATH, got {item!r}")
        pairs.append((name, Path(path)))
    return pairs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--independent", type=Path, required=True)
    p.add_argument("--whitelist", action="append", default=[])
    p.add_argument("--recheck", action="append", default=[])
    p.add_argument("--pool-gate", type=Path)
    p.add_argument("--pool-independent", type=Path)
    p.add_argument("--extra", action="append", default=[], help="NAME=JSON copied verbatim (small facts)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    artifacts = {"gate": pin(a.gate), "independent": pin(a.independent)}
    result: dict[str, Any] = {"schema": SCHEMA, "gate_exact_jaccard": summarize_gate(load(a.gate)),
                              "independent": summarize_independent(load(a.independent)),
                              "whitelist": {}, "recheck": {}}
    for name, path in kv(a.whitelist):
        artifacts[f"whitelist:{name}"] = pin(path)
        result["whitelist"][name] = summarize_whitelist(load(path))
    for name, path in kv(a.recheck):
        artifacts[f"recheck:{name}"] = pin(path)
        result["recheck"][name] = summarize_recheck(load(path))
    if a.pool_gate:
        artifacts["pool_gate"] = pin(a.pool_gate)
        result["pool_gate"] = summarize_gate(load(a.pool_gate))
    if a.pool_independent:
        artifacts["pool_independent"] = pin(a.pool_independent)
        result["pool_independent"] = summarize_independent(load(a.pool_independent))
    for name, path in kv(a.extra):
        artifacts[f"extra:{name}"] = pin(path)
        result.setdefault("extra", {})[name] = load(path)
    result["artifacts"] = artifacts
    a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {a.out} ({a.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
