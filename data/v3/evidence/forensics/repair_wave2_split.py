"""Move eval-side near-duplicate clusters to train until the independent gate passes.

Reads an integrated batch directory and its gate report's near_duplicate pairs, moves every
cluster containing an eval-side row of a pair wholly to train, and writes a new directory.
Only the split assignment changes. Every moved row is listed in the repair manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def repair(src: Path, gate_report: Path, out: Path) -> dict:
    rows = {sp: load(src / f"{sp}.jsonl") for sp in ("train", "dev")}
    report = json.loads(gate_report.read_text())
    pairs = report.get("checks", {}).get("near_duplicate", {}).get("examples", []) or []
    clusters: set[str] = set()
    moved_ids: list[str] = []
    for pair in pairs:
        left, right = str(pair).split("~", 1)
        right = right.split(":", 1)[0]
        for rid in (left, right):
            for r in rows["dev"]:
                if r["id"] == rid:
                    clusters.add(r["cluster_id"])
                    moved_ids.append(rid)
    if not clusters:
        raise SystemExit("no eval-side near-duplicate rows found; nothing to repair")
    moved = []
    for r in rows["dev"]:
        if r["cluster_id"] in clusters:
            r["split"] = "train"
            moved.append({"id": r["id"], "from": "dev", "cluster_id": r["cluster_id"]})
    all_rows = rows["train"] + rows["dev"]
    out.mkdir(parents=True, exist_ok=True)
    train = [r for r in all_rows if r["split"] == "train"]
    dev = [r for r in all_rows if r["split"] == "eval"]
    # moved eval rows are now in train, so the split is cluster-disjoint and total rows are preserved
    assert len(train) + len(dev) == len(all_rows)
    assert all(r["split"] == "train" for r in train)
    assert all(r["split"] == "eval" for r in dev)
    assert not ({r["cluster_id"] for r in train} & {r["cluster_id"] for r in dev})
    for sp, data in (("train", train), ("dev", dev)):
        # File names follow the batch convention train/dev; row split values stay in the
        # canonical namespace train/eval that the independent gate driver expects.
        (out / f"{sp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    (out / "rejected.jsonl").write_text((src / "rejected.jsonl").read_text())
    man = {
        "schema": "krino.v3.split_repair/v1",
        "source": src.name,
        "gate_report": gate_report.name,
        "near_duplicate_pairs": len(pairs),
        "moved_eval_rows": sorted(moved_ids),
        "moved_clusters": sorted(clusters),
        "rows_moved": len(moved),
        "train": {"file": "train.jsonl", "rows": len(train), "sha256": sha(out / "train.jsonl")},
        "dev": {"file": "dev.jsonl", "rows": len(dev), "sha256": sha(out / "dev.jsonl")},
        "source_gate_report_sha256": sha(gate_report),
    }
    man["manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    (out / "repair_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--gate-report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = repair(a.src, a.gate_report, a.out)
    print(json.dumps({k: man[k] for k in ("near_duplicate_pairs", "rows_moved", "moved_eval_rows", "moved_clusters", "train", "dev")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
