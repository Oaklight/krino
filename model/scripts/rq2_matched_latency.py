#!/usr/bin/env python3
"""Matched four-arm latency summary for the RQ2 candidate-wise Tree gap.

Reads one JSONL file per (arm, seed) written by ``bench_latency_matrix --mode
matrix`` in a single GPU/harness session.  The four arms must share context,
option length, K values and repetition count; the Tree arm must be the
candidate-wise ``list_score_cand_tree`` layout, not the slot-only tree.

The script also records why the earlier latency files do not close the gap:
``latency_raw.json`` has the four-arm matrix but its Tree row is slot-only,
and ``candtree_timing.json`` has candidate-wise Tree but no matched
Panel-2/Marker/Chain rows.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ARMS = ("panel2", "marker_causal", "list_score_chain", "list_score_cand_tree")
KS = (8, 16, 32, 64, 128, 256)
CTX = 1024
OPTION_TOKENS = 64
SEEDS = (42, 43)
SCHEMA = "krino.rq2.matched_latency_analysis/1"
SCOPE = "RQ2 resource metric; exploratory; no latency target"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_records(
    records: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (meta, measured cells), dropping control and end records."""
    meta: dict[str, Any] = {}
    cells = []
    for rec in records:
        if rec.get("meta"):
            meta = rec
        elif rec.get("meta_end") or rec.get("control"):
            continue
        else:
            cells.append(rec)
    return meta, cells


def summarise_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta, cells = split_records(load_jsonl(path))
    rows = []
    for cell in cells:
        wall = cell.get("wall_ms") or {}
        rows.append(
            {
                "arm": cell.get("arm"),
                "k": cell.get("k"),
                "ctx": cell.get("ctx"),
                "option_tokens": cell.get("option_tokens"),
                "status": cell.get("status"),
                "n_reps": cell.get("n_reps"),
                "p50_ms": wall.get("p50"),
                "p95_ms": wall.get("p95"),
                "p95_reliable": wall.get("p95_reliable"),
                "peak_vram_gib": cell.get("peak_vram_gib"),
                "processed_tokens": cell.get("processed_tokens"),
                "adapter_sha256": meta.get("adapter_sha256"),
                "model": meta.get("model"),
                "dtype": meta.get("dtype"),
                "code_commit": meta.get("code_commit"),
                "attn_implementation": meta.get("attn_implementation"),
                "hardware": meta.get("hardware"),
                "env": meta.get("env"),
                "source_file": path.name,
            }
        )
    return meta, rows


def validate_grid(rows: Sequence[dict[str, Any]]) -> list[str]:
    problems = []
    seen: set[tuple[Any, Any, Any, Any, Any]] = set()
    for row in rows:
        key = (row["arm"], row.get("seed"), row["k"], row["ctx"], row["option_tokens"])
        if key in seen:
            problems.append(f"duplicate cell: {key}")
        seen.add(key)
    for arm in ARMS:
        for seed in SEEDS:
            for k in KS:
                key = (arm, seed, k, CTX, OPTION_TOKENS)
                if key not in seen:
                    problems.append(f"missing cell: {key}")
    models = {r.get("model") for r in rows}
    dtypes = {r.get("dtype") for r in rows}
    commits = {r.get("code_commit") for r in rows}
    attns = {r.get("attn_implementation") for r in rows}
    if len(models) != 1 or None in models:
        problems.append(f"model mismatch: {sorted(map(str, models))}")
    if dtypes != {"bfloat16"}:
        problems.append(f"dtype mismatch: {sorted(map(str, dtypes))}")
    if len(commits) != 1 or None in commits:
        problems.append(f"code commit mismatch: {sorted(map(str, commits))}")
    if attns != {"sdpa"}:
        problems.append(f"attention mismatch: {sorted(map(str, attns))}")
    for arm in ARMS:
        adapters = {
            r.get("adapter_sha256")
            for r in rows
            if r["arm"] == arm and r.get("seed") in SEEDS
        }
        if len(adapters) != len(SEEDS) or None in adapters:
            problems.append(
                f"adapter provenance for {arm}: expected one per seed, got {sorted(map(str, adapters))}"
            )
    for row in rows:
        if row["arm"] not in ARMS:
            problems.append(f"unexpected arm: {row['arm']}")
        if row["status"] != "ok":
            problems.append(
                f"non-ok cell: {row['arm']} K={row['k']} status={row['status']}"
            )
        if row["ctx"] != CTX or row["option_tokens"] != OPTION_TOKENS:
            problems.append(
                f"wrong shape: {row['arm']} K={row['k']} ctx={row['ctx']} opt={row['option_tokens']}"
            )
        if row["arm"] == "list_score_tree":
            problems.append(
                "slot-only list_score_tree present; candidate-wise Tree required"
            )
        if row["n_reps"] is None or row["n_reps"] < 20:
            problems.append(
                f"too few repetitions: {row['arm']} K={row['k']} n={row['n_reps']}"
            )
        if row["p50_ms"] is None or row["p95_ms"] is None:
            problems.append(f"missing p50/p95: {row['arm']} K={row['k']}")
    return problems


def ratios_to_chain(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    by = defaultdict(dict)
    for row in rows:
        by[(row["seed"], row["k"])][row["arm"]] = row
    out = []
    for (seed, k), arms in sorted(by.items()):
        chain = arms.get("list_score_chain")
        tree = arms.get("list_score_cand_tree")
        if not chain or not tree or not chain["p50_ms"]:
            continue
        out.append(
            {
                "seed": seed,
                "k": k,
                "cand_tree_p50_ms": tree["p50_ms"],
                "chain_p50_ms": chain["p50_ms"],
                "p50_ratio": tree["p50_ms"] / chain["p50_ms"],
            }
        )
    return out


def existing_evidence(
    latency_raw: Path | None, candtree: Path | None
) -> dict[str, Any]:
    """Inventory the two earlier artifacts that do not close the matched gap."""
    out: dict[str, Any] = {"matched_four_arm_with_candidate_tree": False, "sources": {}}
    if latency_raw and latency_raw.exists():
        payload = json.loads(latency_raw.read_text())
        arms = sorted({r.get("arm") for rows in payload.values() for r in rows})
        out["sources"][latency_raw.name] = {
            "arms": arms,
            "has_candidate_tree": "list_score_cand_tree" in arms,
            "has_panel2_marker_chain": all(
                a in arms for a in ("panel2", "marker_causal", "list_score_chain")
            ),
            "reason": "four-arm matrix times Tree under list_score_tree (slot-only), not the trained candidate-wise layout",
        }
    if candtree and candtree.exists():
        payload = json.loads(candtree.read_text())
        arms = sorted(
            {r.get("arm") for rows in payload["seeds"].values() for r in rows}
        )
        out["sources"][candtree.name] = {
            "arms": arms,
            "has_candidate_tree": "list_score_cand_tree" in arms,
            "has_panel2_marker_chain": all(
                a in arms for a in ("panel2", "marker_causal", "list_score_chain")
            ),
            "reason": "candidate-wise Tree and slot-only Tree only; no matched Panel-2/Marker/Chain rows",
        }
    return out


def build_summary(
    latency_dir: Path, latency_raw: Path | None = None, candtree: Path | None = None
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    metas: dict[str, Any] = {}
    for path in sorted(latency_dir.glob("matched_*.jsonl")):
        meta, file_rows = summarise_file(path)
        stem = path.stem
        seed = int(stem.rsplit("_s", 1)[1])
        for row in file_rows:
            row["seed"] = seed
        rows.extend(file_rows)
        metas[path.name] = meta
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["k"]))
    problems = validate_grid(rows)
    expected = {(a, s, k) for a in ARMS for s in SEEDS for k in KS}
    seen = {(r["arm"], r["seed"], r["k"]) for r in rows}
    problems += [f"missing arm/seed/K: {x}" for x in sorted(expected - seen)]
    return {
        "schema": SCHEMA,
        "scope": SCOPE,
        "design": {
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "ks": list(KS),
            "ctx": CTX,
            "option_tokens": OPTION_TOKENS,
            "min_reps": 20,
            "note": "one process per arm/seed on one GPU; identical harness, warmup, synchronization and shape; Tree is the trained candidate-wise layout",
        },
        "verification": {"ok": not problems, "problems": problems},
        "existing_evidence": existing_evidence(latency_raw, candtree),
        "rows": rows,
        "cand_tree_vs_chain_p50": ratios_to_chain(rows),
        "meta": metas,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latency-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--inventory-latency-raw", type=Path, default=None)
    p.add_argument("--inventory-candtree", type=Path, default=None)
    a = p.parse_args()
    summary = build_summary(
        a.latency_dir, a.inventory_latency_raw, a.inventory_candtree
    )
    a.out.write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {
                "ok": summary["verification"]["ok"],
                "rows": len(summary["rows"]),
                "out": str(a.out),
            }
        )
    )
    return 0 if summary["verification"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
