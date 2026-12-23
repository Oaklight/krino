#!/usr/bin/env python3
"""Summarize marker-local pilot evals and latency into compact tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ARMS = (
    "local_scalar",
    "local_set",
    "candend_scalar",
    "candend_set",
    "p0c_causal_scalar",
    "p0c_causal_set",
    "p0c_isolated_scalar",
    "p0c_isolated_set",
)
FIELDS = (
    "accuracy",
    "top1_agreement",
    "flip_rate",
    "order_tv",
    "nll",
    "brier",
    "margin",
)


def eval_table(paths: list[Path]) -> dict:
    out = {}
    for path in paths:
        payload = json.loads(path.read_text())
        out[path.stem] = {
            k: {
                arm: {key: values[arm][key] for key in FIELDS if key in values[arm]}
                for arm in ARMS
                if arm in values
            }
            for k, values in payload["metrics"].items()
        }
    return out


def latency_table(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("meta") or row.get("control"):
            continue
        if row.get("status") != "ok":
            rows.append({"arm": row["arm"], "k": row["k"], "status": row["status"]})
            continue
        rows.append(
            {
                "arm": row["arm"],
                "k": row["k"],
                "p50_ms": row["wall_ms"]["p50"],
                "p95_ms": row["wall_ms"]["p95"],
                "peak_vram_gib": row["peak_vram_gib"],
                "processed_tokens": row["processed_tokens"],
                "backbone_calls": row["backbone_calls"],
                "n_reps": row["n_reps"],
            }
        )
    return rows


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/marker_local_hybrid")
    evals = sorted((root / "evals").glob("merged_new_s*.json"))
    latency_summary = root / "latency" / "summary.json"
    latency = (
        json.loads(latency_summary.read_text())["rows"]
        if latency_summary.exists()
        else []
    )
    raw = sorted((root / "raw").glob("*.jsonl"))
    payload = {
        "evals": eval_table(evals) if evals else {},
        "latency": latency,
        "raw_files": [path.name for path in raw],
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
