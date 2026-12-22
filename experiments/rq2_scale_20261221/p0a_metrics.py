#!/usr/bin/env python3
"""Paired item-level accuracy/flip/TV summaries for the P0-A curriculum pilot.

Reads per-item probe logs (schema krino.position_bias.per_item/1) from
``<root>/<condition>/<split>_<mode>/`` where each directory holds one probe
run with K=32,256.  Full per-item logs stay host-only; this script writes
per-item derived metrics, cell summaries, paired contrasts and hashes.
"""
import argparse
import hashlib
import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path

CONDS = {
    "marker_fixed32_s42": ("marker_causal", "fixed32"),
    "marker_varK_s42": ("marker_causal", "varK_8_256"),
    "marker_natural4_s42": ("marker_causal", "natural4"),
    "panel2_mixedK32_256_s42": ("panel2", "mixedK32_256"),
    "panel2_varK_s42": ("panel2", "varK_8_256"),
    "panel2_natural4_s42": ("panel2", "natural4"),
    "marker_natural4_long_s42": ("marker_causal", "natural4_long"),
    "panel2_natural4_long_s42": ("panel2", "natural4_long"),
    "marker_causal_varK_s43": ("marker_causal", "varK_8_256"),
    "marker_causal_natural4_long_s43": ("marker_causal", "natural4_long"),
    "panel2_varK_s43": ("panel2", "varK_8_256"),
    "panel2_natural4_long_s43": ("panel2", "natural4_long"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flip(preds):
    pairs = list(itertools.combinations(range(len(preds)), 2))
    return sum(preds[i] != preds[j] for i, j in pairs) / len(pairs) if pairs else 0.0


def item_metrics(rows):
    rows = sorted(rows, key=lambda r: r["run_index"])
    k = int(rows[0]["item_k"])
    preds = [int(r["top1"]) for r in rows]
    slots = [int(r["top1_slot"]) for r in rows]
    correct = [bool(r["correct"]) for r in rows]
    hist = [0] * k
    for s in slots:
        hist[s] += 1
    tv = 0.5 * sum(abs(c / len(rows) - 1.0 / k) for c in hist)
    margins = []
    for r in rows:
        s = sorted((float(x) for x in r["scores"]), reverse=True)
        margins.append(s[0] - s[1] if len(s) > 1 else 0.0)
    canon = [r for r in rows if r["order_family"] == "canonical"]
    return {
        "sample_id": rows[0]["sample_id"],
        "k": str(k),
        "n_orders": len(rows),
        "acc": sum(correct) / len(rows),
        "flip": flip(preds),
        "slot_tv_item": tv,
        "margin_mean": sum(margins) / len(margins),
        "canonical_correct": bool(canon[0]["correct"]) if canon else None,
        "canonical_margin": (lambda s: (s[0] - s[1]) if len(s) > 1 else 0.0)(
            sorted((float(x) for x in canon[0]["scores"]), reverse=True)) if canon else None,
    }


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def ci(xs):
    xs = sorted(xs)
    return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def contrast(a, b, ids, rng, n_boot=2000):
    out = {"n_items": len(ids)}
    for metric in ("acc", "flip", "slot_tv_item", "margin_mean"):
        d = [a[i][metric] - b[i][metric] for i in ids]
        boot = []
        n = len(ids)
        for _ in range(n_boot):
            idx = [rng.randrange(n) for _ in range(n)]
            boot.append(sum(d[j] for j in idx) / n)
        out[metric + "_a"] = mean([a[i][metric] for i in ids])
        out[metric + "_b"] = mean([b[i][metric] for i in ids])
        out["delta_" + metric] = mean(d)
        out["delta_" + metric + "_ci95"] = ci(boot)
    both = sum(a[i]["canonical_correct"] and b[i]["canonical_correct"] for i in ids)
    ao = sum(a[i]["canonical_correct"] and not b[i]["canonical_correct"] for i in ids)
    bo = sum(not a[i]["canonical_correct"] and b[i]["canonical_correct"] for i in ids)
    out.update({"canonical_both_correct": both, "canonical_a_only": ao, "canonical_b_only": bo,
                "canonical_neither": len(ids) - both - ao - bo,
                "canonical_mcnemar_p": exact_mcnemar(ao, bo)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="p0a_curriculum directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = []
    per_item = []
    for cond, (arm, condition) in CONDS.items():
        cdir = root / cond
        if not cdir.is_dir():
            continue
        for cell_dir in sorted(cdir.glob("eval_*")):
            gate_path = cell_dir / "gate.json"
            pi_path = cell_dir / "per_item.jsonl"
            if not gate_path.exists() or not pi_path.exists():
                continue
            split_mode = cell_dir.name[len("eval_"):]
            split, mode = split_mode.rsplit("_", 1)
            gate = json.loads(gate_path.read_text())
            by_k = {str(c["k"]): c for c in gate.get("cells", [])}
            lines = pi_path.read_text().splitlines()
            meta = json.loads(lines[0]) if lines else {}
            rows = [json.loads(x) for x in lines[1:]]
            for k in ("32", "256"):
                kr = [r for r in rows if str(r["k"]) == k]
                if not kr:
                    continue
                grouped = defaultdict(list)
                for r in kr:
                    grouped[r["sample_id"]].append(r)
                items = {sid: item_metrics(rs) for sid, rs in grouped.items()}
                c = by_k.get(k, {})
                entry = {
                    "condition": cond, "arm": arm, "training": condition,
                    "split": split, "distractors": mode, "k": k,
                    "n_items": len(items), "n_orders": sorted({v["n_orders"] for v in items.values()}),
                    "per_item_rows": len(kr), "gate": c.get("gate", {}).get("status"),
                    "cell_status": c.get("status"), "gate_point": (c.get("report") or {}).get("point"),
                    "wall_s": c.get("wall_s"), "peak_vram_gib": c.get("peak_vram_gib"),
                    "accuracy": mean([v["acc"] for v in items.values()]),
                    "top1_flip": mean([v["flip"] for v in items.values()]),
                    "slot_tv_item_mean": mean([v["slot_tv_item"] for v in items.values()]),
                    "margin_p50": sorted(v["margin_mean"] for v in items.values())[len(items)//2],
                    "margin_p95": sorted(v["margin_mean"] for v in items.values())[int(.95*(len(items)-1))],
                    "per_item_sha256": sha256(pi_path), "gate_sha256": sha256(gate_path),
                    "data": meta.get("data"), "config_sha256": meta.get("config_sha256"),
                    "adapter_sha256": meta.get("adapter_sha256"),
                    "exploratory": True,
                }
                cells.append(entry)
                for v in items.values():
                    per_item.append({**{k: entry[k] for k in ("condition", "arm", "training", "split", "distractors", "k")}, **v})
    (out / "cells.json").write_text(json.dumps(cells, indent=1, sort_keys=True) + "\n")
    with open(out / "per_item_metrics.jsonl", "w") as fh:
        for r in per_item:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    pairs = []
    rng = random.Random(0)
    for arm in ("marker_causal", "panel2"):
        arm_cells = [c for c in cells if c["arm"] == arm]
        keys = sorted({(c["split"], c["distractors"], c["k"]) for c in arm_cells})
        for split, mode, k in keys:
            group = [c for c in arm_cells if (c["split"], c["distractors"], c["k"]) == (split, mode, k)]
            by_cond = {}
            for c in group:
                rows = [r for r in per_item if r["condition"] == c["condition"] and r["split"] == split
                        and r["distractors"] == mode and r["k"] == k]
                by_cond[c["training"]] = {r["sample_id"]: r for r in rows}
            for a_name, b_name in itertools.combinations(sorted(by_cond), 2):
                a, b = by_cond[a_name], by_cond[b_name]
                ids = sorted(set(a) & set(b))
                if not ids:
                    continue
                rec = {"arm": arm, "split": split, "distractors": mode, "k": k,
                       "a": a_name, "b": b_name}
                rec.update(contrast(a, b, ids, rng, args.n_boot))
                pairs.append(rec)
    (out / "paired.json").write_text(json.dumps(pairs, indent=1, sort_keys=True) + "\n")
    manifest = {
        "schema": "krino.rq2.p0a_curriculum/1",
        "exploratory": True,
        "reason": "V3-generator manifest UNVERIFIED; --smoke; held-apart val/test rows; train-only distractor pool",
        "n_cells": len(cells), "n_paired": len(pairs),
        "n_conditions": len({c["condition"] for c in cells}),
        "cells_by_split": {sp: sum(1 for c in cells if c["split"] == sp)
                            for sp in sorted({c["split"] for c in cells})},
        "expected_cells": len(cells),
        "source": "full per-item logs host-only; sha256 in cells.json; derived per-item metrics committed",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
