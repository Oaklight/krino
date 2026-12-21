#!/usr/bin/env python3
"""Paired Marker-vs-Panel-2 evaluation matrix with input-parity verification.

Reads per-item probe logs (``*.per_item.jsonl`` from position_bias_probe.py
--per-item-output) grouped by condition labels.  For every condition it:
  1. verifies exact input parity inside each stratum (same items, same
     order sequence per item, same data rows sha256, code hashes, model and
     revision) and reports any problem;
  2. pairs every marker_causal cell with every panel2 cell in the same
     stratum, overall and per question-type tier (choice/noul/score), and
     reports battery-averaged accuracy, top-1 flip, primacy gap and slot TV
     for each arm, their paired differences with an item bootstrap 95% CI,
     and the exact McNemar test on canonical-order top-1 correctness.

No model is run.  Works for any checkpoint lane (frozen, joint, LoRA) as long
as the cells were produced by the same probe battery.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from model.evaluation import position_bias as pb
from model.scripts import paired_per_item as ppi

MARKER_ARM = "marker_causal"
PANEL_ARM = "panel2"


def stratum_of(cell: dict[str, Any]) -> tuple:
    m = cell["meta"]; d = m.get("data") or {}
    return (d.get("rows_sha256"), str(m.get("k")), m.get("distractors"), str(m.get("long_factor")),
            m.get("probe_seed"))


def item_signature(recs: list[pb.ItemRecord]) -> dict[str, Any]:
    sig = {}
    for r in recs:
        sig[r.item_id] = (r.k, r.gold, [(run.family, list(run.d2n)) for run in r.runs])
    return sig


def parity_check(cells: list[dict[str, Any]]) -> dict[str, Any]:
    problems: list[str] = []
    if len(cells) < 2:
        return {"ok": True, "problems": []}
    base = cells[0]
    base_sig = item_signature(base["recs"])
    for c in cells[1:]:
        for key in ("model", "model_revision"):
            if c["meta"].get(key) != base["meta"].get(key):
                problems.append(f"{key} differs: {base['path']} vs {c['path']}")
        if (c["meta"].get("code_sha256") or {}) != (base["meta"].get("code_sha256") or {}):
            problems.append(f"code_sha256 differs: {base['path']} vs {c['path']}")
        if (c["meta"].get("data") or {}).get("rows_sha256") != (base["meta"].get("data") or {}).get("rows_sha256"):
            problems.append(f"rows_sha256 differs: {base['path']} vs {c['path']}")
        sig = item_signature(c["recs"])
        if set(sig) != set(base_sig):
            problems.append(f"item set differs ({len(set(sig) ^ set(base_sig))} ids): {base['path']} vs {c['path']}")
            continue
        bad = [sid for sid in base_sig if sig[sid][0] != base_sig[sid][0] or sig[sid][1] != base_sig[sid][1]]
        if bad:
            problems.append(f"{len(bad)} items differ in k/gold: {base['path']} vs {c['path']}")
        order_bad = [sid for sid in base_sig if sig[sid][2] != base_sig[sid][2]]
        if order_bad:
            problems.append(f"{len(order_bad)} items differ in order sequence: {base['path']} vs {c['path']}")
    return {"ok": not problems, "problems": problems, "n_cells_checked": len(cells),
            "n_items": len(base_sig)}


def arm_metrics(recs: list[pb.ItemRecord]) -> dict[str, Any]:
    stats = [pb.item_stats(r) for r in recs]
    pt = pb.pooled_metrics(stats)
    keep = ("n_items", "accuracy", "top1_flip", "primacy_gap", "slot_tv", "gold_rank", "ece",
            "off_modal_accuracy", "off_modal_drop", "modal_bin")
    return {k: pt[k] for k in keep if k in pt}, stats


def canonical_correct(rec: pb.ItemRecord) -> bool:
    canon = [r for r in rec.runs if r.family == "canonical"]
    run = canon[0] if canon else rec.runs[0]
    return pb.argmax_first(run.scores) == rec.gold


def paired_stats(recs_a: list[pb.ItemRecord], recs_b: list[pb.ItemRecord], n_boot: int, seed: int) -> dict[str, Any]:
    by_a = {r.item_id: r for r in recs_a}
    by_b = {r.item_id: r for r in recs_b}
    ids = sorted(set(by_a) & set(by_b))
    if not ids:
        return {"n_items": 0}
    pa, sa = arm_metrics([by_a[i] for i in ids])
    pb_, sb = arm_metrics([by_b[i] for i in ids])
    ca = [canonical_correct(by_a[i]) for i in ids]
    cb = [canonical_correct(by_b[i]) for i in ids]
    a_only = sum(x and not y for x, y in zip(ca, cb))
    b_only = sum((not x) and y for x, y in zip(ca, cb))
    n = len(ids)
    rng = random.Random(seed)
    d_acc, d_flip, d_prim = [], [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d_acc.append(sum(sa[j].acc - sb[j].acc for j in idx) / n)
        d_flip.append(sum(sa[j].flip - sb[j].flip for j in idx) / n)
        g0a = sum(sa[j].gold0[0] for j in idx); t0a = sum(sa[j].gold0[1] for j in idx)
        gna = sum(sa[j].goldn0[0] for j in idx); tna = sum(sa[j].goldn0[1] for j in idx)
        g0b = sum(sb[j].gold0[0] for j in idx); t0b = sum(sb[j].gold0[1] for j in idx)
        gnb = sum(sb[j].goldn0[0] for j in idx); tnb = sum(sb[j].goldn0[1] for j in idx)
        ga = (g0a / t0a - gna / tna) if t0a and tna else 0.0
        gb = (g0b / t0b - gnb / tnb) if t0b and tnb else 0.0
        d_prim.append(ga - gb)

    def ci(xs):
        xs = sorted(xs)
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]

    return {
        "n_items": n,
        "marker": pa, "panel2": pb_,
        "delta_accuracy": pa["accuracy"] - pb_["accuracy"], "accuracy_ci95": ci(d_acc),
        "delta_flip": pa["top1_flip"] - pb_["top1_flip"], "flip_ci95": ci(d_flip),
        "delta_primacy_gap": pa["primacy_gap"] - pb_["primacy_gap"], "primacy_gap_ci95": ci(d_prim),
        "mcnemar_canonical": {"marker_only": a_only, "panel2_only": b_only,
                              "both": sum(x and y for x, y in zip(ca, cb)),
                              "neither": n - a_only - b_only - sum(x and y for x, y in zip(ca, cb)),
                              "p_exact": ppi.exact_mcnemar(a_only, b_only)},
    }


def tier_split(recs: list[pb.ItemRecord]) -> dict[str, list[pb.ItemRecord]]:
    groups: dict[str, list[pb.ItemRecord]] = defaultdict(list)
    for r in recs:
        groups[str(r.group.get("tier", "?"))].append(r)
    return dict(groups)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", action="append", required=True, help="label=glob; repeat for each condition")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--tiers", action="store_true", help="also compute per-tier comparisons")
    args = p.parse_args()

    result: dict[str, Any] = {"schema": "krino.rq2.paired_matrix/1", "conditions": {}, "n_boot": args.n_boot,
                              "boot_seed": args.boot_seed}
    for spec in args.cells:
        if "=" not in spec:
            raise SystemExit(f"--cells expects label=glob, got {spec!r}")
        label, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        cells = []
        skipped = []
        for f in files:
            lines = [ln for ln in Path(f).read_text().splitlines() if ln.strip()]
            if len(lines) <= 1:  # meta-only: refused or in-flight cell
                skipped.append(f)
                continue
            cells.append(ppi.cell_from_file(f))
        by_stratum: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for c in cells:
            by_stratum[stratum_of(c)].append(c)
        cond_out = {"n_cells": len(cells), "n_files": len(files), "skipped_meta_only": skipped, "strata": []}
        for key, group in sorted(by_stratum.items(), key=lambda kv: str(kv[0])):
            par = parity_check(group)
            markers = [c for c in group if c["meta"].get("arm") == MARKER_ARM]
            panels = [c for c in group if c["meta"].get("arm") == PANEL_ARM]
            pairs = []
            for m in markers:
                for pn in panels:
                    entry = {"marker_cell": Path(m["path"]).name, "panel2_cell": Path(pn["path"]).name,
                             "marker_adapter": m["meta"].get("adapter_sha256"),
                             "panel2_adapter": pn["meta"].get("adapter_sha256"),
                             "overall": paired_stats(m["recs"], pn["recs"], args.n_boot, args.boot_seed)}
                    if args.tiers:
                        mt, pt = tier_split(m["recs"]), tier_split(pn["recs"])
                        entry["by_tier"] = {
                            t: paired_stats(mt[t], pt[t], args.n_boot, args.boot_seed)
                            for t in sorted(set(mt) & set(pt))
                        }
                    pairs.append(entry)
            cond_out["strata"].append({
                "stratum": {"rows_sha256": key[0], "k": key[1], "distractors": key[2],
                            "long_factor": key[3], "probe_seed": key[4]},
                "n_cells": len(group), "arms": sorted(c["meta"].get("arm") for c in group),
                "parity": par, "pairs": pairs,
            })
        result["conditions"][label] = cond_out
    Path(args.out).write_text(json.dumps(result, indent=1, default=float))
    for label, cond in result["conditions"].items():
        bad = sum(1 for s in cond["strata"] if not s["parity"]["ok"])
        print(f"{label}: {cond['n_cells']} cells, {len(cond['strata'])} strata, parity problems in {bad} strata")
        for s in cond["strata"]:
            for pair in s["pairs"]:
                o = pair["overall"]
                print(f"  k={s['stratum']['k']:>4} marker-panel2 acc {o['marker']['accuracy']:.3f} vs "
                      f"{o['panel2']['accuracy']:.3f} d={o['delta_accuracy']:+.3f} "
                      f"CI[{o['accuracy_ci95'][0]:+.3f},{o['accuracy_ci95'][1]:+.3f}] "
                      f"p={o['mcnemar_canonical']['p_exact']:.2g} flip d={o['delta_flip']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
