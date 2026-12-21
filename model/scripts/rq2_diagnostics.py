#!/usr/bin/env python3
"""CPU-only RQ2 diagnostics from existing per-item probe logs.

Subcommands:
  slot-profiles  predicted-slot distribution, accuracy by order family,
                 standardized score-by-slot profile and near-tie counts per cell
  k8-subset      compare the 36-item K=8 V2 subset with the other 64 items,
                 and the same 36 items at every K (confound correction)

The diagnostics read the full per-item logs (all orders, score vectors); they
do not run a model.  Output is a JSON object with one record per cell.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

NBIN = 8
FAMILIES = ("canonical", "reverse", "rot", "bal", "rand")


def _zscore(vals: list[float]) -> list[float]:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n)
    return [(v - m) / sd if sd > 0 else 0.0 for v in vals]


def _argmax(vals: list[float]) -> int:
    best = 0
    for i in range(1, len(vals)):
        if vals[i] > vals[best]:
            best = i
    return best


def read_item_rows(path: Path) -> list[dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("record") == "item":
                out.append(r)
    return out


def slot_profile_file(path: Path) -> dict[str, Any]:
    rows = read_item_rows(path)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_item[r["sample_id"]].append(r)
    pred_bins = [0] * NBIN
    gold_pred_acc = [0] * NBIN
    slot_z_sum = [0.0] * NBIN
    slot_z_cnt = [0] * NBIN
    fam_acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    n_runs = 0
    slot0_pred = 0
    n_items = len(by_item)
    item_acc, item_flip, item_tier, item_k = {}, {}, {}, {}
    tie_le = {0.0625: 0, 0.125: 0, 0.25: 0, 0.4: 0}
    margins = []
    for sid, rs in by_item.items():
        rs = sorted(rs, key=lambda r: r["run_index"])
        k = rs[0]["item_k"]
        gold = rs[0]["gold"]
        item_tier[sid] = (rs[0].get("group") or {}).get("tier")
        item_k[sid] = k
        preds = []
        corrects = []
        for r in rs:
            scores = r["scores"]
            d2n = r["display_to_natural"]
            pred = _argmax(scores)
            slot = d2n.index(pred)
            preds.append(pred)
            correct = pred == gold
            corrects.append(correct)
            n_runs += 1
            inv = [0] * k
            for s, nat in enumerate(d2n):
                inv[nat] = s
            pb_bin = min(NBIN - 1, slot * NBIN // k)
            pred_bins[pb_bin] += 1
            gb = min(NBIN - 1, inv[gold] * NBIN // k)
            gold_pred_acc[gb] += int(correct)
            if slot == 0:
                slot0_pred += 1
            z = _zscore(scores)
            for nat, zv in enumerate(z):
                sb = min(NBIN - 1, inv[nat] * NBIN // k)
                slot_z_sum[sb] += zv
                slot_z_cnt[sb] += 1
            f = fam_acc[r["order_family"]]
            f[0] += int(correct)
            f[1] += 1
        pairs = [(i, j) for i in range(len(preds)) for j in range(i + 1, len(preds))]
        flips = sum(preds[i] != preds[j] for i, j in pairs)
        item_acc[sid] = sum(corrects) / len(corrects)
        item_flip[sid] = flips / len(pairs) if pairs else 0.0
        # top-2 margin on the canonical order
        canon = [r for r in rs if r["order_family"] == "canonical"]
        c0 = canon[0] if canon else rs[0]
        srt = sorted(c0["scores"], reverse=True)
        m = srt[0] - srt[1] if len(srt) > 1 else 0.0
        margins.append(m)
        for th in tie_le:
            if m <= th:
                tie_le[th] += 1
    gold_tot = [gold_pred_acc[b] for b in range(NBIN)]
    pred_bin_share = [c / max(1, n_runs) for c in pred_bins]
    zprof = [slot_z_sum[b] / slot_z_cnt[b] if slot_z_cnt[b] else 0.0 for b in range(NBIN)]
    ent = -sum(p * math.log(p, 2) for p in pred_bin_share if p > 0)
    return {
        "file": path.name,
        "n_items": n_items,
        "n_runs": n_runs,
        "pred_slot_bin_share": [round(x, 4) for x in pred_bin_share],
        "pred_slot0_share": round(slot0_pred / max(1, n_runs), 4),
        "pred_bin_entropy_bits": round(ent, 3),
        "accuracy_by_gold_slot_bin": [round(gold_tot[b], 0) for b in range(NBIN)],
        "score_z_by_slot_bin": [round(x, 4) for x in zprof],
        "acc_by_family": {f: (round(a / n, 4) if n else None) for f, (a, n) in sorted(fam_acc.items())},
        "mean_top2_margin_canonical": round(sum(margins) / len(margins), 4) if margins else None,
        "near_tie_items": {str(th): tie_le[th] for th in sorted(tie_le)},
        "item_acc_mean": round(sum(item_acc.values()) / n_items, 4) if n_items else None,
        "item_flip_mean": round(sum(item_flip.values()) / n_items, 4) if n_items else None,
        "items": item_acc,
        "flips": item_flip,
        "tiers": item_tier,
        "item_k": item_k,
    }


def discover(runs: Path) -> list[dict[str, Any]]:
    cells = []
    for f in sorted(runs.glob("choice/s*/*_k*/gate_k*.per_item.jsonl")):
        cell = f.parent.name
        armdir = cell.rsplit("_k", 1)[0]
        seed = int(f.parent.parent.name[1:])
        cells.append({"set": "choice", "seed": seed, "armdir": armdir, "k": cell.rsplit("_k", 1)[1], "path": f})
    for f in sorted(runs.glob("v2plan/s*/*_k*/probe_k*.per_item.jsonl")):
        cell = f.parent.name
        armdir = cell.split("_k", 1)[0][1:]
        seed = int(f.parent.parent.name[1:])
        cells.append({"set": "v2plan", "seed": seed, "armdir": armdir, "k": cell.rsplit("_k", 1)[1], "path": f})
    for f in sorted(runs.glob("v2archplan/*/k*/probe_k*.per_item.jsonl")):
        armdir = f.parent.parent.name
        k = f.parent.name[1:]
        seed = 42 if armdir.endswith("s42") else 43
        cells.append({"set": "v2archplan", "seed": seed, "armdir": armdir, "k": k, "path": f})
    return cells


def arm_name(armdir: str) -> str:
    for a in ("list_score_cand_tree", "list_score_chain", "marker_causal", "panel2"):
        if armdir.startswith(a):
            return a
    return armdir


def cmd_slot_profiles(runs: Path, out: Path, sets: set[str] | None) -> None:
    res = []
    for c in discover(runs):
        if sets and c["set"] not in sets:
            continue
        prof = slot_profile_file(c["path"])
        prof.pop("items"); prof.pop("flips"); prof.pop("tiers"); prof.pop("item_k")
        prof.update({k: c[k] for k in ("set", "seed", "k")})
        prof["arm"] = arm_name(c["armdir"]); prof["armdir"] = c["armdir"]
        res.append(prof)
    out.write_text(json.dumps(res, indent=1, sort_keys=True))
    print("slot profiles:", len(res))


def cmd_k8_subset(runs: Path, out: Path) -> None:
    res = []
    # sample ids of the K=8 V2 cells (same for every arm/seed/set)
    probe = next(runs.glob("v2plan/s42/dpanel2_k8/probe_k8.per_item.jsonl"))
    k8_ids = {r["sample_id"] for r in read_item_rows(probe)}
    for c in discover(runs):
        if c["set"] not in ("v2plan", "v2archplan"):
            continue
        prof = slot_profile_file(c["path"])
        acc, flip, kk = prof["items"], prof["flips"], prof["item_k"]
        inc = [s for s in acc if s in k8_ids]
        exc = [s for s in acc if s not in k8_ids]
        def mean(d, ids):
            return round(sum(d[i] for i in ids) / len(ids), 4) if ids else None
        res.append({
            "set": c["set"], "seed": c["seed"], "k": c["k"], "arm": arm_name(c["armdir"]),
            "armdir": c["armdir"], "n_items": len(acc),
            "acc_mean": round(sum(acc.values()) / len(acc), 4),
            "flip_mean": round(sum(flip.values()) / len(flip), 4),
            "acc_on_k8_36": mean(acc, inc), "acc_on_other_64": mean(acc, exc),
            "flip_on_k8_36": mean(flip, inc), "flip_on_other_64": mean(flip, exc),
            "n_in_k8_subset": len(inc), "n_outside": len(exc),
            "subset_natural_k_min": min((kk[s] for s in inc), default=None),
            "subset_natural_k_max": max((kk[s] for s in inc), default=None),
            "outside_natural_k_min": min((kk[s] for s in exc), default=None),
        })
    out.write_text(json.dumps(res, indent=1, sort_keys=True))
    print("k8 subset records:", len(res))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["slot-profiles", "k8-subset"])
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sets", default="")
    args = p.parse_args()
    runs = Path(args.runs)
    sets = set(x for x in args.sets.split(",") if x) or None
    if args.cmd == "slot-profiles":
        cmd_slot_profiles(runs, Path(args.out), sets)
    else:
        cmd_k8_subset(runs, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
