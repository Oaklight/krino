#!/usr/bin/env python3
"""Join per-item probe logs across arms; verify summaries; run paired tests.

Input is a set of ``*.per_item.jsonl`` files written by
``position_bias_probe.py --per-item-output`` (a meta record, then one record
per (item, order)).  Every file is re-scored here from its rows with
:func:`model.evaluation.position_bias.analyze` and compared to the sibling
gate JSON when it exists.  Cells that share data rows, K, distractors,
long factor and probe seed are compared arm against arm on the same items and
display orders: per-item correctness (canonical order) with an exact McNemar
test and a paired item bootstrap on accuracy and top-1 flip.  Exploratory rows
are split by ``group.tier`` when asked.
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

STRATUM_FIELDS = ("rows_sha256", "k", "distractors", "long_factor", "probe_seed")


def read_per_item(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines or lines[0].get("record") != "meta":
        raise ValueError(f"{path}: first line is not a meta record")
    meta, rows = lines[0], lines[1:]
    for r in rows:
        if r.get("record") != "item":
            raise ValueError(f"{path}: unexpected record {r.get('record')!r}")
        if r.get("config_sha256") != meta.get("config_sha256"):
            raise ValueError(f"{path}: row config_sha256 differs from meta")
    return meta, rows


def records_from_rows(rows: list[dict[str, Any]]) -> list[pb.ItemRecord]:
    by: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for r in rows:
        sid = r["sample_id"]
        if sid not in by:
            by[sid] = []
            order.append(sid)
        by[sid].append(r)
    recs: list[pb.ItemRecord] = []
    for sid in order:
        rs = sorted(by[sid], key=lambda r: r["run_index"])
        first = rs[0]
        for r in rs:
            if r["item_k"] != first["item_k"] or r["gold"] != first["gold"]:
                raise ValueError(f"{sid}: inconsistent item_k/gold across runs")
        runs = [
            pb.Run(r["order_family"], list(r["display_to_natural"]), list(r["scores"]),
                   list(r["code_of_slot"]) if r.get("code_of_slot") is not None else None)
            for r in rs
        ]
        recs.append(pb.ItemRecord(sid, int(first["item_k"]), int(first["gold"]), runs,
                                  dict(first.get("group") or {})))
    return recs


def cell_from_file(path: str | Path) -> dict[str, Any]:
    meta, rows = read_per_item(path)
    rows_by_arm = rows[0]["arm"] if rows else None
    recs = records_from_rows(rows)
    report = pb.analyze(recs, n_boot=0)
    report.pop("_stats", None)
    tier = None
    for r in rows:
        tier = (r.get("group") or {}).get("tier")
        break
    first = rows[0] if rows else {}
    data = meta.get("data") or {}
    return {
        "path": str(path),
        "meta": {
            "config_sha256": meta.get("config_sha256"),
            "code_sha256": meta.get("code_sha256"),
            "args_digest": meta.get("args_digest"),
            "model": meta.get("model"),
            "model_revision": meta.get("model_revision"),
            "adapter_sha256": meta.get("adapter_sha256"),
            "data": data,
            "probe_seed": meta.get("probe_seed"),
            "battery": meta.get("battery"),
            "head": first.get("head"),
            "arm": first.get("arm"),
            "k": first.get("k"),
            "distractors": first.get("distractors"),
            "long_factor": first.get("long_factor"),
            "tier": tier,
        },
        "n_rows": len(rows),
        "n_items": report["n_items"],
        "point": report["point"],
        "ci95": report["ci95"],
        "recs": recs,
    }


def sibling_summary(path: str | Path) -> Path | None:
    p = str(path)
    if p.endswith(".per_item.jsonl"):
        q = Path(p.replace(".per_item.jsonl", ".json"))
        return q if q.exists() else None
    return None


NUMERIC_SKIP = {"n_items"}


NUMERIC_SKIP = {"n_items"}


def truncate_records(recs: list[pb.ItemRecord], n_random: int) -> list[pb.ItemRecord]:
    """The same items restricted to the battery a smaller n_random produces.

    ``build_battery`` appends the ``rand`` orders after every other family, so
    the first ``n_random`` random orders are the battery of that smaller size.
    """
    out = []
    for rec in recs:
        seen = 0
        runs = []
        for run in rec.runs:
            if run.family == "rand":
                if seen >= n_random:
                    continue
                seen += 1
            runs.append(run)
        out.append(pb.ItemRecord(rec.item_id, rec.k, rec.gold, runs, dict(rec.group)))
    return out


def check_against_stored(cell: dict[str, Any]) -> dict[str, Any] | None:
    sib = sibling_summary(cell["path"])
    if sib is None:
        return None
    payload = json.loads(sib.read_text())
    arm = cell["meta"]["arm"]
    kk = str(cell["meta"]["k"])
    match = None
    for c in payload.get("cells", []):
        if c.get("arm") == arm and str(c.get("head", cell["meta"]["head"])) == str(cell["meta"]["head"]):
            if str(c.get("k")) == kk or (c.get("k") == "natural" and kk == "natural"):
                match = c
                break
    if match is None or "report" not in match:
        return {"stored": str(sib), "matched": False}
    stored = match["report"]["point"]
    stored_args = (payload.get("_provenance") or {}).get("args") or {}
    n_random = stored_args.get("n_random")
    seed = stored_args.get("seed", cell["meta"].get("probe_seed"))
    recs = cell["recs"]
    if n_random is not None:
        recs = truncate_records(recs, int(n_random))
    rep = pb.analyze(recs, n_boot=0)
    rep.pop("_stats", None)
    point = rep["point"]
    diffs = {}
    for key, val in stored.items():
        if key in NUMERIC_SKIP or key not in point:
            continue
        try:
            diffs[key] = abs(float(val) - float(point[key]))
        except (TypeError, ValueError):
            pass
    return {"stored": str(sib), "matched": True, "stored_n_random": n_random,
            "stored_seed": seed, "max_abs_diff": max(diffs.values()) if diffs else None,
            "fields": len(diffs), "diffs": {k: v for k, v in diffs.items() if v > 1e-6}}


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def per_item_outcomes(recs: list[pb.ItemRecord]) -> dict[str, tuple[bool, float]]:
    out = {}
    for rec in recs:
        canon = [r for r in rec.runs if r.family == "canonical"]
        run = canon[0] if canon else rec.runs[0]
        pred = pb.argmax_first(run.scores)
        preds = [pb.argmax_first(r.scores) for r in rec.runs]
        pairs = [(i, j) for i in range(len(preds)) for j in range(i + 1, len(preds))]
        flip = sum(preds[i] != preds[j] for i, j in pairs) / len(pairs) if pairs else 0.0
        out[rec.item_id] = (pred == rec.gold, flip)
    return out


def paired_compare(a: dict[str, Any], b: dict[str, Any], n_boot: int = 2000, seed: int = 0,
                   tier: str | None = None) -> dict[str, Any] | None:
    recs_a = a["recs"] if tier is None else [r for r in a["recs"] if str(r.group.get("tier")) == tier]
    recs_b = b["recs"] if tier is None else [r for r in b["recs"] if str(r.group.get("tier")) == tier]
    if not recs_a or not recs_b:
        return None
    oa = per_item_outcomes(recs_a)
    ob = per_item_outcomes(recs_b)
    ids = sorted(set(oa) & set(ob))
    if not ids:
        return None
    if set(oa) != set(ob):
        raise ValueError(f"item sets differ: {a['path']} vs {b['path']}")
    both = sum(oa[i][0] and ob[i][0] for i in ids)
    a_only = sum(oa[i][0] and not ob[i][0] for i in ids)
    b_only = sum((not oa[i][0]) and ob[i][0] for i in ids)
    neither = len(ids) - both - a_only - b_only
    acc_a, acc_b = (both + a_only) / len(ids), (both + b_only) / len(ids)
    fa = [oa[i][1] for i in ids]
    fb = [ob[i][1] for i in ids]
    flip_a, flip_b = sum(fa) / len(ids), sum(fb) / len(ids)
    rng = random.Random(seed)
    d_acc, d_flip = [], []
    n = len(ids)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d_acc.append(sum((oa[ids[j]][0] - ob[ids[j]][0]) for j in idx) / n)
        d_flip.append(sum((fa[j] - fb[j]) for j in idx) / n)
    d_acc.sort()
    d_flip.sort()

    def ci(xs):
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]

    return {
        "a": a["meta"]["arm"] + "@" + str((a["meta"]["adapter_sha256"] or "")[:8]),
        "b": b["meta"]["arm"] + "@" + str((b["meta"]["adapter_sha256"] or "")[:8]),
        "n_items": len(ids),
        "acc_a": acc_a, "acc_b": acc_b, "delta_acc": acc_a - acc_b,
        "acc_delta_ci95": ci(d_acc),
        "both_correct": both, "a_only": a_only, "b_only": b_only, "neither": neither,
        "mcnemar_p": exact_mcnemar(a_only, b_only),
        "flip_a": flip_a, "flip_b": flip_b, "delta_flip": flip_a - flip_b,
        "flip_delta_ci95": ci(d_flip),
    }


def stratum_key(meta: dict[str, Any]) -> tuple:
    data = meta.get("data") or {}
    return (data.get("rows_sha256"), str(meta.get("k")), meta.get("distractors"),
            str(meta.get("long_factor")), meta.get("probe_seed"))


def summarize_cells(cells: list[dict[str, Any]], n_boot: int, boot_seed: int, by_tier: bool) -> dict[str, Any]:
    out_cells = []
    for c in cells:
        out_cells.append({
            "file": Path(c["path"]).name,
            "meta": c["meta"],
            "n_items": c["n_items"],
            "n_rows": c["n_rows"],
            "point": c["point"],
            "ci95": {k: c["ci95"][k] for k in ("accuracy", "top1_flip") if k in c["ci95"]},
            "stored_check": check_against_stored(c),
            **({"by_tier": tier_summaries(c["recs"], n_boot, boot_seed)} if by_tier else {}),
        })
    strata: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for c in cells:
        strata[stratum_key(c["meta"])].append(c)
    out_strata = []
    for key, group in strata.items():
        group = sorted(group, key=lambda c: (c["meta"].get("tier") or "", c["meta"]["arm"], c["meta"]["adapter_sha256"] or ""))
        comps = []
        comps_by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
        tiers: set[str] = set()
        for c in group:
            tiers.update(str(r.group.get("tier")) for r in c["recs"])
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                comp = paired_compare(group[i], group[j], n_boot, boot_seed)
                if comp:
                    comps.append(comp)
                if by_tier and len(tiers) > 1:
                    for t in sorted(tiers):
                        tc = paired_compare(group[i], group[j], n_boot, boot_seed, tier=t)
                        if tc:
                            tc["tier"] = t
                            comps_by_tier[t].append(tc)
        entry = {
            "stratum": {"rows_sha256": key[0], "k": key[1], "distractors": key[2],
                        "long_factor": key[3], "probe_seed": key[4]},
            "cells": [c["meta"]["arm"] + "@" + str((c["meta"]["adapter_sha256"] or "")[:8]) for c in group],
            "comparisons": comps,
        }
        if comps_by_tier:
            entry["comparisons_by_tier"] = dict(comps_by_tier)
        out_strata.append(entry)
    return {"cells": out_cells, "strata": out_strata}


def tier_summaries(recs: list[pb.ItemRecord], n_boot: int, boot_seed: int) -> dict[str, Any]:
    groups: dict[str, list[pb.ItemRecord]] = defaultdict(list)
    for r in recs:
        groups[str(r.group.get("tier", "?"))].append(r)
    out = {}
    for name, members in sorted(groups.items()):
        rep = pb.analyze(members, n_boot=n_boot, seed=boot_seed)
        rep.pop("_stats", None)
        out[name] = {"n_items": rep["n_items"], "point": rep["point"],
                     "ci95": {k: rep["ci95"][k] for k in ("accuracy", "top1_flip") if k in rep["ci95"]}}
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="per_item.jsonl files or glob patterns")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--by-tier", action="store_true", help="split exploratory cells by group.tier")
    args = p.parse_args()

    files: list[str] = []
    for pat in args.paths:
        hits = sorted(glob.glob(pat))
        files.extend(hits if hits else [pat])
    cells = []
    for f in files:
        if Path(f).name.endswith(".per_item.jsonl"):
            cells.append(cell_from_file(f))
    summary = summarize_cells(cells, args.n_boot, args.boot_seed, args.by_tier)
    Path(args.out).write_text(json.dumps(summary, indent=1, default=float))
    for c in summary["cells"]:
        pt = c["point"]
        chk = c.get("stored_check")
        chk_s = "none" if chk is None else ("ok" if chk.get("matched") and (chk.get("max_abs_diff") or 0) < 1e-5 else str(chk))
        print(f"{c['meta']['tier'] or '-':6s} {c['meta']['arm']:22s} k={str(c['meta']['k']):7s} "
              f"n={c['n_items']:3d} acc={pt['accuracy']:.3f} flip={pt['top1_flip']:.3f} "
              f"check={chk_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
