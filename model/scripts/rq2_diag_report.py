#!/usr/bin/env python3
"""Summaries for the RQ2 diagnostic ablations (codeshuf, fp32, null, tree layouts)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from model.evaluation import position_bias as pb
from model.scripts import paired_per_item as ppi


def arm_metrics_from_items(recs: list[pb.ItemRecord]) -> dict[str, Any]:
    stats = [pb.item_stats(r) for r in recs]
    pt = pb.pooled_metrics(stats)
    return {k: pt[k] for k in ("n_items", "accuracy", "top1_flip", "primacy_gap", "slot_tv", "gold_rank")
            if k in pt}


def boot_delta(recs_a, recs_b, n_boot=1000, seed=0):
    ids = sorted({r.item_id for r in recs_a} & {r.item_id for r in recs_b})
    a = {r.item_id: r for r in recs_a}; b = {r.item_id: r for r in recs_b}
    sa = [pb.item_stats(a[i]) for i in ids]; sb = [pb.item_stats(b[i]) for i in ids]
    n = len(ids)
    rng = random.Random(seed)
    da, df = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        da.append(sum(sa[j].acc - sb[j].acc for j in idx) / n)
        df.append(sum(sa[j].flip - sb[j].flip for j in idx) / n)
    def ci(xs):
        xs = sorted(xs)
        return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]
    def canon(rec):
        c = [r for r in rec.runs if r.family == "canonical"]
        run = c[0] if c else rec.runs[0]
        return pb.argmax_first(run.scores) == rec.gold
    ca = [canon(a[i]) for i in ids]; cb = [canon(b[i]) for i in ids]
    a_only = sum(x and not y for x, y in zip(ca, cb)); b_only = sum((not x) and y for x, y in zip(ca, cb))
    ma = arm_metrics_from_items(recs_a); mb = arm_metrics_from_items(recs_b)
    return {"n_items": n, "a": ma, "b": mb, "delta_accuracy": ma["accuracy"] - mb["accuracy"],
            "accuracy_ci95": ci(da), "delta_flip": ma["top1_flip"] - mb["top1_flip"], "flip_ci95": ci(df),
            "mcnemar": {"a_only": a_only, "b_only": b_only, "p_exact": ppi.exact_mcnemar(a_only, b_only)}}


def canon_agreement(recs_a, recs_b):
    a = {r.item_id: r for r in recs_a}; b = {r.item_id: r for r in recs_b}
    ids = sorted(set(a) & set(b))
    agree = 0; maxdiff = 0.0; sumdiff = 0.0; nrows = 0
    for i in ids:
        ra = sorted(a[i].runs, key=lambda r: (r.family, r.d2n))
        rb = {r.family: r for r in b[i].runs}
        for run in a[i].runs:
            other = rb.get(run.family)
            if other is None:
                continue
            pa = pb.argmax_first(run.scores); pb_ = pb.argmax_first(other.scores)
            agree += int(pa == pb_); nrows += 1
            d = max(abs(x - y) for x, y in zip(run.scores, other.scores))
            maxdiff = max(maxdiff, d); sumdiff += d
    return {"n_items": len(ids), "n_orders_compared": nrows,
            "top1_agree": agree, "top1_agree_rate": round(agree / nrows, 4) if nrows else None,
            "max_abs_score_diff": maxdiff, "mean_abs_max_diff": round(sumdiff / nrows, 4) if nrows else None}


def codeshuf_section(runs: Path):
    base_dirs = {
        "choice": runs / "choice",
        "v2plan": runs / "v2plan",
        "v2archplan": runs / "v2archplan",
    }
    out = []
    for f in sorted((runs / "diag" / "codeshuf").glob("*/*_k*/probe_k*.per_item.jsonl")):
        setname = f.parent.parent.name
        cell = f.parent.name  # s{seed}_k{k}
        seed, k = cell.split("_k")
        seed = int(seed[1:])
        ca = ppi.cell_from_file(f)
        recs_cs = ca["recs"]
        # baseline panel2 cell from the original sets
        if setname == "choice":
            bf = base_dirs["choice"] / f"s{seed}" / f"panel2_k{k}" / f"gate_k{k}.per_item.jsonl"
        elif setname == "v2plan":
            bf = base_dirs["v2plan"] / f"s{seed}" / f"dpanel2_k{k}" / f"probe_k{k}.per_item.jsonl"
        else:
            bf = base_dirs["v2archplan"] / f"panel2_s{seed}" / f"k{k}" / f"probe_k{k}.per_item.jsonl"
        entry = {"set": setname, "seed": seed, "k": k, "codeshuf_file": f.name,
                 "baseline_file": str(bf.relative_to(runs)) if bf.exists() else None}
        if bf.exists():
            cb = ppi.cell_from_file(bf)
            entry["codeshuf_vs_panel2"] = boot_delta(recs_cs, cb["recs"])
        # slot vs code prediction concentration from codeshuf rows
        rows = ppi.read_per_item(f)[1]
        by_item = defaultdict(list)
        for r in rows:
            by_item[r["sample_id"]].append(r)
        slot_hist = [0] * 8; code_hist = [0] * 8; slot0 = 0; code0 = 0; nruns = 0
        for sid, rs in by_item.items():
            for r in rs:
                kk = r["item_k"]
                pred = pb.argmax_first(r["scores"])
                slot = r["display_to_natural"].index(pred)
                code = (r.get("code_of_slot") or list(range(kk)))[slot]
                slot_hist[min(7, slot * 8 // kk)] += 1
                code_hist[min(7, code * 8 // kk)] += 1
                slot0 += int(slot == 0); code0 += int(code == 0); nruns += 1
        entry["pred_slot_bin_share"] = [round(x / nruns, 4) for x in slot_hist]
        entry["pred_code_bin_share"] = [round(x / nruns, 4) for x in code_hist]
        entry["pred_slot0_share"] = round(slot0 / nruns, 4)
        entry["pred_code0_share"] = round(code0 / nruns, 4)
        out.append(entry)
    return out


def fp32_section(runs: Path):
    out = []
    for f in sorted((runs / "diag" / "fp32").glob("*_s42_k*/probe_k*.per_item.jsonl")):
        lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
        if len(lines) <= 1:  # empty or meta-only (in-flight cell)
            continue
        # directory name is e.g. panel2_s42_k128 (one level under fp32)
        tag = f.parent.name.split("_s42")[0]
        k = f.parent.name.split("_s42_k")[1]
        arm = "list_score_cand_tree" if tag == "tree" else "panel2"
        rec_fp = ppi.cell_from_file(f)["recs"]
        if tag == "tree":
            bf_path = runs / "v2archplan" / "list_score_cand_tree_s42" / f"k{k}" / f"probe_k{k}.per_item.jsonl"
        else:
            bf_path = runs / "v2archplan" / "panel2_s42" / f"k{k}" / f"probe_k{k}.per_item.jsonl"
        if not bf_path.exists():
            continue
        rec_bf = ppi.cell_from_file(bf_path)["recs"]
        entry = {"tag": tag, "arm": arm, "k": k, "fp32_vs_bf16": boot_delta(rec_fp, rec_bf)}
        entry["fp32_vs_bf16"]["canonical_top1_agreement"] = canon_agreement(rec_fp, rec_bf)
        out.append(entry)
    return out


def tree_equiv_section(runs: Path):
    out = []
    for d in sorted((runs / "diag" / "tree_equiv").glob("s42_k*")):
        k = d.name.split("_k")[1]
        f = d / f"probe_k{k}.per_item.jsonl"
        if not f.exists():
            continue
        rows = ppi.read_per_item(f)[1]
        a = ppi.records_from_rows([r for r in rows if r["arm"] == "list_score_tree"])
        b = ppi.records_from_rows([r for r in rows if r["arm"] == "list_score_cand_tree"])
        entry = {"k": k, "tree_layout_vs_cand_tree_layout": canon_agreement(a, b)}
        # determinism: cand_tree arm here vs the original cells file
        orig = runs / "v2archplan" / "list_score_cand_tree_s42" / f"k{k}" / f"probe_k{k}.per_item.jsonl"
        if orig.exists():
            o = ppi.cell_from_file(orig)["recs"]
            entry["cand_tree_vs_original_cell"] = canon_agreement(b, o)
        out.append(entry)
    return out


def null_section(runs: Path):
    out = []
    for f in sorted((runs / "diag" / "null").glob("*/null.json")):
        d = json.loads(f.read_text())
        out.append({"adapter": f.parent.name,
                    "cells": [{k: c.get(k) for k in ("arm", "k", "status", "prior")} for c in d.get("null", [])]})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = Path(args.runs)
    res = {"schema": "krino.rq2.diag_report/1",
           "codeshuf": codeshuf_section(runs), "fp32": fp32_section(runs),
           "tree_equiv": tree_equiv_section(runs), "null": null_section(runs)}
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    print("sections:", {k: len(v) for k, v in res.items() if isinstance(v, list)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
