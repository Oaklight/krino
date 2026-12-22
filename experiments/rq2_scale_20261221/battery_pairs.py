#!/usr/bin/env python3
"""Paired item-level battery contrasts for the RQ2 high-K/length study.

Reads the compact per-item JSONL (item_mean_acc/top1_flip over the 24-order
battery) and computes paired differences with an item bootstrap, plus
canonical-order exact McNemar.  `length_*` cells are the long-factor-4
condition; other cells are the long-factor-1 condition.  All cells are
EXPLORATORY.
"""

import argparse
import json
import math
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

EXPLORATORY = "EXPLORATORY"


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def ci(xs):
    xs = sorted(xs)
    return [xs[int(0.025 * (len(xs) - 1))], xs[int(0.975 * (len(xs) - 1))]]


def parse_cell(cell):
    seed_s, arm, k_s = cell.split("/")
    m = re.search(r"s(\d+)$", seed_s)
    if not m:
        raise ValueError(f"no seed in cell {cell!r}")
    if seed_s.startswith("length_"):
        cond = "lf4"
    elif seed_s.startswith("order_s1_"):
        cond = "order_s1"
    elif seed_s.startswith("codeshuf_"):
        cond = "codeshuf"
    else:
        cond = "lf1"
    return int(m.group(1)), arm, k_s.lstrip("k"), cond


def compare(a, b, ids, rng, n_boot):
    diffs_acc = [a[i]["item_mean_acc"] - b[i]["item_mean_acc"] for i in ids]
    diffs_flip = [a[i]["item_top1_flip"] - b[i]["item_top1_flip"] for i in ids]
    boot_acc, boot_flip = [], []
    n = len(ids)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boot_acc.append(sum(diffs_acc[j] for j in idx) / n)
        boot_flip.append(sum(diffs_flip[j] for j in idx) / n)
    both = sum(a[i]["correct"] and b[i]["correct"] for i in ids)
    a_only = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    b_only = sum((not a[i]["correct"]) and b[i]["correct"] for i in ids)
    neither = n - both - a_only - b_only
    return {
        "n_items": n,
        "battery_acc_a": sum(a[i]["item_mean_acc"] for i in ids) / n,
        "battery_acc_b": sum(b[i]["item_mean_acc"] for i in ids) / n,
        "battery_delta_acc": sum(diffs_acc) / n,
        "battery_delta_acc_ci95": ci(boot_acc),
        "battery_flip_a": sum(a[i]["item_top1_flip"] for i in ids) / n,
        "battery_flip_b": sum(b[i]["item_top1_flip"] for i in ids) / n,
        "battery_delta_flip": sum(diffs_flip) / n,
        "battery_delta_flip_ci95": ci(boot_flip),
        "canonical_both_correct": both,
        "canonical_a_only": a_only,
        "canonical_b_only": b_only,
        "canonical_neither": neither,
        "canonical_delta_acc": (a_only - b_only) / n,
        "canonical_mcnemar_p": exact_mcnemar(a_only, b_only),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    by_cell = defaultdict(dict)
    for line in Path(args.compact).read_text().splitlines():
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        by_cell[r["cell"]][r["sample_id"]] = r
    groups = defaultdict(dict)
    for cell, rows in by_cell.items():
        seed, arm, k, cond = parse_cell(cell)
        groups[(seed, k, cond)][arm] = rows
    out = []
    rng = random.Random(0)
    # Within-condition arm contrasts (e.g. tree vs marker, chain vs panel2).
    for (seed, k, cond), arms in sorted(groups.items()):
        for a_name, b_name in combinations(sorted(arms), 2):
            a, b = arms[a_name], arms[b_name]
            ids = sorted(set(a) & set(b))
            if not ids:
                continue
            rec = {
                "contrast": "arm_within_condition",
                "seed": int(seed),
                "k": k,
                "condition": cond,
                "a": a_name,
                "b": b_name,
            }
            rec.update(compare(a, b, ids, rng, args.n_boot))
            out.append(rec)
    # Length intervention (lf4 - lf1) and order-battery intervention
    # (order seed 1 - seed 0), same seed, K, arm, items.
    for cond_a, contrast in (
        ("lf4", "length_lf4_minus_lf1"),
        ("order_s1", "order_seed1_minus_seed0"),
    ):
        for (seed, k, cond), arms in sorted(groups.items()):
            if cond != "lf1":
                continue
            treated = groups.get((seed, k, cond_a), {})
            for arm in sorted(set(arms) & set(treated)):
                a, b = treated[arm], arms[arm]
                ids = sorted(set(a) & set(b))
                if not ids:
                    continue
                rec = {
                    "contrast": contrast,
                    "seed": int(seed),
                    "k": k,
                    "condition_a": cond_a,
                    "condition_b": "lf1",
                    "arm": arm,
                }
                rec.update(compare(a, b, ids, rng, args.n_boot))
                out.append(rec)
    # Panel-2 code-shuffle intervention (same display orders, shuffled
    # code-to-slot map): compare to its panel2 baseline at the same K.
    for (seed, k, cond), arms in sorted(groups.items()):
        if cond != "codeshuf" or "panel2_codeshuf" not in arms:
            continue
        base = groups.get((seed, k, "lf1"), {})
        if "panel2" not in base:
            continue
        a, b = arms["panel2_codeshuf"], base["panel2"]
        ids = sorted(set(a) & set(b))
        if not ids:
            continue
        rec = {
            "contrast": "codeshuf_minus_lf1",
            "seed": int(seed),
            "k": k,
            "condition_a": "codeshuf",
            "condition_b": "lf1",
            "arm": "panel2_codeshuf",
            "baseline_arm": "panel2",
        }
        rec.update(compare(a, b, ids, rng, args.n_boot))
        out.append(rec)
    payload = {
        "schema": "krino.rq2_battery_pairs/1",
        "study_status": EXPLORATORY,
        "method": "paired item mean over 24 display orders; 2000-resample item bootstrap CI; canonical exact McNemar",
        "pairs": out,
    }
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(out)} pairs")


if __name__ == "__main__":
    main()
