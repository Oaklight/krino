#!/usr/bin/env python3
"""Markdown tables from ``arch_gate_gpu.py`` JSONL (cost, stability, parity). Reads only; no GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

READOUTS = ("pointwise", "panel2", "chain", "tree")


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def fmt(x, nd=1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def cost_table(rows: list[dict]) -> str:
    cells = {(r["k"], r["readout"]): r for r in rows if r["cell"] == "cost"}
    ks = sorted({k for k, _ in cells})
    body = []
    for k in ks:
        line = [str(k)]
        for ro in READOUTS:
            r = cells.get((k, ro))
            if r is None or r["status"] != "ok":
                line.append(r["status"] if r else "-")
            else:
                line.append(f"{r['p50_ms']:.0f} / {r['p95_ms']:.0f} ms, {r['peak_act_gib']:.2f} GiB, {r['calls']}c/{r['sequences']}s")
        body.append(line)
    return table(["K", *READOUTS], body)


def stable_table(rows: list[dict]) -> str:
    cells = {(r["k"], r["readout"]): r for r in rows if r["cell"] == "stable"}
    ks = sorted({k for k, _ in cells})
    body = []
    for k in ks:
        line = [str(k)]
        for ro in READOUTS:
            r = cells.get((k, ro))
            line.append("-" if r is None or r["status"] != "ok" else f"rho_rev {r['spearman_reverse']:+.2f}, rho_shuf {r['spearman_shuffle']:+.2f}, top1 {r['top1_agree_reverse']:.2f}/{r['top1_agree_shuffle']:.2f}")
        body.append(line)
    return table(["K", *READOUTS], body)


def parity_tables(rows: list[dict]) -> str:
    tree = [r for r in rows if r["cell"] == "parity_tree_vs_replicated"]
    body = [[r["dtype"], str(r["k"]), f"{r['max_abs_hidden']:.4f}", f"{r['max_abs_margin']:.4f}", f"{r['margin_scale']:.2f}", f"{r['top1_agree']:.0f}"] for r in tree]
    a = table(["dtype", "K", "max abs dh", "max abs d margin", "margin scale", "top1 agree"], body)
    pf = [r for r in rows if r["cell"] == "parity_bf16_vs_fp32" and r["status"] == "ok"]
    body = [[str(r["k"]), r["readout"], f"{r['max_rel_diff']:.3f}", f"{r['spearman']:.3f}", f"{r['top1_agree']:.2f}", str(r["n_items"])] for r in pf]
    b = table(["K", "readout", "max rel diff", "spearman", "top1 agree", "items"], body)
    return a + "\n\n" + b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost")
    ap.add_argument("--parity")
    args = ap.parse_args()
    if args.cost:
        rows = load(args.cost)
        meta = rows[0]
        print(f"### Cost: {meta['family']} (`{meta['model']}`, {meta['dtype']}, {meta['attn_implementation']}, commit {meta['code_commit']})\n")
        print("p50 / p95 per item, peak activation memory, backbone calls `c` and sequences `s`.\n")
        print(cost_table(rows) + "\n")
    if args.parity:
        rows = load(args.parity)
        meta = rows[0]
        print(f"### Stability and parity: {meta['family']}\n")
        print("Order stability, canonical vs reverse / shuffled display (Spearman of the score vector; top-1 agreement):\n")
        print(stable_table(rows) + "\n")
        print(parity_tables(rows) + "\n")


if __name__ == "__main__":
    main()
