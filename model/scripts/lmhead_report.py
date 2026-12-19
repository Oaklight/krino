"""Tables for the LM-head readout pilot (torch-free, reads the pilot JSON).

    python -m model.scripts.lmhead_report --zeroshot Z.json [--base-model B.json]
        [--artifact results/jevbench/panel2_Qwen_Qwen3-Reranker-0.6B.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from model.evaluation.lmhead_readout import mcnemar_exact


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def index(doc: dict) -> dict[tuple, dict]:
    return {(c["head"], c["arm"], c["template"], c["order"]): c for c in doc["configs"]}


def paired(a: dict, b: dict) -> tuple[int, int, float]:
    ra = {r["id"]: r["correct"] for r in a["rows"]}
    rb = {r["id"]: r["correct"] for r in b["rows"]}
    shared = set(ra) & set(rb)
    only_a = sum(1 for i in shared if ra[i] and not rb[i])
    only_b = sum(1 for i in shared if rb[i] and not ra[i])
    return only_a, only_b, mcnemar_exact(only_a, only_b)


def agreement(a: dict, b: dict) -> float:
    pa = {r["id"]: r["pred"] for r in a["rows"]}
    pb = {r["id"]: r["pred"] for r in b["rows"]}
    shared = set(pa) & set(pb)
    return sum(pa[i] == pb[i] for i in shared) / len(shared) if shared else 0.0


def row(name: str, c: dict, ref: dict | None) -> str:
    s = c["summary"]
    d = ""
    if ref is not None and c is not ref:
        b, cc_, p = paired(c, ref)
        d = f"{b}/{cc_} p={p:.3g}"
    bt = s["by_type"]
    ty = " ".join(f"{k[0]}{v['correct']}/{v['total']}" for k, v in sorted(bt.items()))
    return (
        f"| {name} | {s['correct']}/{s['n']} | {s['accuracy']:.3f} | {s['cc']:.3f} | "
        f"{s['ece']:.3f} | {ty} | {d} |"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zeroshot", required=True)
    ap.add_argument("--base-model")
    ap.add_argument("--artifact")
    args = ap.parse_args()
    doc = load(args.zeroshot)
    idx = index(doc)
    ref = idx[("retained", "panel2", "plain", "canonical")]
    print("| config | correct | acc | cc | ECE | by type (choice/noul/score) | vs ref (b/c, McNemar) |")
    print("|---|---:|---:|---:|---:|---|---|")
    for key, c in idx.items():
        head, arm, tmpl, order = key
        print(row(f"{head} {arm} {tmpl} {order}", c, ref))
    print()
    print("Order-averaged accuracy and canonical-vs-reverse agreement (same natural index):")
    print("| head | arm | template | acc canonical | acc reverse | mean | agree |")
    print("|---|---|---|---:|---:|---:|---:|")
    for (head, arm, tmpl, order), c in idx.items():
        if order != "canonical" or (head, arm, tmpl, "reverse") not in idx:
            continue
        r = idx[(head, arm, tmpl, "reverse")]
        a1, a2 = c["summary"]["accuracy"], r["summary"]["accuracy"]
        print(f"| {head} | {arm} | {tmpl} | {a1:.3f} | {a2:.3f} | {(a1 + a2) / 2:.3f} | {agreement(c, r):.3f} |")
    if args.artifact:
        art = load(args.artifact)
        for order, key in (("canonical", "predictions_natural"), ("reverse", "predictions_reversed")):
            mine = {r["id"]: r for r in idx[("retained", "panel2", "plain", order)]["rows"]}
            same = 0
            for p in art[key]:
                m = mine.get(p["id"])
                if m is None:
                    continue
                n = p["n_options"]
                natural_pred = p["pred_pos"] if order == "canonical" else n - 1 - p["pred_pos"]
                same += int(m["pred"] == natural_pred)
            print(f"\nParity with committed artifact ({order}): {same}/{len(mine)} identical predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
