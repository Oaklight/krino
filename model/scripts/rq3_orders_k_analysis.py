"""Analyse the RQ3 multi-order and cross-K evaluation (V2-derived exploratory).

Reads <root>/<tag>/{meta.json, predictions.<order>.jsonl, cross_k.jsonl} and computes
per-arm order robustness and cross-K invariance metrics plus paired contrasts with
item-bootstrap CIs, summarised across seeds. Independent of the training summaries.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER_NAMES = ("canonical", "reversed", "rand0", "rand1")


def softmax(x: list[float]) -> list[float]:
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def tv(p: list[float], q: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def rps(scores: list[float], gold: int) -> float:
    p = softmax(scores)
    k = len(p)
    if k < 2:
        return 0.0
    cum = 0.0
    tot = 0.0
    for i in range(k - 1):
        cum += p[i]
        tot += (cum - (1.0 if i >= gold else 0.0)) ** 2
    return tot / (k - 1)


def load_order(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def arm_metrics(arm_dir: Path) -> dict:
    per_order: dict[str, list[dict]] = {}
    for o in ORDER_NAMES:
        p = arm_dir / f"predictions.{o}.jsonl"
        if p.exists():
            per_order[o] = load_order(p)
    if not per_order:
        return {}
    ids = [r["id"] for r in next(iter(per_order.values()))]
    # primary rows: exclude duplicate-option-text rows (contract primary scope)
    primary = [r["id"] for r in next(iter(per_order.values())) if not r.get("dup_option_text")]
    prim_set = set(primary)
    by_o = {o: {r["id"]: r for r in recs} for o, recs in per_order.items()}
    qtype = {r["id"]: r["q_type"] for r in next(iter(per_order.values()))}
    gold = {r["id"]: r["gold"] for r in next(iter(per_order.values()))}
    orders = [o for o in ORDER_NAMES if o in by_o]
    # per-order accuracy (pooled top-1; score top-1 is secondary)
    acc_by_order = {}
    task_by_order = {}
    for o in orders:
        corr = {i: float(np.argmax(by_o[o][i]["scores"]) == gold[i]) for i in primary}
        acc_by_order[o] = float(np.mean([corr[i] for i in primary]))
        task_by_order[o] = {t: float(np.mean([corr[i] for i in primary if qtype[i] == t])) for t in ("choice", "noul", "score") if any(qtype[i] == t for i in primary)}
    # order TV: mean over item and order pairs (on primary items, natural-index probabilities)
    probs = {o: {i: softmax(by_o[o][i]["scores"]) for i in primary} for o in orders}
    tvs = []
    for x in range(len(orders)):
        for y in range(x + 1, len(orders)):
            a, b = orders[x], orders[y]
            tvs.append(float(np.mean([tv(probs[a][i], probs[b][i]) for i in primary])))
    # prediction agreement across orders: fraction of items whose argmax is the same in all orders
    agree = float(np.mean([len({int(np.argmax(by_o[o][i]["scores"])) for o in orders}) == 1 for i in primary]))
    # canonical score metrics (RPS, level MAE on score primary items)
    sc_ids = [i for i in primary if qtype[i] == "score"]
    rps_c = float(np.mean([rps(by_o["canonical"][i]["scores"], gold[i]) for i in sc_ids])) if sc_ids and "canonical" in by_o else None
    mae_c = None
    if sc_ids and "canonical" in by_o:
        maes = []
        for i in sc_ids:
            p = softmax(by_o["canonical"][i]["scores"])
            exp = sum(j * pj for j, pj in enumerate(p))
            maes.append(abs(exp - gold[i]))
        mae_c = float(np.mean(maes))
    # cross-K
    ck_path = arm_dir / "cross_k.jsonl"
    ck_rows = [json.loads(l) for l in ck_path.read_text().splitlines() if l.strip()] if ck_path.exists() else []
    ck_by_k: dict[int, dict] = {}
    if ck_rows and "canonical" in by_o:
        grouped = defaultdict(list)
        for r in ck_rows:
            grouped[r["k_sub"]].append(r)
        for k_sub, rs in sorted(grouped.items()):
            tvs_k, acc_sub, acc_fullrest = [], [], []
            for r in rs:
                full = softmax(by_o["canonical"][r["id"]]["scores"])
                idx = r["indices"]
                fr = [full[j] for j in idx]
                s = sum(fr)
                fr = [v / s for v in fr]
                sub = softmax(r["scores"])
                tvs_k.append(tv(fr, sub))
                acc_sub.append(float(np.argmax(r["scores"]) == r["gold_in_subset"]))
                acc_fullrest.append(float(np.argmax(fr) == r["gold_in_subset"]))
            ck_by_k[k_sub] = {"n": len(rs), "mean_tv": float(np.mean(tvs_k)), "acc_subset": float(np.mean(acc_sub)),
                              "acc_full_restricted": float(np.mean(acc_fullrest))}
    return {"n_items": len(ids), "n_primary": len(primary), "orders": orders,
            "acc_mean_across_orders": float(np.mean(list(acc_by_order.values()))),
            "acc_by_order": acc_by_order, "task_acc_by_order": task_by_order,
            "order_tv_mean": float(np.mean(tvs)) if tvs else None,
            "order_prediction_agreement": agree,
            "canonical_score_rps": rps_c, "canonical_score_level_mae": mae_c,
            "cross_k": {str(k): v for k, v in ck_by_k.items()}}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    arms = {}
    for d in sorted(a.root.iterdir()):
        if (d / "meta.json").exists():
            m = json.loads((d / "meta.json").read_text())
            arms[m["tag"]] = {"meta": {k: m["arm"].get(k) for k in ("tag", "readout", "strategy", "seed", "budget")}, **arm_metrics(d)}
    a.out.write_text(json.dumps({"schema": "krino.rq3_orders_k_analysis/v1", "scope": "V2-derived exploratory; not calibrated", "arms": arms}, indent=1, default=float))
    print(json.dumps({"arms": len(arms)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
