#!/usr/bin/env python3
"""Compare matched training arms from their dumped validation logits.

Inputs: the plan (gold slot, teacher_target per val row) and one
``val_predictions.jsonl`` per arm, written by ``train_panel2_lora.py
--dump-val-predictions``.  Stdlib only.

Per arm and type: accuracy, NLL(gold), Brier, 10-bin ECE, mean confidence,
KL(teacher || model) (fidelity to the teacher, NOT quality) and position bias.
Position bias is reported two ways, per option count K with >= 100 rows: the
accuracy spread across the gold's slot (max - min), and the total-variation
distance between the predicted-slot histogram and the gold-slot histogram.
The plan balances the gold slot, so a position-free model scores ~0 on both.
Paired deltas against the reference arm use a row-level bootstrap on identical
validation rows.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

SEED = 20261219
MIN_K_ROWS = 100


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def softmax(values: list[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def ece(confs: list[float], hits: list[int], bins: int = 10) -> float | None:
    if not confs:
        return None
    total = 0.0
    for b in range(bins):
        members = [i for i, c in enumerate(confs)
                   if b <= c * bins < b + 1 or (b == bins - 1 and c == 1.0)]
        if members:
            total += len(members) / len(confs) * abs(
                sum(hits[i] for i in members) / len(members)
                - sum(confs[i] for i in members) / len(members))
    return total


def load_plan_meta(path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rec = json.loads(line)
            if rec["row_id"] not in meta:
                meta[rec["row_id"]] = {"teacher": rec.get("teacher_target"),
                                       "teacher_name": rec.get("teacher_name")}
    return meta


def per_row(preds: list[dict], meta: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for rec in preds:
        probs = softmax(rec["logits"])
        gold = rec["gold"]
        teacher = (meta.get(rec["row_id"]) or {}).get("teacher")
        kl = None
        if teacher is not None and len(teacher) == len(probs):
            kl = sum(t * math.log(max(t, 1e-6) / max(p, 1e-9))
                     for t, p in zip(teacher, probs) if t > 0)
        pred = max(range(len(probs)), key=probs.__getitem__)
        out[rec["row_id"]] = {
            "type": rec["q_type"], "source": rec["source"], "k": len(probs),
            "gold": gold, "pred": pred, "ok": int(pred == gold),
            "nll": -math.log(max(probs[gold], 1e-9)),
            "brier": sum((p - (1.0 if i == gold else 0.0)) ** 2 for i, p in enumerate(probs)),
            "conf": max(probs), "kl_teacher": kl,
            "yes_margin": rec["logits"][1] - rec["logits"][0] if len(probs) == 2 else None,
        }
    return out


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def binary_extras(rows: list[dict]) -> dict:
    """noul only: accuracy at the majority rate is not skill, so report ranking."""
    rows = [r for r in rows if r["yes_margin"] is not None and r["type"] == "noul"]
    if not rows:
        return {}
    labels = [r["gold"] for r in rows]
    yes_pred = [int(r["yes_margin"] > 0) for r in rows]
    tpr = [p for p, y in zip(yes_pred, labels) if y == 1]
    tnr = [1 - p for p, y in zip(yes_pred, labels) if y == 0]
    return {
        "gold_yes_rate": round(statistics.fmean(labels), 4),
        "pred_yes_rate": round(statistics.fmean(yes_pred), 4),
        "majority_accuracy": round(max(statistics.fmean(labels), 1 - statistics.fmean(labels)), 4),
        "balanced_accuracy": round((statistics.fmean(tpr) + statistics.fmean(tnr)) / 2, 4) if tpr and tnr else None,
        "auroc": None if auroc([r["yes_margin"] for r in rows], labels) is None
        else round(auroc([r["yes_margin"] for r in rows], labels), 4),
    }


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    kls = [r["kl_teacher"] for r in rows if r["kl_teacher"] is not None]
    return {
        "n": len(rows),
        "accuracy": round(statistics.fmean(r["ok"] for r in rows), 4),
        "nll_gold": round(statistics.fmean(r["nll"] for r in rows), 4),
        "brier": round(statistics.fmean(r["brier"] for r in rows), 4),
        "ece_10bin": round(ece([r["conf"] for r in rows], [r["ok"] for r in rows]) or 0.0, 4),
        "mean_confidence": round(statistics.fmean(r["conf"] for r in rows), 4),
        "kl_teacher_to_model": round(statistics.fmean(kls), 4) if kls else None,
        **binary_extras(rows),
    }


def position_bias(rows: list[dict]) -> dict:
    by_k: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if r["k"] >= 3:   # noul is a fixed no/yes pair, not a slot choice
            by_k[r["k"]].append(r)
    out = {}
    for k, items in sorted(by_k.items()):
        if len(items) < MIN_K_ROWS:
            continue
        acc = []
        for slot in range(k):
            sub = [r["ok"] for r in items if r["gold"] == slot]
            acc.append(statistics.fmean(sub) if sub else None)
        known = [a for a in acc if a is not None]
        pred_hist = [sum(1 for r in items if r["pred"] == s) / len(items) for s in range(k)]
        gold_hist = [sum(1 for r in items if r["gold"] == s) / len(items) for s in range(k)]
        out[str(k)] = {
            "n": len(items),
            "accuracy_by_gold_slot": [None if a is None else round(a, 3) for a in acc],
            "accuracy_spread": round(max(known) - min(known), 4) if known else None,
            "pred_vs_gold_slot_tv": round(0.5 * sum(abs(p - g) for p, g in zip(pred_hist, gold_hist)), 4),
        }
    return out


def paired(ref: dict[str, dict], arm: dict[str, dict], key: str, kind: str | None, reps: int = 2000):
    ids = [i for i in ref if i in arm and (kind is None or ref[i]["type"] == kind)]
    deltas = [arm[i][key] - ref[i][key] for i in ids]
    if len(deltas) < 20:
        return None
    rng = random.Random(SEED)
    means = sorted(statistics.fmean(rng.choices(deltas, k=len(deltas))) for _ in range(reps))
    return {"n": len(deltas), "delta": round(statistics.fmean(deltas), 4),
            "ci95": [round(means[int(0.025 * reps)], 4), round(means[int(0.975 * reps) - 1], 4)]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=PREDICTIONS")
    parser.add_argument("--reference", default="gold")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    meta = load_plan_meta(args.plan)
    arms: dict[str, dict[str, dict]] = {}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        arms[name] = per_row(read_jsonl(Path(path)), meta)
    ids = set.intersection(*(set(v) for v in arms.values()))
    result: dict = {"reference": args.reference, "common_val_rows": len(ids), "arms": {}, "paired_vs_reference": {}}
    for name, rows in arms.items():
        common = [rows[i] for i in sorted(ids)]
        result["arms"][name] = {
            "overall": summarise(common),
            "by_type": {t: summarise([r for r in common if r["type"] == t]) for t in ("choice", "noul", "score")},
            "position_bias": position_bias(common),
        }
    if args.reference in arms:
        ref = {i: arms[args.reference][i] for i in ids}
        for name, rows in arms.items():
            if name == args.reference:
                continue
            sub = {i: rows[i] for i in ids}
            result["paired_vs_reference"][name] = {
                kind or "all": {key: paired(ref, sub, key, kind) for key in ("ok", "nll", "brier")}
                for kind in (None, "choice", "noul", "score")
            }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name, block in result["arms"].items():
        print(name, json.dumps(block["overall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
