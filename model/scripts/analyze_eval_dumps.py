"""Score per-row option-logit dumps from the paired gold/teacher arms.

Reads ``<arm>__<plan>/val_predictions.jsonl`` under a directory, one line per
row with the K option logits, and reports per-type accuracy, NLL, ECE, gold and
predicted slot spread, and paired bootstrap deltas between arms on identical
rows. Stdlib plus numpy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

TYPES = ("choice", "noul", "score")


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for row in rows:
        logits = np.array(row["logits"], dtype=np.float64)
        shifted = logits - logits.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        row["p_gold"] = float(probs[row["gold"]])
        row["conf"] = float(probs.max())
        row["ok"] = int(row["chosen"] == row["gold"])
        row["k"] = len(logits)
    return rows


def ece(rows: list[dict], bins: int = 10) -> float:
    if not rows:
        return float("nan")
    total = 0.0
    for b in range(bins):
        cell = [r for r in rows if min(bins - 1, int(r["conf"] * bins)) == b]
        if cell:
            total += len(cell) / len(rows) * abs(
                sum(r["ok"] for r in cell) / len(cell)
                - sum(r["conf"] for r in cell) / len(cell))
    return total


def slot_tv(rows: list[dict]) -> float:
    """Total variation between the predicted-slot and gold-slot distributions."""
    if not rows:
        return float("nan")
    k = max(r["k"] for r in rows)
    pred = np.bincount([r["chosen"] for r in rows], minlength=k) / len(rows)
    gold = np.bincount([r["gold"] for r in rows], minlength=k) / len(rows)
    return float(0.5 * np.abs(pred - gold).sum())


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name, subset in [("all", rows)] + [
            (t, [r for r in rows if r["type"] == t]) for t in TYPES]:
        n = len(subset)
        out[name] = {
            "n": n,
            "acc": sum(r["ok"] for r in subset) / n if n else None,
            "nll": (-sum(math.log(max(r["p_gold"], 1e-12)) for r in subset) / n
                    if n else None),
            "ece": ece(subset) if n else None,
            "slot_tv": slot_tv(subset) if n else None,
        }
    return out


def paired_delta(a: list[dict], b: list[dict], key: str, types=None,
                 draws: int = 4000, seed: int = 0) -> dict:
    """Mean(a - b) of per-row ``key`` on identical rows, bootstrap 95% CI."""
    index_b = {r["row_id"]: r for r in b}
    pairs = [(r, index_b[r["row_id"]]) for r in a
             if r["row_id"] in index_b and (types is None or r["type"] in types)]
    if key == "nll":
        diff = np.array([-math.log(max(x["p_gold"], 1e-12))
                         + math.log(max(y["p_gold"], 1e-12)) for x, y in pairs])
    else:
        diff = np.array([x[key] - y[key] for x, y in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(axis=1)
    return {"n": len(diff), "delta": float(diff.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--plan", required=True, help="plan name suffix")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.eval_dir.glob(f"*__{args.plan}")):
        dump = path / "val_predictions.jsonl"
        if dump.exists():
            runs[path.name.split("__")[0]] = load(dump)
    report = {"plan": args.plan, "arms": {a: summarise(r) for a, r in runs.items()},
              "paired": {}}
    contrasts = []
    for seed in ("s42", "s43"):
        for hi, lo in (("kl", "ce"), ("route", "ce"), ("route", "kl")):
            contrasts.append((f"e3_{seed}_{hi}", f"e3_{seed}_{lo}"))
    for hi, lo in contrasts:
        if hi in runs and lo in runs:
            cell = {}
            for scope, types in (("all", None), ("choice", {"choice"}),
                                 ("noul", {"noul"}), ("score", {"score"})):
                cell[scope] = {key: paired_delta(runs[hi], runs[lo], key, types)
                               for key in ("ok", "nll")}
            report["paired"][f"{hi} - {lo}"] = cell
    for kind in ("ce", "kl", "route"):
        a, b = f"e3_s42_{kind}", f"e3_s43_{kind}"
        if a in runs and b in runs:
            report["paired"][f"seed_gap {kind} s42 - s43"] = {
                "all": {"ok": paired_delta(runs[a], runs[b], "ok")}}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({a: s["all"] for a, s in report["arms"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
