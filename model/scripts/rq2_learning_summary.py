"""Summarize the Marker vs Panel-2 learning-strategy pilot (V2-derived exploratory).

Reads <root>/<readout>_<strategy>_s<seed>/{train_log.jsonl,eval/predictions.jsonl,eval/summary.json}
and writes <root>/pilot_summary.json with per-arm metrics, paired item contrasts,
the pilot gate and the pre-registered hypothesis checks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

READOUTS = ("marker_causal", "panel2")
STRATEGIES = ("frozen_head", "joint", "lora")
LABEL = {"marker_causal": "Marker", "panel2": "Panel-2"}
SCOPE = "V2-derived exploratory; pilot only, not an independent benchmark"


def softmax(scores: list[float]) -> list[float]:
    m = max(scores)
    ex = [math.exp(s - m) for s in scores]
    tot = sum(ex)
    return [e / tot for e in ex]


def rps(scores: list[float], gold: int) -> float:
    k = len(scores)
    if k < 2:
        return 0.0
    p = softmax(scores)
    cum = 0.0
    total = 0.0
    for i in range(k - 1):
        cum += p[i]
        cdf_gold = 1.0 if i >= gold else 0.0
        total += (cum - cdf_gold) ** 2
    return total / (k - 1)


def load_arm(path: Path) -> dict:
    log = [
        json.loads(line)
        for line in (path / "train_log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    preds = [
        json.loads(line)
        for line in (path / "eval/predictions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    for r in preds:
        r["pred"] = max(range(r["k"]), key=lambda i: r["scores"][i])
        r["correct"] = int(r["pred"] == r["gold"])
        r["rps"] = rps(r["scores"], r["gold"])
    return {
        "log": log,
        "preds": preds,
        "summary": json.loads((path / "eval/summary.json").read_text()),
    }


def metrics(recs: list[dict]) -> dict:
    if not recs:
        return {}
    n = len(recs)
    return {
        "n": n,
        "acc": sum(r["correct"] for r in recs) / n,
        "rps": sum(r["rps"] for r in recs) / n,
    }


def boot_ci(vals: list[float], n: int = 2000, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(vals[rng.randrange(len(vals))] for _ in vals) / len(vals))
    means.sort()
    return [means[int(0.025 * (n - 1))], means[int(0.975 * (n - 1))]]


def mcnemar(a: list[int], b: list[int]) -> tuple[float, int, int]:
    b01 = sum(1 for x, y in zip(a, b) if x and not y)
    b10 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n = b01 + b10
    if n == 0:
        return 1.0, 0, 0
    p = min(1.0, 2 * sum(math.comb(n, t) for t in range(0, min(b01, b10) + 1)) / 2**n)
    return p, b01, b10


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    arms = {}
    for ro in READOUTS:
        for st in STRATEGIES:
            name = f"{ro}_{st}_s{a.seed}"
            d = a.root / name
            if (d / "eval/summary.json").exists():
                arms[name] = load_arm(d)
    out = {
        "scope": SCOPE,
        "seed": a.seed,
        "arms": {},
        "paired": [],
        "gate": {},
        "hypotheses": {},
    }
    ids_ref = None
    gate = {
        "all_complete": len(arms) == 6,
        "arms": {},
        "no_nan": True,
        "peak_gb_max": 0.0,
        "loss_drops": True,
    }
    for name, arm in arms.items():
        s = arm["summary"]
        per = s["per_task"]
        log = arm["log"]
        q = max(1, len(log) // 4)
        first = sum(r["loss"] for r in log[:q]) / q
        last = sum(r["loss"] for r in log[-q:]) / q
        nan = any(
            not math.isfinite(r[k])
            for r in log
            for k in ("loss", "ce", "js", "grad_norm")
        )
        gate["no_nan"] = gate["no_nan"] and not nan
        gate["peak_gb_max"] = max(gate["peak_gb_max"], s.get("peak_gb", 0.0))
        gate["loss_drops"] = gate["loss_drops"] and (last < first)
        gate["arms"][name] = {
            "steps": len(log),
            "loss_first_quarter": round(first, 4),
            "loss_last_quarter": round(last, 4),
            "final": log[-1],
            "eval_peak_gb": s.get("peak_gb"),
            "eval_wall_s": s.get("wall_s"),
            "n_items": s["n_items"],
        }
        out["arms"][name] = {
            "readout": LABEL[s["readout"]],
            "strategy": s["strategy"],
            "all": s["all"],
            "per_task": per,
        }
        ids = [r["id"] for r in arm["preds"]]
        if ids_ref is None:
            ids_ref = ids
        elif ids != ids_ref:
            gate.setdefault("id_mismatch", []).append(name)
    gate["all_complete"] = gate["all_complete"] and len(arms) == 6
    gate["peak_ok"] = gate["peak_gb_max"] < 30.0
    gate["pass"] = bool(
        gate["all_complete"]
        and gate["no_nan"]
        and gate["loss_drops"]
        and gate["peak_ok"]
    )
    out["gate"] = gate

    names = list(arms)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            A, B = arms[na]["preds"], arms[nb]["preds"]
            if [r["id"] for r in A] != [r["id"] for r in B]:
                continue
            for subset in ("all", "choice", "noul", "score"):
                if subset == "all":
                    ra, rb = A, B
                else:
                    ra = [r for r in A if r["q_type"] == subset]
                    rb = [r for r in B if r["q_type"] == subset]
                if not ra:
                    continue
                mx = mcnemar([r["correct"] for r in ra], [r["correct"] for r in rb])
                drps = [x["rps"] - y["rps"] for x, y in zip(ra, rb)]
                out["paired"].append(
                    {
                        "a": na,
                        "b": nb,
                        "subset": subset,
                        "n": len(ra),
                        "acc_a": sum(r["correct"] for r in ra) / len(ra),
                        "acc_b": sum(r["correct"] for r in rb) / len(rb),
                        "delta_acc_pp": 100
                        * sum(x["correct"] - y["correct"] for x, y in zip(ra, rb))
                        / len(ra),
                        "delta_acc_ci95_pp": [
                            100 * v
                            for v in boot_ci(
                                [x["correct"] - y["correct"] for x, y in zip(ra, rb)]
                            )
                        ],
                        "mcnemar_p": mx[0],
                        "a_only": mx[1],
                        "b_only": mx[2],
                        "delta_rps": sum(drps) / len(drps),
                        "delta_rps_ci95": boot_ci(drps),
                    }
                )

    # pre-registered hypothesis checks (pilot, directional)
    def acc(ro, st, qtype="all"):
        k = f"{ro}_{st}_s{a.seed}"
        if k not in arms:
            return float("nan")
        s = arms[k]["summary"]
        return (
            s["all"]["acc"]
            if qtype == "all"
            else s["per_task"].get(qtype, {}).get("acc", float("nan"))
        )

    def rps_of(ro, st):
        k = f"{ro}_{st}_s{a.seed}"
        if k not in arms:
            return float("nan")
        return arms[k]["summary"]["per_task"]["score"]["rps"]

    def ece_of(ro, st):
        k = f"{ro}_{st}_s{a.seed}"
        if k not in arms:
            return float("nan")
        return arms[k]["summary"]["all"]["ece"]

    def flip_of(ro, st):
        k = f"{ro}_{st}_s{a.seed}"
        if k not in arms:
            return float("nan")
        return arms[k]["summary"]["all"]["flip_canon_vs_rev"]

    h = {}

    def arm_parts(name: str) -> tuple[str, str]:
        base = name.rsplit("_s", 1)[0]
        for ro in READOUTS:
            if base.startswith(ro + "_"):
                return ro, base[len(ro) + 1 :]
        raise ValueError(name)

    h["H_LS1_order_holds_both"] = all(
        acc(ro, "joint") >= acc(ro, "lora") >= acc(ro, "frozen_head") for ro in READOUTS
    )
    adjacent_excl0 = 0
    for ro in READOUTS:
        for x, y in (("joint", "lora"), ("lora", "frozen_head")):
            for pr in out["paired"]:
                pa, pb = arm_parts(pr["a"]), arm_parts(pr["b"])
                if (
                    pa[0] == pb[0] == ro
                    and pr["subset"] == "all"
                    and {pa[1], pb[1]} == {x, y}
                ):
                    ci = pr["delta_acc_ci95_pp"]
                    if (ci[0] > 0 and pr["delta_acc_pp"] > 0) or (
                        ci[1] < 0 and pr["delta_acc_pp"] < 0
                    ):
                        adjacent_excl0 += 1
    h["H_LS1_adjacent_ci_excl0"] = adjacent_excl0
    gains = {}
    for ro in READOUTS:
        best = max(acc(ro, s) for s in STRATEGIES)
        gains[ro] = best - acc(ro, "frozen_head")
    h["H_LS2_gain_panel2"] = gains["panel2"]
    h["H_LS2_gain_marker"] = gains["marker_causal"]
    h["H_LS2_supported"] = bool(gains["panel2"] > gains["marker_causal"])
    h["H_LS3_flip"] = {
        f"{ro}_{st}": flip_of(ro, st) for ro in READOUTS for st in STRATEGIES
    }
    h["H_LS4_ece"] = {
        f"{ro}_{st}": ece_of(ro, st) for ro in READOUTS for st in STRATEGIES
    }
    h["H_LS4_score_rps"] = {
        f"{ro}_{st}": rps_of(ro, st) for ro in READOUTS for st in STRATEGIES
    }
    h["H_LS5_rps"] = h["H_LS4_score_rps"]
    out["hypotheses"] = h
    (a.root / "pilot_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"gate": gate, "hypotheses": h}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
