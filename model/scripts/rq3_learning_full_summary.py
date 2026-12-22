"""Summarize the RQ3 learning-strategy full study (V2-derived exploratory).

Reads <root>/<readout>_<strategy>_s<seed>/{train_log.jsonl,eval/predictions.jsonl,eval/summary.json}
for seeds 42 and 43 and writes <out> with per-arm metrics, paired item contrasts,
per-seed gate checks and the pre-registered hypothesis outcomes (research/323).
Exploratory only: V2-derived rows, not an independent benchmark, not calibrated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from model.scripts.rq2_learning_summary import (
    LABEL,
    READOUTS,
    SCOPE,
    STRATEGIES,
    boot_ci,
    load_arm,
    mcnemar,
)

FULL_SCOPE = "V2-derived exploratory; full study (900 steps, seeds 42 and 43); not an independent benchmark; not calibrated"


def pooled_acc(s: dict) -> float:
    """Top-1 accuracy pooled over choice, noul and score (score top-1 is secondary)."""
    pt = s["per_task"]
    c, n, sc = pt["choice"]["n"], pt["noul"]["n"], pt["score"]["n"]
    tot = c + n + sc
    return (c * pt["choice"]["acc"] + n * pt["noul"]["acc"] + sc * pt["score"]["top1_level_acc_secondary"]) / tot


def arm_record(s: dict, log: list[dict]) -> dict:
    pt = s["per_task"]
    q = max(1, len(log) // 4)
    return {
        "readout": LABEL[s["readout"]],
        "strategy": s["strategy"],
        "seed": s["seed"],
        "steps": len(log),
        "train_loss_first_quarter": sum(r["loss"] for r in log[:q]) / q,
        "train_loss_last_quarter": sum(r["loss"] for r in log[-q:]) / q,
        "eval_peak_gb": s.get("peak_gb"),
        "eval_wall_s": s.get("wall_s"),
        "n_items": s["n_items"],
        "n_primary_items": s["n_primary_items"],
        "acc": pooled_acc(s),
        "choice": {
            "n": pt["choice"]["n"], "acc": pt["choice"]["acc"], "acc_reverse": pt["choice"]["acc_reverse"],
            "flip_canon_vs_rev": pt["choice"]["flip_canon_vs_rev"], "nll": pt["choice"]["nll_categorical"],
            "ece": pt["choice"]["ece_top1"],
        },
        "noul": {
            "n": pt["noul"]["n"], "acc": pt["noul"]["acc"], "acc_reverse": pt["noul"]["acc_reverse"],
            "nll": pt["noul"]["nll_bernoulli"], "ece": pt["noul"]["ece_bernoulli"],
        },
        "score": {
            "n": pt["score"]["n"], "rps": pt["score"]["rps"], "level_mae": pt["score"]["level_mae"],
            "top1_secondary": pt["score"]["top1_level_acc_secondary"], "nll": pt["score"]["nll_level"],
            "ece_level": pt["score"]["ece_level"], "ece_level_by_level_count": pt["score"].get("ece_level_by_level_count"),
        },
        "contract_version": s.get("contract_version"),
    }


def paired_contrasts(arms: dict, seed: int) -> list[dict]:
    out = []
    for ro in READOUTS:
        names = [f"{ro}_{st}_s{seed}" for st in STRATEGIES]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                if na not in arms or nb not in arms:
                    continue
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
                    out.append({
                        "a": na, "b": nb, "subset": subset, "n": len(ra),
                        "acc_a": sum(r["correct"] for r in ra) / len(ra),
                        "acc_b": sum(r["correct"] for r in rb) / len(rb),
                        "delta_acc_pp": 100 * sum(x["correct"] - y["correct"] for x, y in zip(ra, rb)) / len(ra),
                        "delta_acc_ci95_pp": [100 * v for v in boot_ci([x["correct"] - y["correct"] for x, y in zip(ra, rb)])],
                        "mcnemar_p": mx[0], "a_only": mx[1], "b_only": mx[2],
                        "delta_rps": sum(drps) / len(drps), "delta_rps_ci95": boot_ci(drps),
                    })
    return out


def summarize_seed(root: Path, seed: int) -> dict:
    arms = {}
    for ro in READOUTS:
        for st in STRATEGIES:
            name = f"{ro}_{st}_s{seed}"
            d = root / name
            if (d / "eval/summary.json").exists() and (d / "eval/predictions.jsonl").exists():
                arms[name] = load_arm(d)
    gate = {"all_complete": len(arms) == 6, "no_nan": True, "peak_gb_max": 0.0, "loss_drops": True, "steps_ok": True, "arms": {}}
    records = {}
    for name, arm in arms.items():
        s, log = arm["summary"], arm["log"]
        nan = any(not math.isfinite(r[k]) for r in log for k in ("loss", "ce", "js", "grad_norm"))
        rec = arm_record(s, log)
        gate["no_nan"] = gate["no_nan"] and not nan
        gate["peak_gb_max"] = max(gate["peak_gb_max"], s.get("peak_gb", 0.0))
        gate["loss_drops"] = gate["loss_drops"] and (rec["train_loss_last_quarter"] < rec["train_loss_first_quarter"])
        gate["steps_ok"] = gate["steps_ok"] and len(log) == 900 and s.get("steps") == 900 and s.get("eval_stride") == 1
        records[name] = rec
        gate["arms"][name] = {"steps": len(log), "eval_n_items": s["n_items"]}
    gate["peak_ok"] = gate["peak_gb_max"] < 30.0
    gate["pass"] = bool(gate["all_complete"] and gate["no_nan"] and gate["loss_drops"] and gate["peak_ok"] and gate["steps_ok"])
    paired = paired_contrasts(arms, seed)

    def acc(ro, st):
        k = f"{ro}_{st}_s{seed}"
        return records[k]["acc"] if k in records else float("nan")

    def get(ro, st, *path):
        k = f"{ro}_{st}_s{seed}"
        v = records.get(k)
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        return v if v is not None else float("nan")

    hyp = {}
    hyp["H_LS1_order_holds_both"] = all(acc(ro, "joint") >= acc(ro, "lora") >= acc(ro, "frozen_head") for ro in READOUTS)
    adj = 0
    for ro in READOUTS:
        for x, y in (("joint", "lora"), ("lora", "frozen_head")):
            for pr in paired:
                a, b = pr["a"], pr["b"]
                if a.rsplit("_s", 1)[0] == f"{ro}_{x}" and b.rsplit("_s", 1)[0] == f"{ro}_{y}" and pr["subset"] == "all":
                    ci = pr["delta_acc_ci95_pp"]
                    if (ci[0] > 0 and pr["delta_acc_pp"] > 0) or (ci[1] < 0 and pr["delta_acc_pp"] < 0):
                        adj += 1
    hyp["H_LS1_adjacent_ci_excl0"] = adj
    gains = {ro: max(acc(ro, s) for s in STRATEGIES) - acc(ro, "frozen_head") for ro in READOUTS}
    hyp["H_LS2_best_gain"] = gains
    hyp["H_LS2_gain_diff_pp"] = 100 * (gains["panel2"] - gains["marker_causal"])
    hyp["H_LS3_flip"] = {f"{ro}_{st}": get(ro, st, "choice", "flip_canon_vs_rev") for ro in READOUTS for st in STRATEGIES}
    hyp["H_LS4_choice_ece"] = {f"{ro}_{st}": get(ro, st, "choice", "ece") for ro in READOUTS for st in STRATEGIES}
    hyp["H_LS4_noul_ece"] = {f"{ro}_{st}": get(ro, st, "noul", "ece") for ro in READOUTS for st in STRATEGIES}
    hyp["H_LS4_score_rps"] = {f"{ro}_{st}": get(ro, st, "score", "rps") for ro in READOUTS for st in STRATEGIES}
    return {"seed": seed, "arms": records, "paired": paired, "gate": gate, "hypotheses": hyp}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", default="42,43")
    a = p.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    out = {"scope": FULL_SCOPE, "prereg": "research/323; full study 900 steps, seeds 42 and 43, 3000 plan_indep val items", "seeds": {}}
    for s in seeds:
        out["seeds"][str(s)] = summarize_seed(a.root, s)
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({str(s): {k: out["seeds"][str(s)]["gate"][k] for k in ("pass", "all_complete", "no_nan", "loss_drops", "steps_ok", "peak_gb_max")} for s in seeds}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
