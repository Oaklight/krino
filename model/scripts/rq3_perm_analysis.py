"""Analysis of the RQ3 permutation-augmentation vs control experiment (seed 45).

Reads the 8 run dirs (train/eval summary + per-item predictions) and their
multi-order/cross-K re-evaluations, and reports per-arm metrics plus paired
control vs aug6 effects (item-bootstrap CIs). V2-derived exploratory only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from model.scripts.rq3_orders_k_paired import arm_items, paired, paired_ck
from model.scripts.rq2_learning_summary import rps

ARMS = [("marker_causal", "joint"), ("marker_causal", "lora"), ("panel2", "joint"), ("panel2", "lora")]
CONDS = ("control", "aug6")


def tag(cond, ro, st):
    return f"{cond}_{ro}_{st}_s45"


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    for l in path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["id"]] = r
    return out


def per_item(preds: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for i, r in preds.items():
        sc = r["scores"]
        pred = int(np.argmax(sc))
        revpred = int(np.argmax(r["scores_rev"]))
        out[i] = {"q_type": r["q_type"], "correct": float(pred == r["gold"]), "rps": rps(sc, r["gold"]),
                  "flip": float(pred != revpred)}
    return out


def boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    b = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def delta(x: dict, y: dict, ids: list[str], key: str, scale: float = 1.0) -> dict:
    d = np.array([x[i][key] for i in ids], dtype=float) - np.array([y[i][key] for i in ids], dtype=float)
    d = d * scale
    return {"n": len(ids), "delta": float(d.mean()), "ci95": boot_ci(d), "n_pos_items": int((d > 0).sum()), "n_neg_items": int((d < 0).sum())}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=45)
    a = p.parse_args()
    out = {"schema": "krino.rq3_perm_analysis/v1", "scope": "V2-derived exploratory; not calibrated; seed " + str(a.seed), "arms": {}, "paired": []}
    pi = {}
    items = {}
    for ro, st in ARMS:
        for cond in CONDS:
            t = f"{cond}_{ro}_{st}_s{a.seed}"
            d = a.runs_root / t
            s = json.loads((d / "eval/summary.json").read_text())
            preds = load_preds(d / "eval/predictions.jsonl")
            pi[t] = per_item(preds)
            items[t] = arm_items(a.eval_root / t)
            ids = sorted(pi[t])
            pt = s["per_task"]
            out["arms"][t] = {
                "cond": cond, "readout": ro, "strategy": st, "seed": s.get("seed"), "steps": s.get("steps"),
                "n_perm": None,
                "pooled_acc": float(np.mean([pi[t][i]["correct"] for i in ids])),
                "choice_acc": pt["choice"]["acc"], "choice_flip": pt["choice"]["flip_canon_vs_rev"],
                "choice_ece": pt["choice"]["ece_top1"], "noul_acc": pt["noul"]["acc"], "noul_ece": pt["noul"]["ece_bernoulli"],
                "score_rps": pt["score"]["rps"], "score_level_mae": pt["score"]["level_mae"],
                "score_top1_secondary": pt["score"]["top1_level_acc_secondary"],
                "order_acc_mean": float(np.mean([items[t]["items"][i]["order_acc_mean"] for i in items[t]["items"] if not items[t]["items"][i]["q_type"] == "x"])),
                "order_tv_mean": float(np.mean([items[t]["items"][i]["order_tv_mean"] for i in items[t]["items"]])),
                "order_agreement": float(np.mean([items[t]["items"][i]["order_agreement"] for i in items[t]["items"]])),
                "n_items": len(ids),
            }
            for k_sub in ("2", "3", "4"):
                tv_v, acc_v, full_v = [], [], []
                for i, ck in items[t]["cross_k"].items():
                    if k_sub in ck:
                        tv_v.append(ck[k_sub]["tv"]); acc_v.append(ck[k_sub]["acc_subset"]); full_v.append(ck[k_sub]["acc_full_restricted"])
                out["arms"][t][f"cross_k_{k_sub}_tv"] = float(np.mean(tv_v))
                out["arms"][t][f"cross_k_{k_sub}_acc_subset"] = float(np.mean(acc_v))
                out["arms"][t][f"cross_k_{k_sub}_acc_full_restricted"] = float(np.mean(full_v))
    for ro, st in ARMS:
        tc, ta = f"control_{ro}_{st}_s{a.seed}", f"aug6_{ro}_{st}_s{a.seed}"
        ids = sorted(set(pi[tc]) & set(pi[ta]))
        for key, scale in (("correct", 100.0), ("rps", 1.0), ("flip", 100.0)):
            out["paired"].append({"readout": ro, "strategy": st, "metric": key, **delta(pi[ta], pi[tc], ids, key, scale)})
        ids2 = sorted(set(items[tc]["items"]) & set(items[ta]["items"]))
        for key in ("order_acc_mean", "order_tv_mean", "order_agreement", "canonical_acc"):
            out["paired"].append({"readout": ro, "strategy": st, "metric": key, **paired(items[ta], items[tc], ids2, key, 100.0 if "acc" in key or "agreement" in key else 1.0)})
        for k_sub in ("2", "3", "4"):
            for key in ("tv", "acc_subset"):
                out["paired"].append({"readout": ro, "strategy": st, "metric": f"cross_k_{key}", "k_sub": k_sub, **paired_ck(items[ta], items[tc], ids2, k_sub, key)})
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"arms": len(out["arms"]), "paired": len(out["paired"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

