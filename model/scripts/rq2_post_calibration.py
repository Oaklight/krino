"""Post-hoc calibration stage under output-semantics contract v1.0.

Fits calibrators on a separate calibration split (IDs must be disjoint from the
test split) and evaluates them on the test split, per task:

* ``noul``: temperature scaling and binary affine (vector) scaling.
* ``choice``: temperature scaling only.  Per-option-index vector scaling is
  rejected here: option identities differ across items and the option order is
  permuted by the plan, so index-wise parameters are not permutation-equivariant
  or identifiable across items (choice is conditional on the presented set).
* ``score``: temperature scaling on level logits and proportional-odds
  cumulative-link recalibration on the model's cumulative level log-odds.

Outputs pre/post NLL, Brier, ECE (task-specific definition), reliability bins,
and RPS / expected-level MAE for score.  Never normalises across items.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from model.evaluation import output_semantics as osem


def _load(path: Path, plan: dict) -> list[dict]:
    preds = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in preds:
        r["texts"] = list(plan[r["id"]]["texts"])
    return preds


def _restrict(preds: list[dict], plan: dict) -> dict:
    """Plan map restricted to these prediction ids (for evaluate_predictions)."""
    return {
        r["id"]: {"texts": list(plan[r["id"]]["texts"]), "gold": r["gold"]}
        for r in preds
    }


def apply_noul_vector_affine(
    scores: list[float], a: float, b: float
) -> list[float]:
    """Vector affine for noul in ``["no", "yes"]`` canonical slot order.

    Returns logits whose softmax has p_yes = sigmoid(a * m + b) with
    m = scores[1] - scores[0].
    """
    return [0.0, a * (scores[1] - scores[0]) + b]


def calibrate_and_evaluate(
    cal_preds: list[dict], test_preds: list[dict], plan: dict
) -> dict:
    cal_ids = {r["id"] for r in cal_preds}
    test_ids = {r["id"] for r in test_preds}
    if cal_ids & test_ids:
        raise ValueError(
            f"calibration and test splits share {len(cal_ids & test_ids)} ids; refusing"
        )
    out = {"contract_version": osem.CONTRACT_VERSION, "per_task": {}}
    for task in ("noul", "choice", "score"):
        cal = [r for r in cal_preds if r["q_type"] == task]
        tst = [r for r in test_preds if r["q_type"] == task]
        if not cal or not tst:
            continue
        res = {}
        pre = osem.evaluate_predictions(tst, _restrict(tst, plan))["per_task"][task]
        res["pre"] = pre
        if task == "noul":
            # temperature on the two option logits (natural order ["no","yes"])
            logits = [r["scores"] for r in cal]
            ys = [int(r["gold"]) for r in cal]
            T = osem.fit_temperature(logits, ys)
            margins = [r["scores"][1] - r["scores"][0] for r in cal]
            a, b = osem.fit_binary_affine(margins, ys)
            for name, fn in (
                ("temperature", lambda z: [x / T for x in z]),
                (
                    "vector_affine",
                    lambda z: apply_noul_vector_affine(z, a, b),
                ),
            ):
                mod = [
                    dict(r, scores=fn(r["scores"]), scores_rev=fn(r["scores_rev"]))
                    for r in tst
                ]
                res[name] = {
                    "params": {"T": T} if name == "temperature" else {"a": a, "b": b},
                    "metrics": osem.evaluate_predictions(mod, _restrict(mod, plan))[
                        "per_task"
                    ][task],
                }
        elif task == "choice":
            logits = [r["scores"] for r in cal]
            gs = [int(r["gold"]) for r in cal]
            T = osem.fit_temperature(logits, gs)
            mod = [
                dict(
                    r,
                    scores=[x / T for x in r["scores"]],
                    scores_rev=[x / T for x in r["scores_rev"]],
                )
                for r in tst
            ]
            res["temperature"] = {
                "params": {"T": T},
                "metrics": osem.evaluate_predictions(mod, _restrict(mod, plan))[
                    "per_task"
                ][task],
            }
        else:
            cal_pl = [
                osem.level_distribution(
                    r["scores"], osem.parse_score_levels(plan[r["id"]]["texts"])
                )
                for r in cal
            ]
            cal_gold = [
                osem.parse_score_levels(plan[r["id"]]["texts"])[r["gold"]] for r in cal
            ]
            logits = [[math.log(max(p, 1e-12)) for p in pl] for pl in cal_pl]
            T = osem.fit_temperature(logits, cal_gold)
            ordp = osem.fit_ordinal_cumulative(cal_pl, cal_gold)

            # temperature on level logits: rescale option scores by 1/T then reorder
            def temp_fn(r):
                lv = osem.parse_score_levels(plan[r["id"]]["texts"])
                pl = osem.level_distribution(r["scores"], lv)
                return [math.log(max(p, 1e-12)) / T for p in pl]

            # store calibrated level distributions directly for metric evaluation
            for name in ("temperature", "ordinal_cumulative"):
                mod = []
                for r in tst:
                    lv = osem.parse_score_levels(plan[r["id"]]["texts"])
                    if name == "temperature":
                        pl = temp_fn(r)
                        pl_rev = [
                            math.log(max(p, 1e-12)) / T
                            for p in osem.level_distribution(r["scores_rev"], lv)
                        ]
                    else:
                        pl = osem.apply_ordinal_cumulative(
                            osem.level_distribution(r["scores"], lv), ordp
                        )
                        pl_rev = osem.apply_ordinal_cumulative(
                            osem.level_distribution(r["scores_rev"], lv), ordp
                        )
                    # evaluate_predictions expects option-index scores; convert level probs back to option logits
                    tok = []
                    for prob in pl:
                        tok.append(math.log(max(prob, 1e-12)))
                    tmap = {lv[j]: j for j in range(len(lv))}
                    scores = [tok[tmap[lvl]] for lvl in lv]
                    tokr = [math.log(max(prob, 1e-12)) for prob in pl_rev]
                    scores_rev = [tokr[tmap[lvl]] for lvl in lv]
                    mod.append(dict(r, scores=scores, scores_rev=scores_rev))
                res[name] = {
                    "params": {"T": T} if name == "temperature" else ordp,
                    "metrics": osem.evaluate_predictions(mod, _restrict(mod, plan))[
                        "per_task"
                    ][task],
                }
        out["per_task"][task] = res
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal-plan", type=Path, required=True)
    p.add_argument("--test-plan", type=Path, required=True)
    p.add_argument("--cal-predictions", type=Path, required=True)
    p.add_argument("--test-predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    # plan maps: eval plan rows are keyed by item id -> texts/gold as used in predictions
    cal_plan = _plan_map(a.cal_plan, a.cal_predictions)
    test_plan = _plan_map(a.test_plan, a.test_predictions)
    union = {**cal_plan, **test_plan}
    out = calibrate_and_evaluate(
        _load(a.cal_predictions, cal_plan), _load(a.test_predictions, test_plan), union
    )
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({t: list(v) for t, v in out["per_task"].items()}, indent=1))
    return 0


def _plan_map(plan_path: Path, pred_path: Path) -> dict:
    from model.scripts.rq2_semantics_audit import plan_items

    raw_items, _ = plan_items(plan_path)
    items = {it["id"]: it for it in raw_items}
    ids = {
        json.loads(line)["id"]
        for line in pred_path.read_text().splitlines()
        if line.strip()
    }
    return {i: items[i] for i in ids}


if __name__ == "__main__":
    raise SystemExit(main())
