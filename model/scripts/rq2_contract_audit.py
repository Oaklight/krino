#!/usr/bin/env python3
"""Audit pilot RQ2 learning-strategy predictions against krino.output_semantics/1.0.

Reads the peer pilot's ``predictions.jsonl`` files and the eval plan, then
reports task-specific contract metrics (noul Bernoulli, choice categorical,
score ordinal by parsed ``Level N``), order invariance, risk-coverage and the
legacy index-based numbers side by side.  Calibration is NOT fitted here: the
pilot has no separate leakage-free calibration split.  Output is an audit
artifact, not retrofitted calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from model.scripts import output_semantics_reference as sem


def legacy_softmax(v: list[float]) -> list[float]:
    m = max(v)
    ex = [math.exp(x - m) for x in v]
    t = sum(ex)
    return [e / t for e in ex]


def legacy_rps(scores: list[float], gold: int) -> float:
    k = len(scores)
    if k < 2:
        return 0.0
    probs = legacy_softmax(scores)
    total = 0.0
    cum = 0.0
    for i in range(k - 1):
        cum += probs[i]
        total += (cum - (1.0 if i >= gold else 0.0)) ** 2
    return total / (k - 1)


def legacy_ece(pairs: list[tuple[float, int]], bins: int = 10) -> float:
    total = 0.0
    n = len(pairs)
    for b in range(bins):
        cell = [(c, o) for c, o in pairs if min(bins - 1, int(c * bins)) == b]
        if cell:
            total += len(cell) / n * abs(
                sum(c for c, _ in cell) / len(cell) - sum(o for _, o in cell) / len(cell)
            )
    return total


def legacy_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Replicate ``rq2_learning_study._task_metrics`` on mixed or score rows."""
    n = len(recs)
    correct = 0
    nll = 0.0
    pairs = []
    rps_i = []
    mae_i = []
    flip = 0
    for r in recs:
        p = legacy_softmax(r["scores"])
        pr = legacy_softmax(r["scores_rev"])
        pred = max(range(r["k"]), key=lambda i: r["scores"][i])
        pred_rev = max(range(r["k"]), key=lambda i: r["scores_rev"][i])
        c = int(pred == r["gold"])
        correct += c
        flip += int(pred != pred_rev)
        nll += -0.5 * (
            math.log(max(p[r["gold"]], 1e-12)) + math.log(max(pr[r["gold"]], 1e-12))
        )
        pairs.append((max(p), c))
        if r["q_type"] == "score":
            rps_i.append(legacy_rps(r["scores"], r["gold"]))
            exp_level = sum(i * x for i, x in enumerate(p))
            mae_i.append(abs(exp_level - r["gold"]))
    out = {
        "n": n,
        "acc": correct / n,
        "flip_canon_vs_rev": flip / n,
        "nll_order_avg": nll / n,
        "ece": legacy_ece(pairs),
    }
    if all(r["q_type"] == "score" for r in recs):
        out["rps_index"] = sum(rps_i) / n
        out["level_mae_index"] = sum(mae_i) / n
    return out


def item_facts(plan_path: Path, eval_ids: set[str], noul_polarity: dict[str, Any] | None = None) -> dict[str, Any]:
    from model.scripts.train_panel2_lora import build_rows

    raw = plan_path.read_bytes()
    rows, split_field, masked = build_rows(raw, noul_gold="role")
    by_id = {r.row_id: r for r in rows}
    sel = [by_id[i] for i in eval_ids if i in by_id]
    missing = sorted(eval_ids - set(by_id))
    score_levels = Counter()
    score_rubrics = defaultdict(set)
    dup_option_items = []
    score_items = 0
    gold_pos_ne_level = 0
    for r in sel:
        if len(set(r.texts)) != len(r.texts):
            dup_option_items.append(r.row_id)
        if r.q_type == "score":
            score_items += 1
            lv = [sem.parse_score_level(t) for t in r.texts]
            score_levels[len(lv)] += 1
            score_rubrics[r.source].add(tuple(sorted(r.texts)))
            if lv[int(r.gold)] != int(r.gold):
                gold_pos_ne_level += 1
    return {
        "plan_sha256": hashlib.sha256(raw).hexdigest(),
        "split_field": split_field,
        "n_rows": len(rows),
        "masked_rows": masked,
        "n_eval": len(sel),
        "missing_eval_ids": missing,
        "q_type_counts": dict(Counter(r.q_type for r in sel)),
        "k_by_q_type": {t: sorted({len(r.texts) for r in sel if r.q_type == t}) for t in ("choice", "noul", "score")},
        "duplicate_option_text_items": dup_option_items,
        "score_level_counts": dict(score_levels),
        "score_distinct_rubric_sets_by_source": {s: len(v) for s, v in score_rubrics.items()},
        "score_gold_position_ne_level": gold_pos_ne_level,
        "score_items": score_items,
        "noul_polarity_check": noul_polarity,
    }


def noul_polarity_check(plan_path: Path) -> dict[str, Any]:
    raw = plan_path.read_bytes()
    byrow: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in raw.splitlines():
        if line.strip():
            x = json.loads(line)
            byrow[x["row_id"]].append(x)
    single = multi = disagree = no_pol = 0
    for xs in byrow.values():
        if xs[0]["q_type"] != "noul":
            continue
        if len(xs) == 1:
            single += 1
            x = xs[0]
            if x.get("polarity") is None:
                no_pol += 1
            elif (x.get("label") == 1) != (x.get("polarity") == "true"):
                disagree += 1
        else:
            multi += 1
            for x in xs:
                if x.get("polarity") in ("true", "false") and x.get("label") is not None:
                    if (x["label"] == 1) != (x["polarity"] == "true"):
                        disagree += 1
    return {
        "single_record_rows": single,
        "multi_record_rows": multi,
        "single_without_polarity": no_pol,
        "label_vs_polarity_disagreements": disagree,
    }


def evaluate_arm(recs: list[dict[str, Any]], by_id: dict[str, Any]) -> dict[str, Any]:
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        tasks[r["q_type"]].append(r)

    out: dict[str, Any] = {"n": len(recs), "tasks": {}, "order_invariance": {}, "risk_coverage": {}}

    # noul
    noul = tasks.get("noul", [])
    if noul:
        p_yes, labels, rev_yes = [], [], []
        for r in noul:
            it = by_id[r["id"]]
            p_yes.append(sem.task_probabilities("noul", r["scores"], it.texts)["p_yes"])
            rev_yes.append(sem.task_probabilities("noul", r["scores_rev"], it.texts)["p_yes"])
            labels.append(int(r["gold"]))
        m_c = sem.noul_metrics(p_yes, labels)
        m_r = sem.noul_metrics(rev_yes, labels)
        m_c["order_avg"] = {k: 0.5 * (m_c[k] + m_r[k]) for k in ("acc", "nll", "brier", "ece_prob")}
        out["tasks"]["noul"] = m_c
        out["order_invariance"]["noul"] = sem.order_invariance(
            "noul", [{"p_yes": p} for p in p_yes], [{"p_yes": p} for p in rev_yes]
        )
        out["risk_coverage"]["noul"] = sem.risk_coverage(
            [max(p, 1 - p) for p in p_yes],
            [int((p >= 0.5) != (y == 1)) for p, y in zip(p_yes, labels)],
        )

    # choice (exclude duplicate option-text rows from the main metric)
    choice = tasks.get("choice", [])
    if choice:
        probs, golds, rev_probs, conf, err, dup = [], [], [], [], [], []
        for r in choice:
            it = by_id[r["id"]]
            p = sem.task_probabilities("choice", r["scores"], it.texts)["probs"]
            pr = sem.task_probabilities("choice", r["scores_rev"], it.texts)["probs"]
            if len(set(it.texts)) != len(it.texts):
                dup.append(r["id"])
                continue
            probs.append(p)
            rev_probs.append(pr)
            golds.append(int(r["gold"]))
            conf.append(float(np.max(p)))
            err.append(int(int(np.argmax(p)) != int(r["gold"])))
        m_c = sem.choice_metrics(probs, golds)
        m_r = sem.choice_metrics(rev_probs, golds)
        m_c["order_avg"] = {k: 0.5 * (m_c[k] + m_r[k]) for k in ("acc", "nll", "brier_multiclass", "ece_top1")}
        out["tasks"]["choice"] = m_c
        out["tasks"]["choice"]["excluded_duplicate_option_items"] = dup
        out["order_invariance"]["choice"] = sem.order_invariance(
            "choice", [{"probs": p} for p in probs], [{"probs": p} for p in rev_probs]
        )
        out["risk_coverage"]["choice"] = sem.risk_coverage(conf, err)

    # score
    score = tasks.get("score", [])
    if score:
        by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
        canon_c, rev_c = [], []
        conf, err, mae_loss = [], [], []
        for r in score:
            it = by_id[r["id"]]
            pr = sem.task_probabilities("score", r["scores"], it.texts)
            prr = sem.task_probabilities("score", r["scores_rev"], it.texts)
            levels = [sem.parse_score_level(t) for t in it.texts]
            gold_level = levels[int(r["gold"])]
            canon_c.append({"probs_by_level": pr["probs_by_level"], "levels": pr["levels"], "gold_level": gold_level})
            rev_c.append({"probs_by_level": prr["probs_by_level"], "levels": prr["levels"], "gold_level": gold_level})
            by_level[len(levels)].append((pr, gold_level))
            p = pr["probs_by_level"]
            pred = int(np.argmax(p))
            conf.append(float(np.max(p)))
            err.append(int(pred != gold_level))
            e = float(np.dot(np.arange(p.size), p))
            mae_loss.append(abs(e - gold_level))
        m_c = sem.score_metrics(
            [c["probs_by_level"] for c in canon_c],
            [c["levels"].tolist() for c in canon_c],
            [c["gold_level"] for c in canon_c],
        )
        m_r = sem.score_metrics(
            [c["probs_by_level"] for c in rev_c],
            [c["levels"].tolist() for c in rev_c],
            [c["gold_level"] for c in rev_c],
        )
        m_c["order_avg"] = {
            k: 0.5 * (m_c[k] + m_r[k])
            for k in ("acc", "nll", "brier_multiclass", "rps", "expected_level_mae",
                      "expected_level_mse", "top1_ece", "ordinal_ece_threshold_avg")
        }
        out["tasks"]["score"] = m_c
        out["tasks"]["score"]["by_level_count"] = {
            str(L): sem.score_metrics(
                [p["probs_by_level"] for p, _ in xs],
                [[0, 1, 2, 3, 4, 5][:L] for _ in xs],
                [g for _, g in xs],
            )
            for L, xs in sorted(by_level.items())
        }
        out["order_invariance"]["score"] = sem.order_invariance(
            "score",
            [{"probs_by_level": c["probs_by_level"], "levels": c["levels"]} for c in canon_c],
            [{"probs_by_level": c["probs_by_level"], "levels": c["levels"]} for c in rev_c],
        )
        out["risk_coverage"]["score"] = {
            "label_risk": sem.risk_coverage(conf, err),
            "expected_level_mae_risk": sem.risk_coverage(conf, mae_loss),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--pred", action="append", required=True, help="label=path/to/predictions.jsonl")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    preds = {}
    for spec in args.pred:
        label, path = spec.split("=", 1)
        preds[label] = Path(path)

    from model.scripts.train_panel2_lora import build_rows

    rows, _, _ = build_rows(args.plan.read_bytes(), noul_gold="role")
    by_id = {r.row_id: r for r in rows}
    first = json.loads(preds[next(iter(preds))].open().readline())
    eval_ids = {first["id"]}
    # collect all ids from first arm
    keys = list(preds)
    recs_by_arm: dict[str, list[dict[str, Any]]] = {}
    for k in keys:
        recs = [json.loads(line) for line in preds[k].read_text().splitlines() if line.strip()]
        recs_by_arm[k] = recs
    eval_ids = {r["id"] for r in recs_by_arm[keys[0]]}
    if any({r["id"] for r in rs} != eval_ids for rs in recs_by_arm.values()):
        raise SystemExit("prediction arms do not share the same item ids")

    facts = item_facts(args.plan, eval_ids, noul_polarity_check(args.plan))
    result: dict[str, Any] = {
        "schema": "krino.rq2.contract_audit/1",
        "contract": sem.CONTRACT_VERSION,
        "calibration": {
            "status": "not_performed",
            "reason": "pilot has no separate leakage-free calibration split; metrics are raw model output",
        },
        "sample_facts": facts,
        "arms": {},
    }
    for k, recs in recs_by_arm.items():
        path = preds[k]
        raw = path.read_bytes()
        summary_path = path.parent / "summary.json"
        legacy_all = legacy_metrics(recs)
        legacy_score = legacy_metrics([r for r in recs if r["q_type"] == "score"])
        contract = evaluate_arm(recs, by_id)
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
        entry = {
            "predictions_sha256": hashlib.sha256(raw).hexdigest(),
            "contract_metrics": contract["tasks"],
            "order_invariance": contract["order_invariance"],
            "risk_coverage": contract["risk_coverage"],
            "legacy_index": {
                "all_mixed": legacy_all,
                "score": legacy_score,
            },
            "discrepancy": {
                "score_rps_index_minus_ordinal": legacy_score["rps_index"]
                - contract["tasks"]["score"]["rps"],
                "score_level_mae_index_minus_ordinal": legacy_score["level_mae_index"]
                - contract["tasks"]["score"]["expected_level_mae"],
            },
            "pilot_summary": summary,
        }
        result["arms"][k] = entry
    result["contract_requirements_not_covered_by_pilot"] = [
        "separate leakage-free calibration split (fit temperature vs ordinal/vector alternatives)",
        "calibration reliability curves on held-out eval after fitting",
        "cross-K / candidate-set invariance (choice only)",
        "abstention risk-coverage on calibrated probabilities with principled thresholds",
        "task-specific calibration comparison and paired confidence intervals",
        "leakage-clean eval sample (pilot slice includes one near-duplicate train row and one duplicate-option row)",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
