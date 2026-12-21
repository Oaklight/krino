"""Gated post-hoc calibration stage under output-semantics contract v1.0.

This stage is split into isolated fit and apply/evaluate functions:

``fit_calibrators(cal_predictions, cal_bundle, gate_report=...)``
    Refuses unless the fail-closed calibration-split gate passed (manifest
    ``leakage_gate == "PASS"``, calibration split labels, digest match, no
    overlap/near-duplicate with train/model-selection/eval/test).  Fits only on
    the gate-eligible calibration ids; duplicate-option rows are excluded and
    listed.  Parameters are fit per task, and for score per level-count scale:

    * noul (independent Bernoulli): temperature on ``[z_no, z_yes]`` and
      binary affine ``p_yes = sigmoid(a * (z_yes - z_no) + b)``;
    * choice (categorical over the presented set): temperature only.  Per
      option-index vector scaling is rejected because option identities differ
      across items and the plan permutes option order;
    * score (ordinal level distribution): temperature on level logits and
      proportional-odds cumulative-link recalibration, each fitted separately
      per level count L.  Scales below ``min_score_scale_items`` are recorded
      as not fitted, never pooled across scales.

``apply_calibrators(artifact, eval_predictions, eval_bundle)``
    Applies only stored parameters.  Refuses a tampered artifact digest, an
    artifact whose gate did not pass, an eval split sharing source bytes or
    fit ids with the calibration split, or an eval score scale without fitted
    parameters.  It never calls a fitting function and never sees eval labels
    for parameter estimation.

``evaluate_calibrated(artifact, applied, eval_predictions, eval_bundle)``
    Computes contract metrics for raw and calibrated probabilities on the held
    out eval split, with excluded duplicate-option rows reported explicitly.

Calibration metrics are reported only after a passed gate; the existing V2
splits fail the gate (quarantined / split labels not calibration / manifests
lack ``leakage_gate: PASS``) and post-calibration is reported as not performed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from model.evaluation import output_semantics as osem
from model.scripts import rq2_calibration_gate as gate

ARTIFACT_SCHEMA = "krino.calibration_artifact/1"
APPLIED_SCHEMA = "krino.calibration_applied/1"
EVAL_SCHEMA = "krino.calibration_eval/1"
TASK_METHODS: dict[str, tuple[str, ...]] = {
    "noul": ("temperature", "binary_affine"),
    "choice": ("temperature",),
    "score": ("temperature", "ordinal_cumulative"),
}


class CalibrationIsolationError(ValueError):
    """Raised when fit/apply isolation or artifact integrity fails closed."""


def apply_noul_vector_affine(
    scores: Sequence[float], a: float, b: float
) -> list[float]:
    """Noul binary affine in natural ``["no", "yes"]`` logit order.

    Returns logits whose softmax has ``p_yes = sigmoid(a * m + b)`` with
    ``m = scores[1] - scores[0]`` (single margin factor, not doubled).
    """
    m = float(scores[1]) - float(scores[0])
    return [0.0, a * m + b]


def _param_entry(
    task: str, method: str, params: Mapping[str, Any], scale: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"task": task, "method": method, "params": dict(params)}
    if scale is not None:
        payload["scale"] = int(scale)
    return {
        "params": dict(params),
        "params_sha256": gate.sha256_bytes(gate.canonical_json(payload).encode("utf-8")),
    }


def _artifact_digest(artifact: Mapping[str, Any]) -> str:
    body = {k: v for k, v in artifact.items() if k != "artifact_sha256"}
    return gate.sha256_bytes(gate.canonical_json(body).encode("utf-8"))


def seal_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    artifact["artifact_sha256"] = _artifact_digest(artifact)
    return artifact


def verify_artifact(artifact: Mapping[str, Any]) -> None:
    if not isinstance(artifact, Mapping):
        raise CalibrationIsolationError("calibration artifact missing")
    if artifact.get("schema") != ARTIFACT_SCHEMA:
        raise CalibrationIsolationError(
            f"unexpected artifact schema {artifact.get('schema')!r}"
        )
    if artifact.get("contract_version") != osem.CONTRACT_VERSION:
        raise CalibrationIsolationError(
            f"artifact contract {artifact.get('contract_version')!r} != {osem.CONTRACT_VERSION!r}"
        )
    recorded = artifact.get("artifact_sha256")
    if recorded != _artifact_digest(artifact):
        raise CalibrationIsolationError("calibration artifact digest mismatch (tampered)")
    sealed = artifact.get("sealed_against") or {}
    if sealed.get("gate_passed") is not True or sealed.get("gate_status") != "PASS":
        raise CalibrationIsolationError("artifact is not sealed against a passed gate")


def _check_prediction_record(
    pred: Mapping[str, Any], item: Mapping[str, Any], role: str
) -> None:
    rid = str(pred.get("id"))
    if pred.get("q_type") != item.get("q_type"):
        raise CalibrationIsolationError(
            f"{role}:{rid} q_type mismatch ({pred.get('q_type')!r} vs {item.get('q_type')!r})"
        )
    try:
        gold = int(pred["gold"])
        item_gold = int(item["gold"])
    except Exception as exc:  # noqa: BLE001
        raise CalibrationIsolationError(f"{role}:{rid} missing/invalid gold") from exc
    if gold != item_gold:
        raise CalibrationIsolationError(
            f"{role}:{rid} prediction gold {gold} != plan gold {item_gold}"
        )
    texts = list(item["texts"])
    for key in ("scores", "scores_rev"):
        if key not in pred or not isinstance(pred[key], (list, tuple)):
            raise CalibrationIsolationError(f"{role}:{rid} lacks {key}")
        if len(pred[key]) != len(texts):
            raise CalibrationIsolationError(
                f"{role}:{rid} {key} length {len(pred[key])} != options {len(texts)}"
            )
    if item["q_type"] == "noul":
        if texts != ["no", "yes"] or gold not in (0, 1):
            raise CalibrationIsolationError(f"{role}:{rid} invalid noul item/gold")
    elif item["q_type"] == "choice":
        if not (0 <= gold < len(texts)):
            raise CalibrationIsolationError(f"{role}:{rid} choice gold out of range")
    elif item["q_type"] == "score":
        levels = osem.parse_score_levels(texts)
        if len(levels) != len(texts) or not (0 <= gold < len(texts)):
            raise CalibrationIsolationError(f"{role}:{rid} invalid score rubric/gold")
    else:
        raise CalibrationIsolationError(f"{role}:{rid} unknown q_type {item['q_type']!r}")


def _unique_items(bundle: Mapping[str, Any], role: str) -> dict[str, dict[str, Any]]:
    items = bundle.get("items")
    if not isinstance(items, list):
        raise CalibrationIsolationError(f"{role}: bundle lacks items")
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        rid = str(item.get("id"))
        if rid in out:
            raise CalibrationIsolationError(f"{role}: duplicate item id {rid!r}")
        out[rid] = item
    return out


def fit_calibrators(
    cal_predictions: Sequence[Mapping[str, Any]],
    cal_bundle: Mapping[str, Any],
    *,
    gate_report: Mapping[str, Any],
    min_score_scale_items: int = 1,
) -> dict[str, Any]:
    """Fit task-specific calibrators on gate-approved calibration rows only."""
    gate.assert_gate_passed(gate_report)
    cal_source = (cal_bundle.get("source") or {}).get("sha256")
    if cal_source != gate_report["calibration"].get("source_sha256"):
        raise CalibrationIsolationError(
            "calibration bundle source sha does not match the passed gate report"
        )
    items = _unique_items(cal_bundle, "calibration")
    actual_split_sha = gate.split_digest(list(items.values()))
    if actual_split_sha != gate_report["calibration"].get("split_sha256"):
        raise CalibrationIsolationError(
            "calibration split content digest does not match the passed gate report"
        )
    eligible_ids = set(map(str, gate_report["calibration"]["eligible_ids"]))
    dup_excluded = set(
        map(str, gate_report["calibration"].get("excluded_duplicate_option_ids", []))
    )
    if not eligible_ids:
        raise CalibrationIsolationError("gate report has no fit-eligible ids")
    if not eligible_ids <= set(items):
        raise CalibrationIsolationError("gate eligible ids are not in calibration bundle")
    if dup_excluded & eligible_ids:
        raise CalibrationIsolationError("gate excluded duplicate ids overlap eligible ids")

    preds_by_id: dict[str, Mapping[str, Any]] = {}
    for pred in cal_predictions:
        rid = str(pred.get("id"))
        if rid in preds_by_id:
            raise CalibrationIsolationError(f"duplicate calibration prediction id {rid!r}")
        preds_by_id[rid] = pred
    unknown = set(preds_by_id) - set(items)
    if unknown:
        raise CalibrationIsolationError(
            f"calibration predictions include ids outside the calibration bundle: {sorted(unknown)[:5]}"
        )
    missing = eligible_ids - set(preds_by_id)
    if missing:
        raise CalibrationIsolationError(
            f"calibration split is missing predictions for {len(missing)} eligible ids: {sorted(missing)[:5]}"
        )
    for rid in sorted(eligible_ids):
        _check_prediction_record(preds_by_id[rid], items[rid], "calibration")
    # Duplicate-option rows never enter a fit, even if predictions include them.
    ignored_duplicates = sorted(set(preds_by_id) & dup_excluded)
    fit_preds = [preds_by_id[rid] for rid in sorted(eligible_ids)]

    noul_preds = [p for p in fit_preds if items[str(p["id"])]["q_type"] == "noul"]
    choice_preds = [p for p in fit_preds if items[str(p["id"])]["q_type"] == "choice"]
    score_preds = [p for p in fit_preds if items[str(p["id"])]["q_type"] == "score"]

    tasks: dict[str, Any] = {}

    # Noul: Bernoulli P(true) on natural ["no", "yes"] logits.
    noul_cal: dict[str, Any] = {}
    if noul_preds:
        logits = [[float(x) for x in p["scores"]] for p in noul_preds]
        ys = [int(items[str(p["id"])]["gold"]) for p in noul_preds]
        T = osem.fit_temperature(logits, ys)
        margins = [z[1] - z[0] for z in logits]
        a, b = osem.fit_binary_affine(margins, ys)
        noul_cal["temperature"] = _param_entry("noul", "temperature", {"T": float(T)})
        noul_cal["binary_affine"] = _param_entry(
            "noul", "binary_affine", {"a": float(a), "b": float(b)}
        )
    tasks["noul"] = {"n": len(noul_preds), "calibrators": noul_cal}

    # Choice: categorical over the presented set; temperature only.
    choice_cal: dict[str, Any] = {}
    if choice_preds:
        logits = [[float(x) for x in p["scores"]] for p in choice_preds]
        gs = [int(items[str(p["id"])]["gold"]) for p in choice_preds]
        T = osem.fit_temperature(logits, gs)
        choice_cal["temperature"] = _param_entry("choice", "temperature", {"T": float(T)})
    tasks["choice"] = {"n": len(choice_preds), "calibrators": choice_cal}

    # Score: ordinal level distribution fitted per rubric level count L.
    score_scales: dict[str, list[Mapping[str, Any]]] = {}
    for p in score_preds:
        item = items[str(p["id"])]
        L = len(osem.parse_score_levels(item["texts"]))
        score_scales.setdefault(str(L), []).append(p)
    score_by_scale: dict[str, Any] = {}
    score_not_fitted: dict[str, Any] = {}
    for L_str in sorted(score_scales, key=int):
        L = int(L_str)
        rows = score_scales[L_str]
        if len(rows) < max(1, int(min_score_scale_items)):
            score_not_fitted[L_str] = {
                "n": len(rows),
                "reason": "n_below_min_score_scale_items",
                "min_required": int(min_score_scale_items),
            }
            continue
        level_logits: list[list[float]] = []
        gold_levels: list[int] = []
        probs_by_level: list[list[float]] = []
        for p in rows:
            item = items[str(p["id"])]
            lv = osem.parse_score_levels(item["texts"])
            scores = [float(x) for x in p["scores"]]
            pos_of_level = {level: idx for idx, level in enumerate(lv)}
            level_logits.append([scores[pos_of_level[level]] for level in range(L)])
            gold_levels.append(int(lv[int(item["gold"])]))
            probs_by_level.append(
                [float(x) for x in osem.level_distribution(scores, lv)]
            )
        T = osem.fit_temperature(level_logits, gold_levels)
        ordp = osem.fit_ordinal_cumulative(probs_by_level, gold_levels)
        score_by_scale[L_str] = {
            "n": len(rows),
            "level_count": L,
            "calibrators": {
                "temperature": _param_entry("score", "temperature", {"T": float(T)}, L),
                "ordinal_cumulative": _param_entry(
                    "score", "ordinal_cumulative", dict(ordp), L
                ),
            },
        }
    tasks["score"] = {
        "n": len(score_preds),
        "by_level_count": score_by_scale,
        "not_fitted": score_not_fitted,
    }

    artifact: dict[str, Any] = {
        "schema": ARTIFACT_SCHEMA,
        "contract_version": osem.CONTRACT_VERSION,
        "sealed_against": {
            "gate_schema": gate_report.get("schema"),
            "gate_status": gate_report.get("status"),
            "gate_passed": gate_report.get("passed") is True,
            "gate_report_sha256": gate_report.get("report_sha256"),
            "calibration_source_sha256": cal_source,
            "calibration_split_sha256": actual_split_sha,
            "calibration_name": cal_bundle.get("name"),
            "manifest_leakage_gate": gate_report["calibration"].get(
                "manifest_leakage_gate"
            ),
        },
        "fit_ids": sorted(eligible_ids),
        "fit_ids_sha256": gate.sha256_bytes(
            gate.canonical_json(sorted(eligible_ids)).encode("utf-8")
        ),
        "ignored_excluded_duplicate_ids": ignored_duplicates,
        "masked_answerable_false": int(
            gate_report["calibration"].get("masked_answerable_false", 0)
        ),
        "n_fit_items": len(eligible_ids),
        "min_score_scale_items": int(min_score_scale_items),
        "tasks": tasks,
    }
    return seal_artifact(artifact)


def _apply_record(
    task: str,
    method: str,
    params: Mapping[str, Any],
    pred: Mapping[str, Any],
    item: Mapping[str, Any],
) -> dict[str, Any]:
    if method == "temperature":
        T = float(params["T"])
        if T <= 0 or not math.isfinite(T):
            raise CalibrationIsolationError(f"invalid temperature {T!r}")
        return dict(
            pred,
            scores=[float(x) / T for x in pred["scores"]],
            scores_rev=[float(x) / T for x in pred["scores_rev"]],
        )
    if task == "noul" and method == "binary_affine":
        a, b = float(params["a"]), float(params["b"])
        return dict(
            pred,
            scores=apply_noul_vector_affine(pred["scores"], a, b),
            scores_rev=apply_noul_vector_affine(pred["scores_rev"], a, b),
        )
    if task == "score" and method == "ordinal_cumulative":
        lv = osem.parse_score_levels(item["texts"])
        out_scores: dict[str, list[float]] = {}
        for key in ("scores", "scores_rev"):
            probs = osem.level_distribution(pred[key], lv)
            cal = osem.apply_ordinal_cumulative(probs, params)
            if len(cal) != len(lv) or abs(sum(cal) - 1.0) > 1e-6 or min(cal) < 0.0:
                raise CalibrationIsolationError("ordinal calibrator returned invalid distribution")
            out_scores[key] = [math.log(max(float(cal[level]), 1e-12)) for level in lv]
        return dict(pred, scores=out_scores["scores"], scores_rev=out_scores["scores_rev"])
    raise CalibrationIsolationError(
        f"unsupported calibrator {method!r} for task {task!r}"
    )


def apply_calibrators(
    artifact: Mapping[str, Any],
    eval_predictions: Sequence[Mapping[str, Any]],
    eval_bundle: Mapping[str, Any],
    *,
    exclude_duplicate_option_texts: bool = True,
) -> dict[str, Any]:
    """Apply stored calibrator parameters to held-out eval predictions.

    Never calls any fitting routine.  Checks artifact integrity, source-sha
    difference from calibration, zero fit-id overlap, exact bundle alignment,
    and that every eval score scale has fitted parameters (unfitted/unseen
    scales fail closed).
    """
    verify_artifact(artifact)
    sealed = artifact["sealed_against"]
    eval_source = (eval_bundle.get("source") or {}).get("sha256")
    if not isinstance(eval_source, str) or len(eval_source) != 64:
        raise CalibrationIsolationError("eval bundle source sha256 missing or malformed")
    items = _unique_items(eval_bundle, "eval")
    eval_split_sha = gate.split_digest(list(items.values()))
    if eval_split_sha == sealed.get("calibration_split_sha256"):
        raise CalibrationIsolationError(
            "eval split content is identical to the calibration split; refusing to apply"
        )
    preds_by_id: dict[str, Mapping[str, Any]] = {}
    for pred in eval_predictions:
        rid = str(pred.get("id"))
        if rid in preds_by_id:
            raise CalibrationIsolationError(f"duplicate eval prediction id {rid!r}")
        preds_by_id[rid] = pred
    if set(preds_by_id) != set(items):
        raise CalibrationIsolationError(
            "eval predictions and eval bundle ids differ "
            f"(missing {len(set(items) - set(preds_by_id))}, extra {len(set(preds_by_id) - set(items))})"
        )
    overlap = set(preds_by_id) & set(artifact["fit_ids"])
    if overlap:
        raise CalibrationIsolationError(
            f"eval predictions overlap calibration fit ids ({len(overlap)}), e.g. {sorted(overlap)[:5]}"
        )
    for rid in sorted(items):
        _check_prediction_record(preds_by_id[rid], items[rid], "eval")
    dup_ids = sorted(
        rid for rid, item in items.items() if len(set(item["texts"])) != len(item["texts"])
    )
    excluded = set(dup_ids) if exclude_duplicate_option_texts else set()
    primary_ids = [rid for rid in sorted(items) if rid not in excluded]

    applied_tasks: dict[str, Any] = {}
    for task in ("noul", "choice", "score"):
        task_ids = [rid for rid in primary_ids if items[rid]["q_type"] == task]
        task_entry = artifact["tasks"].get(task) or {}
        if task == "score":
            fitted_scales = task_entry.get("by_level_count") or {}
            methods_present: list[str] = []
            for L_str, L_entry in fitted_scales.items():
                for mname in L_entry.get("calibrators", {}):
                    if mname not in methods_present:
                        methods_present.append(mname)
            methods_present = [m for m in TASK_METHODS[task] if m in methods_present]
            if task_ids and not methods_present:
                raise CalibrationIsolationError(
                    "eval has score items but artifact has no fitted score calibrator"
                )
            for rid in task_ids:
                L_str = str(len(osem.parse_score_levels(items[rid]["texts"])))
                if L_str not in fitted_scales:
                    raise CalibrationIsolationError(
                        f"eval score scale L={L_str} was not fitted "
                        f"(not_fitted={task_entry.get('not_fitted', {}).get(L_str)})"
                    )
            by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods_present}
            for rid in task_ids:
                item = items[rid]
                L_str = str(len(osem.parse_score_levels(item["texts"])))
                cals = fitted_scales[L_str]["calibrators"]
                for mname in methods_present:
                    if mname not in cals:
                        raise CalibrationIsolationError(
                            f"score scale L={L_str} has no {mname!r} calibrator"
                        )
                    by_method[mname].append(
                        _apply_record(
                            "score", mname, cals[mname]["params"], preds_by_id[rid], item
                        )
                    )
            applied_tasks["score"] = {"methods": by_method}
        else:
            cals = task_entry.get("calibrators") or {}
            methods_present = [m for m in TASK_METHODS[task] if m in cals]
            if task_ids and not methods_present:
                raise CalibrationIsolationError(
                    f"eval has {task} items but artifact has no fitted {task} calibrator"
                )
            by_method = {m: [] for m in methods_present}
            for rid in task_ids:
                item = items[rid]
                for mname in methods_present:
                    by_method[mname].append(
                        _apply_record(
                            task, mname, cals[mname]["params"], preds_by_id[rid], item
                        )
                    )
            applied_tasks[task] = {"methods": by_method}
    return {
        "schema": APPLIED_SCHEMA,
        "contract_version": osem.CONTRACT_VERSION,
        "artifact_sha256": artifact["artifact_sha256"],
        "calibration_source_sha256": sealed.get("calibration_source_sha256"),
        "eval_source_sha256": eval_source,
        "eval_split_sha256": eval_split_sha,
        "calibration_split_sha256": sealed.get("calibration_split_sha256"),
        "fit_ids_sha256": artifact["fit_ids_sha256"],
        "eval_ids_sha256": gate.sha256_bytes(
            gate.canonical_json(sorted(items)).encode("utf-8")
        ),
        "n_eval_predictions": len(eval_predictions),
        "n_eval_primary": len(primary_ids),
        "excluded_duplicate_option_ids": sorted(excluded),
        "tasks": applied_tasks,
    }


def evaluate_calibrated(
    artifact: Mapping[str, Any],
    applied: Mapping[str, Any],
    eval_predictions: Sequence[Mapping[str, Any]],
    eval_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate raw and calibrated predictions on the held-out eval split."""
    verify_artifact(artifact)
    if not isinstance(applied, Mapping) or applied.get("schema") != APPLIED_SCHEMA:
        raise CalibrationIsolationError("applied calibration payload missing/invalid")
    if applied.get("artifact_sha256") != artifact.get("artifact_sha256"):
        raise CalibrationIsolationError("applied payload is for a different artifact")
    eval_source = (eval_bundle.get("source") or {}).get("sha256")
    if applied.get("eval_source_sha256") != eval_source:
        raise CalibrationIsolationError("applied payload eval source does not match bundle")
    items = _unique_items(eval_bundle, "eval")
    preds_by_id = {str(p.get("id")): p for p in eval_predictions}
    if len(preds_by_id) != len(eval_predictions) or set(preds_by_id) != set(items):
        raise CalibrationIsolationError("eval predictions and eval bundle ids differ")
    excluded = set(map(str, applied.get("excluded_duplicate_option_ids", [])))
    primary_preds = [preds_by_id[rid] for rid in sorted(preds_by_id) if rid not in excluded]
    plan_primary = {
        rid: {"texts": list(items[rid]["texts"]), "gold": int(items[rid]["gold"])}
        for rid in sorted(items)
        if rid not in excluded
    }
    pre_all = osem.evaluate_predictions(primary_preds, plan_primary)["per_task"]
    per_task: dict[str, Any] = {}
    for task in ("noul", "choice", "score"):
        task_ids = [rid for rid in sorted(plan_primary) if items[rid]["q_type"] == task]
        task_applied = (applied.get("tasks") or {}).get(task) or {"methods": {}}
        methods = task_applied.get("methods") or {}
        if task not in pre_all:
            continue
        entry: dict[str, Any] = {"pre": pre_all[task], "methods": {}}
        for mname, recs in methods.items():
            recs_by_id = {str(r["id"]): r for r in recs}
            if set(recs_by_id) != set(task_ids):
                raise CalibrationIsolationError(
                    f"calibrated {task}/{mname} ids do not match primary eval ids"
                )
            ordered = [recs_by_id[rid] for rid in task_ids]
            metrics = osem.evaluate_predictions(ordered, plan_primary)["per_task"][task]
            if task == "score":
                scales: dict[str, str] = {}
                for rid in task_ids:
                    L_str = str(len(osem.parse_score_levels(items[rid]["texts"])))
                    entry_p = artifact["tasks"]["score"]["by_level_count"][L_str][
                        "calibrators"
                    ][mname]
                    scales[L_str] = entry_p["params_sha256"]
                params_sha: Any = {"by_level_count": scales}
            else:
                params_sha = artifact["tasks"][task]["calibrators"][mname][
                    "params_sha256"
                ]
            entry["methods"][mname] = {
                "params_sha256": params_sha,
                "metrics": metrics,
            }
        per_task[task] = entry
    out: dict[str, Any] = {
        "schema": EVAL_SCHEMA,
        "contract_version": osem.CONTRACT_VERSION,
        "artifact_sha256": artifact["artifact_sha256"],
        "calibration_source_sha256": artifact["sealed_against"].get(
            "calibration_source_sha256"
        ),
        "eval_source_sha256": eval_source,
        "fit_ids_sha256": artifact["fit_ids_sha256"],
        "eval_ids_sha256": applied.get("eval_ids_sha256"),
        "n_eval_items": len(primary_preds),
        "excluded_duplicate_option_ids": sorted(excluded),
        "calibration_stage": "performed_after_passed_gate",
        "per_task": per_task,
    }
    out["report_sha256"] = gate.sha256_bytes(gate.canonical_json(out).encode("utf-8"))
    return out


def _load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal-plan", type=Path, required=True)
    p.add_argument("--cal-manifest", type=Path, required=True)
    p.add_argument("--train-plan", type=Path, required=True)
    p.add_argument("--eval-plan", type=Path, required=True)
    p.add_argument("--model-selection-plan", type=Path, default=None)
    p.add_argument("--cal-split", default="calibration")
    p.add_argument("--train-split", default="train")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--model-selection-split", default="model_selection")
    p.add_argument("--cal-predictions", type=Path, required=True)
    p.add_argument("--eval-predictions", type=Path, required=True)
    p.add_argument("--gate-out", type=Path, default=None)
    p.add_argument("--artifact-out", type=Path, required=True)
    p.add_argument("--eval-out", type=Path, required=True)
    p.add_argument("--near-dup-threshold", type=float, default=0.8)
    p.add_argument("--min-items-per-task", type=int, default=1)
    p.add_argument("--min-score-scale-items", type=int, default=1)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    def _label(path: Path) -> str:
        return f"{path.parent.name}/{path.name}"

    cal_bundle = gate.load_plan_bundle(
        a.cal_plan,
        split=a.cal_split,
        name=_label(a.cal_plan),
        manifest=gate.load_manifest(a.cal_manifest),
    )
    forbidden: dict[str, dict[str, Any]] = {
        "train": gate.load_plan_bundle(
            a.train_plan, split=a.train_split, name=_label(a.train_plan)
        ),
        "eval": gate.load_plan_bundle(
            a.eval_plan, split=a.eval_split, name=_label(a.eval_plan)
        ),
    }
    if a.model_selection_plan is not None:
        forbidden["model_selection"] = gate.load_plan_bundle(
            a.model_selection_plan,
            split=a.model_selection_split,
            name=_label(a.model_selection_plan),
        )
    gate_report = gate.audit_calibration_split(
        cal_bundle,
        forbidden,
        near_dup_threshold=a.near_dup_threshold,
        min_items_per_task=a.min_items_per_task,
    )
    if a.gate_out is not None:
        a.gate_out.parent.mkdir(parents=True, exist_ok=True)
        a.gate_out.write_text(json.dumps(gate_report, indent=1, sort_keys=True))
    if not gate_report["passed"]:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "calibration_stage": "not_performed",
                    "reasons": gate_report["reasons"],
                    "gate_report_sha256": gate_report["report_sha256"],
                },
                indent=1,
            )
        )
        return 2
    cal_preds = _load_predictions(a.cal_predictions)
    eval_preds = _load_predictions(a.eval_predictions)
    artifact = fit_calibrators(
        cal_preds,
        cal_bundle,
        gate_report=gate_report,
        min_score_scale_items=a.min_score_scale_items,
    )
    a.artifact_out.parent.mkdir(parents=True, exist_ok=True)
    a.artifact_out.write_text(json.dumps(artifact, indent=1, sort_keys=True))
    applied = apply_calibrators(artifact, eval_preds, forbidden["eval"])
    evaluation = evaluate_calibrated(artifact, applied, eval_preds, forbidden["eval"])
    a.eval_out.parent.mkdir(parents=True, exist_ok=True)
    a.eval_out.write_text(json.dumps(evaluation, indent=1, sort_keys=True))
    print(
        json.dumps(
            {
                "status": "CALIBRATED",
                "artifact_sha256": artifact["artifact_sha256"],
                "eval_report_sha256": evaluation["report_sha256"],
                "n_fit_items": artifact["n_fit_items"],
                "n_eval_items": evaluation["n_eval_items"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
