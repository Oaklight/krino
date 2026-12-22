"""Gated post-hoc calibration stage under output-semantics contract v1.0.

This stage is split into isolated fit and apply/evaluate functions:

``fit_calibrators(cal_predictions, cal_bundle, gate_report=..., forbidden=...)``
    Refuses unless the fail-closed calibration-split gate passed, its report is
    internally consistent, and re-auditing ``cal_bundle`` + ``forbidden``
    bundles reproduces the report exactly (forged forbidden eval bindings are
    refused; missing bundles fail closed).  Fits only on the gate-eligible
    calibration ids; duplicate-option rows are excluded and listed.  Parameters
    are fit per task, and for score per rubric scale (level count plus
    normalised level-ordered rubric wording; distinct wordings with the same L
    are never pooled):

    * noul (independent Bernoulli): temperature on ``[z_no, z_yes]`` and
      binary affine ``p_yes = sigmoid(a * (z_yes - z_no) + b)``;
    * choice (categorical over the presented set): temperature only.  Per
      option-index vector scaling is rejected because option identities differ
      across items and the plan permutes option order;
    * score (ordinal level distribution): temperature on level logits and
      proportional-odds cumulative-link recalibration, fitted separately per
      rubric scale.  Verified ordinal parameters require strictly increasing
      ``alpha`` and ``beta > 0`` per contract 324 §5.2.  ``min_score_scale_items``
      defaults to the prereg minimum 200 and values below 200 fail closed;
      smaller scales are recorded in ``not_fitted`` and never fitted/pooled.

    The sealed artifact records the gate-audited eval split binding, fit ids,
    excluded ids, manifest/source/split digests and per-parameter digests.
    Artifact and applied payloads carry an HMAC-SHA256 provenance seal keyed by
    ``KRINO_CALIBRATION_PROVENANCE_KEY`` (operator-held secret, minimum 16
    bytes); an unkeyed or re-sealed artifact/applied payload fails closed.
    Standalone gate reports remain unkeyed integrity artifacts and are never
    trusted without bundle re-audit; manifest ``leakage_gate: PASS`` remains an
    operator attestation about external data provenance.

``apply_calibrators(artifact, eval_predictions, eval_bundle)``
    Applies only stored parameters.  Refuses a tampered or internally
    inconsistent artifact/applied seal, an eval split whose source sha or split
    digest or canonical content digest is not the gate-audited eval binding,
    overlap with any calibration id (including excluded duplicate rows), or an
    eval score rubric scale without fitted parameters.  Duplicate-option eval
    rows are always excluded from primary metrics; the legacy
    ``exclude_duplicate_option_texts`` flag is accepted but recorded as a
    request while effective policy stays excluded.  It never calls a fitting
    function.

``evaluate_calibrated(artifact, applied, eval_predictions, eval_bundle)``
    Verifies the applied payload seal and recomputes it from the artifact
    parameters (rejecting even rehashed edits), then computes contract metrics
    for raw and calibrated probabilities on the held-out eval split, with
    excluded duplicate-option rows reported explicitly.

Calibration metrics are reported only after a passed gate; the existing V2
splits fail the gate (quarantined / split labels not calibration / manifests
lack ``leakage_gate: PASS``) and post-calibration is reported as not performed.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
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
PREREG_MIN_SCORE_SCALE_ITEMS = 200
PROVENANCE_KEY_ENV = "KRINO_CALIBRATION_PROVENANCE_KEY"
MIN_PROVENANCE_KEY_LEN = 16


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


def _param_payload(
    task: str, method: str, params: Mapping[str, Any], scale: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"task": task, "method": method, "params": dict(params)}
    if scale is not None:
        payload["scale"] = int(scale)
    return payload


def _param_entry(
    task: str, method: str, params: Mapping[str, Any], scale: int | None = None
) -> dict[str, Any]:
    return {
        "params": dict(params),
        "params_sha256": gate.sha256_bytes(
            gate.canonical_json(_param_payload(task, method, params, scale)).encode("utf-8")
        ),
    }


def _resolve_provenance_key(provenance_key: Any = None) -> bytes:
    """Return the operator-held HMAC key, failing closed when absent/weak."""
    raw = (
        os.environ.get(PROVENANCE_KEY_ENV)
        if provenance_key is None
        else provenance_key
    )
    if isinstance(raw, str):
        key = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        key = bytes(raw)
    else:
        key = b""
    if len(key) < MIN_PROVENANCE_KEY_LEN:
        raise CalibrationIsolationError(
            "calibration provenance key missing or too short: set "
            f"{PROVENANCE_KEY_ENV} to at least {MIN_PROVENANCE_KEY_LEN} bytes "
            "(operator-held secret)"
        )
    return key


def _provenance_hmac(body: Mapping[str, Any], key: bytes) -> str:
    return hmac.new(
        key,
        gate.canonical_json(body).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _artifact_digest(artifact: Mapping[str, Any]) -> str:
    body = {
        k: v
        for k, v in artifact.items()
        if k not in ("artifact_sha256", "artifact_hmac_sha256")
    }
    return gate.sha256_bytes(gate.canonical_json(body).encode("utf-8"))


def _applied_digest(applied: Mapping[str, Any]) -> str:
    body = {
        k: v
        for k, v in applied.items()
        if k not in ("applied_sha256", "applied_hmac_sha256")
    }
    return gate.sha256_bytes(gate.canonical_json(body).encode("utf-8"))


def seal_artifact(
    artifact: dict[str, Any], *, provenance_key: Any = None
) -> dict[str, Any]:
    """Seal an artifact with its content digest and optional keyed HMAC.

    Passing ``provenance_key`` (or letting ``fit_calibrators`` pass the
    operator key) adds ``artifact_hmac_sha256``.  A bare call without a key
    only refreshes the unkeyed digest and removes any stale HMAC, so it cannot
    launder a tampered artifact into a verifiable one.
    """
    artifact.pop("artifact_hmac_sha256", None)
    artifact["artifact_sha256"] = _artifact_digest(artifact)
    if provenance_key is not None:
        key = _resolve_provenance_key(provenance_key)
        body = {k: v for k, v in artifact.items() if k != "artifact_hmac_sha256"}
        artifact["artifact_hmac_sha256"] = _provenance_hmac(body, key)
    return artifact


def seal_applied(
    applied: dict[str, Any], *, provenance_key: Any = None
) -> dict[str, Any]:
    applied.pop("applied_hmac_sha256", None)
    applied["applied_sha256"] = _applied_digest(applied)
    if provenance_key is not None:
        key = _resolve_provenance_key(provenance_key)
        body = {k: v for k, v in applied.items() if k != "applied_hmac_sha256"}
        applied["applied_hmac_sha256"] = _provenance_hmac(body, key)
    return applied


def score_rubric_id(texts: Sequence[str]) -> str:
    """Scale id: level count plus normalised level-ordered rubric wording."""
    levels = osem.parse_score_levels(texts)
    ordered = [
        " ".join(str(t).strip().split())
        for _, t in sorted(zip(levels, texts), key=lambda p: p[0])
    ]
    digest = gate.sha256_bytes("\n".join(ordered).encode("utf-8"))[:12]
    return f"L{len(levels)}-{digest}"


def _is_hex64(value: Any) -> bool:
    return gate._is_hex64(value)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _verify_param_entry(
    task: str, method: str, entry: Any, scale: int | None = None
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise CalibrationIsolationError(f"{task}/{method}: parameter entry missing")
    params = entry.get("params")
    if not isinstance(params, Mapping):
        raise CalibrationIsolationError(f"{task}/{method}: params missing")
    expected = gate.sha256_bytes(
        gate.canonical_json(_param_payload(task, method, params, scale)).encode("utf-8")
    )
    if entry.get("params_sha256") != expected:
        raise CalibrationIsolationError(f"{task}/{method}: params_sha256 mismatch")
    p = dict(params)
    if method == "temperature":
        if set(p) != {"T"} or not _is_finite_number(p["T"]) or float(p["T"]) <= 0:
            raise CalibrationIsolationError(f"{task}/temperature: invalid T")
    elif method == "binary_affine":
        if task != "noul" or set(p) != {"a", "b"} or not all(
            _is_finite_number(p[k]) for k in ("a", "b")
        ):
            raise CalibrationIsolationError(f"{task}/binary_affine: invalid affine params")
    elif method == "ordinal_cumulative":
        if task != "score" or scale is None or not isinstance(scale, int) or scale < 2:
            raise CalibrationIsolationError("score/ordinal_cumulative needs a rubric scale")
        alpha = p.get("alpha")
        beta = p.get("beta")
        if (
            set(p) != {"alpha", "beta"}
            or not isinstance(alpha, list)
            or len(alpha) != scale - 1
            or not all(_is_finite_number(x) for x in alpha)
            or not _is_finite_number(beta)
            or any(float(alpha[i]) >= float(alpha[i + 1]) for i in range(len(alpha) - 1))
            or float(beta) <= 0.0
        ):
            raise CalibrationIsolationError(
                "score/ordinal_cumulative: params must have strictly increasing alpha "
                "and beta > 0"
            )
    else:
        raise CalibrationIsolationError(f"unsupported calibrator {task}/{method}")
    return p


def _artifact_consistency_reasons(artifact: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if artifact.get("schema") != ARTIFACT_SCHEMA:
        reasons.append(f"unexpected artifact schema {artifact.get('schema')!r}")
    if artifact.get("contract_version") != osem.CONTRACT_VERSION:
        reasons.append(f"unexpected artifact contract {artifact.get('contract_version')!r}")
    sealed = artifact.get("sealed_against")
    if not isinstance(sealed, Mapping):
        reasons.append("artifact sealed_against missing")
        sealed = {}
    if sealed.get("gate_schema") != gate.GATE_SCHEMA:
        reasons.append("artifact gate_schema is not the expected gate schema")
    if sealed.get("gate_status") != "PASS" or sealed.get("gate_passed") is not True:
        reasons.append("artifact is not sealed against a passed gate")
    for key in ("gate_report_sha256", "calibration_manifest_sha256"):
        if not _is_hex64(sealed.get(key)):
            reasons.append(f"artifact sealed_against {key} missing or malformed")
    if sealed.get("manifest_leakage_gate") != "PASS":
        reasons.append("artifact sealed manifest_leakage_gate is not PASS")
    cal_source = sealed.get("calibration_source_sha256")
    cal_split = sealed.get("calibration_split_sha256")
    if not _is_hex64(cal_source):
        reasons.append("artifact calibration_source_sha256 malformed")
    elif cal_source in gate.QUARANTINED_SOURCE_SHAS:
        reasons.append("artifact calibration source is a quarantined V2 plan")
    if not _is_hex64(cal_split):
        reasons.append("artifact calibration_split_sha256 malformed")
    eval_binding = sealed.get("eval_binding")
    if not isinstance(eval_binding, Mapping):
        reasons.append("artifact eval_binding missing")
    else:
        role = eval_binding.get("role")
        if role not in ("eval", "test"):
            reasons.append("artifact eval_binding role must be eval or test")
        if not _is_hex64(eval_binding.get("source_sha256")):
            reasons.append("artifact eval_binding source_sha256 malformed")
        if not _is_hex64(eval_binding.get("split_sha256")):
            reasons.append("artifact eval_binding split_sha256 malformed")
        if not _is_hex64(eval_binding.get("content_sha256")):
            reasons.append("artifact eval_binding content_sha256 malformed")
        if eval_binding.get("split_sha256") == cal_split:
            reasons.append("artifact eval_binding split equals calibration split")
    min_items = artifact.get("min_score_scale_items")
    if (
        not isinstance(min_items, int)
        or isinstance(min_items, bool)
        or min_items < PREREG_MIN_SCORE_SCALE_ITEMS
    ):
        reasons.append(
            "artifact min_score_scale_items must be an int >= "
            f"{PREREG_MIN_SCORE_SCALE_ITEMS} (prereg scale minimum)"
        )
        min_items = PREREG_MIN_SCORE_SCALE_ITEMS
    fit_ids = artifact.get("fit_ids")
    if (
        not isinstance(fit_ids, list)
        or not fit_ids
        or not all(isinstance(x, str) and x for x in fit_ids)
        or fit_ids != sorted(set(fit_ids))
    ):
        reasons.append("artifact fit_ids missing, invalid or not sorted unique")
        fit_ids = []
    if artifact.get("fit_ids_sha256") != gate.sha256_bytes(
        gate.canonical_json(sorted(fit_ids)).encode("utf-8")
    ):
        reasons.append("artifact fit_ids_sha256 mismatch")
    if artifact.get("n_fit_items") != len(fit_ids):
        reasons.append("artifact n_fit_items disagrees with fit_ids")
    excluded = artifact.get("ignored_excluded_duplicate_ids")
    if (
        not isinstance(excluded, list)
        or not all(isinstance(x, str) and x for x in excluded)
        or excluded != sorted(set(excluded))
    ):
        reasons.append("artifact ignored_excluded_duplicate_ids invalid")
        excluded = []
    if set(fit_ids) & set(excluded):
        reasons.append("artifact fit_ids overlap excluded duplicate ids")
    n_items = artifact.get("calibration_n_items")
    if not isinstance(n_items, int) or n_items != len(fit_ids) + len(excluded):
        reasons.append("artifact calibration_n_items disagrees with ids")
    masked = artifact.get("masked_answerable_false")
    if not isinstance(masked, int) or isinstance(masked, bool) or masked < 0:
        reasons.append("artifact masked_answerable_false invalid")
    tasks = artifact.get("tasks")
    if not isinstance(tasks, Mapping) or set(tasks) != set(TASK_METHODS):
        reasons.append("artifact tasks missing required task entries")
        tasks = {}
    task_fit_total = 0
    for task in TASK_METHODS:
        te = tasks.get(task)
        if not isinstance(te, Mapping):
            continue
        n = te.get("n")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            reasons.append(f"artifact {task} n invalid")
            n = 0
        task_fit_total += n
        if task == "score":
            byl = te.get("by_level_count")
            nf = te.get("not_fitted")
            if not isinstance(byl, Mapping) or not isinstance(nf, Mapping):
                reasons.append("artifact score by_level_count/not_fitted missing")
                continue
            total = 0
            seen: set[str] = set()
            for scale_id, entry in byl.items():
                if not isinstance(entry, Mapping):
                    reasons.append(f"artifact score scale {scale_id!r} malformed")
                    continue
                seen.add(str(scale_id))
                rubric = entry.get("rubric_id")
                L = entry.get("level_count")
                nrow = entry.get("n")
                if rubric != scale_id or not isinstance(L, int) or L < 2:
                    reasons.append(f"artifact score scale {scale_id!r} id/level invalid")
                if not isinstance(nrow, int) or nrow < int(min_items):
                    reasons.append(f"artifact score scale {scale_id!r} below minimum")
                    nrow = 0
                total += nrow
                cals = entry.get("calibrators")
                if not isinstance(cals, Mapping) or set(cals) != set(TASK_METHODS["score"]):
                    reasons.append(f"artifact score scale {scale_id!r} calibrators invalid")
                    continue
                for method, pentry in cals.items():
                    try:
                        p = _verify_param_entry("score", method, pentry, scale=L)
                        if method == "ordinal_cumulative" and len(p["alpha"]) != L - 1:
                            raise CalibrationIsolationError("alpha length mismatch")
                    except CalibrationIsolationError as exc:
                        reasons.append(str(exc))
            for scale_id, entry in nf.items():
                if str(scale_id) in seen:
                    reasons.append(f"artifact score scale {scale_id!r} both fitted and not")
                if not isinstance(entry, Mapping):
                    reasons.append(f"artifact score not_fitted {scale_id!r} malformed")
                    continue
                nrow = entry.get("n")
                L = entry.get("level_count")
                if entry.get("rubric_id") != scale_id or not isinstance(L, int) or L < 2:
                    reasons.append(f"artifact score not_fitted {scale_id!r} id/level invalid")
                if not isinstance(nrow, int) or nrow < 1 or nrow >= int(min_items):
                    reasons.append(f"artifact score not_fitted {scale_id!r} n invalid")
                    nrow = 0
                total += nrow
            if total != n:
                reasons.append("artifact score scale counts disagree with task n")
        else:
            cals = te.get("calibrators")
            if not isinstance(cals, Mapping) or set(cals) != set(TASK_METHODS[task]):
                reasons.append(f"artifact {task} calibrators missing or invalid")
                continue
            for method, pentry in cals.items():
                try:
                    _verify_param_entry(task, method, pentry)
                except CalibrationIsolationError as exc:
                    reasons.append(str(exc))
    if task_fit_total != len(fit_ids):
        reasons.append("artifact task n sum disagrees with fit_ids")
    return reasons


def verify_artifact(
    artifact: Mapping[str, Any], *, provenance_key: Any = None
) -> None:
    if not isinstance(artifact, Mapping):
        raise CalibrationIsolationError("calibration artifact missing")
    recorded = artifact.get("artifact_sha256")
    if not isinstance(recorded, str) or recorded != _artifact_digest(artifact):
        raise CalibrationIsolationError("calibration artifact digest mismatch (tampered)")
    key = _resolve_provenance_key(provenance_key)
    recorded_hmac = artifact.get("artifact_hmac_sha256")
    body = {k: v for k, v in artifact.items() if k != "artifact_hmac_sha256"}
    if not _is_hex64(recorded_hmac):
        raise CalibrationIsolationError(
            "calibration artifact provenance HMAC missing (unkeyed seal refused)"
        )
    if not hmac.compare_digest(recorded_hmac, _provenance_hmac(body, key)):
        raise CalibrationIsolationError(
            "calibration artifact provenance HMAC mismatch (re-sealed without key)"
        )
    reasons = _artifact_consistency_reasons(artifact)
    if reasons:
        raise CalibrationIsolationError(
            "calibration artifact inconsistent (fail-closed): " + "; ".join(reasons)
        )


def verify_applied(applied: Mapping[str, Any], *, provenance_key: Any = None) -> None:
    if not isinstance(applied, Mapping) or applied.get("schema") != APPLIED_SCHEMA:
        raise CalibrationIsolationError("applied calibration payload missing/invalid")
    if applied.get("applied_sha256") != _applied_digest(applied):
        raise CalibrationIsolationError("applied calibration payload digest mismatch (tampered)")
    key = _resolve_provenance_key(provenance_key)
    recorded_hmac = applied.get("applied_hmac_sha256")
    body = {k: v for k, v in applied.items() if k != "applied_hmac_sha256"}
    if not _is_hex64(recorded_hmac):
        raise CalibrationIsolationError(
            "applied calibration provenance HMAC missing (unkeyed seal refused)"
        )
    if not hmac.compare_digest(recorded_hmac, _provenance_hmac(body, key)):
        raise CalibrationIsolationError(
            "applied calibration provenance HMAC mismatch (re-sealed without key)"
        )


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


def _eval_binding_from_gate_report(gate_report: Mapping[str, Any]) -> dict[str, Any]:
    forbidden = gate_report.get("forbidden") or {}
    for role in ("eval", "test"):
        entry = forbidden.get(role) if isinstance(forbidden, Mapping) else None
        if isinstance(entry, Mapping):
            if entry.get("passed") is not True:
                raise CalibrationIsolationError(
                    f"passed gate report forbidden {role} role did not pass"
                )
            return {
                "role": role,
                "name": entry.get("name"),
                "source_sha256": entry.get("source_sha256"),
                "split_sha256": entry.get("split_sha256"),
                "content_sha256": entry.get("content_sha256"),
            }
    raise CalibrationIsolationError(
        "passed gate report has no forbidden eval/test role binding"
    )


def fit_calibrators(
    cal_predictions: Sequence[Mapping[str, Any]],
    cal_bundle: Mapping[str, Any],
    *,
    gate_report: Mapping[str, Any],
    forbidden: Mapping[str, Mapping[str, Any]] | None = None,
    min_score_scale_items: int = PREREG_MIN_SCORE_SCALE_ITEMS,
    provenance_key: Any = None,
) -> dict[str, Any]:
    """Fit task-specific calibrators on gate-approved calibration rows only.

    ``forbidden`` (the train/eval/test/model-selection bundles) is required so
    the gate report is re-audited against actual bundles before any eval
    binding is sealed; a rehashed report with forged forbidden eval hashes is
    refused (review R8).  The report policy must carry an explicit
    ``model_selection`` declaration (audited role or operator-attested absent),
    and re-audit requires that declaration to match.  Score calibrators are fitted per rubric scale (level
    count plus normalised level-ordered rubric wording), never pooled across
    distinct rubric wordings.  ``min_score_scale_items`` must be >=
    ``PREREG_MIN_SCORE_SCALE_ITEMS`` (200) and defaults to 200 for direct
    callers and the CLI; lower values fail closed.  Smaller scales are recorded
    in ``not_fitted`` and are never silently pooled or fitted.
    """
    gate._assert_report_basic(gate_report)
    key = _resolve_provenance_key(provenance_key)
    if (
        not isinstance(min_score_scale_items, int)
        or isinstance(min_score_scale_items, bool)
        or min_score_scale_items < PREREG_MIN_SCORE_SCALE_ITEMS
    ):
        raise CalibrationIsolationError(
            "min_score_scale_items must be an int >= "
            f"{PREREG_MIN_SCORE_SCALE_ITEMS} (prereg minimum per fitted score scale)"
        )
    if not isinstance(cal_bundle, Mapping):
        raise CalibrationIsolationError("calibration bundle missing or malformed")
    report_cal = gate_report["calibration"]
    cal_source = (cal_bundle.get("source") or {}).get("sha256")
    if cal_source != report_cal.get("source_sha256"):
        raise CalibrationIsolationError(
            "calibration bundle source sha does not match the passed gate report"
        )
    manifest = cal_bundle.get("manifest")
    if not isinstance(manifest, Mapping) or manifest.get("leakage_gate") != "PASS":
        raise CalibrationIsolationError(
            "calibration bundle manifest does not carry leakage_gate PASS"
        )
    manifest_sha = gate.sha256_bytes(gate.canonical_json(manifest).encode("utf-8"))
    if manifest_sha != report_cal.get("manifest_sha256"):
        raise CalibrationIsolationError(
            "calibration bundle manifest digest does not match the passed gate report"
        )
    items = _unique_items(cal_bundle, "calibration")
    actual_split_sha = gate.split_digest(list(items.values()))
    if actual_split_sha != report_cal.get("split_sha256"):
        raise CalibrationIsolationError(
            "calibration split content digest does not match the passed gate report"
        )
    actual_content_sha = gate.canonical_content_digest(list(items.values()))
    if actual_content_sha != report_cal.get("content_sha256"):
        raise CalibrationIsolationError(
            "calibration canonical content digest does not match the passed gate report"
        )
    recheck: list[str] = []
    gate._split_fields(list(items.values()), "calibration", recheck)
    for item in items.values():
        gate._validate_item(item, "calibration", recheck)
    if recheck:
        raise CalibrationIsolationError(
            "calibration bundle failed gate field recheck: " + "; ".join(recheck)
        )
    # Re-audit calibration + forbidden bundles against the full report before
    # trusting any forbidden eval hashes; missing bundles fail closed.
    report_policy = gate_report.get("policy") or {}
    report_attested_absent = (
        report_policy.get("model_selection_declaration")
        == "operator_attested_absent"
    )
    gate.assert_gate_passed(
        gate_report,
        cal_bundle=cal_bundle,
        forbidden=forbidden,
        model_selection_absent_attested=report_attested_absent,
    )
    eligible_ids = set(map(str, report_cal["eligible_ids"]))
    if eligible_ids != set(map(str, report_cal.get("eligible_ids", []))):
        raise CalibrationIsolationError("gate reported duplicate eligible ids")
    dup_excluded = sorted(
        set(map(str, report_cal.get("excluded_duplicate_option_ids", [])))
    )
    actual_dups = sorted(
        rid for rid, item in items.items()
        if gate.has_duplicate_option_texts(item["texts"])
    )
    if dup_excluded != actual_dups:
        raise CalibrationIsolationError(
            "gate excluded duplicate option ids do not match the calibration bundle"
        )
    if eligible_ids & set(dup_excluded):
        raise CalibrationIsolationError("gate excluded duplicate ids overlap eligible ids")
    if eligible_ids != set(items) - set(dup_excluded):
        raise CalibrationIsolationError(
            "gate eligible ids do not cover every non-excluded calibration item"
        )
    if not eligible_ids:
        raise CalibrationIsolationError("gate report has no fit-eligible ids")
    eval_binding = _eval_binding_from_gate_report(gate_report)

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
    ignored_duplicate_preds = sorted(set(preds_by_id) & set(dup_excluded))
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

    # Score: ordinal level distribution fitted per rubric scale (L + wording).
    score_scales: dict[str, list[Mapping[str, Any]]] = {}
    for p in score_preds:
        item = items[str(p["id"])]
        scale_id = score_rubric_id(item["texts"])
        score_scales.setdefault(scale_id, []).append(p)
    score_by_scale: dict[str, Any] = {}
    score_not_fitted: dict[str, Any] = {}
    for scale_id in sorted(score_scales):
        rows = score_scales[scale_id]
        L = len(osem.parse_score_levels(items[str(rows[0]["id"])]["texts"]))
        if len(rows) < min_score_scale_items:
            score_not_fitted[scale_id] = {
                "n": len(rows),
                "level_count": L,
                "rubric_id": scale_id,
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
        score_by_scale[scale_id] = {
            "n": len(rows),
            "level_count": L,
            "rubric_id": scale_id,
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
            "calibration_manifest_sha256": manifest_sha,
            "calibration_name": cal_bundle.get("name"),
            "manifest_leakage_gate": manifest.get("leakage_gate"),
            "eval_binding": eval_binding,
        },
        "fit_ids": sorted(eligible_ids),
        "fit_ids_sha256": gate.sha256_bytes(
            gate.canonical_json(sorted(eligible_ids)).encode("utf-8")
        ),
        "ignored_excluded_duplicate_ids": dup_excluded,
        "ignored_prediction_duplicate_ids": ignored_duplicate_preds,
        "calibration_n_items": len(items),
        "masked_answerable_false": int(
            gate_report["calibration"].get("masked_answerable_false", 0)
        ),
        "n_fit_items": len(eligible_ids),
        "min_score_scale_items": int(min_score_scale_items),
        "tasks": tasks,
    }
    artifact = seal_artifact(artifact, provenance_key=key)
    verify_artifact(artifact, provenance_key=key)
    return artifact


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
    provenance_key: Any = None,
) -> dict[str, Any]:
    """Apply stored calibrator parameters to the gate-audited held-out eval split.

    Never calls any fitting routine.  Verifies artifact integrity/consistency,
    that the eval bundle source sha and split digest match the gate-audited
    eval/test binding, split labels and item validity, zero overlap with all
    calibration ids (fit and excluded duplicate rows), exact id alignment, and
    that every eval score rubric scale has fitted parameters.
    """
    key = _resolve_provenance_key(provenance_key)
    verify_artifact(artifact, provenance_key=key)
    if not isinstance(eval_bundle, Mapping):
        raise CalibrationIsolationError("eval bundle missing or malformed")
    sealed = artifact["sealed_against"]
    eval_binding = sealed.get("eval_binding")
    if not isinstance(eval_binding, Mapping):
        raise CalibrationIsolationError("artifact has no gate-audited eval binding")
    eval_source = (eval_bundle.get("source") or {}).get("sha256")
    if not _is_hex64(eval_source):
        raise CalibrationIsolationError("eval bundle source sha256 missing or malformed")
    if eval_source != eval_binding.get("source_sha256"):
        raise CalibrationIsolationError(
            "eval bundle source sha does not match the gate-audited eval split binding"
        )
    items = _unique_items(eval_bundle, "eval")
    field_reasons: list[str] = []
    gate._split_fields(
        list(items.values()), str(eval_binding.get("role") or "eval"), field_reasons
    )
    for item in items.values():
        gate._validate_item(item, "eval", field_reasons)
    if field_reasons:
        raise CalibrationIsolationError(
            "eval bundle failed gate field recheck: " + "; ".join(field_reasons)
        )
    eval_split_sha = gate.split_digest(list(items.values()))
    eval_content_sha = gate.canonical_content_digest(list(items.values()))
    if eval_split_sha == sealed.get("calibration_split_sha256"):
        raise CalibrationIsolationError(
            "eval split content is identical to the calibration split; refusing to apply"
        )
    if eval_split_sha != eval_binding.get("split_sha256"):
        raise CalibrationIsolationError(
            "eval split content digest does not match the gate-audited eval split binding"
        )
    if eval_content_sha != eval_binding.get("content_sha256"):
        raise CalibrationIsolationError(
            "eval canonical content digest does not match the gate-audited eval split binding"
        )
    cal_ids = set(artifact["fit_ids"]) | set(
        artifact.get("ignored_excluded_duplicate_ids", [])
    )
    overlap = set(items) & cal_ids
    if overlap:
        raise CalibrationIsolationError(
            f"eval items overlap calibration ids ({len(overlap)}), e.g. {sorted(overlap)[:5]}"
        )
    cal_canon = {gate.canonical_id(str(x)) for x in cal_ids}
    eval_canon_map: dict[str, list[str]] = {}
    for rid in items:
        eval_canon_map.setdefault(gate.canonical_id(rid), []).append(rid)
    canon_hits = sorted(set(eval_canon_map) & cal_canon)
    if canon_hits:
        raise CalibrationIsolationError(
            f"eval items overlap calibration canonical ids ({len(canon_hits)}), e.g. {canon_hits[:5]}"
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
    for rid in sorted(items):
        _check_prediction_record(preds_by_id[rid], items[rid], "eval")
    if not isinstance(exclude_duplicate_option_texts, bool):
        raise CalibrationIsolationError(
            "exclude_duplicate_option_texts must be a bool"
        )
    duplicate_option_texts_requested = bool(exclude_duplicate_option_texts)
    dup_ids = sorted(
        rid for rid, item in items.items()
        if gate.has_duplicate_option_texts(item["texts"])
    )
    # Contract: duplicate-option rows are never primary metrics.  The legacy
    # flag is accepted for API compatibility and recorded, but cannot include
    # duplicate rows in primary evaluation.
    excluded = set(dup_ids)
    primary_ids = [rid for rid in sorted(items) if rid not in excluded]

    applied_tasks: dict[str, Any] = {}
    for task in ("noul", "choice", "score"):
        task_ids = [rid for rid in primary_ids if items[rid]["q_type"] == task]
        task_entry = artifact["tasks"].get(task) or {}
        if task == "score":
            fitted_scales = task_entry.get("by_level_count") or {}
            methods_present: list[str] = []
            for scale_entry in fitted_scales.values():
                for mname in scale_entry.get("calibrators", {}):
                    if mname not in methods_present:
                        methods_present.append(mname)
            methods_present = [m for m in TASK_METHODS[task] if m in methods_present]
            if task_ids and not methods_present:
                raise CalibrationIsolationError(
                    "eval has score items but artifact has no fitted score calibrator"
                )
            for rid in task_ids:
                scale_id = score_rubric_id(items[rid]["texts"])
                if scale_id not in fitted_scales:
                    raise CalibrationIsolationError(
                        f"eval score rubric scale {scale_id} was not fitted "
                        f"(not_fitted={task_entry.get('not_fitted', {}).get(scale_id)})"
                    )
            by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods_present}
            for rid in task_ids:
                item = items[rid]
                scale_id = score_rubric_id(item["texts"])
                cals = fitted_scales[scale_id]["calibrators"]
                for mname in methods_present:
                    if mname not in cals:
                        raise CalibrationIsolationError(
                            f"score scale {scale_id} has no {mname!r} calibrator"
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
    out: dict[str, Any] = {
        "schema": APPLIED_SCHEMA,
        "contract_version": osem.CONTRACT_VERSION,
        "artifact_sha256": artifact["artifact_sha256"],
        "calibration_source_sha256": sealed.get("calibration_source_sha256"),
        "eval_source_sha256": eval_source,
        "eval_split_sha256": eval_split_sha,
        "eval_content_sha256": eval_content_sha,
        "calibration_split_sha256": sealed.get("calibration_split_sha256"),
        "eval_binding": dict(eval_binding),
        "fit_ids_sha256": artifact["fit_ids_sha256"],
        "eval_ids_sha256": gate.sha256_bytes(
            gate.canonical_json(sorted(items)).encode("utf-8")
        ),
        "n_eval_predictions": len(eval_predictions),
        "n_eval_primary": len(primary_ids),
        "exclude_duplicate_option_texts": True,
        "exclude_duplicate_option_texts_requested": duplicate_option_texts_requested,
        "duplicate_option_policy": "excluded_from_primary",
        "excluded_duplicate_option_ids": sorted(excluded),
        "tasks": applied_tasks,
    }
    out = seal_applied(out, provenance_key=key)
    return out


def evaluate_calibrated(
    artifact: Mapping[str, Any],
    applied: Mapping[str, Any],
    eval_predictions: Sequence[Mapping[str, Any]],
    eval_bundle: Mapping[str, Any],
    *,
    provenance_key: Any = None,
) -> dict[str, Any]:
    """Evaluate raw and calibrated predictions on the gate-audited eval split."""
    key = _resolve_provenance_key(provenance_key)
    verify_artifact(artifact, provenance_key=key)
    verify_applied(applied, provenance_key=key)
    exclude_dup = applied.get("exclude_duplicate_option_texts")
    if exclude_dup is not True:
        raise CalibrationIsolationError(
            "applied calibration payload does not enforce duplicate-option exclusion"
        )
    exclude_dup_requested = applied.get("exclude_duplicate_option_texts_requested", True)
    if not isinstance(exclude_dup_requested, bool):
        raise CalibrationIsolationError(
            "applied calibration payload has invalid exclude_duplicate_option_texts_requested"
        )
    # Recompute from stored artifact parameters; rejects unsealed/rehashed edits.
    expected = apply_calibrators(
        artifact,
        eval_predictions,
        eval_bundle,
        exclude_duplicate_option_texts=exclude_dup_requested,
        provenance_key=key,
    )
    if gate.canonical_json(applied) != gate.canonical_json(expected):
        raise CalibrationIsolationError(
            "applied calibration payload does not match recomputation from stored parameters"
        )
    applied = expected
    eval_source = (eval_bundle.get("source") or {}).get("sha256")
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
                    scale_id = score_rubric_id(items[rid]["texts"])
                    entry_p = artifact["tasks"]["score"]["by_level_count"][scale_id][
                        "calibrators"
                    ][mname]
                    scales[scale_id] = entry_p["params_sha256"]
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
        "eval_split_sha256": applied.get("eval_split_sha256"),
        "eval_content_sha256": applied.get("eval_content_sha256"),
        "fit_ids_sha256": artifact["fit_ids_sha256"],
        "eval_ids_sha256": applied.get("eval_ids_sha256"),
        "n_eval_items": len(primary_preds),
        "excluded_duplicate_option_ids": sorted(excluded),
        "exclude_duplicate_option_texts": True,
        "exclude_duplicate_option_texts_requested": exclude_dup_requested,
        "duplicate_option_policy": "excluded_from_primary",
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
    p.add_argument(
        "--assert-no-model-selection-split",
        action="store_true",
        help="explicitly attest that no model-selection split exists to audit",
    )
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
    p.add_argument(
        "--min-items-per-task", type=int, default=gate.PREREG_MIN_ITEMS_PER_TASK
    )
    p.add_argument("--min-score-scale-items", type=int, default=PREREG_MIN_SCORE_SCALE_ITEMS)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.min_score_scale_items < PREREG_MIN_SCORE_SCALE_ITEMS:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "calibration_stage": "not_performed",
                    "reasons": [
                        f"min_score_scale_items must be >= "
                        f"{PREREG_MIN_SCORE_SCALE_ITEMS} (prereg minimum per fitted score scale)"
                    ],
                },
                indent=1,
            )
        )
        return 2
    if a.model_selection_plan is None and not a.assert_no_model_selection_split:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "calibration_stage": "not_performed",
                    "reasons": [
                        "model-selection split must be declared: pass "
                        "--model-selection-plan or explicitly attest "
                        "--assert-no-model-selection-split (prereg audited roles)"
                    ],
                },
                indent=1,
            )
        )
        return 2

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
        model_selection_absent_attested=a.assert_no_model_selection_split,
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
    try:
        artifact = fit_calibrators(
            cal_preds,
            cal_bundle,
            gate_report=gate_report,
            forbidden=forbidden,
            min_score_scale_items=a.min_score_scale_items,
        )
        applied = apply_calibrators(artifact, eval_preds, forbidden["eval"])
        evaluation = evaluate_calibrated(artifact, applied, eval_preds, forbidden["eval"])
    except CalibrationIsolationError as exc:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "calibration_stage": "not_performed",
                    "reasons": [str(exc)],
                    "gate_report_sha256": gate_report["report_sha256"],
                },
                indent=1,
            )
        )
        return 2
    a.artifact_out.parent.mkdir(parents=True, exist_ok=True)
    a.artifact_out.write_text(json.dumps(artifact, indent=1, sort_keys=True))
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
