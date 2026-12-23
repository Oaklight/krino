#!/usr/bin/env python3
"""RQ1 formal calibration preflight (read-only; never fits a calibrator).

Checks the canonical R5 artifacts and the local runtime preconditions for the
next-stage RQ1 formal calibration pilot:

* exact plan and manifest SHA-256 values for the full three-task R5 v3 gate and
  the separate Noul/Choice task-scoped gate (both already PASS on origin/main);
* both gate report digests, status/reasons and task scope (no gate rerun);
* R5 score-rubric scale coverage on the full R5 v3 cal/eval plans;
* role disjointness for ids, canonical ids, state keys, normalized states and
  groups, plus the four shared calibration/eval domain families;
* clean-V3 lineage: the source is the deterministic benchmark-family-allowed
  subset of frozen canonical V2, not V2-free bytes; this is reported as
  lineage, not as an admission or licensing decision;
* whether the operator-held ``KRINO_CALIBRATION_PROVENANCE_KEY`` is present
  and at least 16 bytes, without ever printing or persisting it;
* the exact fit/apply CLI contract, metric set and provenance requirements;
* the independent evaluation path that remains usable while V3 training is
  licence-blocked.

The script is torch-free and writes one deterministic JSON report.  It does not
call a model, run a gate, train, allocate a GPU, or create a calibrated metric.

Exit status is 0 for both ``READY`` and ``BLOCKED_OPERATOR_KEY`` because the
preflight itself completed; the machine-readable ``status``/``failures`` fields
carry the blocker.  Missing/unreadable artifacts return 2.  Callers must read
the JSON status, not only the exit code.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_post_calibration as pc

SCHEMA = "krino.rq1_calibration_preflight/1"
EXPECTED: dict[str, dict[str, str]] = {
    "r5_v3": {
        "cal_plan": "a6d82521473071e4e9618078fffcaec8f45edc5c53f525c767a1fdc405962d8d",
        "eval_plan": "25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2",
        "train_plan": "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139",
        "model_selection_plan": "149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b",
        "cal_manifest": "5c407647fb123871c80c0db3019f7f74044a951d43038a4433c80d107b06317d",
        "eval_manifest": "18f7419c28c4810ae139e3be17f885234c68534223c1d0866758b826c2787dcb",
        "train_manifest": "72031c0095c20fe8db027adcec547aa636160c5b3812185497f80adbd5151988",
        "model_selection_manifest": "455a7b8d50124faf940946e1943f155e314f4bf533e9792e4134ad2c263505c8",
        "gate_report_file": "cd2a5b1ce7e7da44ebbff54caedf69af8d9c6a02c6f3623e9f40d751b2d57e72",
        "gate_report_digest": "fdee29d6d2ccd49d36f92eb24f5a5a1ea79b33345e691b642ce41711f2f89890",
        "role_assignment": "9626db090142b627c8d56202fd518664b5095f4c2253862e175e981de0d194d0",
        "builder": "378d31f9f6f60dc851ccff793764045cc2f8fb8ee3556d63affff330ff927f65",
    },
    "r5_nc": {
        "cal_plan": "0ca6425877cb88a9f89319f95710e036f8e8985357e740ef8c85bd4a399c37df",
        "eval_plan": "6c1297b9fa1d3d1a2f82bbaee762c7f537cdc8f7a3384ddc68553dfca88e4652",
        "cal_manifest": "e808b93eeebe306eb54e3858463d4d30360a58abe92d6246c264b2060a5da814",
        "eval_manifest": "522e26036e8a575a56bc7c67d9a8b237d11fe99945e76cb20191a9140221fdf5",
        "gate_report_file": "ca72654047e2997642f8b76bdbccf3e77db559849ab10c53eeb86aef2766c54e",
        "gate_report_digest": "3981fc09350ed83e6d4629876fca3d1ce35dc5a5c7740cc4ca6e99783ffd2ee7",
        "independent_audit_file": "cc67e8ff1109aeb78938092e1461c11f930e5c7b21f2b6160696c2a6703c474e",
    },
}
SOURCE = {
    "clean_v3_sha256": "a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf",
    "clean_v3_rows": 62421,
    "frozen_v2_sha256": "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5",
    "frozen_v2_rows": 234285,
    "denylist_sha256": "e9a9df6bdd395d290def8f72ce1aacc5b12d28e56019f8c5bb5e733b5b6af7d7",
    "build_manifest_sha256": "5e1696c1e6254ba81d54cfe945b35c3d20e627a4df48cf907af17a63031f20ef",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _check(condition: bool, label: str, failures: list[str]) -> bool:
    if not condition:
        failures.append(label)
    return condition


def _role_overlap(
    items_a: Sequence[Mapping[str, Any]], items_b: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    def values(items: Sequence[Mapping[str, Any]], kind: str) -> set[Any]:
        if kind == "id":
            return {str(i["id"]) for i in items}
        if kind == "canonical_id":
            return {gate.canonical_id(str(i["id"])) for i in items}
        if kind == "state_key":
            return {i.get("state_key") for i in items if i.get("state_key")}
        if kind == "state_sha256":
            return {gate.norm_state_sha(str(i["state"])) for i in items}
        if kind == "group":
            return {i.get("group") for i in items if i.get("group")}
        if kind == "family":
            return {i.get("family") for i in items if i.get("family")}
        raise ValueError(kind)

    return {
        kind: len(values(items_a, kind) & values(items_b, kind))
        for kind in (
            "id",
            "canonical_id",
            "state_key",
            "state_sha256",
            "group",
            "family",
        )
    }


def _score_scales(items: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: collections.Counter[str] = collections.Counter()
    for item in items:
        if item.get("q_type") == "score":
            counts[pc.score_rubric_id(item["texts"])] += 1
    return dict(sorted(counts.items()))


def _provenance_key_status() -> dict[str, Any]:
    """Presence/length only.  Never print, hash or persist the key."""
    raw = os.environ.get(pc.PROVENANCE_KEY_ENV)
    if raw is None:
        return {
            "env_var": pc.PROVENANCE_KEY_ENV,
            "present": False,
            "length_bytes": 0,
            "meets_minimum": False,
            "required_min_bytes": pc.MIN_PROVENANCE_KEY_LEN,
            "value_printed": False,
            "blocker": f"{pc.PROVENANCE_KEY_ENV} is not set",
        }
    length = len(raw.encode("utf-8"))
    return {
        "env_var": pc.PROVENANCE_KEY_ENV,
        "present": True,
        "length_bytes": length,
        "meets_minimum": length >= pc.MIN_PROVENANCE_KEY_LEN,
        "required_min_bytes": pc.MIN_PROVENANCE_KEY_LEN,
        "value_printed": False,
        "blocker": None
        if length >= pc.MIN_PROVENANCE_KEY_LEN
        else f"{pc.PROVENANCE_KEY_ENV} is shorter than {pc.MIN_PROVENANCE_KEY_LEN} bytes",
    }


def _gate_summary(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "file_sha256": sha256_file(path),
        "report_sha256": report.get("report_sha256"),
        "digest_verified": gate.verify_report_digest(report),
        "status": report.get("status"),
        "passed": report.get("passed"),
        "reasons": report.get("reasons"),
        "policy": {
            key: (report.get("policy") or {}).get(key)
            for key in (
                "gate_scope",
                "task_scope",
                "task_scope_reason",
                "required_tasks",
                "full_contract_required_tasks",
                "model_selection_declaration",
                "min_items_per_task",
                "near_dup_threshold_effective",
            )
        },
        "calibration_per_task_eligible": (report.get("calibration") or {}).get(
            "per_task_eligible"
        ),
        "calibration_n_eligible": (report.get("calibration") or {}).get("n_eligible"),
        "forbidden_all_pass": all(
            isinstance(entry, Mapping) and entry.get("passed") is True
            for entry in (report.get("forbidden") or {}).values()
        ),
        "cross_role_all_pass": all(
            isinstance(entry, Mapping) and entry.get("passed") is True
            for entry in (report.get("forbidden_cross_role") or {}).values()
        ),
    }


def _load_bundle(plan: Path, manifest: Path, split: str) -> dict[str, Any]:
    return gate.load_plan_bundle(
        plan, split=split, manifest=gate.load_manifest(manifest)
    )


def build_preflight(workspace: Path) -> dict[str, Any]:
    """Build the deterministic preflight report from the canonical workspace."""
    failures: list[str] = []
    r5 = workspace / "r5_shared_rubric_v3"
    nc = workspace / "r5_noul_choice_v3"
    paths = {
        "r5_v3_cal_plan": r5 / "plans/v3_calibration_plan.jsonl",
        "r5_v3_eval_plan": r5 / "plans/v3_eval_plan.jsonl",
        "r5_v3_train_plan": r5 / "plans/v3_train_plan.jsonl",
        "r5_v3_model_selection_plan": r5 / "plans/v3_model_selection_plan.jsonl",
        "r5_v3_cal_manifest": r5 / "manifests/calibration_manifest.json",
        "r5_v3_eval_manifest": r5 / "manifests/eval_manifest.json",
        "r5_v3_train_manifest": r5 / "manifests/train_manifest.json",
        "r5_v3_model_selection_manifest": r5
        / "manifests/model_selection_manifest.json",
        "r5_v3_gate_report": r5 / "reports/gate_r5_v3_report.json",
        "r5_nc_cal_plan": nc / "plans/v3_calibration_plan.jsonl",
        "r5_nc_eval_plan": nc / "plans/v3_eval_plan.jsonl",
        "r5_nc_cal_manifest": nc / "manifests/calibration_manifest.json",
        "r5_nc_eval_manifest": nc / "manifests/eval_manifest.json",
        "r5_nc_gate_report": nc / "reports/gate_noul_choice_task_scoped_report.json",
        "clean_v3_source": workspace / "krino-canonical-v3-clean.jsonl",
        "clean_v3_build_manifest": workspace / "canonical_v3_build.json",
    }
    # The NC independent audit is merged in the repo; the canonical host may
    # keep only the gate artifacts.  Resolve it from the workspace when present,
    # otherwise from this checkout, and record which copy was used.
    nc_audit_candidates = [
        (
            nc / "reports/r5_noul_choice_task_scoped_independent_audit.json",
            "canonical_workspace:r5_noul_choice_v3/reports/r5_noul_choice_task_scoped_independent_audit.json",
        ),
        (
            ROOT
            / "results/calibration/r5_noul_choice_v3/reports/r5_noul_choice_task_scoped_independent_audit.json",
            "repo:results/calibration/r5_noul_choice_v3/reports/r5_noul_choice_task_scoped_independent_audit.json",
        ),
    ]
    nc_audit_entry = next(
        ((path, label) for path, label in nc_audit_candidates if path.is_file()),
        None,
    )
    nc_audit = nc_audit_entry[0] if nc_audit_entry else None
    nc_audit_label = nc_audit_entry[1] if nc_audit_entry else None
    if nc_audit is not None:
        paths["r5_nc_independent_audit"] = nc_audit
    missing = [name for name, path in paths.items() if not path.is_file()]
    if nc_audit is None:
        missing.append("r5_nc_independent_audit")
    if missing:
        return {
            "schema": SCHEMA,
            "status": "BLOCKED_MISSING_ARTIFACTS",
            "missing": missing,
            "failures": [f"missing canonical artifact: {name}" for name in missing],
        }

    observed_hashes = {name: sha256_file(path) for name, path in paths.items()}
    expected_map = {
        "r5_v3_cal_plan": EXPECTED["r5_v3"]["cal_plan"],
        "r5_v3_eval_plan": EXPECTED["r5_v3"]["eval_plan"],
        "r5_v3_train_plan": EXPECTED["r5_v3"]["train_plan"],
        "r5_v3_model_selection_plan": EXPECTED["r5_v3"]["model_selection_plan"],
        "r5_v3_cal_manifest": EXPECTED["r5_v3"]["cal_manifest"],
        "r5_v3_eval_manifest": EXPECTED["r5_v3"]["eval_manifest"],
        "r5_v3_train_manifest": EXPECTED["r5_v3"]["train_manifest"],
        "r5_v3_model_selection_manifest": EXPECTED["r5_v3"]["model_selection_manifest"],
        "r5_v3_gate_report": EXPECTED["r5_v3"]["gate_report_file"],
        "r5_nc_cal_plan": EXPECTED["r5_nc"]["cal_plan"],
        "r5_nc_eval_plan": EXPECTED["r5_nc"]["eval_plan"],
        "r5_nc_cal_manifest": EXPECTED["r5_nc"]["cal_manifest"],
        "r5_nc_eval_manifest": EXPECTED["r5_nc"]["eval_manifest"],
        "r5_nc_gate_report": EXPECTED["r5_nc"]["gate_report_file"],
        "r5_nc_independent_audit": EXPECTED["r5_nc"]["independent_audit_file"],
        "clean_v3_source": SOURCE["clean_v3_sha256"],
        "clean_v3_build_manifest": SOURCE["build_manifest_sha256"],
    }
    for name, expected in expected_map.items():
        _check(
            observed_hashes[name] == expected,
            f"{name} sha256 mismatch",
            failures,
        )

    full_gate = _gate_summary(paths["r5_v3_gate_report"])
    nc_gate = _gate_summary(paths["r5_nc_gate_report"])
    _check(full_gate["digest_verified"] is True, "full gate report digest", failures)
    _check(
        full_gate["report_sha256"] == EXPECTED["r5_v3"]["gate_report_digest"],
        "full gate report digest value",
        failures,
    )
    _check(
        full_gate["status"] == "PASS"
        and full_gate["passed"] is True
        and full_gate["reasons"] == [],
        "full gate not PASS",
        failures,
    )
    _check(
        full_gate["policy"]["required_tasks"] == ["noul", "choice", "score"]
        and full_gate["policy"]["gate_scope"] is None,
        "full gate scope is not the three-task contract",
        failures,
    )
    _check(
        full_gate["forbidden_all_pass"] and full_gate["cross_role_all_pass"],
        "full gate forbidden/cross-role checks",
        failures,
    )
    _check(nc_gate["digest_verified"] is True, "NC gate report digest", failures)
    _check(
        nc_gate["report_sha256"] == EXPECTED["r5_nc"]["gate_report_digest"],
        "NC gate report digest value",
        failures,
    )
    _check(
        nc_gate["status"] == "PASS"
        and nc_gate["passed"] is True
        and nc_gate["reasons"] == [],
        "NC gate not PASS",
        failures,
    )
    _check(
        nc_gate["policy"]["gate_scope"] == "task_scoped"
        and nc_gate["policy"]["task_scope"] == ["noul", "choice"]
        and nc_gate["policy"]["required_tasks"] == ["noul", "choice"],
        "NC gate scope is not noul/choice task-scoped",
        failures,
    )
    _check(
        nc_gate["forbidden_all_pass"] and nc_gate["cross_role_all_pass"],
        "NC gate forbidden/cross-role checks",
        failures,
    )

    bundles = {
        "calibration": _load_bundle(
            paths["r5_v3_cal_plan"], paths["r5_v3_cal_manifest"], "calibration"
        ),
        "eval": _load_bundle(
            paths["r5_v3_eval_plan"], paths["r5_v3_eval_manifest"], "eval"
        ),
        "train": _load_bundle(
            paths["r5_v3_train_plan"], paths["r5_v3_train_manifest"], "train"
        ),
        "model_selection": _load_bundle(
            paths["r5_v3_model_selection_plan"],
            paths["r5_v3_model_selection_manifest"],
            "model_selection",
        ),
    }
    role_summary: dict[str, Any] = {}
    for role, bundle in bundles.items():
        role_summary[role] = {
            "rows": len(bundle["items"]),
            "masked_answerable_false": bundle["masked_total"],
            "per_task": dict(
                collections.Counter(str(i["q_type"]) for i in bundle["items"])
            ),
        }
    overlap: dict[str, Any] = {}
    for left, right in (
        ("calibration", "eval"),
        ("calibration", "train"),
        ("calibration", "model_selection"),
        ("eval", "train"),
        ("eval", "model_selection"),
        ("model_selection", "train"),
    ):
        key = f"{left}|{right}"
        overlap[key] = _role_overlap(bundles[left]["items"], bundles[right]["items"])
        for kind, count in overlap[key].items():
            if kind == "family":
                continue
            _check(count == 0, f"{key} {kind} overlap {count}", failures)
    _check(
        overlap["calibration|eval"]["family"] == 4,
        "R5 v3 cal/eval no longer share exactly four domain families",
        failures,
    )
    _check(
        overlap["calibration|train"]["family"] == 0
        and overlap["eval|train"]["family"] == 0,
        "train families overlap cal/eval",
        failures,
    )

    score = {
        "min_score_scale_items": pc.PREREG_MIN_SCORE_SCALE_ITEMS,
        "calibration": _score_scales(bundles["calibration"]["items"]),
        "eval": _score_scales(bundles["eval"]["items"]),
    }
    cal_scales = set(score["calibration"])
    eval_scales = set(score["eval"])
    score["calibration_scales"] = len(cal_scales)
    score["eval_scales"] = len(eval_scales)
    score["calibration_scales_ge_200"] = sum(
        n >= pc.PREREG_MIN_SCORE_SCALE_ITEMS for n in score["calibration"].values()
    )
    score["eval_scales_ge_200"] = sum(
        n >= pc.PREREG_MIN_SCORE_SCALE_ITEMS for n in score["eval"].values()
    )
    score["eval_scales_covered_by_calibration"] = len(eval_scales & cal_scales)
    score["eval_rows_covered_by_calibration"] = sum(
        n for scale, n in score["eval"].items() if scale in cal_scales
    )
    score["eval_rows"] = sum(score["eval"].values())
    _check(
        score["calibration_scales_ge_200"] == 4
        and score["eval_scales_ge_200"] == 4
        and score["eval_scales_covered_by_calibration"] == 4
        and score["eval_rows_covered_by_calibration"] == score["eval_rows"],
        "R5 score-scale coverage",
        failures,
    )

    nc_cal = _load_bundle(
        paths["r5_nc_cal_plan"], paths["r5_nc_cal_manifest"], "calibration"
    )
    nc_eval = _load_bundle(
        paths["r5_nc_eval_plan"], paths["r5_nc_eval_manifest"], "eval"
    )
    nc_score_rows = sum(
        1 for b in (nc_cal, nc_eval) for i in b["items"] if i["q_type"] == "score"
    )
    _check(nc_score_rows == 0, "NC plans contain score rows", failures)

    key_status = _provenance_key_status()
    if key_status["blocker"]:
        failures.append(key_status["blocker"])

    lineage = {
        "clean_v3": {key: SOURCE[key] for key in ("clean_v3_sha256", "clean_v3_rows")},
        "frozen_v2": {
            key: SOURCE[key] for key in ("frozen_v2_sha256", "frozen_v2_rows")
        },
        "denylist_sha256": SOURCE["denylist_sha256"],
        "build_manifest_sha256": SOURCE["build_manifest_sha256"],
        "v2_ancestor": True,
        "v2_ancestor_is_not_v2_contamination": True,
        "note": (
            "Clean V3 is a deterministic benchmark-family-allowed subset of frozen "
            "canonical V2 (62,421 of 234,285 rows), so it has literal V2 byte ancestry. "
            "The build policy excluded benchmark-family, execution/teacher and "
            "constructed-abstention rows; the independent denylist filter reproduced "
            "the exact clean hash. No V2 plan, V2 split label, or V2 row outside the "
            "nine pure-generation domains is used. This is a data-lineage statement, "
            "not an accepted-corpus or licensing decision."
        ),
        "training_admission": {
            "clean_training_handoff_status": "prepared_not_started",
            "v3_only_batch_accepted": False,
            "v2_salvage_eligible": 0,
            "accepted_training_corpus": False,
            "owner_generator_terms_decision_pending": True,
        },
        "gate_pass_is_not_training_admission": True,
    }

    fit_apply_contract = {
        "entrypoint": "model/scripts/rq2_post_calibration.py",
        "required_predictions": {
            "format": "JSONL; one row per plan row id",
            "fields": ["id", "q_type", "gold", "scores", "scores_rev"],
            "scores": "per-option logits in presented option order",
            "scores_rev": "per-option logits in reversed option order",
            "constraint": "score/gold/q_type must match the gated plan; eval ids must equal the eval bundle ids",
        },
        "cli": [
            "python model/scripts/rq2_post_calibration.py",
            "--cal-plan <workspace>/r5_shared_rubric_v3/plans/v3_calibration_plan.jsonl",
            "--cal-manifest <workspace>/r5_shared_rubric_v3/manifests/calibration_manifest.json",
            "--train-plan <workspace>/r5_shared_rubric_v3/plans/v3_train_plan.jsonl",
            "--eval-plan <workspace>/r5_shared_rubric_v3/plans/v3_eval_plan.jsonl",
            "--model-selection-plan <workspace>/r5_shared_rubric_v3/plans/v3_model_selection_plan.jsonl",
            "--cal-split calibration --eval-split eval --train-split train --model-selection-split model_selection",
            "--cal-predictions <real cal predictions.jsonl>",
            "--eval-predictions <real eval predictions.jsonl>",
            "--min-score-scale-items 200",
            "--artifact-out <out>/calibration_artifact.json",
            "--eval-out <out>/calibration_eval.json",
        ],
        "methods": {
            "noul": ["temperature", "binary_affine"],
            "choice": ["temperature"],
            "score": ["temperature", "ordinal_cumulative per rubric scale"],
        },
        "metrics": {
            "noul": ["nll_bernoulli", "brier_bernoulli", "ece_bernoulli", "accuracy"],
            "choice": ["nll_categorical", "brier_categorical", "ece_top1", "accuracy"],
            "score": [
                "nll_level",
                "brier_levels",
                "ece_level",
                "ece_level_by_level_count",
                "rps",
                "level_mae",
                "reliability",
            ],
            "uncertainty": [
                "task-native confidence/entropy",
                "risk-coverage from model/scripts/rq2_contract_eval.py",
                "abstention remains a separate instrument",
            ],
        },
        "provenance": {
            "env_var": pc.PROVENANCE_KEY_ENV,
            "required_min_bytes": pc.MIN_PROVENANCE_KEY_LEN,
            "artifact": "HMAC-SHA256 artifact seal; wrong/missing/short key fails closed",
            "operator_action": (
                "Set KRINO_CALIBRATION_PROVENANCE_KEY in the operator shell or a "
                "temporary secret store before fit/apply; never commit, print, or reuse "
                "the public test key in conftest.py."
            ),
        },
        "task_scoped_report_usable_for_fit_apply": False,
        "task_scoped_rejection": (
            "assert_gate_passed and fit_calibrators reject gate_scope=task_scoped; "
            "the NC PASS is admission evidence only, not a fit/apply unlock"
        ),
    }

    independent_eval_path = {
        "usable_without_v3_training": True,
        "eligible_current_assets": [
            {
                "asset": "R5 v3 gated eval plan",
                "sha256": EXPECTED["r5_v3"]["eval_plan"],
                "rows": role_summary["eval"]["rows"],
                "tasks": role_summary["eval"]["per_task"],
                "use": "held-out raw probability evaluation for any existing compatible checkpoint; no training licence decision needed for inference-only use, but the corpus remains un-admitted for training",
            },
            {
                "asset": "JevBench public easy/hard/original",
                "path": "data/benchmarks/jevbench/",
                "items": 231,
                "use": "existing zero-shot/reference readouts; independent of V2/V3 training",
            },
            {
                "asset": "authored144 / authored_holdout",
                "path": "data/benchmarks/openjev/",
                "items": [144, 255],
                "use": "independently authored evaluation references",
            },
        ],
        "blocked_assets": [
            "dev_800 and heldout_6400: V2-derived; not valid V3 selection/eval under the owner quarantine",
            "integrated_v3wave2_r1: leakage PASS only, accepted=false pending pkg/generator terms",
            "clean V2 salvage: eligible=0",
            "R5 full three-task fit/apply: blocked by missing real predictions and operator key",
        ],
        "minimal_next_step": (
            "Produce per-option scores and reversed-order scores for the R5 v3 cal/eval "
            "plans with a named existing checkpoint, then run the preflight again. "
            "Only the eval plan is needed for raw metrics; cal predictions are needed "
            "for a calibrated comparison."
        ),
    }

    report = {
        "schema": SCHEMA,
        "status": "BLOCKED_OPERATOR_KEY" if key_status["blocker"] else "READY",
        "failures": failures,
        "canonical_artifacts": {
            "observed_sha256": observed_hashes,
            "expected": expected_map,
            "nc_independent_audit_source": nc_audit_label,
            "all_hashes_match": not any(
                observed_hashes[name] != expected
                for name, expected in expected_map.items()
            ),
            "note": "Hashes verified read-only; the full and NC gates were not rerun.",
        },
        "gates": {"full_three_task": full_gate, "noul_choice_task_scoped": nc_gate},
        "roles": role_summary,
        "role_overlap": overlap,
        "score_scales": score,
        "lineage": lineage,
        "operator_key": key_status,
        "fit_apply_contract": fit_apply_contract,
        "independent_evaluation_path": independent_eval_path,
        "next_actions": [
            "Operator: provision KRINO_CALIBRATION_PROVENANCE_KEY (>=16 bytes) in the fit/apply environment; do not print or commit it.",
            "Independent model step: select a checkpoint on the model_selection role only; record model id, revision, code commit and plan hashes.",
            "Generate real cal/eval prediction JSONL for the R5 v3 plans; no placeholder scores.",
            "Run rq2_post_calibration.py fit/apply/evaluate with the key; verify HMAC and wrong-key refusal; report raw and calibrated metrics per task with uncertainty.",
        ],
        "non_claims": [
            "No calibration fit/apply or calibrated metric is produced by this preflight.",
            "No gate was rerun; prior PASS evidence is verified by hash/digest only.",
            "No model selection, training, GPU job or new study is started.",
            "Gate PASS is not accepted training corpus or licensing clearance.",
        ],
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="Canonical clean-calibration workspace containing r5_shared_rubric_v3 and r5_noul_choice_v3",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_preflight(args.workspace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "n_failures": len(report.get("failures", [])),
                "operator_key_present": report.get("operator_key", {}).get("present"),
                "out": str(args.out),
            },
            indent=1,
        )
    )
    return 0 if report["status"] in ("READY", "BLOCKED_OPERATOR_KEY") else 2


if __name__ == "__main__":
    raise SystemExit(main())
