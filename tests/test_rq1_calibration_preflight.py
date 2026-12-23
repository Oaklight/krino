"""RQ1 formal calibration preflight and next-stage plan bindings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import rq1_calibration_preflight as pf

ROOT = Path(__file__).resolve().parent.parent
PRE = ROOT / "results/calibration/rq1_preflight/rq1_preflight_20261222.json"
PLAN = ROOT / "experiments/rq1_formal_calibration_plan_2026-12-22.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preflight_records_blocked_key_without_exposing_it():
    data = json.loads(PRE.read_text(encoding="utf-8"))
    assert data["schema"] == "krino.rq1_calibration_preflight/1"
    assert data["status"] == "BLOCKED_OPERATOR_KEY"
    assert data["failures"] == ["KRINO_CALIBRATION_PROVENANCE_KEY is not set"]
    assert data["canonical_artifacts"]["all_hashes_match"] is True
    assert data["operator_key"] == {
        "env_var": "KRINO_CALIBRATION_PROVENANCE_KEY",
        "present": False,
        "length_bytes": 0,
        "meets_minimum": False,
        "required_min_bytes": 16,
        "value_printed": False,
        "blocker": "KRINO_CALIBRATION_PROVENANCE_KEY is not set",
    }
    assert "krino-test-only" not in PRE.read_text(encoding="utf-8")


def test_preflight_preserves_both_gate_scopes_and_r5_coverage():
    data = json.loads(PRE.read_text(encoding="utf-8"))
    full = data["gates"]["full_three_task"]
    assert full["status"] == "PASS" and full["reasons"] == []
    assert full["digest_verified"] is True
    assert full["policy"]["required_tasks"] == ["noul", "choice", "score"]
    assert full["policy"]["gate_scope"] is None
    assert full["forbidden_all_pass"] and full["cross_role_all_pass"]
    nc = data["gates"]["noul_choice_task_scoped"]
    assert nc["status"] == "PASS" and nc["reasons"] == []
    assert nc["policy"]["gate_scope"] == "task_scoped"
    assert nc["policy"]["task_scope"] == ["noul", "choice"]
    score = data["score_scales"]
    assert score["calibration_scales_ge_200"] == 4
    assert score["eval_scales_ge_200"] == 4
    assert score["eval_scales_covered_by_calibration"] == 4
    assert score["eval_rows_covered_by_calibration"] == score["eval_rows"] == 1169


def test_preflight_lineage_and_admission_are_separate():
    data = json.loads(PRE.read_text(encoding="utf-8"))
    lineage = data["lineage"]
    assert lineage["v2_ancestor"] is True
    assert lineage["v2_ancestor_is_not_v2_contamination"] is True
    assert lineage["clean_v3"]["clean_v3_rows"] == 62421
    assert lineage["frozen_v2"]["frozen_v2_rows"] == 234285
    assert lineage["gate_pass_is_not_training_admission"] is True
    assert lineage["training_admission"]["accepted_training_corpus"] is False
    assert lineage["training_admission"]["v2_salvage_eligible"] == 0
    assert lineage["training_admission"]["v3_only_batch_accepted"] is False


def test_preflight_role_overlaps_and_eval_path():
    data = json.loads(PRE.read_text(encoding="utf-8"))
    assert data["role_overlap"]["calibration|eval"]["family"] == 4
    for pair, checks in data["role_overlap"].items():
        for kind in ("id", "canonical_id", "state_key", "state_sha256", "group"):
            assert checks[kind] == 0, (pair, kind)
    path = data["independent_evaluation_path"]
    assert path["usable_without_v3_training"] is True
    assert any("JevBench" in a["asset"] for a in path["eligible_current_assets"])
    assert any("dev_800" in b for b in path["blocked_assets"])


def test_preflight_script_refuses_to_print_key_and_handles_missing_workspace(tmp_path):
    report = pf.build_preflight(tmp_path)
    assert report["status"] == "BLOCKED_MISSING_ARTIFACTS"
    assert report["missing"]
    assert pf._provenance_key_status()["value_printed"] is False


def test_formal_plan_binds_hashes_and_blocks():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["schema"] == "krino.rq1_formal_calibration_plan/1"
    assert plan["status"] == "REGISTERED_BLOCKED_ON_OPERATOR_KEY_AND_REAL_PREDICTIONS"
    assert plan["verified_preconditions"]["r5_v3_full_gate"]["report_sha256"] == (
        "fdee29d6d2ccd49d36f92eb24f5a5a1ea79b33345e691b642ce41711f2f89890"
    )
    assert plan["verified_preconditions"]["r5_noul_choice_task_scoped"][
        "report_sha256"
    ] == ("3981fc09350ed83e6d4629876fca3d1ce35dc5a5c7740cc4ca6e99783ffd2ee7")
    assert plan["provenance"]["present_on_cpu_host"] is False
    assert plan["bounded_pilot"]["gpu"].startswith("No GPU")
    assert plan["v2_lineage_and_admission"]["gate_pass_scope"].startswith(
        "leakage/provenance only"
    )
    assert plan["calibration_fit"]["prereg_minimums"]["min_score_scale_items"] == 200


def test_plan_scale_counts_match_preflight_and_sum_to_eval_rows():
    """Regression for review finding: 297 vs 294 in the registered plan."""
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    pre = json.loads(PRE.read_text(encoding="utf-8"))
    coverage = plan["verified_preconditions"]["r5_score_coverage"]
    assert coverage["calibration_scales"] == pre["score_scales"]["calibration"]
    assert coverage["eval_scales"] == pre["score_scales"]["eval"]
    assert sum(coverage["eval_scales"].values()) == coverage["eval_rows"] == 1169
    assert coverage["eval_scales_sum_check"] == 1169
    assert sum(coverage["calibration_scales"].values()) == 1199
