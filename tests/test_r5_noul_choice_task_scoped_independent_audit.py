"""R5 Noul/Choice-only task-scoped independent audit and binding evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/r5_noul_choice_task_scoped_independent_audit_2026-12-22.json"
GATE = ROOT / "results/calibration/r5_noul_choice_v3/reports/gate_noul_choice_task_scoped_unverified.json"


def _body_digest(d):
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def test_nc_audit_scope_hashes_and_score_exclusion():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert d["schema"] == "krino.r5_noul_choice_task_scoped_independent_audit/1"
    assert d["report_sha256"] == _body_digest(d)
    assert d["independent_checks"]["verified"] is True
    assert d["independent_checks"]["mismatches"] == []
    assert d["plans"]["calibration"]["sha256"] == (
        "0ca6425877cb88a9f89319f95710e036f8e8985357e740ef8c85bd4a399c37df"
    )
    assert d["plans"]["eval"]["sha256"] == (
        "6c1297b9fa1d3d1a2f82bbaee762c7f537cdc8f7a3384ddc68553dfca88e4652"
    )
    assert d["plans"]["calibration"]["q_type_rows"] == {"choice": 2279, "noul": 7956}
    assert d["plans"]["eval"]["q_type_rows"] == {"choice": 2232, "noul": 7828}
    assert d["plans"]["calibration"]["rows"] == 10235
    assert d["plans"]["eval"]["rows"] == 10060
    assert d["independent_checks"]["score_rows_present_in_nc_plans"] is False
    assert d["independent_checks"]["score_exclusion"][
        "nc_plans_equal_full_plans_minus_score_lines"
    ] is True
    assert d["independent_checks"]["score_exclusion"]["calibration"][
        "score_rows_excluded"
    ] == 1199
    assert d["independent_checks"]["score_exclusion"]["eval"]["score_rows_excluded"] == 1169
    assert d["independent_checks"]["score_exclusion"]["calibration"][
        "retained_records_byte_identical"
    ] is True
    assert d["independent_checks"]["score_exclusion"]["eval"][
        "retained_records_byte_identical"
    ] is True
    assert d["manifests"]["calibration"]["file_sha256"] == (
        "a21f555b010b2aadebeda362a4e5460de6bcdaf698c277d567872a94858d73bd"
    )
    assert d["manifests"]["eval"]["file_sha256"] == (
        "13c66164c770c2387a1d0358d3b43651c90c275c88893ed14db8c5cdcbb76842"
    )
    assert d["manifests"]["calibration"]["leakage_gate"] == "UNVERIFIED"
    assert d["manifests"]["eval"]["leakage_gate"] == "UNVERIFIED"
    # The audit records the candidate state. The owner has since bound the
    # same plans to PASS manifests and rerun the task-scoped gate; those
    # bytes are independently checked in test_r5_noul_choice_task_scoped_pass.
    pass_cal = json.loads(
        (ROOT / "results/calibration/r5_noul_choice_v3/manifests/calibration_manifest.json").read_text()
    )
    pass_ev = json.loads(
        (ROOT / "results/calibration/r5_noul_choice_v3/manifests/eval_manifest.json").read_text()
    )
    assert pass_cal["plan_sha256"] == d["plans"]["calibration"]["sha256"]
    assert pass_ev["plan_sha256"] == d["plans"]["eval"]["sha256"]
    assert pass_cal["leakage_gate"] == pass_ev["leakage_gate"] == "PASS"
    assert d["manifests"]["train"]["file_sha256"].startswith("72031c00")
    assert d["manifests"]["model_selection"]["file_sha256"].startswith("455a7b8d")


def test_nc_audit_leakage_and_task_scoped_gate_policy():
    d = json.loads(AUDIT.read_text())
    c = d["independent_checks"]
    assert c["structural"]["cross_role_ids"] == 0
    assert c["structural"]["cross_role_groups"] == 0
    assert c["structural"]["cross_role_state_key"] == 0
    assert c["structural"]["cross_role_state_sha256"] == 0
    assert c["option_overlap"]["non_role_n"] == 0
    assert c["near_duplicate_token5_independent"]["n_pairs_ge_0.8"] == 0
    assert c["near_duplicate_token5_independent"]["max_jaccard"] == 0.7302
    fb = c["near_duplicate_full_gate_fallback"]
    assert fb["n_pairs_ge_0.8"] == 0 and fb["max_jaccard"] == 0.7801
    assert c["forbidden_roles_all_pass"] is True
    assert c["forbidden_cross_role_all_pass"] is True
    for checks in (
        *c["forbidden_checks"].values(),
        *c["forbidden_cross_role_checks"].values(),
    ):
        assert checks["id_overlap"] == 0
        assert checks["canonical_id_overlap"] == 0
        assert checks["state_key_overlap"] == 0
        assert checks["state_sha256_overlap"] == 0
        assert checks["non_role_option_overlap"] == 0
        assert checks["near_dup_pairs"] == 0
    g = d["task_scoped_gate_verification"]
    assert g["byte_identical_to_committed_report"] is True
    assert g["report_sha256"] == (
        "a522d434869629f99baf1508d2ed4df70c0dce3f880afa15d193c4a5b483c6ba"
    )
    assert g["sole_reason_is_manifest_unverified"] is True
    assert g["status"] == "REFUSED" and g["passed"] is False
    assert g["policy"]["gate_scope"] == "task_scoped"
    assert g["policy"]["required_tasks"] == ["noul", "choice"]
    assert g["policy"]["task_scope"] == ["noul", "choice"]
    assert g["policy"]["full_contract_required_tasks"] == ["noul", "choice", "score"]
    assert g["full_gate_rejects_task_scoped_report"] is True
    assert d["verdict"]["full_three_task_contract"].startswith("NOT CLAIMED")
    assert d["verdict"]["manifest_leakage_gate_remaining"].startswith("UNVERIFIED")
    assert d["verdict"]["formal_calibration_status"].startswith("阻塞")
    assert d["verdict"]["full_r5_v3_gate"].startswith("Separate full three-task PASS")
    # The fit/apply isolation suite independently proves the full gate and
    # post-calibration path reject a task-scoped PASS report.
    iso = ROOT / "tests/test_rq2_post_calibration_isolation.py"
    assert "test_task_scoped_gate_report_cannot_reach_fit_apply" in iso.read_text()


def test_committed_task_scoped_probe_report_is_the_audited_one():
    d = json.loads(AUDIT.read_text())
    gate = json.loads(GATE.read_text())
    assert hashlib.sha256(GATE.read_bytes()).hexdigest() == d[
        "task_scoped_gate_verification"
    ]["report_file_sha256"]
    assert gate["report_sha256"] == _body_digest(gate)
    assert gate["report_sha256"] == d["task_scoped_gate_verification"]["report_sha256"]
    assert gate["reasons"] == [
        "calibration manifest leakage_gate must be PASS, got 'UNVERIFIED'"
    ]
