"""Validate the independent R5 per-scale counts and gate-to-fit readiness record."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "experiments" / "r5_scale_counts_gate_to_fit_2026-12-21.json"
REPORT = ROOT / "research" / "344-r5-scale-counts-and-gate-to-fit-readiness.md"


def _git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), check=True, stdout=subprocess.PIPE
    ).stdout


def test_r5_record_digest_and_counts():
    raw = RECORD.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "e4807b985844c2f677cfa212278bb8fc3b1cbfc04407343610c95b3908a3978e"
    )
    data = json.loads(raw)
    assert data["schema"] == "krino.r5_scale_counts_gate_to_fit/1"
    body = {k: v for k, v in data.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert digest == data["report_sha256"]
    assert data["threshold"]["value"] == 200
    cal = data["score_scale_counts"]["calibration"]
    assert cal["score_items"] == 1957 and cal["scales"] == 394
    assert cal["scales_ge_200"] == 2 and cal["scales_below_200"] == 392
    assert cal["rows_in_fitted_scales"] == 1174
    assert cal["rows_in_below_200_scales"] == 783
    ev = data["score_scale_counts"]["eval"]
    assert ev["score_items"] == 2000 and ev["scales"] == 404
    assert ev["scales_shared_with_calibration"] == 0
    assert ev["scales_shared_with_calibration_fitted"] == 0
    assert ev["rows_covered_by_fitted_calibration_scales"] == 0
    readiness = data["gate_to_fit_readiness"]
    assert readiness["ready"] is False
    assert readiness["r5_scale_coverage_pass"] is False
    assert len(readiness["blockers"]) == 5
    assert any("prediction" in b for b in readiness["blockers"])
    assert any("KRINO_CALIBRATION_PROVENANCE_KEY" in b for b in readiness["blockers"])
    assert REPORT.exists()
    text = REPORT.read_text(encoding="utf-8")
    assert "未就绪" in text and "0 overlap" in text


def test_gate_pass_and_r5_threshold_source_evidence():
    data = json.loads(RECORD.read_text(encoding="utf-8"))
    gate = data["gate_pass"]
    raw = _git(
        "show", f"{gate['peer_commit']}:results/calibration/gate_v3_four_role_pass.json"
    )
    assert hashlib.sha256(raw).hexdigest() == gate["report_file_sha256"]
    report = json.loads(raw)
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert digest == gate["report_sha256"] == report["report_sha256"]
    assert report["status"] == "PASS" and report["reasons"] == []
    assert (
        len(report["calibration"]["eligible_ids"]) == gate["calibration_eligible_ids"]
    )
    # Source evidence preserved: plans unchanged and independent report bound.
    for role, expected in data["source_evidence"]["plans"].items():
        mraw = _git(
            "show",
            f"{gate['peer_commit']}:results/calibration/v3_four_role_manifests/{role}_manifest.json",
        )
        m = json.loads(mraw)
        assert m["plan_sha256"] == expected
        assert m["leakage_gate"] == "PASS"
    # R5 source constants remain present in the gate/fit implementation.
    code = _git(
        "show", f"{gate['peer_commit']}:model/scripts/rq2_post_calibration.py"
    ).decode("utf-8")
    assert "PREREG_MIN_SCORE_SCALE_ITEMS = 200" in code
    assert "eval score rubric scale" in code
    assert "was not fitted" in code


def test_r5_peer_artifacts_and_dry_run_hold():
    peer = "58fda62cdb1f14ace5390930e073a49a69b9c928"
    expected = {
        "v3_four_role_r5_scale_counts.json": "5e23a6bcde472118a2d598fc36896648f9dc598c494ae2807c197a7811d5e9da",
        "v3_four_role_calibration_dry_run.json": "292d5706a9314a84866def8e7199858963c779bc64c2516ffdd26ed2f78ad017",
        "contract_cli_fit_apply_cpu_fixture.json": "66a9cab0bdc8d7222264db3168cd4428355a144ae92ec8cf8b74157a753eb1d9",
        "v3_clean_training_handoff.json": "656fe4062fbe5d897c6c3644bae2222beec2cd384675bb6b87a3517ab49990e7",
        "v3_clean_train_dry_run_provenance.json": "e98a57392a5eff7967b8c92f798a0b5f81048c35f9bb2e11ba168c82118e58ce",
    }
    for name, sha in expected.items():
        raw = _git("show", f"{peer}:results/calibration/{name}")
        assert hashlib.sha256(raw).hexdigest() == sha
    r5 = json.loads(
        _git(
            "show",
            f"{peer}:results/calibration/v3_four_role_r5_scale_counts.json",
        )
    )
    body = {k: v for k, v in r5.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == r5["report_sha256"]
        == ("ea60c5e1e6b392eca92a6d60b12ba10e03769f30159a3452f1b427f283364b0b")
    )
    assert r5["eval_apply_gate"]["readiness"] == "BLOCKED_SCALE_MISMATCH"
    assert r5["roles"]["calibration"]["distinct_scales"] == 394
    assert r5["roles"]["calibration"]["ge_200_scales"] == 2
    assert r5["roles"]["calibration"]["lt_200_scales"] == 392
    dry = json.loads(
        _git(
            "show",
            f"{peer}:results/calibration/v3_four_role_calibration_dry_run.json",
        )
    )
    assert dry["fit"]["n_fit_items"] == 13611
    assert dry["fit"]["score_fitted_scales"] == 2
    assert dry["fit"]["score_not_fitted_scales"] == 392
    assert dry["apply"]["status"] == "REFUSED_CLOSED"
    assert dry["evaluation"]["status"] == "NOT_RUN"
    assert dry["key_handling"]["wrong_key_rejected"] is True
    assert dry["key_handling"]["secret_persisted"] is False
    handoff = json.loads(
        _git(
            "show",
            f"{peer}:results/calibration/v3_clean_training_handoff.json",
        )
    )
    assert handoff["status"] == "prepared_not_started"
    assert handoff["operator_key"]["present_in_environment"] is False
    assert handoff["operator_key"]["persisted_in_repo_or_workspace"] is False
    prov = json.loads(
        _git(
            "show",
            f"{peer}:results/calibration/v3_clean_train_dry_run_provenance.json",
        )
    )
    assert prov["train_rows"] + prov["val_rows"] + prov["eval_rows"] == 27896
    assert prov["split_report"]["groups"] == 798
    assert prov["plan_sha256"] == (
        "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139"
    )
