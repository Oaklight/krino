"""Validate the independent four-role V3 leakage audit record against peer artifacts."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments" / "v3_four_role_independent_leakage_audit_2026-12-21.json"
REPORT = ROOT / "research" / "340-v3-four-role-independent-review.md"


def _git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=str(ROOT), check=True, stdout=subprocess.PIPE
    ).stdout


def test_audit_digest_and_binding():
    raw = AUDIT.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6"
    )
    data = json.loads(raw)
    assert data["schema"] == "krino.independent_v3_four_role_leakage_audit/1"
    body = {k: v for k, v in data.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert digest == data["report_sha256"]
    assert data["verdict"]["independent_leakage_verification"].startswith("PASS")
    assert data["verdict"]["manifest_leakage_gate_remaining"].startswith("UNVERIFIED")
    assert data["verdict"]["formal_calibration_status"] == "阻塞"
    assert REPORT.exists()
    assert "Independent" in REPORT.read_text(encoding="utf-8")


def test_source_split_and_plan_hashes_match_peer_commit():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    peer = data["peer_gate_report_verification"]["commit"]
    manifest = json.loads(
        _git("show", f"{peer}:results/calibration/v3_four_role_plan_manifest.json")
    )
    assert (
        manifest["source_corpus"]["sha256"] == data["source_bytes"]["clean_v3_sha256"]
    )
    assert (
        manifest["role_assignment"]["sha256"]
        == data["four_role_split"]["role_assignment_sha256"]
    )
    for role in ("calibration", "eval", "model_selection", "train"):
        expected = data["plans"][role]
        m = manifest["plans"][role]
        assert m["plan_sha256"] == expected["plan_sha256"]
        assert m["plan_bytes"] == expected["bytes"]
        assert m["plan_records"] == expected["records"]
        assert m["plan_rows"] == expected["rows"]
        assert m["manifest_sha256"] == expected["manifest_sha256"]
        assert m["leakage_gate"] == "UNVERIFIED"
    roles = ("calibration", "eval", "model_selection", "train")
    assert (
        sum(data["plans"][r]["bytes"] for r in roles)
        == data["plans"]["plan_all"]["bytes"]
    )
    assert (
        sum(data["plans"][r]["records"] for r in roles)
        == data["plans"]["plan_all"]["lines"]
    )


def test_leakage_and_option_overlap_results_and_gate_report():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    roles = ("calibration", "eval", "model_selection", "train")
    pairs = [f"{a}|{b}" for i, a in enumerate(roles) for b in roles[i + 1 :]]
    assert set(data["near_duplicates"]["results"]) == set(pairs)
    for pair, res in data["near_duplicates"]["results"].items():
        assert res["token5_hits_ge_0_8"] == 0, pair
        assert res["char5_hits_ge_0_8"] == 0, pair
        assert res["max_char5_jaccard"] < 0.8, pair
    assert set(data["option_overlap"]["results"]) == set(pairs)
    for pair, res in data["option_overlap"]["results"].items():
        assert res == {
            "non_role_overlaps": 0,
            "role_only_overlaps": 2,
            "score_rubric_overlaps": 0,
        }, pair
    assert data["plans"]["content_matches_four_role_corpus"] is True
    assert data["plans"]["plan_parse_and_content_mismatches"] == 0
    gate = data["peer_gate_report_verification"]
    raw = _git(
        "show", f"{gate['commit']}:results/calibration/gate_v3_four_role_refused.json"
    )
    assert hashlib.sha256(raw).hexdigest() == gate["file_sha256"]
    assert len(raw) == gate["file_bytes"]
    report = json.loads(raw)
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert digest == gate["report_sha256"] == report["report_sha256"]
    assert report["status"] == "REFUSED" and report["passed"] is False
    assert report["reasons"] == gate["reasons"]
    assert len(report["reasons"]) == 1
    assert report["forbidden"]["eval"]["passed"] is True
    assert report["forbidden"]["train"]["passed"] is True
    assert report["forbidden"]["model_selection"]["passed"] is True
    assert all(v["passed"] for v in report["forbidden_cross_role"].values())
