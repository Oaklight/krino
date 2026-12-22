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


def test_bound_manifests_and_gate_pass_report():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    commit = "9d91003a554b116d378e492ec138670c219f9304"
    # Copied independent audit matches the bound report exactly.
    copied = _git(
        "show", f"{commit}:results/calibration/v3_four_role_independent_audit.json"
    )
    assert (
        hashlib.sha256(copied).hexdigest()
        == "7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6"
    )
    assert copied == AUDIT.read_bytes()
    manifest_hashes = {
        "calibration": "e67372a6e7e5e16ff57066d013746a06b7f93e6a55525343f555f9b1142f7ba4",
        "eval": "9e8008d26bd0e8707b9f18db5dd1ababc05cfcffba640d9dd29a80e1693e0ce8",
        "model_selection": "a32af946cc1c724298b46e9de1ccb2f76afa0e8de81d6adc980b173eec9526dc",
        "train": "eb8f754c6729356140d6061f55d1ea43957d038e0a0ecf0690df358f0ec596a9",
    }
    for role, expected_sha in manifest_hashes.items():
        raw = _git(
            "show",
            f"{commit}:results/calibration/v3_four_role_manifests/{role}_manifest.json",
        )
        assert hashlib.sha256(raw).hexdigest() == expected_sha
        m = json.loads(raw)
        assert m["leakage_gate"] == "PASS"
        assert m["plan_sha256"] == data["plans"][role]["plan_sha256"]
        binding = m["independent_leakage_report"]
        assert (
            binding["file_sha256"]
            == "7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6"
        )
        assert binding["report_sha256"] == data["report_sha256"]
        assert binding["commit"] == "7fb9cc45ed13ded5b0134165ac65568dc1feaaba"
    gate_raw = _git("show", f"{commit}:results/calibration/gate_v3_four_role_pass.json")
    assert (
        hashlib.sha256(gate_raw).hexdigest()
        == "795f83a3096e1ff285d695a5729c9096dc31f76e953a88afe8c0acc7e1268b32"
    )
    assert len(gate_raw) == 879668
    gate = json.loads(gate_raw)
    body = {k: v for k, v in gate.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert (
        digest
        == gate["report_sha256"]
        == "8e0262a0c7e85d4ab6922475a30d89367afee38c1cd1529cf3dde7248a71a83b"
    )
    assert gate["status"] == "PASS" and gate["passed"] is True and gate["reasons"] == []
    assert gate["calibration"]["manifest_leakage_gate"] == "PASS"
    assert len(gate["calibration"]["eligible_ids"]) == 13611
    assert gate["calibration"]["duplicate_option_text_ids"] == []
    assert gate["calibration"]["masked_answerable_false"] == 0
    for role in ("train", "eval", "model_selection"):
        assert gate["forbidden"][role]["passed"] is True
    assert all(v["passed"] for v in gate["forbidden_cross_role"].values())


def test_refreshed_manifests_and_rerun_gate_pass_report():
    commit = "5a2da8174c2adb5ee9a75f515ffa0a9012ee56e5"
    expected_manifests = {
        "calibration": "959adb3575ee9c4b73393194296566df638716731fe0a7788b46a4662fab1b68",
        "eval": "c9bb163b8e51dad4141e1a5c4643f494d4aad876adaaf82650c176854b97516e",
        "model_selection": "455a7b8d50124faf940946e1943f155e314f4bf533e9792e4134ad2c263505c8",
        "train": "72031c0095c20fe8db027adcec547aa636160c5b3812185497f80adbd5151988",
    }
    for role, expected in expected_manifests.items():
        raw = _git(
            "show",
            f"{commit}:results/calibration/v3_four_role_manifests/{role}_manifest.json",
        )
        assert hashlib.sha256(raw).hexdigest() == expected
        m = json.loads(raw)
        assert m["gate_status"] == "PASS" and m["leakage_gate"] == "PASS"
        assert m["independent_leakage_report"]["file_sha256"] == (
            "7d7a15dbe7b638229e9aeeae470e2fc5009f81ffe32a0b946d2cd72363be9aa6"
        )
    raw = _git("show", f"{commit}:results/calibration/gate_v3_four_role_pass.json")
    assert hashlib.sha256(raw).hexdigest() == (
        "b89fe21939eaba992466915fb74eacd4f417f652deea8476e7c609bfdc4c969f"
    )
    report = json.loads(raw)
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert (
        digest
        == report["report_sha256"]
        == ("0aa6515531e0ad35b75c749837fab12cdbf52f2ec70dedad042af8768b109258")
    )
    assert report["status"] == "PASS" and report["reasons"] == []
    assert report["calibration"]["manifest_sha256"] == (
        "b17cc6463d2ac5021ee7d21df2ce35df3d118ad980e5a3bd1c426507e9bd33fd"
    )
    assert all(v["passed"] for v in report["forbidden"].values())
    assert all(v["passed"] for v in report["forbidden_cross_role"].values())
    manifest = json.loads(
        _git("show", f"{commit}:results/calibration/v3_four_role_plan_manifest.json")
    )
    assert manifest["gate_report"]["report_sha256"] == report["report_sha256"]
