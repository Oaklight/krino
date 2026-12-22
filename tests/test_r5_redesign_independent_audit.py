import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/r5_shared_rubric_v1_independent_audit_2026-12-22.json"


def test_audit_hash_and_leakage_verdict():
    raw = AUDIT.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "bb8fde927de8b0a070efc993800c72acaaa3b1d6a10fc407f4457f64ffd1414b"
    )
    d = json.loads(raw)
    assert d["schema"] == "krino.r5_shared_rubric_redesign_independent_audit/1"
    assert d["structural_checks_verified"] is True
    assert (
        d["candidate"]["builder_sha256"]
        == "8e48b73fc335163e9c2d8abf8f120f08164edc886a4896b50d0707160de444f4"
    )
    assert (
        d["candidate"]["build_manifest_sha256"]
        == "83123282a931165dd9f64686cbfe3f98ba45fa7d860c07721568106ccdac8b34"
    )
    assert (
        d["leakage_and_gate_findings"]["near_duplicate_token5"]["n_pairs_ge_0.8"] == 240
    )
    assert (
        d["leakage_and_gate_findings"]["choice_noul_non_role_option_overlap_count"]
        == 47
    )
    assert d["r5_readiness"]["all_calibration_score_scales_ge_200"] is True
    assert "NOT PASS" in d["verdict"]["independent_leakage_verdict"]
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
