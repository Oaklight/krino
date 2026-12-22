"""R5 v3 exact-plan leakage PASS audit; manifests remain UNVERIFIED."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/r5_v3_independent_leakage_audit_2026-12-22.json"


def test_v3_audit_and_binding_hashes():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert d["schema"] == "krino.r5_v3_independent_leakage_audit/1"
    assert d["verdict"]["independent_leakage_verification"].startswith("PASS")
    assert d["verdict"]["manifest_leakage_gate_remaining"].startswith("UNVERIFIED")
    assert d["independent_checks"]["choice_noul_non_role_option_overlap"] == 0
    assert (
        d["independent_checks"]["near_duplicate_token5_independent"]["n_pairs_ge_0.8"]
        == 0
    )
    assert d["gate_verification"]["sole_reason_is_manifest_unverified"] is True
    assert (
        d["gate_verification"]["independent_rerun"][
            "byte_identical_to_committed_report"
        ]
        is True
    )
    assert (
        d["gate_verification"]["independent_rerun"]["report_sha256"]
        == "eb1dc8fa3f28507cf845011653780acb049cb11f270d8c525e26030a22a5b6de"
    )
    assert (
        d["gate_verification"]["report_sha256"]
        == d["gate_verification"]["recomputed_report_sha256"]
    )
    assert (
        d["candidate"]["plans"]["calibration"]["sha256"]
        == "a6d82521473071e4e9618078fffcaec8f45edc5c53f525c767a1fdc405962d8d"
    )
    assert (
        d["candidate"]["plans"]["eval"]["sha256"]
        == "25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2"
    )
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
