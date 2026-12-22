"""Final R5 v3 PASS: exact manifests/plans and independently verified report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/r5_v3_final_gate_audit_2026-12-22.json"


def test_final_gate_binding_and_pass():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert d["schema"] == "krino.r5_v3_final_gate_audit/1"
    assert d["binding"]["all_manifests_pass"] is True
    assert d["binding"]["bound_manifests"]["calibration"]["file_sha256"] == "5c407647fb123871c80c0db3019f7f74044a951d43038a4433c80d107b06317d"
    assert d["binding"]["bound_manifests"]["eval"]["file_sha256"] == "18f7419c28c4810ae139e3be17f885234c68534223c1d0866758b826c2787dcb"
    assert d["final_report"]["status"] == "PASS"
    assert d["final_report"]["passed"] is True
    assert d["final_report"]["reasons"] == []
    assert d["final_report"]["report_sha256"] == d["final_report"]["recomputed_report_sha256"]
    assert d["final_report"]["forbidden_all_pass"] is True
    assert d["final_report"]["cross_role_all_pass"] is True
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
