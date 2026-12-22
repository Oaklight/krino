import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/rq3_orders_k_independent_audit_2026-12-22.json"
ANALYSIS = ROOT / "results/rq3_orders_k_analysis.json"
PAIRED = ROOT / "results/rq3_orders_k_paired.json"


def test_audit_hash_and_verification():
    raw = AUDIT.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "4858b5b4480fdd08c178fbd6bc9c025c880deb89bc370476d54a94fcc0946f1c"
    )
    d = json.loads(raw)
    assert d["schema"] == "krino.rq3_orders_k_independent_audit/1"
    assert d["recomputation"]["verified"] is True
    assert d["recomputation"]["analysis_mismatches"] == 0
    assert d["raw_input"]["arms"] == 36
    assert d["committed_artifacts"]["paired_rows"] == 234
    assert d["committed_artifacts"]["paired_item_contrasts"] == 702
    assert (
        hashlib.sha256(ANALYSIS.read_bytes()).hexdigest()
        == d["committed_artifacts"]["analysis_sha256"]
    )
    assert (
        hashlib.sha256(PAIRED.read_bytes()).hexdigest()
        == d["committed_artifacts"]["paired_sha256"]
    )
    assert (
        "765" in d["recomputation"]["doc_discrepancy"]
        and "764" in d["recomputation"]["doc_discrepancy"]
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
