"""Regression test for the clean-vs-provisional V2 salvage audit."""

import json
from pathlib import Path

from data.v3.evidence.forensics.clean_salvage_audit import main


def test_clean_audit_refuses_provisional_generator_assumption(tmp_path, capsys):
    clean = tmp_path / "clean"; prov = tmp_path / "prov"; clean.mkdir(); prov.mkdir()
    def ledger(state, reason, old_id="x"):
        return {"old_id": old_id, "state": state, "reason": reason}
    (clean / "ledger.jsonl").write_text(json.dumps(ledger("eligible_pending_license", "license_unresolved:_generator_terms")) + "\n" + json.dumps(ledger("quarantined", "benchmark_family", "y")) + "\n")
    (prov / "ledger.jsonl").write_text(json.dumps(ledger("eligible", None)) + "\n" + json.dumps(ledger("quarantined", "benchmark_family", "y")) + "\n")
    for d, extra in ((clean, {"eligible": 0, "eligible_pending_license": 1, "batch_written": False, "accepted": False, "provisional_assumption": None}), (prov, {"eligible": 1, "eligible_pending_license": 0, "batch_written": True, "accepted": False, "provisional_assumption": {"_generator_terms": "permissive"}})):
        m = {"v2_status": "FAIL (unchanged)", "v2_corpus_sha256": "c", **extra}
        (d / "manifest.json").write_text(json.dumps(m))
    out = tmp_path / "out.json"
    assert main(["--clean-dir", str(clean), "--provisional-dir", str(prov), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["provisional_eligible_under_clean_policy"] == {"eligible_pending_license": 1}
    assert rep["non_eligible_mismatch_rows"] == 0
