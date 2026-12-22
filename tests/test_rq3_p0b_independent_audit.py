"""Verify the independent P0-B raw paired audit and committed evidence hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/rq3_p0b_independent_audit_2026-12-22.json"


def test_p0b_audit_hash_and_raw_verification():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert d["schema"] == "krino.rq3_p0b_independent_audit/1"
    assert d["raw_evaluation"]["arms_per_seed"] == 8
    assert d["raw_evaluation"]["all_meta_file_sha256_match"] is True
    assert d["independent_paired_recompute"]["seed45_exact_mismatches"] == 0
    assert d["independent_paired_recompute"]["seed46_exact_mismatches"] == 0
    assert d["independent_paired_recompute"]["seed45_pairs"] == 52
    assert d["independent_paired_recompute"]["seed46_pairs"] == 52
    assert d["flip_metric_discrepancy"]["choice_n"] == 1427
    assert d["verdict"]["p0b"].startswith("NEGATIVE")
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(raw).hexdigest()
        == hashlib.sha256(
            json.dumps(d, sort_keys=True, indent=1).encode() + b"\n"
        ).hexdigest()
    )
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
    for rel, want in d["committed_artifacts"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel
