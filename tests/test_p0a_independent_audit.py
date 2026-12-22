"""P0-A raw metrics and paired contrasts are independently exact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/p0a_independent_audit_2026-12-22.json"


def test_p0a_audit_counts_splits_and_exposure():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert d["schema"] == "krino.p0a_independent_audit/1"
    assert d["raw_recompute"]["seed42_cells"] == 64
    assert d["raw_recompute"]["seed43_cells"] == 40
    assert d["raw_recompute"]["seed42_paired"] == 80
    assert d["raw_recompute"]["seed43_paired"] == 20
    assert d["raw_recompute"]["paired_mismatches"] == 0
    assert d["raw_recompute"]["split_id_verification"]["test"].startswith(
        "primary eval IDs are exactly test.jsonl first 100"
    )
    assert d["raw_recompute"]["split_id_verification"]["test_tail39"].startswith(
        "tail IDs are exactly test.jsonl remaining 39"
    )
    for key in ("seed42", "seed43"):
        s = d["split_integrity"][key]
        assert s["test_tail_id_overlap"] == 0
        assert s["tail_is_remaining_39"] is True
        assert s["train_val_id_overlap"] == s["train_test_id_overlap"] == 0
    assert d["verdict"]["verified"].startswith("Raw per-item logs")
    assert "byte-for-byte" in d["verdict"]["verified"]
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
    for rel, want in d["artifacts_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel
