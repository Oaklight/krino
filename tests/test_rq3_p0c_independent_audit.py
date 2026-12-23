"""P0-C arithmetic is checked, but test-NLL selection blocks validity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/rq3_p0c_independent_audit_2026-12-22.json"


def test_p0c_audit_distinguishes_arithmetic_from_validity():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert (
        hashlib.sha256(raw).hexdigest()
        == "297d41be99dd4056d62e17da20c2156102fb0a7a16ed60aeb7989870486a2e91"
    )
    assert d["raw_recompute"]["paired_ci_mismatches"] == 0
    assert d["raw_recompute"]["per_item_accuracy_max_abs_diff"] == 0.0
    assert d["checkpoint_selection_validity"]["validation_split_present"] is False
    assert (
        d["checkpoint_selection_validity"]["val_only_checkpoint_selection_demonstrated"]
        is False
    )
    assert d["verdict"].startswith("Arithmetic verified; scientific validity blocked")
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )


def test_original_audit_remains_invalid_under_representation_invalidation():
    """The test-NLL audit and the later representation audit both stand."""
    invalidation = json.loads(
        (
            ROOT
            / "experiments/rq3_p0c_representation_mismatch_invalidation_2026-12-22.json"
        ).read_text()
    )
    assert invalidation["commits"]["invalid_original"] == "0a6f6aa"
    assert invalidation["registered_design"]["matched"] is False
    assert "INVALIDATED" in invalidation["verdict"]
