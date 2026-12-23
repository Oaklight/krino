"""P0-C val-selection correction is verified; original test-selected fits stay invalid."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/rq3_p0c_valselect_independent_audit_2026-12-22.json"


def test_valselect_audit_and_correction():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert (
        hashlib.sha256(raw).hexdigest()
        == "b28ae9b75883b55df874beef930c3d4ad89dfad878ee38d0342c850a93f511d4"
    )
    assert d["schema"] == "krino.p0c_valselect_independent_audit/1"
    assert d["selection_verification"]["test_nll_selection_in_corrected_code"] is False
    assert d["selection_verification"]["original_413_invalid_for_inference"] is True
    assert d["selection_verification"]["val_epochs"]["isolated_set_s42"] == 3
    assert d["raw_recompute"]["per_item_accuracy_max_abs_diff"] == 0.0
    assert d["raw_recompute"]["paired_ci_mismatches"] == 0
    assert d["raw_recompute"]["mixed_split_groups"] == 0
    assert d["verdict"].startswith("VALIDATED as a corrected exploratory diagnostic")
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


def test_valselect_audit_is_superseded_by_representation_mismatch_invalidation():
    """The val-only audit remains valid for selection, not the factorial."""
    invalidation = json.loads(
        (
            ROOT
            / "experiments/rq3_p0c_representation_mismatch_invalidation_2026-12-22.json"
        ).read_text()
    )
    assert invalidation["schema"] == "krino.p0c_representation_mismatch_invalidation/1"
    assert invalidation["disposition"]["factorial_2x2"].startswith("INVALIDATED")
    assert (
        invalidation["prior_audits"]["valselect"]
        == "experiments/rq3_p0c_valselect_independent_audit_2026-12-22.json (val-only selection)"
    )
    assert (
        "did not compare the causal training cache"
        in invalidation["prior_audits"]["miss"]
    )
    note = (
        ROOT / "research/416-p0c-representation-mismatch-invalidation.md"
    ).read_text()
    assert "representation mismatch" in note.lower()
