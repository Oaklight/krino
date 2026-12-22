"""Validate the independent RQ2 round-4 raw re-collection and alias repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/rq2_round4_recollect_independent_2026-12-22.json"
CELLS = ROOT / "results/rq2_highk_20261221/cells.json"


def test_audit_hash_and_alias_free_result():
    raw = AUDIT.read_bytes()
    d = json.loads(raw)
    assert (
        hashlib.sha256(raw).hexdigest()
        == "77dbc1440fc1fb3f44e4936405a46b6ee8c98d49e7479e1207d35019114e0144"
    )
    assert d["schema"] == "krino.rq2_round4_recollect_independent/1"
    assert d["collector_fix"]["old_cells"] == 94
    assert d["collector_fix"]["old_ok_cells"] == 80
    assert d["collector_fix"]["new_cells"] == 98
    assert d["collector_fix"]["new_ok_cells"] == 84
    assert d["collector_fix"]["unique_ok_per_item_sha"] == 84
    assert d["collector_fix"]["byte_identical_aliases_remaining"] == 0
    assert d["result"]["paired_contrasts"] == 150
    assert d["result"]["all_ok_gate_fail"] is True
    assert d["result"]["all_cells_exploratory"] is True
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )
    cells = json.loads(CELLS.read_text())
    assert len(cells) == 98
    assert sum(1 for c in cells if c["status"] == "ok") == 84
    assert len({c["per_item_sha256"] for c in cells if c["status"] == "ok"}) == 84
    assert not any(
        c["cell"].startswith("s44/") and c["cell"].endswith("/k304") for c in cells
    )
    for rel, want in d["result"]["artifact_hashes"].items():
        assert hashlib.sha256((CELLS.parent / rel).read_bytes()).hexdigest() == want
