"""Run the independent RQ2/RQ3 raw-artifact recomputation against committed evidence."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "recompute_rq2_rq3_evidence.py"
RECORD = ROOT / "experiments" / "rq2_rq3_raw_recompute_2026-12-21.json"


def test_recompute_script_matches_committed_record(tmp_path):
    out = tmp_path / "recompute.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out)],
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.returncode == 0, proc.stderr
    fresh = json.loads(out.read_text())
    recorded = json.loads(RECORD.read_text())
    assert fresh == recorded
    assert fresh["all_verified"] is True
    assert fresh["rq2_highk"]["cells"]["total"] == 98
    assert fresh["rq2_highk"]["cells"]["status_counts"] == {
        "budget": 2,
        "ok": 84,
        "refused": 12,
    }
    assert fresh["rq2_highk"]["cells"]["compact_rows"] == 8563
    assert fresh["rq2_highk"]["paired_battery"]["pairs_checked"] == 150
    assert fresh["rq2_highk"]["paired_canonical"]["comparisons_checked"] == 122
    assert fresh["rq2_highk"]["cells"]["unique_ok_per_item_sha"] == 84
    assert fresh["rq2_highk"]["cells"]["byte_identical_alias_cells"] == 0
    assert fresh["rq2_highk"]["raw_inventory"] == {
        "path": "results/rq2_highk_20261221/highk_raw_per_item_manifest.json",
        "sha256": "eb8480396698b6088a59e9ad39e67c36d01358302511c8efcbf2ad933ef84d99",
        "cells": 98,
        "raw_files": 98,
        "item_rows": 205512,
        "ok_item_rows": 201600,
        "missing_specs": 18,
        "mapping_mismatches": 0,
    }
    assert fresh["rq2_highk"]["checkpoint_inventory"] == {
        "path": "results/rq2_highk_20261221/checkpoint_inventory.json",
        "sha256": "88b54e69e60c6b631dcac18c16646b341841c1750da9d6f74d2570d75bb7740f",
        "n_checkpoints": 16,
        "total_bytes": 84218416,
        "validation_errors": 0,
    }
    assert fresh["rq2_highk"]["runs"] == {
        "all_completed_rc0": True,
        "completed": 106,
        "rows": 106,
        "running": 0,
    }
    assert fresh["rq2_arch_scaling"]["cells"]["cells_v2archplan.json"]["checked"] == 48
    assert fresh["rq3_position_bias_and_lmhead"]["trained_gated"]["checked"] == 32
    assert fresh["rq3_position_bias_and_lmhead"]["hardgate"]["checked"] == 24
    assert (
        fresh["rq3_position_bias_and_lmhead"]["lmhead_zero_shot"]["configs_checked"]
        == 84
    )
    assert fresh["rq3_learning_strategy"]["evidence_index"] == {
        "full_arms": 18,
        "ext_arms": 18,
        "alt_arms": 36,
        "alt24_arms": 24,
    }
    assert fresh["rq3_learning_strategy"]["raw_item_predictions_committed"] is False
    assert fresh["rq3_orders_k"]["verified"] is True
    assert fresh["rq3_orders_k"]["arms"] == 36
    assert fresh["rq3_orders_k"]["paired_rows"] == 234
    assert fresh["rq3_orders_k"]["paired_contrasts"] == 702
    assert fresh["rq3_orders_k"]["cross_k_n_by_subset"] == {
        "2": [1426],
        "3": [1426],
        "4": [764],
    }
    assert fresh["rq3_orders_k"]["raw_item_predictions_committed"] is False
    assert (ROOT / "research" / "341-rq2-rq3-raw-recompute.md").exists()
