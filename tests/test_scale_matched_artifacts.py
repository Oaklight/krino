"""Verify committed matched-scale raw artifacts without optional dependencies."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "experiments" / "matched_scale_corrected_20261223"
RESULTS = PACKAGE / "results"
EXPECTED_RAW_SHA256 = {
    "final_4b_random.json": "f02d4570aad88b4017da93bf4e725f3e8d1353a97591218a09d08ec1f6caec49",
    "final_4b_hard.json": "c4510f93d4584d5c3d26180f67f51a86252820d9e9c87d3d7917e030c6c719f8",
    "final_06b_random.json": "ef29f0f8a0c8cb98d86141bf1367841a0e26d7f22bc1390abcb875218e33c425",
    "final_06b_hard.json": "9ebc4d0bd5f480226cbbe01a1a40c864f2706108aaccd75c0fe880f16904598f",
}


def test_raw_artifact_hashes_and_final_cells():
    for name, expected in EXPECTED_RAW_SHA256.items():
        path = RESULTS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        payload = json.loads(path.read_text())
        assert payload["meta"]["artifact_role"] == "final"
        assert payload["meta"]["limit"] == 0
        assert payload["meta"]["n_items"] == 46
        assert payload["meta"]["seeds"] == [42, 43]
        assert set(payload["cells"]) == {"native", "32", "256"}
        assert all(len(cell["per_item"]) == 46 for cell in payload["cells"].values())


def test_independent_recomputation_and_protected_overlap():
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(PACKAGE / "independent_recompute.py"),
            "--root",
            str(PACKAGE),
            "--check",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "INDEPENDENT_RECOMPUTE_PASS 48" in completed.stdout
    assert "PROTECTED_OVERLAP_PASS 4" in completed.stdout


def test_primary_verifier_recomputes_committed_reports(tmp_path):
    raw = [RESULTS / name for name in EXPECTED_RAW_SHA256]
    output = tmp_path / "verify.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(PACKAGE / "verify_scale_matched_corrected.py"),
            *(str(path) for path in raw),
            "--require-final",
            "--source-rows",
            str(PACKAGE / "data" / "source_train_val.jsonl"),
            "--out",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(output.read_text())
    assert report["verified"] is True
    assert len(report["inputs"]) == 4
    assert all(
        cell["items"] == 46
        for artifact in report["inputs"]
        for cell in artifact["cells"].values()
    )
