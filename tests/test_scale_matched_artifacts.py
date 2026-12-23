"""Verify committed matched-scale raw artifacts without optional dependencies."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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
    assert "PROTECTED_OVERLAP_PASS_WITH_CANDIDATE_DISCLOSURE 4" in completed.stdout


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


def test_check_rejects_missing_and_stale_reports_without_writing(tmp_path):
    package = tmp_path / "package"
    shutil.copytree(PACKAGE, package)
    repository = tmp_path / "repository"
    (repository / "experiments").mkdir(parents=True)
    (repository / "results" / "p0c_isolated_set").mkdir(parents=True)
    shutil.copy2(
        ROOT / "results" / "p0c_isolated_set" / "rows_split4.jsonl",
        repository / "results" / "p0c_isolated_set" / "rows_split4.jsonl",
    )
    package = repository / "experiments" / PACKAGE.name
    shutil.copytree(PACKAGE, package)
    script = package / "independent_recompute.py"

    def run_check():
        return subprocess.run(
            [sys.executable, "-I", str(script), "--root", str(package), "--check"],
            cwd=repository,
            text=True,
            capture_output=True,
            check=False,
        )

    target = package / "results" / "final_matched_scale_independent_recompute.json"
    original = target.read_bytes()
    target.unlink()
    missing = run_check()
    assert missing.returncode != 0
    assert not target.exists(), "--check recreated a missing report"

    target.write_bytes(original)
    target.write_text("{}", encoding="utf-8")
    stale = run_check()
    assert stale.returncode != 0
    assert target.read_text() == "{}", "--check overwrote a stale report"


def test_unique_view_report_has_no_duplicate_native_seed_dimension():
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(PACKAGE / "unique_scale_views.py"),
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
    report = json.loads((RESULTS / "final_matched_scale_unique_views.json").read_text())
    assert len(report["comparisons"]) == 42
    assert report["trained_head_comparisons"] == 36
    assert report["native_comparisons"] == 6
    assert report["trained_intervals_including_zero"] == 0
    assert report["native_intervals_including_zero"] == 2


def test_candidate_overlap_is_disclosed_not_hidden():
    report = json.loads(
        (RESULTS / "final_protected_overlap_independent.verify.json").read_text()
    )
    assert report["status"] == "PASS_WITH_CANDIDATE_TEXT_OVERLAP_DISCLOSED"
    for artifact in report["artifacts"]:
        mode = "random" if "random" in artifact["artifact"] else "hard"
        expected = 27 if mode == "random" else 10
        cell = artifact["cells"]["256"]
        assert cell["test_content_overlap_count"] == 0
        assert cell["protected_gold_text_overlap_count"] == expected
        assert len(cell["protected_gold_text_overlap"]) == expected


def test_runner_cache_checkpoint_provenance_and_cpu_regeneration():
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(PACKAGE / "verify_provenance.py"),
            "--check",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "PROVENANCE_PASS 6 caches 12 heads" in completed.stdout
    assert "CPU_RETRAIN_PASS 12 heads" in completed.stdout
    report = json.loads((RESULTS / "final_provenance.verify.json").read_text())
    assert report["status"] == "PASS"
    assert report["cpu_retraining"]["state_history_metadata_exact"] is True
    assert report["cpu_retraining"]["file_bytes_identical"] is False


def test_full_wrapper_rejects_stale_primary_report_without_writing(tmp_path):
    repository = tmp_path / "repository"
    package = repository / "experiments" / PACKAGE.name
    shutil.copytree(PACKAGE, package)
    target = package / "results" / "final_4b_pairwise.verify.json"
    original = target.read_bytes()
    target.write_text("{}", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(package / "verify_final_artifacts.py"),
        ],
        cwd=repository,
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert target.read_text() == "{}", "wrapper overwrote stale primary report"
    target.write_bytes(original)


def test_provenance_rejects_altered_retrain_flags_and_tensor(tmp_path):
    package = tmp_path / "package"
    shutil.copytree(PACKAGE, package)
    script = package / "verify_provenance.py"
    report = package / "provenance" / "cpu-retraining" / "retrain-verification.json"
    payload = json.loads(report.read_text())
    payload["runs"][0]["state_dict_exact"] = False
    report.write_text(json.dumps(payload), encoding="utf-8")
    manifest = package / "provenance" / "SHA256SUMS"
    lines = manifest.read_text().splitlines()
    import hashlib

    relative = report.relative_to(package / "provenance")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    lines = [
        f"{digest}  {relative}" if line.endswith(f"  {relative}") else line
        for line in lines
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-I", str(script), "--check"],
        cwd=package.parent.parent,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode != 0


def test_cross_python_ulp_difference_is_tolerated(tmp_path):
    package = tmp_path / "package"
    shutil.copytree(PACKAGE, package)
    target = package / "results" / "final_matched_scale_unique_views.json"
    report = json.loads(target.read_text())
    row = next(
        row
        for row in report["comparisons"]
        if row["distractors"] == "random"
        and row["K"] == "native"
        and row["arm"] == "tree_s42"
    )
    row["ci95"][1] = math.nextafter(row["ci95"][1], math.inf)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(package / "unique_scale_views.py"),
            "--root",
            str(package),
            "--check",
        ],
        cwd=package.parent.parent,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_scale_contract_collection_preserves_model_module_identity():
    code = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import model.scripts.train_residual as residual
import model.scripts.train_listwise as listwise
before = (residual, residual.split_items, residual.file_sha256)
import tests.test_scale_matched_corrected
import model.scripts.train_residual as after_residual
import model.scripts.train_listwise as after_listwise
assert after_residual is before[0]
assert after_residual.split_items is before[1]
assert after_residual.file_sha256 is before[2]
assert after_listwise.split_items is before[1]
print('IMPORT_STATE_RESTORED')
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 and "No module named 'torch'" in completed.stderr:
        pytest.skip("torch is not installed")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "IMPORT_STATE_RESTORED" in completed.stdout
