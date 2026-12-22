"""Validate the independent calibration-split provenance audit record."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments" / "calibration_split_provenance_2026-12-21.json"
REPORT = ROOT / "research" / "338-calibration-split-provenance-audit.md"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def test_audit_schema_and_required_evidence():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert data["schema"] == "krino.calibration_split_provenance/1"
    assert data["clean_calibration_split_found"] is False
    assert data["blocker"]
    assert len(data["required_evidence"]) >= 5
    assert any("leakage_gate: PASS" in x for x in data["required_evidence"])
    assert REPORT.exists()
    text = REPORT.read_text(encoding="utf-8")
    assert "source bytes" in text and "leakage_gate: PASS" in text
    assert "阻塞" in text


def test_v2_refusal_artifact_and_digest():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    v2 = data["v2_refusal"]
    raw = _git("show", f"{v2['artifact_commit']}:{v2['path']}")
    assert hashlib.sha256(raw).hexdigest() == v2["file_sha256"]
    report = json.loads(raw)
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
    ).hexdigest()
    assert digest == v2["report_sha256"] == report["report_sha256"]
    assert report["status"] == "REFUSED" and report["passed"] is False
    assert report["policy"]["model_selection_declaration"] == "operator_attested_absent"
    assert report["policy"]["min_items_per_task_required"] == 1
    assert (
        report["forbidden"]["eval"]["per_task_eligible"] == v2["eval_per_task_eligible"]
    )
    assert report["calibration"]["source_sha256"] == v2["calibration_source_sha256"]
    assert len(report["reasons"]) == v2["n_refusal_reasons"]


def test_v3_candidates_have_no_calibration_split_or_gate_pass_manifest():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in data["candidates"]}
    for cid, rel, require_no_cal in (
        (
            "v3_train_dev_manifest",
            "results/v3_production/V3_TRAIN_DEV_MANIFEST.v1.json",
            True,
        ),
        (
            "v3only_1098_batch_manifest",
            "results/v3_production/v3only_1098_batch_manifest.json",
            True,
        ),
        (
            "v3gen_only_integrated_manifest",
            "results/v3_production/integrated_v3gen_only_manifest.json",
            True,
        ),
        (
            "v3gen_plus_v2_provisional_manifest",
            "results/v3_production/integrated_provisional_v2plus_v3gen_manifest.json",
            True,
        ),
        ("v3_stage100_manifest", "results/v3_production/stage100_manifest.json", True),
        (
            "jevbench_panel2_dev_fit_config_338",
            "results/jevbench/panel2_calibration_config_338.json",
            True,
        ),
    ):
        c = by_id[cid]
        assert c["paths"] == [rel]
        assert _sha(ROOT / rel) == c["manifest_sha256"]
        payload = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        if require_no_cal:
            assert c["calibration_label"] is False
            encoded = json.dumps(payload).lower()
            for key in ('"split"', '"internal_split"'):
                assert key not in encoded or '"calibration"' not in encoded
    v1 = json.loads(
        (ROOT / "results/v3_production/V3_TRAIN_DEV_MANIFEST.v1.json").read_text()
    )
    assert "leakage_gate" not in v1
    assert set(v1["files"]) == {
        "dev_full",
        "dev_independently_gated",
        "train_full",
        "train_independently_gated",
    }
    v3 = json.loads(
        (ROOT / "results/v3_production/v3only_1098_batch_manifest.json").read_text()
    )
    assert "leakage_gate" not in v3
    assert set(v3["full"]) == {"train", "dev"}
    assert "same-state sibling pairs" in v3["independent_gate"]["known_issue"]
    assert not (ROOT / "results/v3_production/gate_v3only_998.json").exists()
    assert not (ROOT / "results/v3_production/gate_v3only_1098.json").exists()
    cfg = json.loads(
        (ROOT / "results/jevbench/panel2_calibration_config_338.json").read_text()
    )
    assert cfg["fit"]["fit_dataset"] == "dev"
    assert cfg["fit"]["never_fit_on"] == "jevbench"
    assert "leakage_gate" not in json.dumps(cfg)


def test_scan_has_no_calibration_label_and_no_literal_gate_pass():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert "calibration" not in {
        s.lower() for s in data["scan"]["committed_data_split_labels"]
    }
    files = _git("ls-files").decode("utf-8").splitlines()
    assert len(files) >= 1500
    cal_re = re.compile(
        r'"\s*(?:split|internal_split)\s*"\s*:\s*"(?:calibration|calib|cal)"'
    )
    pass_re = re.compile(r'"\s*leakage_gate\s*"\s*:\s*"PASS"')
    for rel in files:
        if not rel.endswith((".json", ".jsonl")):
            continue
        if not rel.startswith(("data/", "results/", "experiments/")):
            continue
        path = ROOT / rel
        if path.stat().st_size > 2_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not cal_re.search(text), rel
        assert not pass_re.search(text), rel
    assert data["scan"]["calibration_labeled_files"] == []
    assert data["scan"]["recipe_leakage_gate_status"] == "FAIL"
