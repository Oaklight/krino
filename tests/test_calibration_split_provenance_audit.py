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
REPORT_339 = ROOT / "research" / "339-calibration-split-source-verification.md"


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
    assert REPORT_339.exists()
    text339 = REPORT_339.read_text(encoding="utf-8")
    assert "a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf" in text339
    assert "not gate-ready" in text339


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
        # Post-audit PASS manifests are legitimate only at these exact
        # independently audited bytes: the four-role manifests (research
        # 342-343), the full R5 v3 manifests, and the NC-only task-scoped
        # manifests (bound to the independently merged audit in PR #421).
        # Any new PASS literal still fails this scan.
        audited_pass_sha = {
            "results/calibration/v3_four_role_plan_manifest.json": "ce2ee04cb3d3cc45",
            "results/calibration/v3_four_role_manifests/calibration_manifest.json": "959adb3575ee9c4b",
            "results/calibration/v3_four_role_manifests/eval_manifest.json": "c9bb163b8e51dad4",
            "results/calibration/v3_four_role_manifests/model_selection_manifest.json": "455a7b8d50124faf",
            "results/calibration/v3_four_role_manifests/train_manifest.json": "72031c0095c20fe8",
            "results/calibration/r5_shared_rubric_v1/model_selection_manifest.json": "455a7b8d50124faf",
            "results/calibration/r5_shared_rubric_v1/train_manifest.json": "72031c0095c20fe8",
            "results/calibration/r5_noul_choice_v3/manifests/model_selection_manifest.json": "455a7b8d50124faf",
            "results/calibration/r5_noul_choice_v3/manifests/train_manifest.json": "72031c0095c20fe8",
            "results/calibration/r5_noul_choice_v3/manifests/calibration_manifest.json": "e808b93eeebe306",
            "results/calibration/r5_noul_choice_v3/manifests/eval_manifest.json": "522e26036e8a575a",
            "results/calibration/r5_shared_rubric_v3/manifests/model_selection_manifest.json": "455a7b8d50124faf",
            "results/calibration/r5_shared_rubric_v3/manifests/train_manifest.json": "72031c0095c20fe8",
            "results/calibration/r5_shared_rubric_v3/manifests/calibration_manifest.json": "5c407647fb123871",
            "results/calibration/r5_shared_rubric_v3/manifests/eval_manifest.json": "18f7419c28c4810a",
        }
        if rel in audited_pass_sha:
            import hashlib

            assert (
                hashlib.sha256(path.read_bytes())
                .hexdigest()
                .startswith(audited_pass_sha[rel])
            ), rel
            continue
        assert not pass_re.search(text), rel
    assert data["scan"]["calibration_labeled_files"] == []
    assert data["scan"]["recipe_leakage_gate_status"] == "FAIL"


def test_source_byte_and_family_separation_verification():
    data = json.loads(AUDIT.read_text(encoding="utf-8"))
    sv = data["source_byte_verification"]["clean_v3"]
    assert (
        sv["sha256"]
        == sv["independent_allow_filter_sha256"]
        == ("a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf")
    )
    assert sv["bytes"] == 120801184 and sv["rows"] == 62421
    assert sv["build_manifest_sha256"] == (
        "5e1696c1e6254ba81d54cfe945b35c3d20e627a4df48cf907af17a63031f20ef"
    )
    assert sv["frozen_canonical_v2_sha256"] == (
        "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
    )
    assert sv["frozen_canonical_v2_rows"] == 234285
    assert sv["denylist_sha256"] == (
        "e9a9df6bdd395d290def8f72ce1aacc5b12d28e56019f8c5bb5e733b5b6af7d7"
    )
    assert sv["peer_audit_artifact_sha256"] == (
        "ee250c42d389d83f3df2ec7e50b208af80214cc57d96d49c350e3a7fa4fbd2bf"
    )
    peer_raw = _git(
        "show",
        f"{sv['peer_audit_artifact_commit']}:results/calibration/clean_split_source_audit.json",
    )
    assert hashlib.sha256(peer_raw).hexdigest() == sv["peer_audit_artifact_sha256"]
    fs = data["family_separation_verification"]
    assert fs["clean_rows"] == fs["unique_ids"] == 62421
    assert fs["original_splits"] == {"train": 62348, "test": 73}
    assert fs["groups"] == 1792 and fs["domains"] == 9
    orig = fs["original_split"]
    assert orig["straddling_groups"] == 61
    assert orig["rows_in_straddling_groups"] == 2127
    assert orig["test_rows_in_straddling_groups"] == 73
    assert orig["normalized_state_straddling_keys"] == 71
    assert orig["normalized_state_straddling_rows"] == 999
    cand = fs["candidate_assignment"]
    assert cand["cross_split_groups"] == 0
    assert cand["cross_split_normalized_states"] == 0
    assert cand["cross_split_exact_states"] == 0
    assert cand["cross_split_domains"] == 0
    assert cand["pairwise_normalized_overlap"] == {
        "calibration|eval": 0,
        "train|calibration": 0,
        "train|eval": 0,
    }
    total_rows = sum(cand[s]["rows"] for s in ("calibration", "eval", "train"))
    total_groups = sum(cand[s]["groups"] for s in ("calibration", "eval", "train"))
    total_norm = sum(
        cand[s]["normalized_states"] for s in ("calibration", "eval", "train")
    )
    assert (total_rows, total_groups, total_norm) == (62421, 1792, 5365)
    assert cand["calibration"] == {
        "domains": ["education_assessment", "game_strategy"],
        "rows": 13611,
        "groups": 392,
        "q_types": {"choice": 3870, "noul": 7784, "score": 1957},
        "normalized_states": 1174,
    }
    assert cand["eval"] == {
        "domains": ["multi_agent_coordination", "navigation_planning"],
        "rows": 13929,
        "groups": 400,
        "q_types": {"choice": 3929, "noul": 8000, "score": 2000},
        "normalized_states": 1199,
    }
    assert cand["train"]["rows"] == 34881
    assert cand["train"]["groups"] == 1000
    review = data["candidate_review"]
    assert review["status"] == "source_verified_family_separated_not_gate_ready"
    assert review["gate_run"] is False
    assert any("leakage_gate: PASS" in x for x in review["missing_before_gate"])
