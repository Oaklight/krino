"""Validate the review-branch evidence matrix and archive reachability snapshot."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "experiments" / "evidence_matrix_2026-12-21.json"
ARCHIVE = ROOT / "experiments" / "archive_reachability_2026-12-21.json"
PAPER = ROOT / "paper" / "evidence-index.md"
SCRIPT = ROOT / "scripts" / "check_archive_reachability.py"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


def test_evidence_matrix_schema_and_columns():
    data = json.loads(MATRIX.read_text(encoding="utf-8"))
    assert data["schema"] == "krino.evidence_matrix/1"
    assert data["columns"] == [
        "rq",
        "hypothesis",
        "runs",
        "raw_predictions",
        "configs",
        "stats",
        "threats",
    ]
    rows = data["rows"]
    assert rows and len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        for key in data["columns"]:
            value = row[key]
            assert value, (row["id"], key)
            if isinstance(value, list):
                assert all(str(v).strip() for v in value)
        assert row["evidence_refs"], row["id"]
        assert "V2" not in row["id"] or row["threats"]


def test_evidence_matrix_refs_exist():
    data = json.loads(MATRIX.read_text(encoding="utf-8"))
    missing = []
    for row in data["rows"]:
        for ref in row["evidence_refs"]:
            kind, target = ref["kind"], ref["target"]
            if kind == "path":
                if not (ROOT / target).exists():
                    missing.append((row["id"], target))
            elif kind == "git":
                assert re.match(r"^[0-9a-f]{7,40}:.+$", target), target
                proc = _git("cat-file", "-e", target)
                if proc.returncode != 0:
                    missing.append((row["id"], f"git:{target}"))
            else:
                missing.append((row["id"], f"unknown kind {kind}"))
    assert missing == []


def test_paper_evidence_index_has_matrix_and_archive_sections():
    text = PAPER.read_text(encoding="utf-8")
    assert (
        "## 1a. RQ → hypothesis → runs → raw predictions → configs → stats → threats"
        in text
    )
    assert "## 1b. Archive reachability snapshot" in text
    assert "experiments/evidence_matrix_2026-12-21.json" in text
    assert "experiments/archive_reachability_2026-12-21.json" in text
    assert "V2 leakage gate" in text and "FAIL" in text


def test_archive_reachability_booleans_match_recorded_shas():
    data = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert data["schema"] == "krino.archive_reachability/1"
    assert re.match(r"^[0-9a-f]{40}$", data["main_sha"])
    assert re.match(r"^[0-9a-f]{40}$", data["archive_sha"])
    for row in data["refs"]:
        assert re.match(r"^[0-9a-f]{40}$", row["sha"])
        main_ok = (
            _git("merge-base", "--is-ancestor", row["sha"], data["main_sha"]).returncode
            == 0
        )
        arch_ok = (
            _git(
                "merge-base", "--is-ancestor", row["sha"], data["archive_sha"]
            ).returncode
            == 0
        )
        assert row["reachable_from_main"] is main_ok, row["ref"]
        assert row["reachable_from_archive"] is arch_ok, row["ref"]
    unreachable = set(data["active_unarchived_refs"])
    expected = {
        r["ref"]
        for r in data["refs"]
        if not r["reachable_from_main"] and not r["reachable_from_archive"]
    }
    assert unreachable == expected


def test_manifest_archive_refs_exist_and_reach_archive_head():
    data = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert data["manifest_archive_refs"]
    for row in data["manifest_archive_refs"]:
        assert row["exists"] is True, row
        assert row["reachable_from_archive"] is True, row


def test_reachability_script_reproduces_schema_and_manifest_status():
    data = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert SCRIPT.exists()
    out = subprocess.run(
        [
            "python3",
            str(SCRIPT),
            "--repo",
            str(ROOT),
            "--main-ref",
            data["main_sha"],
            "--archive-ref",
            data["archive_sha"],
            "--exclude-ref",
            "refs/heads/review/evidence-matrix-20261221",
        ],
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    fresh = json.loads(out.stdout)
    assert fresh["schema"] == "krino.archive_reachability/1"
    assert fresh["main_sha"] == data["main_sha"]
    assert fresh["archive_sha"] == data["archive_sha"]
    assert len(fresh["manifest_archive_refs"]) == len(data["manifest_archive_refs"])
    assert all(
        r["exists"] and r["reachable_from_archive"]
        for r in fresh["manifest_archive_refs"]
    )
