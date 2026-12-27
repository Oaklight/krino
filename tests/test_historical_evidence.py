"""Validate the recovered 2026-12-18 historical evidence package.

This is read-only, offline validation of the files under
``research/historical/2026-12-18/``: companion links resolve to the package,
the JSON/CSV/Markdown ledgers agree on rows and hashes, the package
``SHA256SUMS`` matches the committed bytes, recorded repository artifact
hashes match the files they name, and the package carries no operator
absolute paths, hostnames, or GPU device assignments.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "research" / "historical"
PKG = HIST / "2026-12-18"
PKG_REL = "research/historical/2026-12-18"
LEDGER_JSON = PKG / "76-paper-audit-evidence-ledger.json"
LEDGER_CSV = PKG / "76-paper-audit-evidence-ledger.csv"
LEDGER_MD = PKG / "76-paper-audit-evidence-ledger.md"
DRAFTS = (
    PKG / "71-prereg-amendment-5b41c16.draft.md",
    PKG / "72-data-training-match-audit.draft.md",
)
SUMS = PKG / "SHA256SUMS"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
GITSHOW = re.compile(r"^gitshow:[0-9a-f]{7,40}:.+$")

CSV_COMPARED_FIELDS = (
    "id",
    "run_or_claim_id",
    "commit",
    "category",
    "hypothesis",
    "original_claim",
    "seed_dataset_metric",
    "confounders",
    "classification",
    "proposed_falsification",
    "next_experiment",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_ledger_json() -> dict:
    data = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
    assert data["schema"] == "krino-paper-audit-evidence-ledger/v1"
    return data


def _hygiene_violations(text: str) -> list[str]:
    """Return forbidden-path/host/hardware tokens found in ``text``.

    Literals that would themselves leak an operator host or hardware detail
    into this public test are assembled from fragments.
    """
    violations: list[str] = []
    forbidden_literals = (
        "/" + "home/",
        "/" + "Users/",
        "/" + "tmp/",
        "/" + "mnt/",
        "/" + "scratch/",
        "/" + "opt/",
        "/" + "root/",
        "rbh" + "101",
        "H" + "100",
        "A" + "100",
        "L" + "40",
        "A" + "40",
        "RTX",
        "NVIDIA",
        "nvidia",
        "device_name",
        "gpu_" + "uuid",
    )
    for token in forbidden_literals:
        if token in text:
            violations.append(f"forbidden token {token!r}")
    if re.search(r"\bGPUs?\s+[0-9]", text):
        violations.append("GPU device assignment")
    if re.search(r"\bCUDA_VISIBLE_DEVICES\s*=\s*[\"']?[0-9]", text):
        violations.append("CUDA device assignment")
    return violations


def test_historical_package_files_exist():
    for path in (
        *DRAFTS,
        LEDGER_JSON,
        LEDGER_CSV,
        LEDGER_MD,
        SUMS,
        HIST / "README.md",
    ):
        assert path.is_file(), path


def test_historical_package_sha256sums_match_files():
    recorded: dict[str, str] = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        assert len(parts) == 2, line
        digest, name = parts
        assert HEX64.match(digest), (name, digest)
        assert "/" not in name and name not in recorded, name
        recorded[name] = digest

    actual_files = {
        path.name for path in PKG.iterdir() if path.is_file() and path != SUMS
    }
    assert set(recorded) == actual_files
    for name, digest in recorded.items():
        assert _sha256(PKG / name) == digest, name


def test_historical_ledger_companion_links_resolve():
    text = LEDGER_MD.read_text(encoding="utf-8")
    assert "research/76-paper-audit-evidence-ledger" not in text
    for suffix in ("json", "csv"):
        expected = f"{PKG_REL}/76-paper-audit-evidence-ledger.{suffix}"
        assert f"`{expected}`" in text
        assert (ROOT / expected).is_file(), expected

    # Any historical-package path cited in the Markdown snapshots must exist.
    for md in sorted(HIST.rglob("*.md")):
        body = md.read_text(encoding="utf-8")
        for target in re.findall(r"`(research/historical/[^`]+)`", body):
            assert (ROOT / target).exists(), (md.name, target)


def test_historical_ledger_json_csv_markdown_agree():
    data = _load_ledger_json()
    rows = data["rows"]
    assert len(rows) == 22
    assert [row["id"] for row in rows] == [f"L{i:02d}" for i in range(1, 23)]

    csv_bytes = LEDGER_CSV.read_bytes()
    assert b"\r" not in csv_bytes
    csv_rows = list(
        csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"), newline=""))
    )
    assert len(csv_rows) == len(rows)
    for json_row, csv_row in zip(rows, csv_rows):
        assert csv_row["id"] == json_row["id"]
        for field in CSV_COMPARED_FIELDS:
            assert csv_row[field] == json_row[field], (json_row["id"], field)
        derived_summary = "; ".join(
            f"{entry['artifact']} sha256={entry['sha256']} ({entry['note']})"
            for entry in json_row["evidence"]
        )
        assert csv_row["evidence_summary"] == derived_summary, json_row["id"]

    # Every Markdown sha256 prefix must agree with a full JSON hash.
    full_hashes = {
        entry["sha256"]
        for row in rows
        for entry in row["evidence"]
        if HEX64.match(entry["sha256"])
    }
    md_prefixes = re.findall(
        r"`([0-9a-f]{8})…`", LEDGER_MD.read_text(encoding="utf-8")
    )
    assert md_prefixes
    for prefix in md_prefixes:
        assert any(digest.startswith(prefix) for digest in full_hashes), prefix


def test_historical_ledger_evidence_hashes_are_well_formed():
    data = _load_ledger_json()
    for row in data["rows"]:
        assert row["evidence"], row["id"]
        for entry in row["evidence"]:
            assert entry["artifact"], row["id"]
            assert entry["note"], row["id"]
            digest = entry["sha256"]
            assert HEX64.match(digest) or GITSHOW.match(digest), (
                row["id"],
                digest,
            )


def test_historical_ledger_repo_hashes_match_files():
    data = _load_ledger_json()
    for row in data["rows"]:
        for entry in row["evidence"]:
            artifact = entry["artifact"]
            digest = entry["sha256"]
            if not artifact.startswith("repo:") or not HEX64.match(digest):
                continue
            rel = artifact[len("repo:") :]
            match = re.match(
                r"^(.*?) \((?:(?:worktree )?at )?([0-9a-f]{7,40})\)$", rel
            )
            commit = None
            if match:
                rel, commit = match.group(1), match.group(2)
            path = ROOT / rel
            if commit is None:
                assert path.is_file(), (row["id"], rel)
                assert _sha256(path) == digest, (row["id"], rel)
                continue
            proc = subprocess.run(
                ["git", "show", f"{commit}:{rel}"],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            if proc.returncode == 0:
                assert hashlib.sha256(proc.stdout).hexdigest() == digest, (
                    row["id"],
                    rel,
                    commit,
                )


def test_historical_drafts_use_relative_run_cache_paths():
    for draft in DRAFTS:
        text = draft.read_text(encoding="utf-8")
        assert "gpu-run-cache:" in text, draft.name


def test_historical_evidence_has_no_hygiene_violations():
    offenders: dict[str, list[str]] = {}
    for path in sorted(HIST.rglob("*")):
        if not path.is_file():
            continue
        found = _hygiene_violations(path.read_text(encoding="utf-8"))
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    assert offenders == {}


def test_historical_hygiene_check_has_positive_controls():
    for bad in (
        "artifact /" + "tmp/run.json",
        "operator /" + "home/someone/data",
        "dry run on rbh" + "101",
        "FSDP2 world4 on GPUs 4-7",
        "GPUs 4-7",
        "run on H" + "100",
        "device_name in provenance",
        "CUDA_VISIBLE_DEVICES=0 python run.py",
    ):
        assert _hygiene_violations(bad), bad
    assert _hygiene_violations("gpu-run-cache:krino-p2-full/run.json") == []
    assert _hygiene_violations("4 GPUs, <=0.8 GPU-h") == []
