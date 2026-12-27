"""Mutation regressions for results/lsa_compat_profile_20261225/verify_evidence.py."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_NAME = "lsa_compat_profile_20261225"
EVIDENCE_SOURCE = REPO_ROOT / "results" / EVIDENCE_NAME
RESEARCH_SOURCE = REPO_ROOT / "research" / "104-lsa-compat-profile-2026-12-25.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_evidence(tmp_path: Path) -> Path:
    root = tmp_path / "results" / EVIDENCE_NAME
    shutil.copytree(EVIDENCE_SOURCE, root)
    research = tmp_path / "research" / RESEARCH_SOURCE.name
    research.parent.mkdir(parents=True)
    shutil.copy2(RESEARCH_SOURCE, research)
    return root


def refresh_public_hashes(root: Path) -> None:
    """Recompute every public hash an attacker could refresh after a mutation."""
    receipts = (
        ("execution_receipt.json", "lsa_compat_profile.json", "profile_lsa.log"),
        ("execution_receipt_rerun.json", "lsa_compat_profile_rerun.json", "profile_lsa_rerun.log"),
    )
    for receipt_name, artifact_name, log_name in receipts:
        path = root / receipt_name
        data = json.loads(path.read_text())
        data["artifact_sha256"] = sha256(root / artifact_name)
        data["log_sha256"] = sha256(root / log_name)
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")

    sums_path = root / "SHA256SUMS"
    names = []
    for line in sums_path.read_text().splitlines():
        if line.strip():
            _, name = line.split()
            names.append(name)
    sums_path.write_text("".join(f"{sha256(root / name)}  {name}\n" for name in sorted(names)))


def run_verifier(root: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *flags, str(root / "verify_evidence.py")],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def edit_profile(root: Path, mutate) -> None:
    path = root / "lsa_compat_profile.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def test_clean_evidence_verifies(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)
    for flags in ((), ("-O",)):
        result = run_verifier(root, *flags)
        assert result.returncode == 0, result.stdout + result.stderr


def test_mutated_recorded_lsa_source_hash_fails_after_public_refresh(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)

    def mutate(data: dict) -> None:
        data["sources"]["files"]["lsa_sm70/read.py"] = "0" * 64

    edit_profile(root, mutate)
    refresh_public_hashes(root)
    result = run_verifier(root)
    assert result.returncode != 0
    assert "recorded LSA source hashes" in result.stderr


def test_mutated_recorded_decode_hash_fails_after_public_refresh(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)

    def mutate(data: dict) -> None:
        data["sources"]["decode_attention_sha256"] = "f" * 64

    edit_profile(root, mutate)
    refresh_public_hashes(root)
    result = run_verifier(root)
    assert result.returncode != 0
    assert "recorded decode hash" in result.stderr


def test_mutated_profile_script_fails_after_public_refresh(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)
    script = root / "profile_lsa.py"
    script.write_text(script.read_text() + "\n# mutated probe script\n")
    refresh_public_hashes(root)
    result = run_verifier(root)
    assert result.returncode != 0
    assert "profile_lsa.py pinned hash mismatch" in result.stderr


def test_mutated_bundled_source_bytes_fail_after_public_refresh(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)
    source = root / "sources" / "lsa-sm70" / "lsa_sm70" / "read.py"
    source.write_text(source.read_text() + "\n# mutated source\n")
    refresh_public_hashes(root)
    result = run_verifier(root)
    assert result.returncode != 0
    assert "bundled LSA source hash mismatch" in result.stderr


def test_generated_pycache_does_not_fail_hygiene(tmp_path: Path) -> None:
    root = copy_evidence(tmp_path)
    cache = root / "sources" / "lsa-sm70" / "lsa_sm70" / "__pycache__"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "read.cpython-312.pyc").write_bytes(b"\xcb\r\r\n" + b"\x00" * 16)
    result = run_verifier(root)
    assert result.returncode == 0, result.stdout + result.stderr
