"""Mutation regressions for the committed 512-step Qwen3-4B evidence verifier."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_REL = Path("results") / "qwen3_4b_budget512_final_20261225"
PACKAGE = ROOT / PACKAGE_REL

SUPPORT_FILES = (
    Path("results") / "qwen3_4b_budget128_20261224" / "evidence.json",
    Path("results")
    / "shared_prefix_native_implementation_daacdd0c"
    / "train_candidate_local_matched.py",
    Path("research") / "101-qwen3-4b-budget512-launch-2026-12-25.md",
    Path("research") / "102-qwen3-4b-budget512-recovery-2026-12-25.md",
    Path("research") / "103-qwen3-4b-budget512-final-2026-12-25.md",
)


def _prepare_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(PACKAGE, repo / PACKAGE_REL)
    for relative in SUPPORT_FILES:
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return repo


def _refresh_sums(package: Path) -> None:
    lines = []
    for name in ("evidence.json", "summary.json"):
        digest = hashlib.sha256((package / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (package / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_verifier(repo: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    package = repo / PACKAGE_REL
    return subprocess.run(
        [sys.executable, *extra_args, str(package / "verify_evidence.py"), str(package)],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )


def _mutated(repo: Path, mutate) -> subprocess.CompletedProcess[str]:
    package = repo / PACKAGE_REL
    evidence_path = package / "evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    mutate(evidence)
    evidence_path.write_text(json.dumps(evidence, indent=1), encoding="utf-8")
    _refresh_sums(package)
    return _run_verifier(repo)


def test_committed_evidence_verifies_with_optimizations():
    completed = _run_verifier(ROOT, "-O")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "VERIFIED 12 Qwen3-4B budget-512 runs" in completed.stdout


def test_rejects_mutated_ledger_source_hash(tmp_path):
    repo = _prepare_repo(tmp_path)

    def mutate(evidence):
        entry = next(item for item in evidence["ledger_sources"] if item["attempt"] == "original")
        entry["sha256"] = "f" * 64

    completed = _mutated(repo, mutate)
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "ledger source hash" in completed.stdout + completed.stderr


def test_rejects_mutated_failure_ledger_pid(tmp_path):
    repo = _prepare_repo(tmp_path)

    def mutate(evidence):
        evidence["original_failures"][0]["ledger_end_pid"] += 1

    completed = _mutated(repo, mutate)
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "failure ledger pid" in completed.stdout + completed.stderr


@pytest.mark.parametrize(
    "mutation_name",
    (
        "checkpoint_hash_pair",
        "canonical_payload_hash",
        "result_hash_pair",
    ),
)
def test_rejects_mutated_failure_file_hashes(tmp_path, mutation_name):
    repo = _prepare_repo(tmp_path)

    def mutate(evidence):
        failure = evidence["original_failures"][0]
        if mutation_name == "checkpoint_hash_pair":
            failure["latest_checkpoint_sha256"] = "a" * 64
            failure["latest_checkpoint_file_sha256"] = "a" * 64
        elif mutation_name == "canonical_payload_hash":
            failure["train_result_canonical_payload_sha256"] = "b" * 64
        else:
            failure["result_sha256"] = "c" * 64
            failure["ledger_end_result_sha256"] = "c" * 64

    completed = _mutated(repo, mutate)
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "FAIL" in completed.stdout + completed.stderr


@pytest.mark.parametrize(
    ("tag", "new_value"),
    (
        ("q4b512_dense_frozen_s42", 0),  # one flipped source -> zero
        ("q4b512_dense_frozen_s42", 2),  # exceeds cell-row flips
        ("q4b512_dense_full_s42", 1),  # zero-flip dense run -> nonzero
        ("q4b512_shared_frozen_s42", 1),  # shared run must stay zero
    ),
)
def test_rejects_mutated_run_source_flips(tmp_path, tag, new_value):
    repo = _prepare_repo(tmp_path)

    def mutate(evidence):
        run = next(item for item in evidence["runs"] if item["tag"] == tag)
        run["sources_with_order_prediction_flip"] = new_value

    completed = _mutated(repo, mutate)
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "FAIL" in completed.stdout + completed.stderr


def test_rejects_mutated_cell_source_flip_partition(tmp_path):
    repo = _prepare_repo(tmp_path)

    def mutate(evidence):
        run = next(item for item in evidence["runs"] if item["tag"] == "q4b512_dense_frozen_s42")
        cell = next(
            check for check in run["recompute_checks"] if check["cell"] == "choice_K4_native_subset"
        )
        cell["orders"]["sources_with_any_flip"] = 0

    completed = _mutated(repo, mutate)
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "source flips" in completed.stdout + completed.stderr
