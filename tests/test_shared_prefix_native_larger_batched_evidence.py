"""Regression and mutation tests for the larger batched shared-prefix verifier.

These tests are stdlib-only (no torch) so the main CI lane runs them and gates
the evidence package on every pull request. The verifier is exercised through
its CLI on staged copies of the committed package, with SHA256SUMS refreshed
after each mutation so hash binding never masks the check under test.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "shared_prefix_native_larger_batched_20261224"
SOURCE_PACKAGE = ROOT / "results" / PACKAGE_NAME
IMPLEMENTATION = ROOT / "results" / "shared_prefix_native_implementation_daacdd0c"
NOTES = (
    "93-shared-prefix-native-batched-2026-12-24.md",
    "97-native-batched-review-followup-2026-12-24.md",
)
DENSE_REPRESENTATION = "candidate_local_independent_causal_v2"


def _stage(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    package = repo / "results" / PACKAGE_NAME
    shutil.copytree(SOURCE_PACKAGE, package)
    shutil.copytree(IMPLEMENTATION, repo / "results" / IMPLEMENTATION.name)
    research = repo / "research"
    research.mkdir(parents=True)
    for name in NOTES:
        shutil.copy2(ROOT / "research" / name, research / name)
    return package


def _rewrite_sums(package: Path) -> None:
    lines = []
    for line in (package / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        _, name = line.split()
        digest = hashlib.sha256((package / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    (package / "SHA256SUMS").write_text("\n".join(lines) + "\n")


def _mutate_evidence(package: Path, mutate) -> None:
    path = package / "evidence.json"
    evidence = json.loads(path.read_text())
    mutate(evidence)
    path.write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")
    _rewrite_sums(package)


def _mutate_benchmark(package: Path, name: str, mutate) -> None:
    path = package / name
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    key = "benchmark" if name == "bench_frozen.json" else "benchmark_lora"
    evidence_path = package / "evidence.json"
    evidence = json.loads(evidence_path.read_text())
    evidence[key]["artifact_sha256"] = digest
    evidence_path.write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")
    summary_path = package / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary[key]["artifact_sha256"] = digest
    summary_path.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    _rewrite_sums(package)


def _dense_run(evidence: dict) -> dict:
    return next(
        run
        for run in evidence["runs"]
        if run["representation"] == DENSE_REPRESENTATION
    )


def _cell_check(run: dict, cell: str) -> dict:
    return next(
        check for check in run["recompute_checks"] if check["cell"] == cell
    )


def _sync_aggregate_flips(run: dict) -> None:
    run["items_with_order_prediction_flip"] = sum(
        check["orders"]["items_with_any_flip"]
        for check in run["recompute_checks"]
    )


def _run_verifier(package: Path, *, optimized: bool = False):
    command = [sys.executable, "-I"]
    if optimized:
        command.append("-O")
    command += [str(package / "verify_evidence.py"), str(package)]
    return subprocess.run(command, text=True, capture_output=True)


def _assert_rejected(proc, *fragments: str) -> None:
    output = proc.stdout + proc.stderr
    assert proc.returncode != 0, output
    assert "FAIL:" in output, output
    for fragment in fragments:
        assert fragment in output, output


@pytest.mark.parametrize("optimized", [False, True])
def test_committed_package_verifies(optimized):
    proc = _run_verifier(SOURCE_PACKAGE, optimized=optimized)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.startswith("VERIFIED")


@pytest.mark.parametrize("optimized", [False, True])
def test_blocker_mutation_any_flip_105_on_n_104_is_rejected(tmp_path, optimized):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        assert check["n"] == 104
        assert check["orders"]["reverse"]["flips"] == 0
        assert check["orders"]["random"]["flips"] == 0
        check["orders"]["items_with_any_flip"] = 105
        _sync_aggregate_flips(run)

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package, optimized=optimized)
    _assert_rejected(
        proc,
        "items_with_any_flip 105 outside [0, 104]",
        "choice_K4_native",
    )


def test_mutation_rejects_any_flip_above_reverse_plus_random(tmp_path):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        check["orders"]["items_with_any_flip"] = 1
        _sync_aggregate_flips(run)

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(
        proc,
        "items_with_any_flip 1 outside [0, 0]",
        "reverse=0 random=0",
    )


def test_mutation_rejects_any_flip_below_max_order_flips(tmp_path):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        n = check["n"]
        reverse = check["orders"]["reverse"]
        reverse["flips"] = 10
        reverse["flip_rate"] = 10 / n
        run["metrics_by_cell"]["choice_K4_native"]["choice"][
            "flip_canon_vs_rev"
        ] = 10 / n
        check["orders"]["items_with_any_flip"] = 9
        _sync_aggregate_flips(run)

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(
        proc,
        "items_with_any_flip 9 outside [10, 10]",
        "reverse=10 random=0",
    )


@pytest.mark.parametrize(
    ("order", "value", "fragment"),
    [
        ("reverse", 105, "reverse flips 105 outside [0, 104]"),
        ("reverse", -1, "reverse flips: -1 < 0"),
        ("random", 105, "random flips 105 outside [0, 104]"),
        ("random", -1, "random flips: -1 < 0"),
    ],
)
def test_mutation_rejects_out_of_bounds_order_flips(tmp_path, order, value, fragment):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        check["orders"][order]["flips"] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, fragment, "choice_K4_native")


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        (-1, "items_with_any_flip: -1 < 0"),
        (True, "items_with_any_flip: expected integer"),
    ],
)
def test_mutation_rejects_invalid_any_flip_type_or_negative(tmp_path, value, fragment):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        check["orders"]["items_with_any_flip"] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, fragment, "choice_K4_native")


def test_mutation_rejects_negative_n(tmp_path):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        check["n"] = -1
        run["metrics_by_cell"]["choice_K4_native"]["choice"]["n"] = -1

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, "row count: -1 < 0", "choice_K4_native")


@pytest.mark.parametrize(
    ("value", "fragment"),
    [
        (385, "aggregate order flips 385 outside [0, 384]"),
        (-1, "aggregate order flips: -1 < 0"),
        (0, "aggregate order flips 0 outside [11, 11]"),
    ],
)
def test_mutation_rejects_invalid_aggregate_flips(tmp_path, value, fragment):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        _dense_run(evidence)["items_with_order_prediction_flip"] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, fragment)


@pytest.mark.parametrize("any_flip", [10, 15])
def test_valid_cross_field_boundaries_still_pass(tmp_path, any_flip):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K4_native")
        n = check["n"]
        reverse = check["orders"]["reverse"]
        reverse["flips"] = 10
        reverse["flip_rate"] = 10 / n
        random = check["orders"]["random"]
        random["flips"] = 5
        random["flip_rate"] = 5 / n
        check["orders"]["items_with_any_flip"] = any_flip
        run["metrics_by_cell"]["choice_K4_native"]["choice"][
            "flip_canon_vs_rev"
        ] = 10 / n
        _sync_aggregate_flips(run)

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.startswith("VERIFIED")


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (("acc",), 1.1, "acc: 1.1 outside [0, 1]"),
        (("acc_reverse",), -0.01, "acc_reverse: -0.01 outside [0, 1]"),
        (("flip_canon_vs_rev",), 1.2, "flip_canon_vs_rev: 1.2 outside [0, 1]"),
        (("order_tv_mean",), 1.5, "order_tv_mean: 1.5 outside [0, 1]"),
        (("nll_categorical",), -0.5, "nll_categorical: must be nonnegative"),
        (("brier_categorical",), 2.5, "brier_categorical: 2.5 outside [0, 2]"),
    ],
)
def test_mutation_rejects_out_of_bounds_cell_metrics(tmp_path, path, value, fragment):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        metric = run["metrics_by_cell"]["choice_K32_random"]["choice"]
        metric[path[0]] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, fragment)


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (("accuracy",), -0.1, "recomputed accuracy: -0.1 outside [0, 1]"),
        (("accuracy_reverse",), 1.3, "recomputed accuracy_reverse: 1.3 outside [0, 1]"),
        (("nll",), -0.2, "recomputed nll: must be nonnegative"),
        (("brier",), 2.1, "recomputed brier: 2.1 outside [0, 2]"),
    ],
)
def test_mutation_rejects_out_of_bounds_recomputed_metrics(
    tmp_path, path, value, fragment
):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        check = _cell_check(run, "choice_K32_random")
        check["recomputed"][path[0]] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, fragment)


@pytest.mark.parametrize(
    ("other", "field", "value", "fragment"),
    [
        ("reverse", "tv_mean", 1.2, "reverse tv_mean: 1.2 outside [0, 1]"),
        ("reverse", "flip_rate", 0.5, "reverse flip rate"),
        ("reverse", "max_abs_score_diff", -0.1, "reverse max_abs_score_diff: must be nonnegative"),
        (
            "reverse",
            "mean_max_abs_score_diff",
            1.0,
            "reverse mean_max_abs_score_diff 1.0 > max_abs_score_diff 0.0",
        ),
    ],
)
def test_mutation_rejects_out_of_bounds_order_stats(
    tmp_path, other, field, value, fragment
):
    package = _stage(tmp_path)

    def mutate(evidence: dict) -> None:
        run = _dense_run(evidence)
        _cell_check(run, "choice_K4_native")["orders"][other][field] = value

    _mutate_evidence(package, mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, "choice_K4_native", fragment)


def test_mutation_rejects_benchmark_min_above_median(tmp_path):
    package = _stage(tmp_path)

    def mutate(payload: dict) -> None:
        row = payload["rows"][0]
        row["min_s"] = row["median_s"] + 1.0

    _mutate_benchmark(package, "bench_frozen.json", mutate)
    proc = _run_verifier(package)
    _assert_rejected(proc, "min time", "> median")
