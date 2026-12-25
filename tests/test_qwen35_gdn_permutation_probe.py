"""Offline mutation tests for the real-model GDN permutation evidence."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen35_gdn_permutation"


def _load_verifier():
    path = RESULTS / "verify_evidence.py"
    spec = importlib.util.spec_from_file_location("qwen35_gdn_permutation_verify", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_artifacts(tmp_path: Path) -> Path:
    for name in (
        "probe_public.json",
        "summary.json",
        "fixture_provenance.json",
        "checks.txt",
    ):
        shutil.copy2(RESULTS / name, tmp_path / name)
    shutil.copytree(RESULTS / "executed", tmp_path / "executed", dirs_exist_ok=True)
    return tmp_path


def _read(path: Path):
    return json.loads(path.read_text())


def _write(path: Path, value) -> None:
    path.write_text(json.dumps(value))


def _refresh_derived(tmp_path: Path, verifier) -> None:
    public_path = tmp_path / "probe_public.json"
    public = _read(public_path)
    public["summary"] = verifier.compute_summary(public)
    _write(public_path, public)
    summary_path = tmp_path / "summary.json"
    summary = _read(summary_path)
    summary["summary"] = public["summary"]
    summary["records_sha256"] = verifier.canonical_hash(public["records"])
    _write(summary_path, summary)


def test_verifier_recomputes_real_model_artifacts():
    verifier = _load_verifier()
    result = verifier.verify(RESULTS)
    assert result["records"] == 12
    assert result["status"] == "PASS_RAW_CE_JS"
    assert "producer_attestations_not_verified" in result


def test_verifier_rejects_raw_score_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    record = next(row for row in public["records"] if row["mode"] == "display")
    scores = record["arms"]["functional_gdn"]["order_diagnostics"][0]["orders"][0]
    scores["display_scores"][0] += 0.25
    _write(path, public)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_recorded_js_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    record = next(row for row in public["records"] if row["mode"] == "display")
    record["arms"]["dense_batched"]["js"] += 0.01
    _write(path, public)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_duplicate_order(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    record = next(row for row in public["records"] if len(row["orders"]) > 1)
    record["orders"][1] = list(record["orders"][0])
    _write(path, public)
    with pytest.raises(AssertionError, match="duplicate"):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_zero_raw_js_with_forged_recorded_gate(tmp_path):
    """Review blocker: zero raw JS plus recorded 1.5e-6 must not pass."""
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    public_path = tmp_path / "probe_public.json"
    public = _read(public_path)
    lam = public["config"]["lam"]
    forged_js = 1.5 * public["config"]["js_gate_nats"]
    for record in public["records"]:
        if record["mode"] != "display":
            continue
        for arm in ("dense_batched", "functional_gdn"):
            cell = record["arms"][arm]
            diagnostic = cell["order_diagnostics"][0]
            base = list(diagnostic["orders"][0]["natural_scores"])
            for order_record in diagnostic["orders"]:
                order = order_record["order"]
                order_record["natural_scores"] = list(base)
                order_record["display_scores"] = [
                    base[candidate] for candidate in order
                ]
            entry = {"gold": record["gold"], "orders": diagnostic["orders"]}
            recomputed = verifier.recompute_entry(entry, lam, "zeroed-display")
            assert abs(recomputed["js"]) < 1e-12
            diagnostic.update(
                ce=recomputed["ce"],
                js=forged_js,
                loss=recomputed["ce"] + lam * forged_js,
            )
            cell.update(
                ce=recomputed["ce"],
                js=forged_js,
                loss=recomputed["ce"] + lam * forged_js,
            )
        dense = record["arms"]["dense_batched"]["order_diagnostics"][0]["orders"]
        functional = record["arms"]["functional_gdn"]["order_diagnostics"][0]["orders"]
        record["between_arm_max_abs_score_diff"] = max(
            abs(left - right)
            for dense_order, functional_order in zip(dense, functional)
            for left, right in zip(
                dense_order["natural_scores"], functional_order["natural_scores"]
            )
        )
    _write(public_path, public)
    # Recompute the dishonest summary from recorded cells to imitate the old bypass.
    public["summary"] = copy.deepcopy(public["summary"])
    for arm in ("dense_batched", "functional_gdn"):
        values = [
            record["arms"][arm]["js"]
            for record in public["records"]
            if record["mode"] == "display"
        ]
        public["summary"]["display"]["arms"][arm].update(
            max_js_nats=max(values),
            mean_js_nats=sum(values) / len(values),
            items_above_js_gate=sum(
                value > public["config"]["js_gate_nats"] for value in values
            ),
        )
    _write(public_path, public)
    summary_path = tmp_path / "summary.json"
    summary = _read(summary_path)
    summary["summary"] = public["summary"]
    summary["records_sha256"] = verifier.canonical_hash(public["records"])
    _write(summary_path, summary)
    with pytest.raises(
        AssertionError,
        match="recomputed JS gate|summary recomputation|cell js|diagnostic js",
    ):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_missing_implementation_and_artifact_keys(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    public_path = tmp_path / "probe_public.json"
    public = _read(public_path)
    public["implementation"].clear()
    _write(public_path, public)
    with pytest.raises(AssertionError, match="implementation key set"):
        verifier.verify(tmp_path, check_hashes=False)
    _copy_artifacts(tmp_path)
    summary_path = tmp_path / "summary.json"
    summary = _read(summary_path)
    summary["artifacts"].clear()
    _write(summary_path, summary)
    with pytest.raises(AssertionError, match="artifact key set"):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_unpaired_or_unregistered_fixture_records(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    for index, record in enumerate(public["records"]):
        record["id"] = f"unregistered-{record['mode']}-{index}"
    _write(path, public)
    with pytest.raises(AssertionError, match="unregistered record"):
        verifier.verify(tmp_path, check_hashes=False)
    _copy_artifacts(tmp_path)
    public = _read(path)
    public["records"] = [
        record for record in public["records"] if record["mode"] == "display"
    ]
    _write(path, public)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_mismatched_pair_orders(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    row_id = public["fixture"]["row_ids"][0]
    display = next(
        record
        for record in public["records"]
        if record["id"] == row_id and record["mode"] == "display"
    )
    display["orders"] = list(reversed(display["orders"]))
    _write(path, public)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_gradient_statistics_are_not_independent_execution_proof(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    for record in public["records"]:
        record["gdn_gradient_parity"] = {
            "cosine": 1.0,
            "diff_norm": 0.0,
            "dot": 1.0,
            "elements": 1,
            "max_abs_diff": 0.0,
            "nonfinite_tensors": 0,
            "norm_dense": 1.0,
            "norm_functional": 1.0,
            "relative_l2": 0.0,
            "tensors": 1,
        }
    _write(path, public)
    _refresh_derived(tmp_path, verifier)
    result = verifier.verify(tmp_path, check_hashes=False)
    assert result["status"] == "PASS_RAW_CE_JS"
    assert "nonzero GDN gradients" in result["producer_attestations_not_verified"]


def test_verifier_rejects_diagnostic_metric_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "probe_public.json"
    public = _read(path)
    record = next(row for row in public["records"] if row["mode"] == "display")
    diagnostic = record["arms"]["dense_batched"]["order_diagnostics"][0]
    diagnostic.update(ce=-999, js=999, loss=12345)
    _write(path, public)
    with pytest.raises(AssertionError, match="diagnostic"):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_executed_source_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    with (tmp_path / "executed" / "pilot.py").open("a") as handle:
        handle.write("\n# tamper\n")
    with pytest.raises(AssertionError, match="executed source hash"):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_summary_metric_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    path = tmp_path / "summary.json"
    summary = _read(path)
    summary["summary"]["display"]["arms"]["functional_gdn"]["max_js_nats"] += 1.0
    _write(path, summary)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_weakened_preregistered_js_gate(tmp_path):
    """The recorded gate cannot be lowered to certify a weaker challenge."""
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    public_path = tmp_path / "probe_public.json"
    public = _read(public_path)
    public["config"]["js_gate_nats"] = 6e-7
    _write(public_path, public)
    summary_path = tmp_path / "summary.json"
    summary = _read(summary_path)
    summary["config"]["js_gate_nats"] = 6e-7
    _write(summary_path, summary)
    with pytest.raises(AssertionError, match="pre-registered 1e-6"):
        verifier.verify(tmp_path, check_hashes=False)


def test_derived_comparison_rejects_nonzero_metric_tamper():
    verifier = _load_verifier()
    public = _read(RESULTS / "probe_public.json")
    recomputed = verifier.compute_summary(public)
    tampered = copy.deepcopy(recomputed)
    tampered["display"]["arms"]["functional_gdn"]["mean_js_nats"] += 1e-3
    with pytest.raises(AssertionError, match="mean_js_nats"):
        verifier.require_derived_equal(tampered, recomputed, "summary")


def test_derived_comparison_enforces_json_types():
    verifier = _load_verifier()
    with pytest.raises(AssertionError, match="int.*float|float.*int"):
        verifier.require_derived_equal(6, 6.0, "count")
    with pytest.raises(AssertionError, match="bool"):
        verifier.require_derived_equal(True, 1, "flag")
    with pytest.raises(AssertionError, match="bool"):
        verifier.require_derived_equal(False, 0.0, "flag")
    verifier.require_derived_equal(6, 6, "count")
    verifier.require_derived_equal(6.0, 6.0, "metric")
