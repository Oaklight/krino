"""CPU checks for the Qwen3.5 GDN functional pilot helpers and verifier."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "experiments" / "qwen35_gdn_functional"

# Load under a unique name: another experiment also has a ``pilot.py`` and its
# tests import the generic module name ``pilot``.
_spec = importlib.util.spec_from_file_location(
    "qwen35_gdn_functional_pilot", PILOT_DIR / "pilot.py"
)
assert _spec.loader is not None
pilot = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pilot
_spec.loader.exec_module(pilot)


def _load_verifier():
    path = ROOT / "results" / "qwen35_gdn_functional" / "verify_evidence.py"
    spec = importlib.util.spec_from_file_location("qwen35_gdn_verify", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_unpermute_remaps_display_to_natural():
    import torch

    states = torch.tensor([[1.0], [2.0], [3.0]])
    order = [2, 0, 1]
    natural = pilot._unpermute(states, order)
    assert natural.flatten().tolist() == [2.0, 3.0, 1.0]


def test_make_batch_is_deterministic_and_requested_order_count():
    items = [
        {"id": f"i{index}", "texts": ["a", "b", "c", "d"], "gold": index % 4}
        for index in range(4)
    ]
    first = pilot.make_batch(
        items, 1, batch_items=2, n_perm=2, seed=42, q_type="choice"
    )
    second = pilot.make_batch(
        items, 1, batch_items=2, n_perm=2, seed=42, q_type="choice"
    )
    assert first == second
    for _, orders in first:
        assert len(orders) == 2
        assert all(sorted(order) == [0, 1, 2, 3] for order in orders)


def test_gradient_stats_recomputes_cosine_and_relative_l2():
    import torch

    dense = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0])}
    functional = {"w": torch.tensor([1.0, 1.0]), "b": torch.tensor([3.0])}
    stats = pilot.gradient_stats(dense, functional)
    dot = 1.0 + 2.0 + 9.0
    norm_d = math.sqrt(1 + 4 + 9)
    norm_f = math.sqrt(1 + 1 + 9)
    diff = math.sqrt(0 + 1 + 0)
    assert stats["dot"] == pytest.approx(dot)
    assert stats["cosine"] == pytest.approx(dot / (norm_d * norm_f))
    assert stats["relative_l2"] == pytest.approx(diff / norm_d)
    assert stats["elements"] == 3
    assert stats["max_abs_diff"] == pytest.approx(1.0)


def test_gradient_stats_rejects_a_missing_gradient():
    import torch

    with pytest.raises(RuntimeError, match="missing gradient"):
        pilot.gradient_stats({"w": torch.ones(2)}, {"w": None})


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_gdn_functional" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_recomputes_the_committed_artifacts():
    verifier = _load_verifier()
    result = verifier.verify(ROOT / "results" / "qwen35_gdn_functional")
    assert result == {"q_types": 3, "scaling_cells": 4}


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_gdn_functional" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_rejects_a_tampered_eval_accuracy(tmp_path):
    verifier = _load_verifier()
    source = ROOT / "results" / "qwen35_gdn_functional"
    for name in ("pilot_public.json", "summary.json", "checks.txt"):
        path = source / name
        if path.is_file():
            shutil.copy2(path, tmp_path / name)
    public = json.loads((tmp_path / "pilot_public.json").read_text())
    public["quality"]["choice"]["functional_gdn"]["eval"]["per_item"][0]["probs"][
        public["quality"]["choice"]["functional_gdn"]["eval"]["per_item"][0]["gold"]
    ] += 0.2
    (tmp_path / "pilot_public.json").write_text(json.dumps(public))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_gdn_functional" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_rejects_a_tampered_gradient_cosine(tmp_path):
    verifier = _load_verifier()
    source = ROOT / "results" / "qwen35_gdn_functional"
    for name in ("pilot_public.json", "summary.json", "checks.txt"):
        path = source / name
        if path.is_file():
            shutil.copy2(path, tmp_path / name)
    public = json.loads((tmp_path / "pilot_public.json").read_text())
    public["gradient_parity"]["choice"]["gdn_only"]["cosine"] = 0.5
    (tmp_path / "pilot_public.json").write_text(json.dumps(public))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def _copy_artifacts(tmp_path):
    source = ROOT / "results" / "qwen35_gdn_functional"
    for name in ("pilot_public.json", "summary.json", "checks.txt"):
        path = source / name
        if path.is_file():
            shutil.copy2(path, tmp_path / name)
    return tmp_path


def _edit_public(tmp_path, mutate):
    public = json.loads((tmp_path / "pilot_public.json").read_text())
    mutate(public)
    (tmp_path / "pilot_public.json").write_text(json.dumps(public))


def _edit_summary(tmp_path, mutate):
    summary = json.loads((tmp_path / "summary.json").read_text())
    mutate(summary)
    (tmp_path / "summary.json").write_text(json.dumps(summary))


def _has_artifacts():
    return (ROOT / "results" / "qwen35_gdn_functional" / "summary.json").is_file()


ARTIFACTS = pytest.mark.skipif(not _has_artifacts(), reason="pilot artifacts absent")


@ARTIFACTS
def test_verifier_rejects_tampered_recorded_accuracy(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(
        tmp_path,
        lambda p: p["quality"]["choice"]["functional_gdn"]["eval"].update(accuracy=0.5),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_gram_identity_catches_coordinated_consistent_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)

    def mutate(p):
        g = p["gradient_parity"]["choice"]["gdn_only"]
        g["diff_norm"] *= 1.1
        g["relative_l2"] = g["diff_norm"] / g["norm_dense"]
        g["max_abs_diff"] = min(g["max_abs_diff"], g["diff_norm"])

    _edit_public(tmp_path, mutate)
    with pytest.raises(AssertionError, match="Gram identity"):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_diff_norm_without_matching_relative_l2(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(
        tmp_path,
        lambda p: p["gradient_parity"]["choice"]["gdn_only"].update(diff_norm=0.01),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_summary_train_loss_mismatch(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_summary(
        tmp_path,
        lambda s: s["quality"]["score"]["functional_gdn"].update(train_loss_last=9.0),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
@pytest.mark.parametrize("field", ["rows_total", "selected_rows"])
def test_verifier_rejects_wrong_r5_row_counts(tmp_path, field):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(tmp_path, lambda p: p["data"]["eval"].update({field: 7}))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_item_identity_mismatch(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)

    def mutate(p):
        item = p["quality"]["noul"]["functional_gdn"]["selection"]["per_item"][0]
        item["id"] = item["id"] + "-other"

    _edit_public(tmp_path, mutate)
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_scaling_ratio_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(
        tmp_path,
        lambda p: p["scaling"]["8"].update(wall_ratio_dense_over_functional=9.0),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_checks_memory_ratio_against_private_peaks(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    public = json.loads((tmp_path / "pilot_public.json").read_text())
    peaks = {
        key: {
            "dense_batched": 1.0,
            "functional_gdn": cell["memory_ratio_functional_over_dense"],
        }
        for key, cell in public["scaling"].items()
    }
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"private": {"scaling_peak_allocated_gib": peaks}}))
    result = verifier.verify(tmp_path, check_hashes=False, private_path=private)
    assert result == {"q_types": 3, "scaling_cells": 4}
    peaks["8"]["functional_gdn"] *= 1.5
    private.write_text(json.dumps({"private": {"scaling_peak_allocated_gib": peaks}}))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False, private_path=private)


@ARTIFACTS
def test_verifier_rejects_self_attested_verification_block(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(tmp_path, lambda p: p.update(verification={"ok": True}))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)
    _copy_artifacts(tmp_path)
    _edit_summary(tmp_path, lambda s: s.update(verification={"ok": True}))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_role_disjointness_tamper(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_public(
        tmp_path,
        lambda p: p.update(
            role_disjointness={"all_disjoint": False, "pairs_checked": 3}
        ),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


@ARTIFACTS
def test_verifier_rejects_artifact_hash_mismatch(tmp_path):
    verifier = _load_verifier()
    _copy_artifacts(tmp_path)
    _edit_summary(
        tmp_path,
        lambda s: s["artifacts"]["pilot_public.json"].update(sha256="0" * 64),
    )
    with pytest.raises(AssertionError, match="hash changed"):
        verifier.verify(tmp_path, check_hashes=True)
