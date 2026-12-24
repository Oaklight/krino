"""Verifier mutation tests for the matched GDN scaling follow-up."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen35_gdn_functional"


def _load_verifier():
    path = RESULTS / "verify_scaling.py"
    spec = importlib.util.spec_from_file_location("qwen35_gdn_scaling_verify", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _copy(tmp_path):
    for name in ("scaling_sweep_public.json", "scaling_sweep_summary.json"):
        shutil.copy2(RESULTS / name, tmp_path / name)


def _edit_public(tmp_path, mutate):
    path = tmp_path / "scaling_sweep_public.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))


pytestmark = pytest.mark.skipif(
    not (RESULTS / "scaling_sweep_summary.json").is_file(),
    reason="scaling follow-up artifacts are not present",
)


def test_verifier_recomputes_the_scaling_artifacts(tmp_path):
    verifier = _load_verifier()
    assert verifier.verify(RESULTS) == {"cells": 9}


def test_verifier_rejects_wall_ratio_tamper(tmp_path):
    verifier = _load_verifier()
    _copy(tmp_path)
    _edit_public(
        tmp_path,
        lambda public: public["cells"]["K32_cb4"].update(
            wall_ratio_dense_over_functional=9.0
        ),
    )
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_rejects_missing_grid_cell(tmp_path):
    verifier = _load_verifier()
    _copy(tmp_path)
    _edit_public(tmp_path, lambda public: public["cells"].pop("K128_cb16"))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False)


def test_verifier_recomputes_private_memory_ratios(tmp_path):
    verifier = _load_verifier()
    _copy(tmp_path)
    public = json.loads((tmp_path / "scaling_sweep_public.json").read_text())
    peaks = {
        key: {
            "dense_batched": 1.0,
            "functional_gdn": cell["memory_ratio_functional_over_dense"],
        }
        for key, cell in public["cells"].items()
    }
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"private": {"cells": peaks}}))
    assert verifier.verify(tmp_path, check_hashes=False, private_path=private) == {
        "cells": 9
    }
    peaks["K64_cb8"]["functional_gdn"] *= 1.5
    private.write_text(json.dumps({"private": {"cells": peaks}}))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_hashes=False, private_path=private)


def test_verifier_rejects_artifact_hash_mismatch(tmp_path):
    verifier = _load_verifier()
    _copy(tmp_path)
    path = tmp_path / "scaling_sweep_summary.json"
    summary = json.loads(path.read_text())
    summary["artifacts"]["scaling_sweep_public.json"]["sha256"] = "0" * 64
    path.write_text(json.dumps(summary))
    with pytest.raises(AssertionError, match="hash changed"):
        verifier.verify(tmp_path, check_hashes=True)
