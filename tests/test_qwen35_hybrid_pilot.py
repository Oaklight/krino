"""CPU checks for the Qwen3.5 hybrid pilot helpers and evidence verifier.

The model-level inspection and pilot run on the GPU host; these tests cover
the deterministic helper arithmetic, prompt-shape mirroring, and the
independent recomputation in ``results/qwen35_hybrid_pilot/verify_evidence.py``.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "experiments" / "qwen35_hybrid_pilot"
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import pilot


def _load_verifier():
    path = ROOT / "results" / "qwen35_hybrid_pilot" / "verify_evidence.py"
    spec = importlib.util.spec_from_file_location("qwen35_verify_evidence", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _item(texts: list[str], gold: int) -> dict:
    return {"id": "i1", "texts": texts, "gold": gold}


def test_shrink_keeps_gold_and_source_order():
    texts = [f"option {index}" for index in range(10)]
    out, gold, how = pilot.build_candidates(_item(texts, 7), 4, [], "seed")
    assert how == "shrunk"
    assert len(out) == 4
    assert out[gold] == texts[7]
    assert out == [text for text in texts if text in set(out)]


def test_shrink_keeps_the_gold_after_an_earlier_option_drops():
    texts = ["first", "second", "third", "fourth", "fifth"]
    for seed in range(20):
        out, gold, _ = pilot.build_candidates(_item(texts, 4), 2, [], f"s{seed}")
        assert len(out) == 2
        assert out[gold] == "fifth"


def test_widen_adds_exact_distractors_and_keeps_gold():
    texts = ["option a", "option b", "option c"]
    pool = [f"distractor {index}" for index in range(20)]
    out, gold, how = pilot.build_candidates(_item(texts, 1), 12, pool, "seed")
    assert how == "widened"
    assert gold == 1
    assert out[:3] == texts
    assert len(out) == 12
    assert len({pilot._norm(text) for text in out}) == 12


def test_widen_never_readds_an_item_text_from_the_pool():
    texts = ["option a", "option b"]
    pool = ["Option A", "option b", *[f"distractor {index}" for index in range(10)]]
    out, gold, _ = pilot.build_candidates(_item(texts, 0), 6, pool, "seed")
    assert gold == 0
    assert len({pilot._norm(text) for text in out}) == 6
    assert pilot._norm("option a") not in {pilot._norm(text) for text in out[2:]}


def test_candidate_construction_is_deterministic():
    texts = ["option a", "option b", "option c"]
    pool = [f"distractor {index}" for index in range(20)]
    first = pilot.build_candidates(_item(texts, 0), 8, pool, "seed")
    second = pilot.build_candidates(_item(texts, 0), 8, pool, "seed")
    assert first == second


def test_build_pool_uses_choice_items_only_and_dedupes():
    items = [
        {"q_type": "choice", "texts": ["Yes", "yes", "x", "a longer option"]},
        {"q_type": "noul", "texts": ["not an option"]},
        {"q_type": "score", "texts": ["rubric text"]},
    ]
    pool = pilot.build_pool(items)
    assert pool == ["a longer option", "Yes"]
    assert all(len(text) >= pilot.MIN_DISTRACTOR_CHARS for text in pool)


def test_normalize_and_summarize():
    probs = [pilot.normalize([2.0, 1.0, 1.0]), pilot.normalize([0.0, 3.0, 1.0])]
    assert probs[0] == pytest.approx([0.5, 0.25, 0.25])
    summary = pilot.summarize(probs, [0, 1])
    assert summary["accuracy"] == 1.0
    assert summary["n"] == 2


def test_summarize_nll_and_max_prob():
    summary = pilot.summarize([[0.5, 0.5]], [0])
    assert summary["mean_gold_nll"] == pytest.approx(0.6931471805599453)
    assert summary["mean_max_prob"] == pytest.approx(0.5)


def test_normalize_zero_total_falls_back_to_uniform():
    assert pilot.normalize([0.0, 0.0, 0.0]) == pytest.approx([1 / 3] * 3)


def test_parity_reports_a_flip_and_a_difference():
    dense = [[0.9, 0.1], [0.2, 0.8]]
    branch = [[0.9, 0.1], [0.7, 0.3]]
    measured = pilot.parity(dense, branch)
    assert measured["argmax_flips"] == 1
    assert measured["max_abs_prob_diff"] == pytest.approx(0.5)
    assert measured["mean_abs_prob_diff"] == pytest.approx(0.25)
    assert measured["rows_above_1e-3"] == 1


def test_parity_is_zero_for_equal_rows():
    dense = [[0.6, 0.4], [0.3, 0.7]]
    measured = pilot.parity(dense, [list(row) for row in dense])
    assert measured["max_abs_prob_diff"] == 0.0
    assert measured["argmax_flips"] == 0


def test_prompt_shape_mirrors_the_branch_suffix_floor():
    short = pilot.prompt_shape(100, 10, 8192)
    assert short["width"] == 64
    assert short["prefix_bucket"] == 128
    wide = pilot.prompt_shape(100, 200, 8192)
    assert wide["width"] == 256
    assert wide["prefix_bucket"] == 128
    assert wide["prefix_bucket"] + wide["width"] <= 8192


def test_option_labels_use_stable_ids_and_rubric_indices():
    assert pilot.option_labels("choice", 3) == [
        ("C001", ""),
        ("C002", ""),
        ("C003", ""),
    ]
    assert pilot.option_labels("choice", 1000)[-1][0] == "C1000"
    assert pilot.option_labels("noul", 2) == [("no", "No"), ("yes", "Yes")]
    assert pilot.option_labels("score", 5) == [(str(i), "") for i in range(5)]


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_hybrid_pilot" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_recomputes_the_committed_artifacts():
    verifier = _load_verifier()
    result = verifier.verify(ROOT / "results" / "qwen35_hybrid_pilot")
    assert result == {"cells": 6, "items": 96}


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_hybrid_pilot" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_rejects_a_tampered_summary_accuracy(tmp_path):
    verifier = _load_verifier()
    source = ROOT / "results" / "qwen35_hybrid_pilot"
    for name in ("arch.json", "pilot_public.json", "summary.json"):
        shutil.copy2(source / name, tmp_path / name)
    summary = json.loads((tmp_path / "summary.json").read_text())
    summary["cells"]["choice:4"]["accuracy"]["branch"] += 0.01
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_script_hashes=False)


@pytest.mark.skipif(
    not (ROOT / "results" / "qwen35_hybrid_pilot" / "summary.json").is_file(),
    reason="pilot artifacts are not present",
)
def test_verifier_rejects_a_tampered_pilot_parity(tmp_path):
    verifier = _load_verifier()
    source = ROOT / "results" / "qwen35_hybrid_pilot"
    for name in ("arch.json", "pilot_public.json", "summary.json"):
        shutil.copy2(source / name, tmp_path / name)
    pilot_data = json.loads((tmp_path / "pilot_public.json").read_text())
    pilot_data["cells"]["choice:256"]["per_item"][0]["probs_branch"][0] += 0.05
    (tmp_path / "pilot_public.json").write_text(json.dumps(pilot_data))
    with pytest.raises(AssertionError):
        verifier.verify(tmp_path, check_script_hashes=False)
