"""Unit checks for the R5 shared-rubric candidate builder helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from model.scripts import rq2_post_calibration as pc

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_r5_shared_rubric_split.py"


def _load():
    spec = importlib.util.spec_from_file_location("build_r5_shared_rubric_split", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_group_rank_is_deterministic_and_distinct():
    mod = _load()
    assert mod._group_rank("synthetic-education_assessment-0001") == mod._group_rank(
        "synthetic-education_assessment-0001"
    )
    assert mod._group_rank("synthetic-education_assessment-0001") != mod._group_rank(
        "synthetic-education_assessment-0002"
    )


def test_shared_ids_by_family_requires_exactly_one_scale_over_minimum():
    mod = _load()
    shared_texts = ["Level 0: low", "Level 1: mid", "Level 2: high"]
    rare_texts = ["Level 0: rare low", "Level 1: rare mid", "Level 2: rare high"]
    items = [
        {"q_type": "score", "family": "fam_a", "texts": shared_texts}
        for _ in range(mod.SHARED_MIN)
    ] + [{"q_type": "score", "family": "fam_a", "texts": rare_texts}]
    got = mod._shared_ids_by_family(items)
    assert got == {"fam_a": {pc.score_rubric_id(shared_texts)}}
    # Two eligible scales for one family is refused, not pooled.
    items_dup = items + [
        {"q_type": "score", "family": "fam_a", "texts": ["Level 0: a", "Level 1: b"]}
        for _ in range(mod.SHARED_MIN)
    ]
    try:
        mod._shared_ids_by_family(items_dup)
    except SystemExit as exc:
        assert "expected 1" in str(exc)
    else:
        raise AssertionError("multiple eligible scales must fail closed")
