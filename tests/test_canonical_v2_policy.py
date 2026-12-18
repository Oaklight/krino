"""Guardrails for the active canonical v2 policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.canonical_policy import (
    ACTIVE_CANONICAL_SHA256,
    ARCHIVED_CANONICAL_SHA256S,
    CanonicalPolicyError,
    require_active_canonical,
    validate_canonical_identity,
)

ARCHIVED_V1 = "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6"


def test_active_v2_is_sole_identity():
    assert len(ACTIVE_CANONICAL_SHA256) == 64
    assert ACTIVE_CANONICAL_SHA256 not in ARCHIVED_CANONICAL_SHA256S
    assert validate_canonical_identity(
        ACTIVE_CANONICAL_SHA256, "krino-canonical-234285.jsonl"
    ) == ACTIVE_CANONICAL_SHA256


@pytest.mark.parametrize("digest", sorted(ARCHIVED_CANONICAL_SHA256S))
def test_known_archives_are_rejected_for_new_runs(digest):
    with pytest.raises(CanonicalPolicyError, match="historical archive only"):
        validate_canonical_identity(digest, "canonical.jsonl")


def test_archive_override_is_explicit():
    assert (
        validate_canonical_identity(ARCHIVED_V1, "canonical.jsonl", allow_archived=True)
        == ARCHIVED_V1
    )


def test_unrecognized_canonical_name_is_rejected(tmp_path: Path):
    path = tmp_path / "krino-canonical-243366.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    with pytest.raises(CanonicalPolicyError, match="unrecognized canonical snapshot"):
        require_active_canonical(path)


def test_noncanonical_fixture_name_remains_allowed(tmp_path: Path):
    path = tmp_path / "canonical.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    assert require_active_canonical(path) == require_active_canonical(path)


def test_abstention_build_rejects_non_active_canonical(tmp_path: Path):
    from scripts.build_abstention_eval import build

    canonical = tmp_path / "krino-canonical-243366.jsonl"
    canonical.write_text("{}\n", encoding="utf-8")
    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({"ids": [], "clusters": []}), encoding="utf-8")
    with pytest.raises(CanonicalPolicyError):
        build(canonical, heldout, tmp_path / "out.json", None, 1, 1, 1)


def test_census_cli_rejects_non_active_canonical(tmp_path: Path):
    from model.scripts.census_answerable import main

    canonical = tmp_path / "krino-canonical-243366.jsonl"
    canonical.write_text("{}\n", encoding="utf-8")
    with pytest.raises(CanonicalPolicyError):
        main(["--items", str(canonical), "--out", str(tmp_path / "out.json")])


def test_judgement_plan_rejects_non_active_canonical(tmp_path: Path):
    from argparse import Namespace

    pytest.importorskip("torch")
    from model.scripts.build_judgement_plan import corpus_items

    canonical = tmp_path / "krino-canonical-243366.jsonl"
    canonical.write_text("{}\n", encoding="utf-8")
    args = Namespace(
        corpus=canonical,
        holdout_ids=None,
        sample=None,
        config=None,
        capped=False,
        max_rows_per_source=None,
    )
    with pytest.raises(CanonicalPolicyError):
        corpus_items(args, __import__("random").Random(0))


def test_score_generation_rejects_non_active_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from scripts import generate_score_questions

    canonical = tmp_path / "krino-canonical-243366.jsonl"
    canonical.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate_score_questions.py",
            "--corpus",
            str(canonical),
            "--dry-run",
            "--report",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(CanonicalPolicyError):
        generate_score_questions.main()


def test_dev_set_rejects_non_active_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from model.experiments.dev_set import build_dev_set

    canonical = tmp_path / "krino-canonical-243366.jsonl"
    canonical.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_dev_set.py",
            str(canonical),
            "--out",
            str(tmp_path / "dev.jsonl"),
            "--manifest",
            str(tmp_path / "dev.json"),
        ],
    )
    with pytest.raises(CanonicalPolicyError):
        build_dev_set.main()
