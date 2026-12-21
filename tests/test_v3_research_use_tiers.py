"""The research-use tier table must stay consistent with the original manifest."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = json.loads(
    (ROOT / "model/scripts/v3_salvage_audit/research_use_tiers.json").read_text()
)
MANIFEST = json.loads((ROOT / "data/licence_manifest.json").read_text())
ENUM = set(TABLE["enums"]["research_training"])


def test_every_manifest_group_is_covered_exactly_once():
    names = [g["group"] for g in TABLE["groups"]]
    assert len(names) == len(set(names))
    # "project" (pure synthetic) is covered by the provider rows instead.
    assert set(names) | {"project"} == set(MANIFEST["groups"])


def test_original_verdicts_and_counts_match_the_manifest_and_research_note():
    for g in TABLE["groups"]:
        assert g["original_verdict"] == MANIFEST["groups"][g["group"]]["verdict"]
    assert TABLE["original_total_records"] == 243366
    assert sum(g["original_records"] for g in TABLE["groups"]) + 62558 == 243366


def test_v2_rows_add_up_to_the_pinned_v2_corpus():
    synthetic = 152807
    assert (
        sum(g["v2_rows"] for g in TABLE["groups"]) + synthetic == TABLE["v2_total_rows"]
    )


def test_tiers_use_the_enum_and_never_invent_a_prohibition():
    for g in TABLE["groups"]:
        assert g["research_training"] in ENUM
        assert g["training_prohibition_found"] is False
        assert g["stated_terms"] and g["evidence_checked"]


def test_unresolved_or_credentialed_sources_are_never_marked_allowed():
    for g in TABLE["groups"]:
        if (
            g["original_verdict"] == "unresolved"
            or "credentialed_access" in g["restriction_flags"]
        ):
            assert g["research_training"] != "allowed_on_stated_terms", g["group"]


def test_provider_terms_are_owner_decisions_with_a_quoted_clause():
    assert {p["group"] for p in TABLE["providers"]} >= {
        "provider:anthropic_claude",
        "provider:openai_gpt",
        "provider:google_gemini",
    }
    for p in TABLE["providers"]:
        assert p["research_training"] in {"owner_decision", "unresolved"}
        assert p["stated_terms"]
