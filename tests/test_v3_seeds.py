"""Seed adapters, scenario derivation, and gold checks run offline on fixtures."""

from __future__ import annotations

import re

import pytest

from data.v3.seeds import adapters as A
from data.v3.seeds.derive import derive, summarize
from data.v3.seeds.run import check_gold
from data.v3.seeds.schema import validate_question, validate_seed

ROWS = [
    {"label": "France", "capital": "Paris", "continent": "Europe", "currency": "Euro"},
    {"label": "Germany", "capital": "Berlin", "continent": "Europe", "currency": "Euro"},
    {"label": "Italy", "capital": "Rome", "continent": "Europe", "currency": "Euro"},
    {"label": "Spain", "capital": "Madrid", "continent": "Europe", "currency": "Euro"},
    {"label": "Japan", "capital": "Tokyo", "continent": "Asia", "currency": "Yen"},
    {"label": "China", "capital": "Beijing", "continent": "Asia", "currency": "Yuan"},
    {"label": "India", "capital": "New Delhi", "continent": "Asia", "currency": "Rupee"},
    {"label": "Brazil", "capital": "Brasilia", "continent": "America", "currency": "Real"},
    {"label": "Mexico", "capital": "Mexico City", "continent": "America", "currency": "Peso"},
    {"label": "Canada", "capital": "Ottawa", "continent": "America", "currency": "Dollar"},
]


def _seeds(rows=ROWS):
    return A.wikidata_from_rows(rows, "https://query.wikidata.org/sparql?q=fixture", "2026-12-24T00:00:00Z")


def test_seed_validation_and_licence_gate():
    seeds = _seeds()
    assert seeds and all(validate_seed(s) == [] for s in seeds)
    with pytest.raises(ValueError):
        A._seed(source_name="x", source_url="u", license_id="Proprietary", license_verdict="permissive",
                domain="d", operation="o", label="l", attrs={"a": "1"})


def test_pypi_licence_classifier():
    assert A.pypi_license_id({"license": "MIT", "classifiers": []}) == "MIT"
    assert A.pypi_license_id({"license": "", "classifiers": ["License :: OSI Approved :: Apache Software License"]}) == "Apache-2.0"
    assert A.pypi_license_id({"license": "Proprietary", "classifiers": []}) is None


def test_openapi_operations_become_seeds():
    spec = {"paths": {
        "/pets": {"get": {"parameters": [{"name": "limit", "in": "query", "required": False}]},
                  "post": {"parameters": [{"name": "body", "in": "body", "required": True}]}},
        "/owners": {"get": {"parameters": [{"name": "ownerId", "in": "path", "required": True}]},
                    "delete": {"parameters": []}},
    }}
    seeds = A.openapi_operation_seeds(spec, source_name="fixture_api", source_url="u", source_revision="r",
                                      license_id="MIT", license_evidence_url="e", retrieved_at="t")
    assert {s["label"] for s in seeds} == {"GET /pets", "POST /pets", "GET /owners", "DELETE /owners"}
    assert all(validate_seed(s) == [] for s in seeds)


def test_derived_questions_pass_schema_and_are_striated():
    seeds = _seeds()
    qs = derive(seeds, {"choice": 12, "noul": 12, "score": 12}, seed=7)
    assert {q["task"] for q in qs} == {"choice", "noul", "score"}
    assert all(validate_question(q) == [] for q in qs)
    summary = summarize(qs)
    assert summary["by_gold_kind"] == {"program_gold": len(qs)}
    assert summary["by_license"] == {"CC0-1.0": len(qs)}


def test_choice_hard_negatives_are_valid_and_gold_unique():
    qs = [q for q in derive(_seeds(), {"choice": 12, "noul": 0, "score": 0}, seed=3) if q["task"] == "choice"]
    assert qs
    for q in qs:
        m = re.search(r"constraints (\w+) = (.+?) and (\w+) = (.+?)\.", q["state"])
        assert m, q["state"]
        a1, v1, a2, v2 = m.group(1), m.group(2), m.group(3), m.group(4)
        matches = [r["label"] for r in q["records"]
                   if r["attrs"][a1] == v1 and r["attrs"][a2] == v2]
        assert matches == [q["gold"]["value"]]
        assert len(q["records"]) == 4
        # every distractor is a hard negative (fails exactly one constraint)
        for r in q["records"]:
            if r["label"] == q["gold"]["value"]:
                continue
            hits = int(r["attrs"][a1] == v1) + int(r["attrs"][a2] == v2)
            assert hits == 1


def test_noul_truth_matches_records():
    qs = [q for q in derive(_seeds(), {"choice": 0, "noul": 12, "score": 0}, seed=5) if q["task"] == "noul"]
    assert qs and len({q["gold"]["value"] for q in qs}) == 2
    for q in qs:
        m = re.search(r"Statement: (.+?) has (\w+) = (.+?) and (\w+) = (.+?)\.", q["state"])
        assert m
        label, a1, v1, a2, v2 = m.groups()
        row = next(r for r in q["records"] if r["label"] == label)
        truth = row["attrs"][a1] == v1 and row["attrs"][a2] == v2
        assert truth is q["gold"]["value"]


def test_score_gold_is_exact_and_check_gold_accepts_only_match():
    qs = [q for q in derive(_seeds(), {"choice": 0, "noul": 0, "score": 12}, seed=9) if q["task"] == "score"]
    assert qs and all(0.0 <= q["gold"]["value"] <= 1.0 for q in qs)
    q = qs[0]
    assert check_gold(q, q["gold"]["value"]) is True
    assert check_gold(q, q["gold"]["value"] + 0.25) is False


def test_template_share_cap_and_multisource_interleave():
    wd = _seeds()
    py = A.pypi_from_payloads([
        {"info": {"name": n, "version": "1.0", "license": "MIT", "requires_python": ">=3.9",
                  "requires_dist": [f"dep{i}"]}}
        for i, n in enumerate(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"])
    ], "t")
    qs = derive(wd + py, {"choice": 20, "noul": 0, "score": 0}, seed=1, max_template_share=0.3)
    assert {q["source_name"] for q in qs} == {"wikidata", "pypi"}
    per_tpl = summarize(qs)["by_template"]
    assert all(per_tpl[t] <= 6 for t in per_tpl)  # 30% of 20


def test_parse_answer_handles_prose_fences_and_bare_scalars():
    from data.v3.seeds.run import _parse_answer
    assert _parse_answer('```json\n{"answer": "France"}\n```') == "France"
    assert _parse_answer('The result is {"answer": 0.6667} done') == 0.6667
    assert _parse_answer('0.5') == 0.5
    assert _parse_answer('{"answer": true}') is True
