import json

import pytest

from data.v3 import migrate_v2 as M


def r(i, src="synthetic"):
    return {"id": i, "source": src, "question": {"type": "choice"}}


def test_key_is_seed_domain_for_synthetic_only():
    assert M.license_key(r("synthetic-medical_triage-0040-choice-1")) == "synthetic:medical_triage"
    assert M.license_key(r("synthetic-code_review-0001-para-state-choice-0")) == "synthetic:code_review"
    assert M.license_key(r("x1", "mednli")) == "mednli"


@pytest.mark.parametrize("seed,gen,expect", [
    ("permissive", "permissive", "permissive"),
    ("permissive", "unresolved", "unresolved"),   # generator terms unknown keep the row pending
    ("permissive", None, "unresolved"),           # missing generator verdict is unresolved, never permissive
    ("restrictive", "permissive", "restrictive"),
    ("conditional", "permissive", "conditional"),
    ("permissive", "restrictive", "restrictive"),
])
def test_synthetic_takes_worst_of_seed_and_generator(seed, gen, expect):
    lic = {"synthetic:medical_triage": seed}
    if gen:
        lic["_generator_terms"] = gen
    assert M.resolve_license(r("synthetic-medical_triage-1-choice-0"), lic)[0] == expect


def test_missing_or_unknown_verdict_is_never_admitted():
    assert M.resolve_license(r("a", "mednli"), {})[0] == "unresolved"
    assert M.resolve_license(r("a", "mednli"), {"mednli": "yes please"})[0] == "unresolved"


def test_restrictive_rejects_instead_of_admitting():
    assert M.resolve_license(r("a", "mednli"), {"mednli": "restrictive"})[0] == "restrictive"
    assert M.resolve_license(r("a", "mednli"), {"mednli": "permissive"})[0] == "permissive"


def test_generator_terms_do_not_apply_to_human_sources():
    assert M.resolve_license(r("a", "tabfact"), {"tabfact": "permissive"})[0] == "permissive"


def test_seeded_synthetic_rows_resolve_their_benchmark_seed():
    assert M.seed_source(r("synthetic-financial_analysis-3-choice-0")) == "tabfact"
    assert M.seed_source(r("synthetic-game_strategy-3-choice-0")) is None
    assert M.seed_source(r("x", "mednli")) is None
