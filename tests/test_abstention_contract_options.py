"""Tests for the abstention-contract option quantification and the flagged-row review helpers."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.abstention_contract_options import composition, option_a, option_b  # noqa: E402
from scripts.review_flagged_rows import (  # noqa: E402
    classify, longest_run, phrase_from_shingles)


def row(rid, source, group, qtype="noul", answerable=True, reason=None):
    r = {"id": rid, "source": source, "group": group, "question": {"type": qtype},
         "answerable": answerable, "state": rid, "label": True}
    if reason:
        r["reason"] = reason
    return r


def corpus():
    rows = {}
    for c in ("A", "B", "C", "D"):                       # four clusters, one pair each
        rows[f"{c}-1"] = row(f"{c}-1", "toy", f"g{c}")
        rows[f"{c}-1-abstain-x"] = row(f"{c}-1-abstain-x", "toy", f"g{c}", answerable=False, reason="x")
    return rows


def test_option_a_counts_exact_ids_and_cluster_rows_separately():
    rows = corpus()
    plan = {"A-1", "A-1-abstain-x", "B-1", "C-1"}
    out = option_a(plan, 10, rows, eval_ids={"A-1"}, excluded={("toy", "gA"), ("toy", "gB")})
    assert out["A0_drop_eval_ids"]["dropped_rows"] == 1
    assert out["A1_drop_instrument_clusters"]["dropped_rows"] == 3   # A-1, A-1-abstain-x, B-1
    assert out["A1_drop_instrument_clusters"]["retained_rows"] == 1
    assert out["A1_drop_instrument_clusters"]["retained_fraction"] == 0.25


def test_composition_counts_abstention_variants_and_qtypes():
    rows = corpus()
    comp = composition({"A-1", "A-1-abstain-x"}, rows)
    assert comp["abstention_variant_rows"] == 1 and comp["by_qtype"] == {"noul": 2}


def test_option_b_avoids_training_clusters_and_heldout():
    rows = corpus()
    res, ids, chosen = option_b(rows, heldout_clusters={("toy", "gD")}, heldout_ids=set(),
                                train_clusters={("toy", "gA")}, target_pairs=5, rows_floor=2)
    assert {p["variant"]["group"] for p in chosen} == {"gB", "gC"}
    assert res["eligible_existing_pairs"] == 2 and res["selected_rows"] == 4
    assert not res["meets_target_with_existing_pairs"] and res["meets_row_floor_with_existing_pairs"]
    assert res["eligible_clusters"] == 2


def test_option_b_without_training_clusters_keeps_more_pairs():
    rows = corpus()
    res, _, _ = option_b(rows, set(), set(), set(), 5, 2)
    assert res["eligible_existing_pairs"] == 4


def test_classify_rules():
    assert classify(500, 0.9, 400) == "near_identical_state"
    assert classify(12, 0.55, 8) == "short_template_stem"
    assert classify(800, 0.55, 300) == "shared_long_preamble"
    assert classify(800, 0.55, 20) == "partial_overlap"


def test_longest_run_and_phrase_chain():
    assert longest_run("a b c d e".split(), "x b c d y".split()) == 3
    sh = ["w1 w2 w3 w4 w5 w6 w7 w8", "w2 w3 w4 w5 w6 w7 w8 w9", "w3 w4 w5 w6 w7 w8 w9 w10"]
    assert phrase_from_shingles([sh[2], sh[0], sh[1]]) == "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10"
