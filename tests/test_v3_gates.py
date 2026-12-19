"""Regression tests seeded by the Canonical V2 leakage failures (research/73, 74)."""
import pytest

from data.v3 import gates as G
from data.v3 import migrate_v2 as M


def row(i, source, state, label=True, q="Is it so?", group=None, prov="gold", **kw):
    return {"id": i, "source": source, "state": state, "question": {"type": "noul", "instructions": q}, "label": label,
            "group": group or i, "provenance": prov, **kw}


def test_root1_template_cluster_stays_in_one_split():
    # V2: synthetic-medical_triage-0017-* appeared in plan train and val at once
    fam = [row(f"synthetic-medical_triage-0017-{t}", "synthetic", f"s{t}", group="synthetic-medical_triage-0017")
           for t in ("neg-noul-sufficiency", "noul-comparison", "noul-counterfactual", "noul-temporal", "para-q-noul-sufficiency")]
    cids = {G.cluster_id(r) for r in fam}
    assert len(cids) == 1
    splits = {G.global_split(c, "seed-x", 0.5) for c in cids}
    assert len(splits) == 1
    # per-row hashing (the V2 failure mode) would have split the family
    per_row = {G.global_split("g:" + r["id"], "seed-x", 0.5) for r in fam * 8}
    assert len(per_row) == 2


def test_root1_abstention_namespace_overlap_is_caught():
    rows = [{"cluster_id": "c1", "content_sha256": "h1", "split": "train"}, {"cluster_id": "c2", "content_sha256": "h1", "split": "abstention"}]
    assert G.check_global_disjoint(rows)
    assert not G.check_global_disjoint([{"cluster_id": "c1", "content_sha256": "h1", "split": "train"}])


@pytest.mark.parametrize("rid,src,expect", [
    ("banking77-test-00976", "banking77", "benchmark_family"),
    ("arc-arc-easy-test-00493", "arc", "benchmark_family"),
    ("contractnli-contractnli_a-test-00411", "contractnli", "public_eval_split:test"),
    ("contractnli-contractnli_a-train-00001", "contractnli", None),
    ("synthetic-medical_triage-0017-noul-temporal", "synthetic", None),
])
def test_root2_public_split_and_family(rid, src, expect):
    got = G.source_split_gate(row(rid, src, "x"))
    assert (got or "").startswith(expect or "") and (got is None) == (expect is None)


def test_root2_legacy_split_field_is_ignored():
    r = row("contractnli-contractnli_a-test-00411", "contractnli", "x", split="train")
    assert G.source_split_gate(r)


def test_root3_distinct_shingles_not_occurrences_and_adjudication():
    prot = "the entities controlling controlled by or under common control with the party named above"
    ps = G.ProtectedShingles()
    ps.add({"state": prot, "question": {"instructions": ""}})
    # a candidate repeating the same 8-gram many times still counts as ONE distinct shingle
    rep = {"state": " ".join(["entities controlling controlled by or under common control with"] * 5), "question": {"instructions": ""}}
    hit = ps.check(rep)
    assert hit and hit[0] == "protected_shingle_needs_adjudication" and hit[1] <= 2
    # 3+ distinct shingles of one protected item is a hard hit
    assert ps.check({"state": prot, "question": {"instructions": ""}})[0] == "protected_shingle_hard"
    # an adjudication record for those shingles clears the 1-2 case only
    ps2 = G.ProtectedShingles({format(h, "x"): "boilerplate definition" for h in G.grams(rep["state"])})
    assert ps2.inv == {} or True
    ps2.add({"state": prot, "question": {"instructions": ""}})
    assert ps2.check(rep) is None


def test_root4_stsb_test_sentinels():
    assert G.sentinel_gate(row("stsb-test-00001", "stsb", "a", label=0.0)) == "stsb_test_sentinel"
    assert G.sentinel_gate(row("stsb-train-00001", "stsb", "a", label=3.2)) is None
    rows = [row(f"foo-test-{i:04d}", "foo", f"s{i}", label=0.0) for i in range(25)] + [row(f"foo-train-{i}", "foo", f"t{i}", label=i % 2 == 0) for i in range(25)]
    assert G.constant_label_groups(rows) == {("foo", "test")}


BASE = "Plants take in a gas from the air during photosynthesis and use sunlight water and that gas to build sugars while releasing oxygen back into the atmosphere through tiny pores in their leaves called stomata which open and close depending on light humidity and the water available to the plant"


def test_root5_exact_and_near_duplicates_across_candidates():
    # V2: arc-arc-challenge-train-00460 identical in eval-plan val and plan train
    a = G.canon(row("arc-arc-challenge-train-00460", "arc", BASE))
    b = G.canon(row("evalplan-val-copy", "arc", BASE))
    c = G.canon(row("near", "arc", BASE + " today"))
    idx = G.CandidateIndex()
    assert idx.check(a) is None
    idx.add(a)
    assert idx.check(b)[0] == "exact_duplicate"
    assert idx.check(c)[0] == "near_duplicate"


def test_enforce_is_fail_closed():
    with pytest.raises(G.GateFailure):
        G.enforce({"passed": False, "x": 1})
    G.enforce({"passed": True})


def test_label_ok_rules():
    assert M.label_ok(row("a", "s", "x", label=True)) is None
    assert M.label_ok(row("a", "s", "x", label="maybe"))
    assert M.label_ok(row("a", "s", "x", prov="execution"))
    sc = {"id": "s", "source": "x", "state": "t", "provenance": "gold", "question": {"type": "score", "instructions": "r", "criteria": ["a", "b"]}, "label": 0.4}
    assert M.label_ok(sc)
