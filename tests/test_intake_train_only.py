"""Profiles of the V2 migration: strict vs train_only, and per-reference-class leakage attribution."""

import hashlib
import json

import pytest

from data.intake import migrate_v2
from data.intake.leakage import BLOCKING_RULES, ReferenceIndex, attribute, decide
from data.intake.verify import verify_dir

OPTS = {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"}
PHRASE = "the northern dispatch ledger recorded seventeen unmatched pallets during the overnight reconciliation window"
LEG = dict(instructions="Pick the logistics move now", criteria={"A": "mail", "B": "ship", "C": "store", "D": "scrap"})


def ch(rid, src, state, label="B", split="train", **kw):
    return {"id": rid, "state": state, "question": {"type": "choice", "instructions": "Which action should the planner take?", "criteria": OPTS}, "label": label, "source": src, "split": split, **kw}


def noul(rid, src, state, label=True, split="train"):
    return {"id": rid, "state": state, "question": {"type": "noul", "instructions": "Is this a billing issue?"}, "label": label, "source": src, "split": split}


def score(rid, src, state, label, kind):
    return {"id": rid, "state": state, "question": {"type": "score", "instructions": "Rate the urgency.", "criteria": ["none", "low", "mid", "high", "urgent"]}, "label": label, "label_kind": kind, "source": src, "split": "train"}


def v2_rows():
    return [
        ch("mmlu-unproven-split-13", "mmlu", "Depot thirteen holds nine crates and needs restock plan 1313."),  # no public train token in the id
        ch("mmlu-train-1", "mmlu", "Depot one holds nine crates and needs restock plan 1701."),
        ch("mmlu-train-2", "mmlu", "Depot two holds forty crates and needs restock plan 2802."),
        noul("mmlu-train-noul-3", "mmlu", "Ticket three reports a duplicate charge on invoice 3903.", label="true"),
        score("mmlu-train-score-4", "mmlu", "Customer four asks politely for a refund of order 4404.", "3", "level"),
        ch("arc-arc-easy-train-5", "arc", "Depot five holds ten crates and needs restock plan 5505."),  # CC BY-SA: conditional
        ch("synthetic-resource_management-0006-base", "synthetic", "Depot six holds crates and needs restock plan 6606."),  # generator terms unresolved
        ch("synthetic-arc-0007-base", "synthetic", "Depot seven holds crates and needs restock plan 7707."),  # seeded by a benchmark and generated
        noul("typed_decisions-train-8", "typed_decisions", "Ticket eight reports a duplicate charge on invoice 8808."),
        noul("authored144-9", "openjev_authored144", "Ticket nine reports a duplicate charge on invoice 9909."),
        {**ch("mmlu-test-10", "mmlu", "Warehouse east received forty pallets needing a routing choice before dawn.", split="test"), "question": {"type": "choice", **LEG}},
        # same content as the legacy test row above -> exact leak against a v2_eval_split reference
        {**ch("mmlu-train-11", "mmlu", "Warehouse east received forty pallets needing a routing choice before dawn."), "question": {"type": "choice", **LEG}},
        ch("mmlu-train-12", "mmlu", f"Shift twelve notes that {PHRASE} and then asks for a follow up."),  # shares a long phrase with the references
    ]


def write(tmp_path, rows=None):
    p = tmp_path / "v2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in (rows or v2_rows())))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def ref_file(tmp_path, name, state):
    p = tmp_path / name
    p.write_text(json.dumps({"id": name + "-0", "state": f"Intro. {state} Closing remarks follow here with entirely different words.", "question": {"type": "noul", "instructions": "Is it ok?"}, "label": True}) + "\n")
    return p


def run(tmp_path, profile, refs=(), classes=None):
    p, sha = write(tmp_path)
    out = tmp_path / f"out-{profile}"
    return migrate_v2.migrate(p, out, verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha, seed=1, profile=profile, reference_files=list(refs), reference_classes=classes or {}), out


def test_train_only_admits_tagged_benchmark_rows_and_holds_back_the_rest(tmp_path):
    m, out = run(tmp_path, "train_only")
    rej = m["rejected_by_reason_and_type"]
    assert rej["licence_conditional"] == {"choice": 1}  # arc is CC BY-SA: conditional, never permissive
    assert rej["generator_terms_unresolved"] == {"choice": 2}  # synthetic rows, seeded or not
    assert rej["eval_family_protected"] == {"noul": 1} and rej["eval_reference_source"] == {"noul": 1}
    assert rej["public_split_unproven"] == {"choice": 1}  # legacy split == train is V2's own assignment, not proof
    assert m["output_tier"] == "train_only_exploratory" and m["retained_toward_target"] == {"choice": 0, "noul": 0, "score": 0}
    meta = [json.loads(x) for x in (out / "train_only_exploratory" / "meta.jsonl").read_text().splitlines()]
    assert meta and all(x["benchmark_derived"] and x["source_kind"] == "benchmark_derivative" and x["usage"] == "train_only_exploratory" for x in meta)
    assert all(x["source"] == "mmlu" for x in meta)
    assert verify_dir(out / "train_only_exploratory") == []


def test_strict_profile_still_excludes_every_benchmark_family(tmp_path):
    m, _ = run(tmp_path, "strict")
    assert m["rejected_by_reason_and_type"]["benchmark_family"]["choice"] >= 2
    assert m["rows_by_source"].get("mmlu", 0) == 0


def test_label_repair_is_the_corpus_contract_coercion_and_recorded(tmp_path):
    _, out = run(tmp_path, "train_only")
    d = out / "train_only_exploratory"
    rows = {json.loads(x)["id"]: json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()}
    meta = {json.loads(x)["migration"]["v2_id"]: json.loads(x) for x in (d / "meta.jsonl").read_text().splitlines()}
    n = rows[meta["mmlu-train-noul-3"]["id"]]
    s = rows[meta["mmlu-train-score-4"]["id"]]
    assert n["label"] is True and isinstance(s["label"], int) and s["label"] == 3
    assert meta["mmlu-train-noul-3"]["migration"]["label_repair"] == {"from": "true", "to": True}
    assert meta["mmlu-train-1"]["migration"]["label_repair"] is None


def test_circular_reference_is_released_but_independent_reference_still_blocks(tmp_path):
    derived = ref_file(tmp_path, "abstention_like.jsonl", PHRASE)
    m, out = run(tmp_path, "strict", refs=[derived], classes={str(derived): "v2_derived"})
    # strict still rejects benchmark rows, so use the train_only run to look at the mmlu phrase row
    m, out = run(tmp_path, "train_only", refs=[derived], classes={str(derived): "v2_derived"})
    meta = {json.loads(x)["migration"]["v2_id"]: json.loads(x) for x in (out / "train_only_exploratory" / "meta.jsonl").read_text().splitlines()}
    rel = {e["ref_class"]: e for e in meta["mmlu-train-12"]["ref_overlap_released"]}
    assert rel["v2_derived"]["gram_distinct"] >= 3
    ind = ref_file(tmp_path, "jev_like.jsonl", PHRASE)
    m2, out2 = run(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, "train_only", refs=[ind])
    q = [json.loads(x) for x in (out2 / "train_only_exploratory" / "quarantine.jsonl").read_text().splitlines()]
    assert any(e["id"] == "mmlu-train-12" and e["reason"].startswith("leakage:shingle8:") for e in q)


def test_exact_content_hit_on_a_v2_eval_split_blocks_in_both_profiles(tmp_path):
    m, out = run(tmp_path, "train_only")
    assert m["quarantined_by_reason_and_type"]["leakage_exact_content"] == {"choice": 1}
    for prof in ("strict", "train_only"):
        assert BLOCKING_RULES[prof]["v2_eval_split"] >= {"exact", "near"} and "exact" in BLOCKING_RULES[prof]["independent"]
    assert "gram" in BLOCKING_RULES["strict"]["v2_eval_split"] and "gram" not in BLOCKING_RULES["train_only"]["v2_eval_split"]
    for prof in BLOCKING_RULES:  # content overlap with a V2-built eval still blocks; only phrase overlap is released
        assert BLOCKING_RULES[prof]["v2_derived"] == frozenset({"exact", "near"})


def test_independent_class_always_blocks_phrase_overlap_under_every_profile(tmp_path):
    for prof in BLOCKING_RULES:
        assert {"exact", "near", "gram"} <= BLOCKING_RULES[prof]["independent"]
    idx = ReferenceIndex(adjudications=[])
    idx.add_records([{"id": "r1", "state": f"Intro. {PHRASE} done.", "question": {"type": "noul", "instructions": "ok?"}, "label": True}], "x", origin="independent")
    idx.add_records([{"id": "r2", "state": f"Other. {PHRASE} done again.", "question": {"type": "noul", "instructions": "fine?"}, "label": True}], "y", origin="v2_derived")
    rec = {"id": "c", "state": f"Row {PHRASE} extra tail words.", "question": {"type": "noul", "instructions": "go?"}, "label": True}
    att = attribute(idx, rec)
    assert set(att) == {"independent", "v2_derived"} and att["v2_derived"]["gram"][0] >= 3
    assert decide(att, BLOCKING_RULES["strict"]).startswith("leakage:shingle8:r1")
    only_derived = {"v2_derived": att["v2_derived"]}
    assert decide(only_derived, BLOCKING_RULES["strict"]) is None and decide(only_derived, BLOCKING_RULES["train_only"]) is None
    exact_derived = {"v2_derived": {**att["v2_derived"], "exact": "r2"}}
    assert all(decide(exact_derived, BLOCKING_RULES[p]).startswith("leakage:exact_content:r2") for p in BLOCKING_RULES)


def test_unknown_profile_and_class_are_refused(tmp_path):
    p, sha = write(tmp_path)
    with pytest.raises(migrate_v2.IntakeRefused):
        migrate_v2.migrate(p, tmp_path / "o", pinned_v2_sha256=sha, profile="loose")
    with pytest.raises(migrate_v2.IntakeRefused):
        migrate_v2.migrate(p, tmp_path / "o2", pinned_v2_sha256=sha, reference_classes={"a": "whatever"})


def test_forensics_reports_every_cause_sole_causes_and_per_reference_attribution(tmp_path):
    from data.intake import forensics

    p, _ = write(tmp_path)
    derived = ref_file(tmp_path, "abstention_like.jsonl", PHRASE)
    rep = forensics.run(p, tmp_path / "fx", reference_files=[(derived, "v2_derived")], heldout_ids=set(), verdicts_path=tmp_path / "none.json")
    assert rep["rows"] == len(v2_rows())
    # arc is held out of train_only by its share-alike licence alone; strict also names the benchmark family
    assert rep["train_only"]["sole_cause"]["licence_conditional"]["choice"] == 1
    assert "licence_conditional" in rep["strict"]["any_cause"] and "benchmark_family" in rep["strict"]["any_cause"]
    assert any(k.startswith("v2_derived|") for k in rep["leakage_by_reference"])
    lines = [json.loads(x) for x in (tmp_path / "fx" / "forensic_causes.jsonl").read_text().splitlines()]
    assert len(lines) == rep["rows"] and all("strict_causes" in x and "train_only_causes" in x for x in lines)
    assert rep["train_only"]["eligible_by_task"]["choice"] >= 1


def test_reconcile_names_lineage_rows_and_group_verdicts(tmp_path):
    from data.intake import forensics

    p, _ = write(tmp_path)
    derived = ref_file(tmp_path, "abs.jsonl", PHRASE)
    forensics.run(p, tmp_path / "fx", reference_files=[(derived, "v2_derived")], heldout_ids=set(), verdicts_path=tmp_path / "none.json")
    cand = tmp_path / "cand.jsonl"
    cand.write_text("".join(json.dumps({"old_id": i}) + "\n" for i in ("mmlu-train-1", "arc-arc-easy-train-5", "synthetic-arc-0007-base", "nope")))
    rep = forensics.reconcile(tmp_path / "fx" / "forensic_causes.jsonl", {"c": [cand]}, tmp_path / "rc", verdicts_path=tmp_path / "none.json")["sets"]["c"]
    assert rep["rows"] == 4 and rep["missing_in_cause_table"] == 1 and rep["rows_with_benchmark_lineage"] == 3
    assert rep["by_licence_group"]["arc"]["verdict"] == "conditional"  # share-alike is not permissive
    ex = [json.loads(x) for x in (tmp_path / "rc" / "lineage_exclusions.c.jsonl").read_text().splitlines()]
    assert {e["old_id"] for e in ex} == {"mmlu-train-1", "arc-arc-easy-train-5", "synthetic-arc-0007-base"}


def test_by_sa_note_without_the_word_share_alike_is_conditional(tmp_path):
    from data.intake import migrate_v2

    m = {"groups": {"fever": {"verdict": "permissive", "note": "CC BY-SA 3.0; GPL-3.0 (code)", "included_in": ["full"]},
                    "mmlu": {"verdict": "permissive", "note": "MIT", "included_in": ["full"]}}}
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m))
    got = migrate_v2.load_licence_manifest(f, verdicts_path=tmp_path / "none.json")["groups"]
    assert got["fever"]["verdict"] == "conditional" and got["mmlu"]["verdict"] == "permissive"


def test_research_use_policy_admits_share_alike_tier_b_and_keeps_unresolved_out(tmp_path):
    """research/30 policy: research training allowed for tiers a and b; tier d stays out; nothing is promoted to permissive."""
    tiers = migrate_v2.load_research_tiers()
    assert set(tiers["groups"]) == set(json.loads((migrate_v2.ROOT / "data" / "licence_manifest.json").read_text())["groups"]) | set(json.loads(migrate_v2.VERDICTS_PATH.read_text())["groups"])
    assert not any(e["tier"] == "c_no_training_prohibition" for e in tiers["groups"].values())
    assert tiers["groups"]["arc"]["tier"] == "b_commercial_or_redistribution_restricted"
    assert tiers["groups"]["hellaswag"]["tier"] == "d_unresolved"
    assert tiers["groups"]["project"]["tier"] == "d_provider_terms_owner_decision"
    p, sha = write(tmp_path)
    out = tmp_path / "out-research"
    m = migrate_v2.migrate(p, out, verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha, seed=1, profile="train_only", licence_policy="research_use")
    rej = m["rejected_by_reason_and_type"]
    assert "licence_conditional" not in rej and "licence_restrictive" not in rej
    assert rej["generator_terms_unresolved"] == {"choice": 2}  # synthetic rows still need provider terms: tier file cannot admit project or seeded rows
    assert m["licence_policy"] == "research_use"
    meta = [json.loads(x) for x in (out / "train_only_exploratory" / "meta.jsonl").read_text().splitlines()]
    assert "arc" in {x["source"] for x in meta}  # tier b admitted under the research-use policy
    assert verify_dir(out / "train_only_exploratory") == []
    # an unresolved tier is still excluded
    bad = migrate_v2.policy_causes(v2_rows()[6], "hellaswag", set(), {"groups": {"hellaswag": {"verdict": "unresolved"}}}, profile="train_only", research=tiers)
    assert any(c.startswith("research_tier_not_admitted:d_unresolved") for c in bad) or any(c.startswith("research_tier_not_admitted") for c in bad)
    # research_use is refused for the strict profile and unknown policies are refused
    with pytest.raises(migrate_v2.IntakeRefused):
        migrate_v2.migrate(p, tmp_path / "o2", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha, profile="strict", licence_policy="research_use")
