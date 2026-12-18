"""Offline tests for the gold-only converter (no corpus, no network)."""

from __future__ import annotations

import json

import pytest

from data import gold_only as go


def choice(i, group="g1", source="arc", label="a", split="train", **extra):
    rec = {
        "id": f"{source}-{i}",
        "state": f"state text number {i}",
        "question": {"type": "choice", "instructions": "pick", "criteria": {"a": "x", "b": "y"}},
        "label": label,
        "source": source,
        "split": split,
        "group": group,
        "provenance": "gold",
    }
    rec.update(extra)
    return rec


def noul(i, group="n1", source="boolq", label=True, **extra):
    rec = {
        "id": f"{source}-{i}",
        "state": f"claim {i}",
        "question": {"type": "noul", "instructions": "true?"},
        "label": label,
        "source": source,
        "split": "train",
        "group": group,
        "provenance": "gold",
    }
    rec.update(extra)
    return rec


def score(i, label=2.0, group="s1", **extra):
    rec = {
        "id": f"sst5-{i}",
        "state": f"review {i}",
        "question": {"type": "score", "instructions": "rate", "criteria": ["0", "1", "2", "3"]},
        "label": label,
        "source": "sst5",
        "split": "train",
        "group": group,
        "provenance": "gold",
    }
    rec.update(extra)
    return rec


def run(records, protected=None, policy="exclude"):
    return go.build_eligible(records, protected or go.Protected(), policy)


def test_gold_and_execution_kept_teacher_dropped():
    rows = [
        choice(1),
        choice(2, provenance="execution", source="apigen_x"),
        choice(3, provenance="teacher"),
    ]
    eligible, audit = run(rows)
    assert [r["id"] for r in eligible] == ["arc-1", "apigen_x-2"]
    assert audit["dropped_first_reason"]["tier_teacher"] == 1


def test_teacher_presence_is_not_required():
    rows = [choice(1), choice(2, teacher_probs={"jev": {"a": 0.9, "b": 0.1}})]
    eligible, _ = run(rows)
    assert len(eligible) == 2


def test_abstention_unsafe_dropped():
    rows = [
        choice(1, answerable=False, reason="insufficient"),
        choice(2, label_kind="withheld_gold"),
        choice(3, id="arc-train-3-abstain-out_of_scope"),
        choice(4),
    ]
    eligible, audit = run(rows)
    assert [r["id"] for r in eligible] == ["arc-4"]
    assert audit["dropped_first_reason"]["abstention_unsafe"] == 3


def test_invalid_label_dropped():
    rows = [choice(1, label="zzz"), noul(2, label="maybe"), score(3, label=9.0), choice(4)]
    eligible, audit = run(rows, policy="integer_levels")
    assert [r["id"] for r in eligible] == ["arc-4"]
    assert audit["dropped_first_reason"]["invalid_label"] == 3


def test_score_rows_pending_until_extension_enabled():
    rows = [score(1), score(2, label=1.5, label_kind="fractional"), choice(3)]
    eligible, audit = run(rows, policy="exclude")
    assert [r["id"] for r in eligible] == ["arc-3"]
    assert audit["dropped_first_reason"]["score_pending_unified_extension"] == 1
    assert audit["dropped_first_reason"]["score_fractional"] == 1
    eligible, audit = run(rows, policy="integer_levels")
    assert sorted(r["id"] for r in eligible) == ["arc-3", "sst5-1"]
    assert audit["dropped_first_reason"]["score_fractional"] == 1


def test_non_train_split_dropped():
    eligible, audit = run([choice(1, split="test"), choice(2, split="validation"), choice(3)])
    assert [r["id"] for r in eligible] == ["arc-3"]
    assert audit["dropped_first_reason"]["not_train_split"] == 2


def test_cluster_gate_removes_whole_cluster_even_when_sibling_is_unmatched():
    protected = go.Protected()
    protected.add_clusters("heldout", [{"source": "arc", "group": "bad"}])
    protected.add_ids("heldout", ["arc-1"])  # only one sibling is a protected id
    rows = [choice(1, group="bad"), choice(2, group="bad"), choice(3, group="ok")]
    eligible, audit = run(rows, protected)
    assert [r["id"] for r in eligible] == ["arc-3"]
    # cluster is evaluated before the id gate, so both rows count as cluster hits
    assert audit["dropped_first_reason"]["cluster_protected"] == 2
    assert audit["dropped_first_reason"]["protected_id"] == 0
    assert audit["reasons_any"]["protected_id"] == 1


def test_protected_content_blocks_same_text_under_a_new_id():
    protected = go.Protected()
    protected.add_records("jevbench", [choice(99, source="jb")])
    twin = choice(1)
    twin["state"] = "  STATE text   number 99 "
    eligible, audit = run([twin, choice(2)], protected)
    assert [r["id"] for r in eligible] == ["arc-2"]
    assert audit["dropped_first_reason"]["protected_content"] == 1


def test_duplicate_id_and_content_and_conflict():
    rows = [
        choice(1),
        choice(1),  # same id
        dict(choice(2), id="arc-2b", state="state text number 1"),  # same content+label
        dict(choice(3), id="arc-3", state="other", label="a"),
        dict(choice(4), id="arc-4", state="other", label="b"),  # conflicts with arc-3
    ]
    eligible, audit = run(rows)
    assert [r["id"] for r in eligible] == ["arc-1"]
    d = audit["dropped_first_reason"]
    assert d["duplicate_id"] == 1
    assert d["duplicate_content"] == 1
    assert d["label_conflict"] == 2


def test_option_reorder_is_same_content_key():
    a = choice(1)
    b = dict(choice(2), id="arc-2")
    b["state"] = a["state"]
    b["question"] = {**a["question"], "criteria": {"a": "y", "b": "x"}}
    assert go.content_key(a) == go.content_key(b)


def test_accounting_adds_up():
    rows = [choice(1), choice(2, split="test"), noul(3), {"id": "", "question": {}}]
    eligible, audit = run(rows)
    assert audit["input_rows"] == 4
    assert len(eligible) + sum(audit["dropped_first_reason"].values()) == 4


def test_dev_split_is_cluster_disjoint_and_seed_stable():
    rows = [choice(i, group=f"g{i % 40}") for i in range(400)]
    train, dev = go.split_dev(rows, seed=7, dev_fraction=0.25)
    assert dev and train
    assert not ({go.cluster_of(r) for r in dev} & {go.cluster_of(r) for r in train})
    again_train, again_dev = go.split_dev(list(reversed(rows)), seed=7, dev_fraction=0.25)
    assert {r["id"] for r in dev} == {r["id"] for r in again_dev}
    other = go.split_dev(rows, seed=8, dev_fraction=0.25)[1]
    assert {r["id"] for r in other} != {r["id"] for r in dev}


def make_pool(n):
    pool = []
    for i in range(n):
        base = noul(i, group=f"n{i}") if i % 3 == 0 else choice(i, group=f"c{i}")
        if i % 2 == 0:
            base["teacher_probs"] = {"jev": {"a": 0.8, "b": 0.2}}
        pool.append(base)
    return pool


def test_matched_arms_share_quota_rows_and_steps():
    pool = make_pool(300)
    out = go.matched_arms(pool, budget_rows=60, seed=1, batch_rows=4, world=2)
    arms = out["arms"]
    assert arms["gold_only_all"]["type_counts"] == arms["gold_only_teacher_rows"]["type_counts"]
    assert all(a["rows"] == 60 and a["steps"] == 8 for a in arms.values())
    assert arms["gold_only_teacher_rows"]["ids_sha256"] == arms["gold_teacher"]["ids_sha256"]
    assert arms["gold_teacher"]["uses_teacher_target"] and not arms["gold_only_all"]["uses_teacher_target"]
    assert arms["gold_only_teacher_rows"]["teacher_present"] == 60
    # gold-only draw is not restricted to teacher-present rows
    assert arms["gold_only_all"]["teacher_present"] < 60


def test_matched_arms_match_token_totals():
    pool = make_pool(600)
    for i, rec in enumerate(pool):
        # teacher rows short, the rest long: a type-only draw would overshoot
        rec["state"] = rec["state"] + (" w" * 5 if rec.get("teacher_probs") else " word" * 400)
    arms = go.matched_arms(pool, 120, 1, 4, 2)["arms"]
    ratio = arms["gold_only_all"]["proxy_token_ratio_vs_teacher_rows"]
    assert 0.9 < ratio < 1.1


def test_matched_arms_are_seed_reproducible_and_seed_sensitive():
    pool = make_pool(300)
    a = go.matched_arms(pool, 60, 1, 4, 2)["arms"]
    b = go.matched_arms(list(reversed(pool)), 60, 1, 4, 2)["arms"]
    c = go.matched_arms(pool, 60, 2, 4, 2)["arms"]
    assert a["gold_only_all"]["ids_sha256"] == b["gold_only_all"]["ids_sha256"]
    assert a["gold_only_all"]["ids_sha256"] != c["gold_only_all"]["ids_sha256"]


def test_budget_larger_than_teacher_pool_refused():
    with pytest.raises(ValueError):
        go.matched_arms(make_pool(30), budget_rows=500, seed=1, batch_rows=4, world=2)


def test_cli_end_to_end(tmp_path):
    rows = [choice(i, group=f"c{i}") for i in range(60)]
    for r in rows[:30]:
        r["teacher_probs"] = {"jev": {"a": 0.7, "b": 0.3}}
    rows += [noul(100 + i, group=f"n{i}", teacher_probs={"jev": {"true": 0.9}}) for i in range(30)]
    rows.append(choice(500, provenance="teacher"))
    canon = tmp_path / "c.jsonl"
    canon.write_text("".join(json.dumps(r) + "\n" for r in rows))
    held = tmp_path / "h.json"
    held.write_text(json.dumps({"clusters": [{"source": "arc", "group": "c0"}], "ids": ["arc-1"], "ids_sha256": "x"}))
    out = tmp_path / "out"
    code = go.main(
        ["build", "--canonical", str(canon), "--heldout", str(held), "--out", str(out),
         "--budget-rows", "20", "--dev-fraction", "0.1", "--seed", "3", "--batch-rows", "2", "--world", "2"]
    )
    assert code == 0
    manifest = json.loads((out / "audit.json").read_text())
    audit = manifest["audit"]
    assert audit["dropped_first_reason"]["tier_teacher"] == 1
    assert audit["dropped_first_reason"]["cluster_protected"] == 1
    assert audit["dev_cluster_disjoint"] is True
    assert manifest["inputs"]["canonical"]["sha256"] == go.sha256_file(canon)
    assert set(manifest["file_hashes"]) >= {"dev.ids", "train_pool.ids", "arm_gold_only_all.ids"}
    # dev rows and arm rows never overlap
    dev = set((out / "dev.ids").read_text().split())
    arm = set((out / "arm_gold_only_all.ids").read_text().split())
    assert not dev & arm
