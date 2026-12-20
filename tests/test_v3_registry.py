"""Offline tests for the V3 recipe and batch registry."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from data.v3 import recipe as R
from data.v3 import registry as G
from data.v3.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
RECIPE_PATH = ROOT / "data/v3/recipe.v3.0.json"
CATALOG_PATH = ROOT / "data/v3/example/catalog.example.json"


@pytest.fixture
def recipe():
    return R.load_recipe(RECIPE_PATH)


@pytest.fixture
def catalog():
    return R.load_json(CATALOG_PATH)


def h(x: str) -> str:
    """Hash of a row's ``content`` as the registry computes it."""
    return hashlib.sha256(R.canonical_json(x).encode()).hexdigest()


def row(i, source="example_choice_1", task="choice", text=None, **kw):
    return {"row_id": i, "source_id": source, "task_type": task, "content": text or i, **kw}


def batch(recipe, catalog, rows, quar=()):
    return G.new_batch("b0", recipe, catalog, [G.normalise_row(r) for r in rows], quar)


# ---- recipe -----------------------------------------------------------------


@pytest.mark.parametrize("version", ["v3.0", "v3.1", "v3.2", "v3.3"])
def test_recipe_pinned_hash(version):
    want = (ROOT / f"data/v3/recipe.{version}.sha256").read_text().strip()
    assert hashlib.sha256((ROOT / f"data/v3/recipe.{version}.json").read_bytes()).hexdigest() == want


def test_quotas_are_exact(recipe):
    assert R.task_quotas(recipe) == {"choice": 9000, "noul": 6000, "score": 5000}


def test_tool_api_is_not_a_task_type(recipe):
    bad = copy.deepcopy(recipe)
    bad["task_mix"] = {"choice": 0.45, "noul": 0.30, "score": 0.20, "tool_api": 0.05}
    assert any("task_mix keys" in e for e in R.validate_recipe(bad))
    bad = copy.deepcopy(recipe)
    bad["capability_tags"]["tool_api"]["counts_toward_task_quota"] = True
    assert R.validate_recipe(bad)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r["task_mix"].update(choice=0.5),
        lambda r: r["benchmark_exclusion"].update(fail_closed=False),
        lambda r: r["benchmark_exclusion"].update(derivatives_inherit=False),
        lambda r: r["split"].update(unit="row"),
        lambda r: r["protected_eval"].update(never_in_train=False),
        lambda r: r.update(exact_dedup=False),
        lambda r: r.update(target_rows=19999),
    ],
)
def test_recipe_rejects_weakening(recipe, edit):
    bad = copy.deepcopy(recipe)
    edit(bad)
    assert R.validate_recipe(bad)


def test_schema_enums_match_code():
    schema = R.load_json(ROOT / "data/v3/recipe.schema.json")
    d = schema["$defs"]
    assert tuple(d["task_type"]["enum"]) == R.TASK_TYPES
    assert tuple(d["license_verdict"]["enum"]) == R.LICENSE_VERDICTS
    assert tuple(d["source_kind"]["enum"]) == R.SOURCE_KINDS
    assert tuple(d["row_state"]["enum"]) == R.ROW_STATES
    assert tuple(d["split"]["enum"]) == R.SPLITS
    assert tuple(d["benchmark_verdict"]["enum"]) == R.BENCHMARK_VERDICTS


def test_largest_remainder_sums_and_is_deterministic():
    from fractions import Fraction as F

    w = {"a": F(1), "b": F(1), "c": F(1)}
    out = R.largest_remainder(10, w)
    assert sum(out.values()) == 10 and out == {"a": 4, "b": 3, "c": 3}


def test_allocation_caps_and_redistribution():
    from fractions import Fraction as F

    alloc, short = R.allocate_capped(
        100, {"a": F(1), "b": F(1), "c": F(1)}, {"a": 10, "b": 100, "c": 100}
    )
    assert alloc == {"a": 10, "b": 45, "c": 45} and short == 0
    alloc, short = R.allocate_capped(100, {"a": F(1), "b": F(1)}, {"a": 10, "b": 20})
    assert alloc == {"a": 10, "b": 20} and short == 70


def test_example_allocation_is_20k_and_plan_only(recipe, catalog):
    plan = R.allocate(recipe, catalog)
    assert plan["planned_rows"] == 20000 and plan["rows_acquired"] == 0
    assert plan["status"] == "plan_only"
    assert [plan["tasks"][t]["allocated"] for t in R.TASK_TYPES] == [9000, 6000, 5000]
    for t in plan["tasks"].values():
        for spec in t["sources"].values():
            assert spec["rows"] <= spec["cap"]
    assert plan == R.allocate(recipe, catalog)
    committed = R.load_json(ROOT / "data/v3/example/allocation.example.json")
    assert committed == plan
    # tool_api sources are counted only as a tag report
    assert plan["capability_tags"]["tool_api"]["counts_toward_task_quota"] is False


def test_allocation_independent_of_catalog_order(recipe, catalog):
    rev = copy.deepcopy(catalog)
    rev["sources"].reverse()
    a, b = R.allocate(recipe, catalog), R.allocate(recipe, rev)
    assert a["tasks"] == b["tasks"]


def test_shortfall_is_reported_not_fabricated(recipe, catalog):
    small = copy.deepcopy(catalog)
    for s in small["sources"]:
        s["available_rows"] = 100
    plan = R.allocate(recipe, small)
    assert plan["shortfall_total"] > 0 and plan["planned_rows"] < 20000


# ---- benchmark gate ---------------------------------------------------------


def _gate(recipe, catalog, sid):
    by = {s["source_id"]: s for s in catalog["sources"]}
    return R.benchmark_gate(by[sid], recipe, by)


def test_benchmark_gate_fails_closed(recipe, catalog):
    assert _gate(recipe, catalog, "example_choice_1") is None
    assert _gate(recipe, catalog, "example_arc_like").startswith("benchmark_family")
    assert _gate(recipe, catalog, "example_unscreened") == "benchmark_screen_missing"
    assert _gate(recipe, catalog, "example_synth_from_benchmark").startswith("derived_from_benchmark")


def test_gate_ignores_license_split_and_public_train(recipe, catalog):
    by = copy.deepcopy({s["source_id"]: s for s in catalog["sources"]})
    s = by["example_choice_1"]
    s["source_id"] = "mmlu_train"  # public train split of a denylisted family
    assert R.benchmark_gate(s, recipe, by).startswith("benchmark_family_denylist")
    s["source_id"] = "search_api_docs"
    assert R.benchmark_gate(s, recipe, by) is None
    s = by["example_choice_2"]
    s["source_kind"] = "academic_dataset"
    assert R.benchmark_gate(s, recipe, by).startswith("source_kind_not_allowed")
    s = by["example_choice_3"]
    s["benchmark_screen"]["verdict"] = "unknown"
    assert R.benchmark_gate(s, recipe, by) == "benchmark_screen_unknown"
    s["benchmark_screen"] = {"verdict": "not_benchmark"}
    assert R.benchmark_gate(s, recipe, by) == "benchmark_screen_no_evidence"


def test_derivative_inherits_uncleared_parent(recipe, catalog):
    cat = copy.deepcopy(catalog)
    by = {s["source_id"]: s for s in cat["sources"]}
    by["example_choice_1"]["benchmark_screen"]["verdict"] = "unknown"
    assert _gate(recipe, cat, "example_synth_choice").startswith("derived_from_uncleared")


def test_excluded_sources_get_no_quota(recipe, catalog):
    plan = R.allocate(recipe, catalog)
    given = {sid for t in plan["tasks"].values() for sid in t["sources"]}
    gates = {e["source_id"]: e["gate"] for e in plan["excluded_sources"]}
    assert gates["example_arc_like"] == "benchmark"
    assert gates["example_unresolved_license"] == "license"
    assert gates["example_eval_only"] == "role"
    assert not given & set(gates)


def test_denylist_mismatch_with_intake_fails(tmp_path, capsys):
    f = tmp_path / "fam.json"
    f.write_text(json.dumps(["ARC"]))
    assert main(["validate-recipe", str(RECIPE_PATH), "--denylist", str(f)]) == 1
    assert "denylist mismatch" in capsys.readouterr().err
    r = R.load_json(RECIPE_PATH)
    f.write_text(json.dumps(r["benchmark_exclusion"]["denylist_families"]))
    assert main(["validate-recipe", str(RECIPE_PATH), "--denylist", str(f)]) == 0


def test_candidate_order_is_input_order_independent(recipe):
    seed = recipe["candidate_order"]["seed"]
    rows = [{"source_id": "s", "row_id": str(i)} for i in range(50)]
    a = R.order_candidates(rows, seed)
    b = R.order_candidates(list(reversed(rows)), seed)
    assert a == b and a != rows
    assert a != R.order_candidates(rows, seed + "x")


# ---- registry ---------------------------------------------------------------


def test_build_quarantines_gate_failures(recipe, catalog):
    m = batch(
        recipe,
        catalog,
        [
            row("ok"),
            row("arc", "example_arc_like"),
            row("lic", "example_unresolved_license"),
            row("ev", "example_eval_only"),
            row("fam", benchmark_family="SQuAD"),
        ],
    )
    st = {r["row_id"]: (r["state"], r.get("reason", "")) for r in m["rows"]}
    assert st["ok"][0] == "candidate"
    assert st["arc"][1].startswith("benchmark_gate:benchmark_family")
    assert st["lic"][1] == "license=unresolved"
    assert st["ev"][1] == "role=eval_only"
    assert st["fam"][1] == "benchmark_gate:benchmark_family:SQuAD"
    assert G.verify_manifest(m) == []


def test_build_rejects_unknown_source_and_task_mismatch(recipe, catalog):
    with pytest.raises(G.RegistryError):
        batch(recipe, catalog, [row("x", "nope")])
    with pytest.raises(G.RegistryError):
        batch(recipe, catalog, [row("x", task="noul")])


def test_manifest_hash_tamper_and_no_overwrite(recipe, catalog, tmp_path):
    m = batch(recipe, catalog, [row("a")])
    p = tmp_path / "m.json"
    G.write_manifest(m, p)
    with pytest.raises(FileExistsError):
        G.write_manifest(m, p)
    bad = json.loads(p.read_text())
    bad["rows"][0]["state"] = "accepted"
    assert any("manifest_sha256" in e for e in G.verify_manifest(bad))
    with pytest.raises(G.RegistryError):
        G.write_manifest(bad, tmp_path / "bad.json")


def test_manifest_hash_independent_of_row_order(recipe, catalog):
    rows = [row(str(i)) for i in range(5)]
    a = batch(recipe, catalog, rows)
    b = batch(recipe, catalog, list(reversed(rows)))
    assert a["manifest_sha256"] == b["manifest_sha256"]


def test_lifecycle_edges(recipe, catalog):
    m = G.screen(batch(recipe, catalog, [row("a"), row("b")]), recipe, allow_unprotected=True)
    m2 = G.transition(m, ["a"], "accepted", "ok")
    assert m2["parent_sha256"] == m["manifest_sha256"]
    assert m["rows"][0]["state"] == "candidate"  # parent is untouched
    m3 = G.transition(m2, ["a"], "rejected", "bad")
    with pytest.raises(G.RegistryError):
        G.transition(m3, ["a"], "accepted", "undo")  # rejected is terminal
    with pytest.raises(G.RegistryError):
        G.transition(m, ["a"], "accepted", "")
    unscreened = batch(recipe, catalog, [row("c")])
    with pytest.raises(G.RegistryError):
        G.transition(unscreened, ["c"], "accepted", "no cluster")
    q = G.transition(m2, ["a"], "quarantined", "leak found")
    assert q["rows"][0]["state"] == "quarantined"


def test_screen_exact_dup_protected_and_known(recipe, catalog):
    rows = [
        row("a", text="same"),
        row("b", text="same"),
        row("c", text="x", cluster_id="near"),
        row("d", text="y", cluster_id="near"),
        row("e", text="prot"),
        row("f", text="seen"),
        row("g", text="solo"),
    ]
    m = G.screen(
        batch(recipe, catalog, rows),
        recipe,
        protected_hashes=[h("y")],
        known_hashes=[h("seen")],
    )
    st = {r["row_id"]: r["state"] for r in m["rows"]}
    assert sorted([st["a"], st["b"]]) == ["candidate", "rejected"]
    assert st["c"] == st["d"] == "quarantined"  # whole near-dup cluster
    assert st["f"] == "rejected" and st["g"] == "candidate" and st["e"] == "candidate"
    cl = {r["row_id"]: r["cluster_id"] for r in m["rows"]}
    assert cl["a"] == cl["b"] and cl["c"] == cl["d"] and cl["a"] != cl["g"]
    assert all(r["reason"] for r in m["rows"] if r["state"] in ("rejected", "quarantined"))
    assert G.verify_manifest(m) == []


def _accepted(recipe, catalog, rows):
    m = G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True)
    ids = [r["row_id"] for r in m["rows"] if r["state"] == "candidate"]
    return G.transition(m, ids, "accepted", "ok")


def test_split_is_cluster_first_and_immutable(recipe, catalog):
    rows = []
    for c in range(200):
        for k in range(3):
            rows.append(row(f"r{c}_{k}", text=f"t{c}_{k}", cluster_id=f"cl{c}"))
    m = G.assign_split(_accepted(recipe, catalog, rows), recipe, catalog)
    by_cluster: dict[str, set[str]] = {}
    for r in m["rows"]:
        by_cluster.setdefault(r["cluster_id"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_cluster.values())
    n_eval = sum(1 for v in by_cluster.values() if v == {"eval"})
    assert 0 < n_eval < 40  # eval_fraction 0.05 of 200 clusters, loosely
    assert G.check_split([m], catalog) == []
    again = G.assign_split(m, recipe, catalog)
    assert [r["split"] for r in again["rows"]] == [r["split"] for r in m["rows"]]
    # split is deterministic across rebuilds
    m_b = G.assign_split(_accepted(recipe, catalog, list(reversed(rows))), recipe, catalog)
    assert {r["row_id"]: r["split"] for r in m_b["rows"]} == {r["row_id"]: r["split"] for r in m["rows"]}


def test_split_requires_screening(recipe, catalog):
    m = batch(recipe, catalog, [row("a")])
    m["rows"][0]["state"] = "accepted"
    m = G.seal(m)
    with pytest.raises(G.RegistryError):
        G.assign_split(m, recipe, catalog)


def test_eval_only_cluster_goes_to_protected_eval(recipe, catalog):
    cat = copy.deepcopy(catalog)
    # an eval-only source that passes the other gates, to test the split rule
    ev = next(s for s in cat["sources"] if s["source_id"] == "example_eval_only")
    rows = [row("p", "example_eval_only", text="shared", cluster_id="k"), row("q", text="other", cluster_id="k")]
    m = G.screen(G.new_batch("b", recipe, cat, [G.normalise_row(r) for r in rows]), recipe, allow_unprotected=True)
    # build-time quarantine keeps eval_only rows out of acceptance; force the edge via manifest edit
    m = json.loads(json.dumps(m))
    for r in m["rows"]:
        r["state"], r["reason"] = "accepted", "test"
    m = G.assign_split(G.seal(m), recipe, cat)
    assert {r["split"] for r in m["rows"]} == {"protected_eval"}
    del ev


def test_check_split_catches_violations(recipe, catalog):
    m = G.assign_split(
        _accepted(recipe, catalog, [row(f"x{i}", text=f"t{i}", cluster_id=f"c{i}") for i in range(60)]),
        recipe,
        catalog,
    )
    bad = json.loads(json.dumps(m))
    train = [r for r in bad["rows"] if r["split"] == "train"]
    train[0]["source_id"] = "example_eval_only"
    errs = G.check_split([G.seal(bad)], catalog, protected_hashes=[train[1]["content_sha256"]])
    assert any("eval_only source in train" in e for e in errs)
    assert any("protected hash in train" in e for e in errs)
    bad = json.loads(json.dumps(m))
    a, b = bad["rows"][0], bad["rows"][1]
    b["cluster_id"], b["split"], a["split"] = a["cluster_id"], "eval", "train"
    assert any("spans" in e for e in G.check_split([G.seal(bad)], catalog))


def test_progress_never_claims_unaccepted_rows(recipe, catalog):
    plan = R.allocate(recipe, catalog)
    empty = G.progress(recipe, [], plan)
    assert empty["effective_eligible"] == 0 and empty["complete"] is False
    m = batch(recipe, catalog, [row(f"r{i}") for i in range(10)])  # candidates only
    assert G.progress(recipe, [m], plan)["effective_eligible"] == 0
    acc = _accepted(recipe, catalog, [row(f"r{i}", text=f"t{i}", tags=["tool_api"]) for i in range(10)])
    pr = G.progress(recipe, [acc], plan)
    assert pr["effective_eligible"] == 10 and pr["by_task"]["choice"]["have"] == 10
    assert pr["tagged_rows"] == {"tool_api": 10} and pr["complete"] is False


def test_select_respects_plan_and_order(recipe, catalog):
    plan = R.allocate(recipe, catalog)
    acc = _accepted(recipe, catalog, [row(f"r{i}", text=f"t{i}") for i in range(30)])
    sel = G.select(recipe, plan, [acc])
    assert sel["selected_rows"] == 30 and sel["shortfall_by_source"]["example_choice_1"] > 0
    assert sel == G.select(recipe, plan, [G.seal({**acc, "rows": list(reversed(acc["rows"]))})])


def test_intake_dir_roundtrip(recipe, catalog, tmp_path):
    d = tmp_path / "intake"
    d.mkdir()
    (d / "rows.jsonl").write_text(
        "\n".join(json.dumps({"id": i, "question": i}) for i in ("a", "b")) + "\n"
    )
    meta = [
        {"id": "a", "source": "example_choice_1", "task_type": "choice", "norm_sha256": h("a"), "tool_api": True},
        {"id": "b", "source": "example_choice_1", "task_type": "choice", "norm_sha256": h("b"), "benchmark_family": "BoolQ"},
    ]
    (d / "meta.jsonl").write_text("\n".join(map(json.dumps, meta)) + "\n")
    (d / "quarantine.jsonl").write_text(
        json.dumps({"id": "q", "source": "example_choice_1", "task_type": "choice", "reason": "pii", "norm_sha256": h("q")}) + "\n"
    )
    rows, quar = G.read_intake_dir(d)
    m = G.new_batch("i", recipe, catalog, rows, quar)
    st = {r["row_id"]: r for r in m["rows"]}
    assert st["a"]["state"] == "candidate" and st["a"]["tags"] == ["tool_api"]
    assert st["b"]["state"] == "quarantined" and "BoolQ" in st["b"]["reason"]
    assert st["q"]["reason"] == "intake:pii"
    assert "question" not in json.dumps(m)  # no row text in the manifest


def test_cli_end_to_end(recipe, tmp_path, capsys):
    rec, cat = str(RECIPE_PATH), str(CATALOG_PATH)
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(row(f"r{i}", text=f"t{i}", cluster_id=f"c{i % 20}")) for i in range(60)
        )
        + "\n"
    )
    t = tmp_path
    assert main(["build-batch", "--recipe", rec, "--catalog", cat, "--batch-id", "e2e", "--rows", str(rows), "--out", str(t / "m0.json")]) == 0
    assert main(["screen", str(t / "m0.json"), "--recipe", rec, "--out", str(t / "m1.json")]) == 1  # no protected hashes: fail closed
    assert main(["screen", str(t / "m0.json"), "--recipe", rec, "--allow-unprotected", "--out", str(t / "m1.json")]) == 0
    assert main(["transition", str(t / "m1.json"), "--to", "accepted", "--all-in-state", "candidate", "--reason", "gate ok", "--out", str(t / "m2.json")]) == 0
    assert main(["split", str(t / "m2.json"), "--recipe", rec, "--catalog", cat, "--out", str(t / "m3.json")]) == 0
    assert main(["verify", str(t / "m3.json")]) == 0
    assert main(["check-split", str(t / "m3.json"), "--catalog", cat]) == 0
    assert main(["split", str(t / "m2.json"), "--recipe", rec, "--catalog", cat, "--out", str(t / "m3.json")]) == 1  # no overwrite
    capsys.readouterr()
    assert main(["progress", "--recipe", rec, str(t / "m3.json")]) == 0
    assert '"effective_eligible": 60' in capsys.readouterr().out
    tampered = json.loads((t / "m3.json").read_text())
    tampered["rows"][0]["state"] = "rejected"
    (t / "bad.json").write_text(json.dumps(tampered))
    assert main(["verify", str(t / "bad.json")]) == 1


def test_cli_strict_shortfall(tmp_path):
    cat = R.load_json(CATALOG_PATH)
    for s in cat["sources"]:
        s["available_rows"] = 10
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cat))
    assert main(["allocate", "--recipe", str(RECIPE_PATH), "--catalog", str(p), "--strict", "--out", str(tmp_path / "o.json")]) == 2


def test_screen_fails_closed_without_protected_hashes(recipe, catalog):
    m = batch(recipe, catalog, [row("a")])
    with pytest.raises(G.RegistryError, match="protect nothing"):
        G.screen(m, recipe)
    out = G.screen(m, recipe, allow_unprotected=True)
    assert out["screening"]["unprotected"] is True


# ---- evaluation export ------------------------------------------------------


def _export_inputs(recipe, catalog, n=12):
    rows = []
    for i in range(n):
        rows.append(
            row(
                f"c{i}",
                text=f"c{i}",
                cluster_id=f"cl{i}",
                source_row_id=f"s{i}",
                tags=["tool_api"] if i < 4 else [],
            )
        )
    m = G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True)
    m = G.transition(m, [r["row_id"] for r in m["rows"]], "accepted", "ok")
    m = G.assign_split(m, recipe, catalog)
    train = [r["row_id"] for r in m["rows"] if r["split"] == "train"]
    return m, train


def test_export_eval_shape_and_audits(recipe, catalog):
    m, train = _export_inputs(recipe, catalog, 60)
    tagged = [r["row_id"] for r in m["rows"] if r["split"] == "train" and "tool_api" in r["tags"]]
    plain = [t for t in train if t not in tagged]
    assign = {t: "B1" for t in plain[:5]} | {t: "B4" for t in tagged}
    tok = {t: 10 for t in assign}
    doc = G.export_eval(
        recipe, catalog, [m], {"B1": "choice", "B4": "tool_api"}, assign, tok, {"id": "tk", "revision": "r"}
    )
    assert doc["schema"] == "krino.v3.batch_registry/1" and doc["tokenizer"] == {"id": "tk", "revision": "r"}
    b1, b4 = doc["batches"]
    assert b1["eligible_rows"] == 5 == sum(b1["rows"].values()) and b1["tokens"]["choice"] == 50
    assert b4["tool_api_rows"] == b4["eligible_rows"] == len(tagged)
    assert b1["overlap"]["other_batches"] == {"B4": 0}
    assert b1["benchmark_family_audit"] == {"checked": True, "benchmark_family_rows": 0}
    assert b1["lineage"]["rows_without_lineage"] == 0 and b1["fabricated_rows"] == 0
    assert len(b1["content_sha256"]) == 64 and b1["content_sha256"] != b4["content_sha256"]
    assert doc == G.export_eval(
        recipe, catalog, [m], {"B1": "choice", "B4": "tool_api"}, assign, tok, {"id": "tk", "revision": "r"}
    )


def test_export_eval_fails_closed(recipe, catalog):
    m, train = _export_inputs(recipe, catalog, 300)
    tk = {"id": "t", "revision": "r"}
    roles = {"B1": "choice"}
    with pytest.raises(G.RegistryError, match="no token count"):
        G.export_eval(recipe, catalog, [m], roles, {train[0]: "B1"}, {}, tk)
    ev = next(r["row_id"] for r in m["rows"] if r["split"] == "eval")
    with pytest.raises(G.RegistryError, match="train-split"):
        G.export_eval(recipe, catalog, [m], roles, {ev: "B1"}, {ev: 1}, tk)
    with pytest.raises(G.RegistryError, match="unknown batch"):
        G.export_eval(recipe, catalog, [m], roles, {train[0]: "B9"}, {train[0]: 1}, tk)
    untagged = next(t for t in train if "tool_api" not in next(r for r in m["rows"] if r["row_id"] == t)["tags"])
    with pytest.raises(G.RegistryError, match="untagged"):
        G.export_eval(recipe, catalog, [m], {"B4": "tool_api"}, {untagged: "B4"}, {untagged: 1}, tk)
    with pytest.raises(G.RegistryError, match="task"):
        G.export_eval(recipe, catalog, [m], {"B2": "noul"}, {train[0]: "B2"}, {train[0]: 1}, tk)


def test_export_eval_counts_cross_batch_overlap(recipe, catalog):
    # two rows with one content hash (a different row_id each) in two batches
    rows = [row("a", text="dup", cluster_id="k1", source_row_id="x"), row("b", text="dup", cluster_id="k2", source_row_id="y")]
    m = batch(recipe, catalog, rows)
    m = G.screen(m, recipe, allow_unprotected=True)
    # exact dup was rejected by screen, so force both accepted to model a bad registry state
    m = json.loads(json.dumps(m))
    for r in m["rows"]:
        r["state"], r["reason"], r["split"] = "accepted", "t", "train"
    m = G.seal(m)
    doc = G.export_eval(
        recipe, catalog, [m], {"B1": "choice", "B2": "choice"}, {"a": "B1", "b": "B2"}, {"a": 1, "b": 1}, {"id": "t", "revision": "r"}
    )
    assert doc["batches"][0]["overlap"]["other_batches"] == {"B2": 1}


def test_export_eval_reports_missing_lineage(recipe, catalog):
    rows = [row(f"n{i}", text=f"n{i}", cluster_id=f"q{i}") for i in range(60)]  # no source_row_id
    m = G.assign_split(
        G.transition(
            G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True),
            [f"n{i}" for i in range(60)],
            "accepted",
            "ok",
        ),
        recipe,
        catalog,
    )
    t = next(r["row_id"] for r in m["rows"] if r["split"] == "train")
    doc = G.export_eval(recipe, catalog, [m], {"B1": "choice"}, {t: "B1"}, {t: 3}, {"id": "t", "revision": "r"})
    assert doc["batches"][0]["lineage"]["rows_without_lineage"] == 1  # reported, not hidden


# ---- canonical V2 quarantine -------------------------------------------------

V2_SHA = "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"


def test_recipe_cannot_relax_v2_gate(recipe):
    bad = copy.deepcopy(recipe)
    bad["quarantined_corpora"]["leakage_gate_status"] = "PASS"
    assert any("must be FAIL" in e for e in R.validate_recipe(bad))
    bad = copy.deepcopy(recipe)
    bad["quarantined_corpora"]["corpora"][0]["status"] = "released"
    assert R.validate_recipe(bad)
    bad = copy.deepcopy(recipe)
    del bad["quarantined_corpora"]
    assert R.validate_recipe(bad)


@pytest.mark.parametrize(
    "src",
    [
        {"source_id": "canonical_v2_train"},
        {"source_id": "krino_canonical_234285"},
        {"source_id": "ok", "derived_from": ["canonical_v1"]},
        {"source_id": "ok", "corpus_lineage": [V2_SHA]},
        {"source_id": "ok", "corpus_lineage": ["768c4e53aaaa"]},
        {"source_id": "ok", "derived_from": ["Canonical V2"]},
    ],
)
def test_quarantine_gate_hits(recipe, src):
    assert R.quarantine_gate(src, recipe)


def test_quarantine_gate_no_false_positive(recipe):
    assert R.quarantine_gate({"source_id": "canonical_docs_tool_spec"}, recipe) is None
    assert R.quarantine_gate({"source_id": "api_spec_v2"}, recipe) is None


def test_v2_sources_get_no_quota_and_are_counted(recipe, catalog):
    plan = R.allocate(recipe, catalog)
    given = {sid for t in plan["tasks"].values() for sid in t["sources"]}
    assert not given & {"example_v2_derived", "example_v2_lineage"}
    assert plan["excluded_by_gate"]["quarantined_corpus"] == 3  # incl. the migration source under v3.0
    assert plan["canonical_v2_leakage_gate"] == "FAIL"


def test_v2_rows_quarantined_at_build_and_never_exported(recipe, catalog):
    m = batch(
        recipe,
        catalog,
        [row("v", "example_v2_lineage", text="v"), row("ok", text="ok"), row("rl", text="rl", corpus_lineage=["canonical_v2"])],
    )
    st = {r["row_id"]: r for r in m["rows"]}
    assert st["v"]["state"] == "quarantined" and "quarantined_corpus_gate" in st["v"]["reason"]
    assert st["rl"]["state"] == "quarantined" and st["ok"]["state"] == "candidate"
    # even a hand-forced accepted V2 row cannot be exported
    forged = json.loads(json.dumps(m))
    for r in forged["rows"]:
        if r["row_id"] == "rl":
            r.update(state="accepted", reason="forged", split="train", cluster_id="c")
    forged = G.seal(forged)
    with pytest.raises(G.RegistryError, match="quarantined corpus"):
        G.export_eval(recipe, catalog, [forged], {"B1": "choice"}, {"rl": "B1"}, {"rl": 1}, {"id": "t", "revision": "r"})


def test_exclusion_report_exact_counts(recipe, catalog):
    m = batch(
        recipe,
        catalog,
        [
            row("a"),
            row("v", "example_v2_derived", text="v"),
            row("b", "example_arc_like", text="b"),
            row("d1", text="dup"),
            row("d2", text="dup"),
        ],
    )
    m = G.screen(m, recipe, allow_unprotected=True)
    rep = G.exclusion_report([m], recipe)
    assert rep["rows_total"] == 5 and rep["canonical_v2_leakage_gate"] == "FAIL"
    assert rep["excluded_by_gate"] == {"benchmark_gate": 1, "exact_duplicate": 1, "quarantined_corpus_gate": 1}
    assert rep["rows_without_lineage"] == 5 and rep["unprotected_screens"] == ["b0"]
    assert sum(rep["by_state"].values()) == 5
    assert G.exclusion_report([], recipe)["rows_total"] == 0


def test_export_has_quarantine_audit_and_rejects_v2_family(recipe, catalog):
    m, train = _export_inputs(recipe, catalog, 60)
    t = train[0]
    tk = {"id": "t", "revision": "r"}
    doc = G.export_eval(recipe, catalog, [m], {"B1": "choice"}, {t: "B1"}, {t: 1}, tk)
    assert doc["batches"][0]["quarantine_audit"] == {"checked": True, "canonical_v2_rows": 0, "v2_migrated_rows": 0}
    cat = copy.deepcopy(catalog)
    next(s for s in cat["sources"] if s["source_id"] == "example_choice_1")["source_family"] = "dev_800"
    with pytest.raises(G.RegistryError, match="quarantined corpus"):
        G.export_eval(recipe, cat, [m], {"B1": "choice"}, {t: "B1"}, {t: 1}, tk)


# ---- V2 root-cause regressions (seeded from the Canonical V2 leakage audit) ---

RECIPE31 = ROOT / "data/v3/recipe.v3.1.json"
SCREENS = list(R.MIGRATION_SCREENS)


@pytest.fixture
def recipe31():
    return R.load_recipe(RECIPE31)


def _mig(v2_id, ok=True, drop=None, fail=None, sha=V2_SHA, legacy="train"):
    screens = {n: {"passed": True, "evidence_sha256": h(n)} for n in SCREENS}
    if drop:
        del screens[drop]
    if fail:
        screens[fail]["passed"] = False
    return {"v2_id": v2_id, "v2_corpus_sha256": sha, "v2_row_sha256": h(v2_id), "legacy_split": legacy, "screens": screens}


def _acc31(recipe31, catalog, rows):
    m = G.screen(batch(recipe31, catalog, rows), recipe31, allow_unprotected=True)
    ids = [r["row_id"] for r in m["rows"] if r["state"] == "candidate"]
    return G.transition(m, ids, "accepted", "ok") if ids else m


def test_root1_split_is_global_across_batches(recipe, catalog):
    # V2 failure: the same state sat in two families on opposite sides. Same content
    # in two batches, each with a different local cluster, must get the same split.
    n = 400
    a = G.assign_split(_accepted(recipe, catalog, [row(f"a{i}", text=f"t{i}", cluster_id=f"x{i}") for i in range(n)]), recipe, catalog)
    b_rows = [row(f"b{i}", text=f"t{i}", cluster_id=f"y{i}") for i in range(n)]
    plain = G.assign_split(_accepted(recipe, catalog, b_rows), recipe, catalog)
    sa = {r["content_sha256"]: r["split"] for r in a["rows"]}
    assert all(sa[r["content_sha256"]] == r["split"] for r in plain["rows"])  # content-keyed
    assert {"train", "eval"} <= set(sa.values())
    # inherit across batches even when the cluster mixes new and known content
    mixed = _accepted(recipe, catalog, [row("m1", text="t0", cluster_id="z"), row("m2", text="brand-new", cluster_id="z")])
    out = G.assign_split(mixed, recipe, catalog, known=[a])
    assert {r["split"] for r in out["rows"]} == {sa[h("t0")]}


def test_root1_legacy_split_is_not_used(recipe31, catalog):
    rows = [row(f"v{i}", "example_v2mig_ops", text=f"v{i}", cluster_id=f"c{i}", migration=_mig(f"old{i}", legacy="test")) for i in range(300)]
    m = G.assign_split(_acc31(recipe31, catalog, rows), recipe31, catalog)
    assert {r["split"] for r in m["rows"]} == {"train", "eval"}  # placed by cluster hash
    assert all(r["migration"]["legacy_split"] == "test" for r in m["rows"])  # kept for audit only


def test_root2_benchmark_test_and_validation_families_excluded(recipe):
    by = {"x": {"source_id": "x"}}
    for sid in ("squad_validation", "glue_stsb_test", "beir-eval", "hellaswag.val", "bfcl_v3", "mmlu_dev"):
        src = {**copy.deepcopy(R.load_json(CATALOG_PATH)["sources"][0]), "source_id": sid}
        assert R.benchmark_gate(src, recipe, {sid: src}), sid


def test_root3_unadjudicated_shingle_overlap_is_quarantined_with_cluster(recipe, catalog):
    rows = [row("a", text="a", cluster_id="k"), row("b", text="b", cluster_id="k"), row("c", text="c"), row("d", text="d")]
    flags = [{"row_id": "a", "ref": "jevbench:17", "score": 3}, {"row_id": "c", "ref": "jevbench:9", "score": 3}]
    adj = [{"row_id": "c", "ref": "jevbench:9", "verdict": "cleared", "evidence": "differs in entity set", "adjudicator": "op"}]
    m = G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True, overlap_flags=flags, adjudications=adj)
    st = {r["row_id"]: (r["state"], r.get("reason")) for r in m["rows"]}
    assert st["a"] == ("quarantined", "unadjudicated_overlap_flag") and st["b"][0] == "quarantined"
    assert st["c"][0] == "candidate" and st["d"][0] == "candidate"
    assert m["screening"]["overlap_cleared"] == 1 and m["screening"]["overlap_flag_count"] == 2
    adj2 = [{"row_id": "a", "ref": "jevbench:17", "verdict": "overlap", "evidence": "x", "adjudicator": "op"}]
    m2 = G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True, overlap_flags=flags[:1], adjudications=adj2)
    assert {r["row_id"]: r["reason"] for r in m2["rows"] if r["state"] == "quarantined"}["a"] == "adjudicated_overlap"
    with pytest.raises(G.RegistryError):  # cleared without evidence is refused
        G.screen(batch(recipe, catalog, rows), recipe, allow_unprotected=True, overlap_flags=flags, adjudications=[{"row_id": "c", "ref": "jevbench:9", "verdict": "cleared"}])


def test_root4_stsb_sentinel_rows_excluded(recipe, catalog):
    rows = [
        row("s1", "example_score_1", "score", text="s1", label_sentinel=True),
        row("s2", "example_score_1", "score", text="s2", label_status="sentinel"),
        row("s3", "example_score_1", "score", text="s3", label_status="verified"),
    ]
    m = batch(recipe, catalog, rows)
    st = {r["row_id"]: r["state"] for r in m["rows"]}
    assert st == {"s1": "quarantined", "s2": "quarantined", "s3": "candidate"}
    assert {r["reason"] for r in m["rows"] if r["state"] == "quarantined"} == {"label_sentinel"}


def test_root5_ci_gate_fail_closed(recipe, catalog):
    assert G.ci_gate(recipe, catalog, []) == ["no manifests given (fail closed)"]
    rows = [row(f"r{i}", text=f"t{i}", cluster_id=f"c{i}") for i in range(80)]
    unprot = G.assign_split(_accepted(recipe, catalog, rows), recipe, catalog)
    assert any("no protected hashes" in e for e in G.ci_gate(recipe, catalog, [unprot]))
    m = G.screen(batch(recipe, catalog, rows), recipe, protected_hashes=[h("never-matches")])
    m = G.assign_split(G.transition(m, [r["row_id"] for r in m["rows"] if r["state"] == "candidate"], "accepted", "ok"), recipe, catalog)
    assert G.ci_gate(recipe, catalog, [m], [h("never-matches")]) == []
    # exact duplicate across two manifests fails even on the same split
    other = G.new_batch("b1", recipe, catalog, [G.normalise_row(row("dup", text="t3", cluster_id="zz"))])
    other = G.screen(other, recipe, protected_hashes=[h("never-matches")])
    other = G.assign_split(G.transition(other, ["dup"], "accepted", "ok"), recipe, catalog)
    assert any("exact duplicate" in e for e in G.ci_gate(recipe, catalog, [m, other]))
    # tamper and recipe drift
    bad = json.loads(json.dumps(m))
    bad["rows"][0]["tags"] = ["x"]
    assert any("manifest_sha256" in e for e in G.ci_gate(recipe, catalog, [bad]))
    assert any("different recipe" in e for e in G.ci_gate(copy.deepcopy({**recipe, "version": "vX"}), catalog, [m]))


def test_root5_ci_gate_catches_forced_accepts(recipe, catalog):
    m = G.screen(batch(recipe, catalog, [row("a", text="a", cluster_id="c"), row("b", "example_arc_like", text="b", cluster_id="d")]), recipe, protected_hashes=[h("z")])
    forced = json.loads(json.dumps(m))
    for r in forced["rows"]:
        r.update(state="accepted", reason="forced", split="train", label_sentinel=r["row_id"] == "a")
    errs = G.ci_gate(recipe, catalog, [G.seal(forced)], [h("z")])
    assert any("benchmark gate" in e for e in errs) and any("sentinel" in e for e in errs)


def test_migration_default_deny_under_v30(recipe, catalog):
    rows = [row("v", "example_v2mig_ops", text="v", migration=_mig("old"))]
    m = batch(recipe, catalog, rows)
    assert m["rows"][0]["state"] == "quarantined" and "quarantined_corpus_gate" in m["rows"][0]["reason"]


@pytest.mark.parametrize(
    "mig,reason",
    [
        (None, "migration_record_missing"),
        (_mig("o", sha="0" * 64), "migration_v2_corpus_sha_not_pinned"),
        (_mig("o", drop="near_dup"), "migration_screen_missing:near_dup"),
        (_mig("o", fail="protected_refs"), "migration_screen_failed:protected_refs"),
        (_mig("o", fail="sentinel_labels"), "migration_screen_failed:sentinel_labels"),
    ],
)
def test_migration_requires_complete_row_record(recipe31, catalog, mig, reason):
    r = row("v", "example_v2mig_ops", text="v")
    if mig:
        r["migration"] = mig
    m = batch(recipe31, catalog, [r])
    assert m["rows"][0]["state"] == "quarantined" and m["rows"][0]["reason"] == f"migration_gate:{reason}"


def test_migration_record_on_non_migration_source_refused(recipe31, catalog):
    m = batch(recipe31, catalog, [row("x", text="x", migration=_mig("o"))])
    assert m["rows"][0]["reason"] == "migration_gate:migration_record_on_non_migration_source"


def test_migration_ledger_report_and_export(recipe31, catalog):
    rows = [row(f"v{i}", "example_v2mig_ops", text=f"v{i}", cluster_id=f"c{i}", migration=_mig(f"old{i}")) for i in range(40)]
    rows += [row("bad", "example_v2mig_ops", text="bad", migration=_mig("oldbad", fail="near_dup"))]
    m = G.screen(batch(recipe31, catalog, rows), recipe31, protected_hashes=[h("z")])
    m = G.assign_split(G.transition(m, [r["row_id"] for r in m["rows"] if r["state"] == "candidate"], "accepted", "ok"), recipe31, catalog)
    led = G.migration_ledger([m])
    assert led["row_count"] == 41 and led["counts_by_task"]["choice"]["accepted"] == 40 and led["counts_by_task"]["choice"]["quarantined"] == 1
    x = next(r for r in led["rows"] if r["v3_id"] == "bad")
    assert x["v2_id"] == "oldbad" and x["reason"] == "migration_gate:migration_screen_failed:near_dup"
    assert led == G.migration_ledger([m]) and len(led["ledger_sha256"]) == 64
    rep = G.exclusion_report([m], recipe31)
    assert rep["excluded_by_reason_and_task"]["choice"]["migration_gate:migration_screen_failed:near_dup"] == 1
    assert rep["v2_migration_rows_by_state"]["accepted"] == 40 and rep["canonical_v2_leakage_gate"] == "FAIL"
    assert G.ci_gate(recipe31, catalog, [m], [h("z")]) == []
    forged = json.loads(json.dumps(m))
    next(r for r in forged["rows"] if r["state"] == "accepted")["migration"]["screens"]["near_dup"]["passed"] = False
    assert any("migration gate" in e for e in G.ci_gate(recipe31, catalog, [G.seal(forged)], [h("z")]))
    # export: V2 lineage allowed only with a record, and the audit counts them apart
    tr = [r["row_id"] for r in m["rows"] if r.get("split") == "train"][:3]
    doc = G.export_eval(recipe31, catalog, [m], {"B1": "choice"}, {t: "B1" for t in tr}, {t: 5 for t in tr}, {"id": "t", "revision": "r"})
    assert doc["batches"][0]["quarantine_audit"] == {"checked": True, "canonical_v2_rows": 0, "v2_migrated_rows": 3}
    with pytest.raises(G.RegistryError):  # the v3.0 recipe still refuses V2-derived rows
        G.export_eval(recipe31 | {"quarantined_corpora": R.load_recipe(RECIPE_PATH)["quarantined_corpora"]}, catalog, [m], {"B1": "choice"}, {tr[0]: "B1"}, {tr[0]: 1}, {"id": "t", "revision": "r"})


def test_leakage_rows_export(recipe, catalog):
    m = G.assign_split(_accepted(recipe, catalog, [row(f"r{i}", text=f"t{i}", cluster_id=f"c{i}") for i in range(30)]), recipe, catalog)
    texts = {r["row_id"]: {"text": f"txt {r['row_id']}", "label": "A", "origin_split": "train"} for r in m["rows"]}
    out = G.leakage_rows(catalog, [m], texts, {r["row_id"]: "B1" for r in m["rows"] if r["split"] == "train"})
    assert len(out) == 30 and {x["schema"] for x in out} == {"krino.v3.leakage_rows/1"}
    assert all(("batch" in x) == (x["pool"] == "train") for x in out)
    assert {x["pool"] for x in out} <= {"train", "eval"}
    by = {r["row_id"]: r["content_sha256"] for r in m["rows"]}
    assert all(x["item_sha256"] == by[x["row_id"]] and "state_sha256" not in x for x in out)
    texts["r1"]["state_sha256"] = "ab" * 32
    assert next(x for x in G.leakage_rows(catalog, [m], texts) if x["row_id"] == "r1")["state_sha256"] == "ab" * 32
    texts.pop("r0")
    with pytest.raises(G.RegistryError, match="no text"):
        G.leakage_rows(catalog, [m], texts)


def test_batch_content_sha256_serialisation(recipe, catalog):
    rows = [{"row_id": "b", "content_sha256": "2" * 64}, {"row_id": "a", "content_sha256": "1" * 64}]
    pairs = [["a", "1" * 64], ["b", "2" * 64]]
    want = hashlib.sha256(json.dumps(pairs, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    assert G.batch_content_sha256(rows) == want


def test_v32_denylist_covers_v2_pilot_leaks():
    r = R.load_recipe(ROOT / "data/v3/recipe.v3.2.json")
    for sid in ("mednli", "2wiki_long_choice", "typed_decisions", "contractnli", "codesearchnet", "musique-long"):
        src = {**R.load_json(CATALOG_PATH)["sources"][0], "source_id": sid}
        assert R.benchmark_gate(src, r, {sid: src}), sid
    assert R.quarantine_gate({"source_id": "x", "derived_from": ["canonical_v2"]}, r)  # still quarantined


def test_v33_denylist_covers_every_seed_in_the_evidence_map():
    """The S2R3 tiering error: DROP and QuALITY seeded domains passed as unseeded because the list lacked them."""
    ev = R.load_json(ROOT / "data/v3/evidence/license_evidence.v2_salvage.json")
    seeds = set(ev["verdicts"]["seeded_synthetic_domains"]["domain_to_seed"].values())
    r33 = R.load_recipe(ROOT / "data/v3/recipe.v3.3.json")
    r32 = R.load_recipe(ROOT / "data/v3/recipe.v3.2.json")
    deny33 = {R._norm_family(x) for x in r33["benchmark_exclusion"]["denylist_families"]}
    deny32 = {R._norm_family(x) for x in r32["benchmark_exclusion"]["denylist_families"]}
    assert [s for s in seeds if not R._hits_denylist(s, deny33)] == []
    assert sorted(s for s in seeds if not R._hits_denylist(s, deny32)) == ["drop", "quality"]  # the gap v3.3 closes


def test_license_evidence_file_is_complete():
    ev = R.load_json(ROOT / "data/v3/evidence/license_evidence.v2_salvage.json")
    v = ev["verdicts"]
    assert v["project_generated_domains"]["verdict"] == "restrictive"
    assert all(e["page_sha256"] and e["quote"] for e in v["project_generated_domains"]["evidence"])
    assert "benchmark:official" in v["typed_decisions"]["evidence"][0]["tags"]
    assert set(v["seeded_synthetic_domains"]["domain_to_seed"]) == {
        "medical_triage", "legal_judgment", "code_review", "financial_analysis", "scientific_reasoning",
        "content_analysis", "academic_reasoning", "commonsense_decision", "logical_inference",
        "adversarial_inference", "passage_decision", "long_document", "multi_hop_reasoning", "numerical_reasoning",
    }


def test_source_with_several_task_types(recipe, catalog):
    cat = copy.deepcopy(catalog)
    src = next(s for s in cat["sources"] if s["source_id"] == "example_choice_1")
    del src["task_type"]
    src["task_types"] = ["choice", "noul"]
    assert R.validate_catalog(cat, recipe) == []
    plan = R.allocate(recipe, cat)
    assert "example_choice_1" in plan["tasks"]["choice"]["sources"] and "example_choice_1" in plan["tasks"]["noul"]["sources"]
    m = batch(recipe, cat, [row("a", "example_choice_1", "noul", text="a")])
    assert m["rows"][0]["state"] == "candidate"
    with pytest.raises(G.RegistryError):
        batch(recipe, cat, [row("b", "example_choice_1", "score", text="b")])
    bad = copy.deepcopy(cat)
    next(s for s in bad["sources"] if s["source_id"] == "example_choice_1")["task_type"] = "choice"
    assert R.validate_catalog(bad, recipe)


def test_intake_quarantine_without_content_hash(recipe, catalog, tmp_path):
    d = tmp_path / "i"
    d.mkdir()
    (d / "rows.jsonl").write_text("")
    (d / "meta.jsonl").write_text("")
    (d / "quarantine.jsonl").write_text(
        "\n".join(
            json.dumps({"id": i, "norm_sha256": "", "reason": "heldout_protected", "source": "stsb", "task_type": "score"})
            for i in ("q1", "q2")
        )
        + "\n"
    )
    rows, quar = G.read_intake_dir(d)
    m = G.new_batch("q", recipe, catalog, rows, quar)  # source stsb is not in the catalog: fine for quarantined rows
    assert [r["state"] for r in m["rows"]] == ["quarantined", "quarantined"]
    assert m["rows"][0]["content_sha256"] != m["rows"][1]["content_sha256"]
    assert all(r["content_unhashed"] for r in m["rows"])


def _load_fix5():
    import importlib.util, pathlib
    p = pathlib.Path(__file__).resolve().parent.parent / "data/v3/evidence/forensics/fix_strict5_eval_overlap.py"
    spec = importlib.util.spec_from_file_location("fix5", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fix_strict5_moves_clusters_that_overlap_eval(tmp_path):
    import hashlib, json
    fix5 = _load_fix5()
    base = "the supply officer must allocate scarce medical stock across three remote clinics this week"
    near = base + " today"          # Jaccard well above 0.7, not identical
    other = "a completely different question about route planning for a delivery drone fleet in winter"
    rows = [("a1", "g1", "c1", base), ("a2", "g1", "c1", other + " one"),   # a1 identical to eval, a2 is a cluster mate
            ("b1", "g2", "c2", near),                                       # near-duplicate of eval
            ("k1", "g3", "c3", other)]                                      # clean
    sd = tmp_path / "staged"; sd.mkdir()
    with open(sd / "rows.jsonl", "w") as r, open(sd / "meta.jsonl", "w") as m, open(sd / "TEXT.jsonl", "w") as t:
        for i, g, c, s in rows:
            r.write(json.dumps({"id": i, "group": g, "state": s}) + "\n")
            m.write(json.dumps({"id": i, "cluster_id": c}) + "\n")
            t.write(json.dumps({"row_id": i, "text": s}) + "\n")
    ev = tmp_path / "eval.jsonl"
    ev.write_text(json.dumps({"old_id": "e1", "group": "ge", "state": base}) + "\n"
                  + json.dumps({"old_id": "e2", "group": "ge", "state": base + " now"}) + "\n")
    sha = hashlib.sha256(ev.read_bytes()).hexdigest()
    out = tmp_path / "out"
    assert fix5.main(str(sd), str(ev), sha, str(out)) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["counts"]["state_pairs_before"] >= 2 and man["counts"]["exact_before"] == 1
    assert man["counts"]["state_pairs_after"] == 0 and man["counts"]["kept"] == 1
    assert {json.loads(l)["id"] for l in (out / "quarantined_eval_overlap.jsonl").read_text().splitlines()} == {"a1", "a2", "b1"}
    assert hashlib.sha256(ev.read_bytes()).hexdigest() == sha          # eval untouched
    with pytest.raises(Exception):                                      # never overwrite an output
        fix5.main(str(sd), str(ev), sha, str(out))
    with pytest.raises(AssertionError):                                 # pinned eval hash is enforced
        fix5.main(str(sd), str(ev), "0" * 64, str(tmp_path / "out2"))
