"""Row contract and training-plan tests (torch-free)."""

import hashlib
import json

import pytest

from model.evaluation import position_bias_data as pbd
from model.scripts import position_bias_train as tr


def _rows(n=40, base=4):
    return [
        {"id": f"r{i}", "state": f"s{i}", "instr": "pick", "gold": i % base,
         "texts": [f"opt{i}-{j}" for j in range(base)]}
        for i in range(n)
    ]


def _write(tmp_path, rows, **manifest):
    raw = "\n".join(json.dumps(r) for r in rows).encode()
    rp, mp = tmp_path / "rows.jsonl", tmp_path / "manifest.json"
    rp.write_bytes(raw)
    m = {"rows_sha256": hashlib.sha256(raw).hexdigest(), "leakage_gate": "PASS", **manifest}
    mp.write_text(json.dumps(m))
    return rp, mp


def _report(**over):
    rep = {"schema": "krino.v3.leakage_gate/1", "result": "PASS",
           "checks": {c: {"status": "pass"} for c in pbd.REQUIRED_CHECKS},
           "binding": {"train_file_sha256": "T", "dev_file_sha256": "D", "protected_item_hashes_sha256": "P"}}
    rep.update(over)
    return rep


def _install_verifier(monkeypatch, fn):
    import sys
    import types

    mod = types.ModuleType("model.evaluation.v3_batch.leakage_gate")
    mod.verify_report = fn
    monkeypatch.setitem(sys.modules, "model.evaluation.v3_batch", types.ModuleType("model.evaluation.v3_batch"))
    monkeypatch.setitem(sys.modules, "model.evaluation.v3_batch.leakage_gate", mod)


def test_pass_manifest_loads(tmp_path, monkeypatch):
    _install_verifier(monkeypatch, lambda rep, exp=None: [])
    rp, mp = _write(tmp_path, _rows(), leakage_report=_report(), train_sha256="T", dev_sha256="D")
    out = pbd.load_rows(rp, mp)
    assert len(out["rows"]) == 40 and out["smoke"] is False


def test_bare_pass_string_refused(tmp_path):
    rp, mp = _write(tmp_path, _rows())
    with pytest.raises(pbd.RowsRefused, match="leakage_report"):
        pbd.load_rows(rp, mp)


def test_failed_check_or_missing_verifier_refused(tmp_path, monkeypatch):
    bad = _report()
    bad["checks"]["near_duplicate"] = {"status": "fail"}
    rp, mp = _write(tmp_path, _rows(), leakage_report=bad)
    with pytest.raises(pbd.RowsRefused, match="near_duplicate"):
        pbd.load_rows(rp, mp)
    import sys
    rp, mp = _write(tmp_path, _rows(), leakage_report=_report(), train_sha256="T", dev_sha256="D")
    monkeypatch.setitem(sys.modules, "model.evaluation.v3_batch.leakage_gate", None)
    with pytest.raises(pbd.RowsRefused, match="verifier"):
        pbd.load_rows(rp, mp)  # verifier module not importable here: fail closed


def test_verifier_problem_list_is_enforced(tmp_path, monkeypatch):
    """verify_report returns problems rather than raising: a non-empty list must refuse."""
    _install_verifier(monkeypatch, lambda rep, exp=None: ["report_sha256 does not match"])
    rp, mp = _write(tmp_path, _rows(), leakage_report=_report(), train_sha256="T", dev_sha256="D")
    with pytest.raises(pbd.RowsRefused, match="does not verify"):
        pbd.load_rows(rp, mp)


def test_file_binding_is_passed_to_the_verifier(tmp_path, monkeypatch):
    seen = {}

    def spy(rep, exp=None):
        seen["exp"] = exp
        return []

    _install_verifier(monkeypatch, spy)
    rp, mp = _write(tmp_path, _rows(), leakage_report=_report(), train_sha256="T", dev_sha256="D")
    pbd.load_rows(rp, mp)
    assert seen["exp"] == {"train_file_sha256": "T", "dev_file_sha256": "D"}
    rp, mp = _write(tmp_path, _rows(), leakage_report=_report())  # manifest lacks file hashes
    with pytest.raises(pbd.RowsRefused, match="train_sha256"):
        pbd.load_rows(rp, mp)


def test_digest_mismatch_refused(tmp_path):
    rp, mp = _write(tmp_path, _rows())
    rp.write_bytes(rp.read_bytes() + b"\n")
    with pytest.raises(pbd.RowsRefused, match="rows_sha256"):
        pbd.load_rows(rp, mp)


def test_non_pass_needs_smoke(tmp_path):
    rp, mp = _write(tmp_path, _rows(), leakage_gate="UNKNOWN")
    with pytest.raises(pbd.RowsRefused, match="PASS"):
        pbd.load_rows(rp, mp)
    assert pbd.load_rows(rp, mp, smoke=True)["smoke"] is True


def test_v2_refused_even_in_smoke(tmp_path):
    for extra in ({"v2_derived": True}, {"source": "canonical_v2"}):
        rp, mp = _write(tmp_path, _rows(), **extra)
        with pytest.raises(pbd.RowsRefused):
            pbd.load_rows(rp, mp, smoke=True)
    rows = _rows()
    rows[3]["corpus"] = "canonical_v2"
    rp, mp = _write(tmp_path, rows)
    with pytest.raises(pbd.RowsRefused, match="quarantined"):
        pbd.load_rows(rp, mp, smoke=True)


def test_quarantined_path_refused(tmp_path):
    d = tmp_path / "dev_800"
    d.mkdir()
    rp, mp = _write(d, _rows())
    with pytest.raises(pbd.RowsRefused, match="quarantined"):
        pbd.load_rows(rp, mp)


def test_split_is_deterministic_and_disjoint():
    rows = _rows(300)
    a, b = pbd.split_rows(rows), pbd.split_rows(rows)
    assert a == b
    ids = [set(r["id"] for r in a[s]) for s in a]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert 0.6 < len(a["train"]) / 300 < 0.8 and a["test"]


def test_plan_same_for_every_arm_and_balanced():
    rows = _rows(60)
    p1 = tr.make_plan(rows, 40, 4, (8, 16), 7)
    p2 = tr.make_plan(rows, 40, 4, (8, 16), 7)
    assert tr.plan_digest(p1) == tr.plan_digest(p2)
    assert tr.plan_digest(p1) != tr.plan_digest(tr.make_plan(rows, 40, 4, (8, 16), 8))
    for it in p1:
        k = it["k"]
        assert len(set(it["texts"])) == k
        for o in it["orders"]:
            assert sorted(o) == list(range(k))
    # gold slot of the first order is spread over many slots, not concentrated
    slots = [it["orders"][0].index(it["gold"]) for it in p1 if it["k"] == 8]
    assert len(set(slots)) >= 5


def test_plan_orders_remap_gold_slot():
    it = tr.make_plan(_rows(30), 4, 1, (8,), 1)[0]
    assert it["orders"][0].index(it["gold"]) in range(8)


def test_dev_origin_rows_never_train_and_clusters_stay_together():
    rows = _rows(200)
    for i, r in enumerate(rows):
        r["cluster"] = f"c{i // 4}"
        if i % 10 == 0:
            r["origin_split"] = "dev"
    parts = pbd.split_rows(rows)
    assert all(r.get("origin_split") != "dev" for r in parts["train"] + parts["val"])
    assert all(r["id"] in {x["id"] for x in parts["test"]} for r in rows if r.get("origin_split") == "dev")
    where = {}
    for name, rs in parts.items():
        for r in rs:
            if r.get("origin_split") != "dev":
                where.setdefault(r["cluster"], set()).add(name)
    assert all(len(v) == 1 for v in where.values())


def test_natural_k_uses_each_rows_own_candidate_count():
    rows = _rows(20, base=4)
    plan = tr.make_plan(rows, 3, 2, (32,), 5, natural_k=True)
    assert {it["k"] for it in plan} == {4}
    assert all(len(it["texts"]) == 4 for it in plan)
    # The same seed still selects the same base row ids; only K changes.
    fixed = tr.make_plan(rows, 3, 2, (32,), 5)
    assert [it["id"] for it in plan] == [it["id"] for it in fixed]
    with pytest.raises(ValueError, match="k=32"):
        tr.make_plan(_rows(20, base=40), 1, 1, (32,), 0)
