from collections import Counter
from data.v3 import gen_stage as g


def test_routing_excludes_disabled_and_poor_and_caps():
    w = g.routing_weights()
    for task, ws in w.items():
        assert "inkling" not in ws and "muse-spark-open" not in ws
        assert abs(sum(ws.values()) - 1) < 1e-3 and max(ws.values()) <= g.CAP + 1e-6
    assert "nemochonk-nano" not in w["choice"]


def _acc(i, gold_key, task="choice"):
    opts = {"a": "w", "b": "xx", "c": "yyy", "d": "zz"}
    p = {"prompt_id": f"choice:p{i}", "task": task, "domain": "pkg", "state": "s", "generator": "ergo", "solver": "inkling-2-small", "difficulty": "easy"}
    return {"prompt": p, "verdict": {"question": f"q{i}", "options": opts, "answer": gold_key, "gold": 0}, "repaired": False}


def test_choice_gold_position_balanced_and_gold_text_preserved():
    rows = g.to_rows([_acc(i, "abcd"[i % 4]) for i in range(40)])
    pos = Counter(r["label"] for r in rows)
    assert set(pos) == set("abcd") and max(pos.values()) - min(pos.values()) <= 1
    for r in rows:
        assert sorted(r["question"]["criteria"].values()) == ["w", "xx", "yyy", "zz"]
        assert r["id"].startswith("v3gen-choice-pkg-")


def test_score_levels_cover_unit_interval():
    c = g.level_criteria(5)
    assert c[0] == "0% to under 20%" and c[-1] == "80% or more" and len(c) == 5
    assert len(g.level_criteria(6)) == 6
