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


def test_dedup_against_corpora_rejects_exact_and_near_duplicates(tmp_path):
    import json
    from data.v3 import gen_stage as G
    base = ("Package alpha-tools, version 1.2.3-1, from extra: Parses configuration files for several build systems. "
            "It needs 0.5 MiB to download and 2.1 MiB on disk; 3 runtime dependencies; licensed MIT.")
    old = {"id": "v2-1", "state": base, "question": {"type": "noul", "instructions": "Is the package licensed MIT?"}, "label": True}
    f = tmp_path / "v2.jsonl"
    f.write_text(json.dumps(old) + "\n")
    same = dict(old, id="n1")
    fresh = {"id": "n2", "state": "Zone Europe/Oslo has offset +01:00 and observes daylight saving in summer months only for this test.",
             "question": {"type": "noul", "instructions": "Does the zone observe daylight saving?"}, "label": True}
    kept, rej, info = G.dedup_against_corpora([same, fresh], [f], log=lambda *_: None)
    assert [r["id"] for r in kept] == ["n2"]
    assert rej[0]["reason"].startswith("corpus_") and rej[0]["matches"] == "v2-1"
    assert info["corpus_rows"] == 1
