import json

from data.v3 import integrate as I


def row(i, state, label=True, src="v3gen"):
    return {"id": i, "source": src, "state": state, "group": i, "provenance": "program_gold",
            "question": {"type": "noul", "instructions": "Does the statement hold for this state?"}, "label": label}


LONG = ("The package alpha-tools version 1.2.3 from the extra repository parses configuration files for many build systems "
        "and needs half a mebibyte to download and two mebibytes on disk with three runtime dependencies under the MIT license.")


def w(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_new_row_that_duplicates_any_v2_row_is_rejected_and_split_is_global(tmp_path):
    corpus = w(tmp_path / "v2.jsonl", [row("v2-1", LONG, src="synthetic")])
    fresh_state = "Zone Europe/Oslo observes daylight saving time between the last Sunday of March and the last Sunday of October every year."
    staged = w(tmp_path / "s.jsonl", [row("n1", LONG), row("n2", fresh_state), row("n3", fresh_state)])
    res = I.integrate(None, [("stage", staged)], corpus, {}, "seed", 0.5)
    assert [r["id"] for r in res["accepted"]] == ["n2"]
    reasons = {r["id"]: r["reason"] for r in res["rejected"]}
    assert reasons["n1"] == "exact_duplicate" and reasons["n3"] == "exact_duplicate"
    assert res["accepted"][0]["split"] in ("train", "eval") and res["accepted"][0]["cluster_id"].startswith("g:")


def test_duplicate_ids_are_rejected(tmp_path):
    corpus = w(tmp_path / "v2.jsonl", [row("v2-1", LONG, src="synthetic")])
    a = w(tmp_path / "a.jsonl", [row("n1", "State one is about the Oslo time zone and its offset from UTC in winter months only.")])
    b = w(tmp_path / "b.jsonl", [row("n1", "State two is about unicode block names for the Cyrillic supplement range of code points.")])
    res = I.integrate(None, [("a", a), ("b", b)], corpus, {}, "s", 0.5)
    assert len(res["accepted"]) == 1 and res["rejected"][0]["reason"] == "duplicate_id"


def test_same_state_siblings_share_one_cluster_and_split(tmp_path):
    corpus = w(tmp_path / "v2.jsonl", [row("v2-1", LONG, src="synthetic")])
    shared = "Zone Africa/Lagos has a fixed offset of plus one hour from UTC all year and never observes daylight saving time."
    rows = []
    for i in range(40):
        a = row(f"a{i}", shared + f" Variant {i} of the shared state text for this sibling test row.")
        b = dict(row(f"b{i}", a["state"], label=False), group=f"other{i}")
        b["question"] = {"type": "noul", "instructions": "Is the offset constant throughout the whole year for this zone?"}
        rows += [a, b]
    staged = w(tmp_path / "s.jsonl", rows)
    res = I.integrate(None, [("stage", staged)], corpus, {}, "seed", 0.5)
    by = {}
    for r in res["accepted"]:
        by.setdefault(r["state"], set()).add((r["cluster_id"], r["split"]))
    assert len(res["accepted"]) == 80 and res["clusters_merged_by_state"] > 0
    assert all(len(v) == 1 for v in by.values())  # one cluster and one split per state
