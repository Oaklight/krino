"""Tests for the independent leakage check and clean-eval whitelist (research/74)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.check_v2_leakage_gate import run_gate  # noqa: E402
from scripts.leakage_independent_check import (  # noqa: E402
    CheckError, build_whitelist, gate_flagged_ids, run_check, whitelist_restrict)
from test_v2_leakage_gate import (  # noqa: E402
    LONG_NEAR, LONG_TRAIN, base_fixture, make_question, write_jsonl)

# a word-level near duplicate: one word of twenty changed (word-4gram Jaccard well above 0.5)
WORD_NEAR = LONG_TRAIN.replace("tango", "tangx")
# a paraphrase the char-5 gate also catches is not required; this one only changes one word


def _add_dev(fx, rows):
    write_jsonl(fx["dev"], rows)


def _dev(i, state, **kw):
    return {"id": f"dev-{i}", "state": state, "question": make_question("noul"),
            "label": True, "source": "dev", "split": "test", **kw}


def test_clean_fixture_has_zero_flags(tmp_path):
    fx = base_fixture(tmp_path)
    res = run_check(fx["config"])
    assert all(s["flagged_rows"] == 0 for s in res["sets"].values()), res["sets"]


def test_independent_exact_catches_reformatted_identical_item(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [{"id": "dev-r", "source": "dev", "split": "test",
                   "state": "  ALPHA, bravo—charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango!  ",
                   "question": make_question("choice", {"b": "BETA", "a": " alpha "}), "label": "a"}])
    res = run_check(fx["config"])
    per = res["sets"]["dev_800"]["per_train"]["plan_a20k"]["exact"]
    assert per["identical"]["ids"] == ["dev-r"] and per["state"]["ids"] == ["dev-r"]


def test_independent_exact_label_conflict(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [{"id": "dev-c", "state": LONG_TRAIN, "source": "dev", "split": "test",
                   "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "b"}])
    per = run_check(fx["config"])["sets"]["dev_800"]["per_train"]["plan_a20k"]["exact"]
    assert per["conflict"]["ids"] == ["dev-c"]


def test_plan_with_only_masked_rows_fails_closed(tmp_path):
    fx = base_fixture(tmp_path)
    write_jsonl(fx["plan"], [{"row_id": "corpus:c-train-1", "answerable": False, "internal_split": "train"}])
    fx["config"]["plans"][0]["sha256"] = None
    _add_dev(fx, [_dev(1, LONG_TRAIN)])
    with pytest.raises(CheckError, match="zero usable rows"):
        run_check(fx["config"])


def test_near_word_duplicate_is_flagged_without_minhash(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [_dev(1, WORD_NEAR), _dev(2, "a completely different sentence about migratory birds in autumn weather")])
    res = run_check(fx["config"])
    near = res["sets"]["dev_800"]["per_train"]["plan_a20k"]["near_word"]
    assert near["ids"] == ["dev-1"] and near["max_jaccard"] >= 0.5


def test_near_join_has_no_false_negatives_vs_bruteforce(tmp_path):
    """The prefix-filter join must equal an O(n*m) exact Jaccard on random-ish text."""
    import random
    from scripts.leakage_independent_check import gram_set
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(4)]
    fx = base_fixture(tmp_path)
    train_rows = [{"id": f"c-r{i}", "state": " ".join(rng.choices(vocab, k=rng.randint(8, 14))),
                   "question": make_question("noul"), "label": True, "source": "toy",
                   "split": "train", "group": f"toy-r{i}"} for i in range(60)]
    canon = [json.loads(line) for line in fx["canon"].read_text().splitlines()]
    canon = [r for r in canon if r["id"] not in {"c-train-1", "c-train-2"}] + train_rows
    write_jsonl(fx["canon"], canon)
    write_jsonl(fx["plan"], [{"row_id": f"corpus:{r['id']}", "answerable": True, "internal_split": "train"} for r in train_rows])
    fx["config"]["canonical"]["sha256"] = None
    fx["config"]["plans"][0]["sha256"] = None
    fx["config"]["include_eval_plan_train_as_training"] = False
    fx["config"]["eval_plan"] = None
    fx["config"]["eval_plan_sets"] = {}
    evals = [_dev(i, " ".join(rng.choices(vocab, k=rng.randint(8, 14)))) for i in range(40)]
    _add_dev(fx, evals)
    fx["config"]["eval_sets"] = {"dev_800": fx["config"]["eval_sets"]["dev_800"]}
    fx["config"]["source_benchmarks"] = None
    for thr in (0.1, 0.2, 0.3):
        res = run_check(fx["config"], threshold=thr)
        got = set(res["sets"]["dev_800"]["per_train"]["plan_a20k"]["near_word"]["ids"]) if "dev_800" in res["sets"] else set()
        want = set()
        for e in evals:
            ge = gram_set(e["state"], 4)
            for t in train_rows:
                gt = gram_set(t["state"], 4)
                if len(ge & gt) / len(ge | gt) >= thr:
                    want.add(e["id"])
        assert got == want, (thr, got ^ want)
        assert want, "fixture must contain near pairs or the test asserts nothing"


def _gate_and_check(fx):
    fx["config"]["policy"]["near_dup"]["jaccard_threshold"] = 0.7
    gate = run_gate(fx["config"], workers=1)
    check = run_check(fx["config"])
    return gate, check


def test_whitelist_drops_flagged_rows_and_their_clusters(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [
        _dev(1, LONG_NEAR, source="toy", group="g-hit"),                       # near duplicate
        _dev(2, "completely separate birdwatching state number two", source="toy", group="g-hit"),  # same cluster
        _dev(3, "another unrelated gardening state with soil and compost", source="toy", group="g-ok"),
    ])
    gate, check = _gate_and_check(fx)
    wl = build_whitelist(fx["config"], gate, check)
    s = wl["sets"]["dev_800"]
    assert s["clean_ids"] == ["dev-3"]
    assert s["dropped"]["cluster_propagation"] == 1
    assert wl["status"] == "exploratory" and "P2" in wl["use"]
    assert wl["gate_near_dup_basis"] == "exact_char5_jaccard"


def test_whitelist_unions_both_methods_and_reports_disagreement(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [_dev(1, "unique birdwatching state alpha"), _dev(2, "unique gardening state beta")])
    gate, check = _gate_and_check(fx)
    check["sets"]["dev_800"]["flagged_ids"] = ["dev-2"]  # method B alone flags dev-2
    wl = build_whitelist(fx["config"], gate, check)
    s = wl["sets"]["dev_800"]
    assert s["clean_ids"] == ["dev-1"] and s["dropped"]["only_b"] == 1


def test_recheck_of_whitelist_is_clean_and_detects_injection(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [_dev(1, LONG_NEAR), _dev(2, "unrelated cooking state about pasta and tomato sauce")])
    gate, check = _gate_and_check(fx)
    wl = build_whitelist(fx["config"], gate, check)
    res = run_check(fx["config"], restrict=whitelist_restrict(wl))
    assert all(s["flagged_rows"] == 0 for s in res["sets"].values())
    # injecting a leaked id into the whitelist must be caught by the recheck
    wl["sets"]["dev_800"]["clean_ids"].append("dev-1")
    res = run_check(fx["config"], restrict=whitelist_restrict(wl))
    assert res["sets"]["dev_800"]["flagged_ids"] == ["dev-1"]


def test_gate_result_without_exposed_ids_is_refused(tmp_path):
    fx = base_fixture(tmp_path)
    gate = run_gate(fx["config"], workers=1)
    for by_train in gate["near_dup"]["results"].values():
        for r in by_train.values():
            r.pop("eval_ids_exposed")
    with pytest.raises(CheckError, match="eval_ids_exposed"):
        gate_flagged_ids(gate)


def test_cli_recheck_fails_closed_on_missing_config(tmp_path):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/leakage_independent_check.py"), "check",
                           "--config", str(tmp_path / "nope.json"), "--out", str(tmp_path / "o.json")],
                          capture_output=True, text=True)
    assert proc.returncode != 0


def test_cluster_disjoint_option_drops_rows_in_training_clusters(tmp_path):
    fx = base_fixture(tmp_path)
    _add_dev(fx, [
        _dev(1, "unrelated aquarium maintenance state number one", source="toy", group="toy-1"),  # train cluster
        _dev(2, "unrelated mountaineering state number two", source="toy", group="g-free"),
    ])
    gate, check = _gate_and_check(fx)
    base = build_whitelist(fx["config"], gate, check)["sets"]["dev_800"]
    strict = build_whitelist(fx["config"], gate, check, cluster_disjoint=True)["sets"]["dev_800"]
    assert base["clean_ids"] == ["dev-1", "dev-2"]
    assert strict["clean_ids"] == ["dev-2"] and strict["dropped"]["in_training_cluster"] == 1
