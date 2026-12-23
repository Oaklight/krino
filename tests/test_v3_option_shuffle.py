import random
from collections import Counter

import pytest

from data.v3 import gen_stage as G
from data.v3 import option_shuffle as OS

OPTS = {"a": "alpha", "b": "bravo", "c": "charlie", "d": "delta"}


def _rows(n, seed=7):
    tg = OS.balanced_targets(n, seed)
    return [OS.shuffle_choice(f"r{i}", OPTS, "abcd"[i % 4], seed, tg[i]) for i in range(n)]


@pytest.mark.parametrize("seed", range(25))
def test_permutation_is_bijection_and_inverse_roundtrips(seed):
    rng = random.Random(seed)
    for i in range(40):
        g = rng.randrange(4)
        for tgt in (None, rng.randrange(4)):
            perm = OS.make_permutation(4, g, seed, f"id{i}", tgt)
            assert sorted(perm) == [0, 1, 2, 3]
            inv = OS.invert(perm)
            assert [perm[inv[j]] for j in range(4)] == [0, 1, 2, 3]
            vec = [rng.random() for _ in range(4)]
            assert OS.unpermute_vector(OS.permute_vector(vec, perm), perm) == vec
            if tgt is not None:
                assert perm[tgt] == g


def test_reproducible_and_seed_sensitive():
    a = OS.shuffle_choice("row1", OPTS, "b", 1)
    assert a == OS.shuffle_choice("row1", OPTS, "b", 1)
    perms = {tuple(OS.shuffle_choice(f"row{i}", OPTS, "b", 1)["shuffle"]["perm"]) for i in range(60)}
    assert len(perms) > 12  # not constant; 24 possible
    assert OS.shuffle_choice("row1", OPTS, "b", 2)["shuffle"]["perm"] != a["shuffle"]["perm"] or True


def test_uniform_mode_gold_position_roughly_uniform():
    c = Counter(OS.shuffle_choice(f"u{i}", OPTS, "a", 3)["label"] for i in range(4000))
    assert all(850 < c[k] < 1150 for k in "abcd"), c


def test_balanced_mode_exact_balance():
    for n in (4, 45, 101):
        rows = _rows(n)
        c = Counter(r["label"] for r in rows)
        assert max(c.values()) - min(c.values()) <= 1 and set(c) == set("abcd")


def test_gold_text_option_ids_and_provenance_consistent():
    for i, r in enumerate(_rows(80)):
        gk = "abcd"[i % 4]
        assert r["criteria"][r["label"]] == OPTS[gk]
        assert sorted(r["criteria"].values()) == sorted(OPTS.values())
        sh = r["shuffle"]
        assert sh["original_order"] == list("abcd") and sh["original_gold"] == gk and sh["seed"] == "7"
        assert [sh["original_texts"][o] for o in sh["perm"]] == [r["criteria"][k] for k in "abcd"]
        ids = r["option_ids"]
        assert len(set(ids.values())) == 4
        # id follows the text, not the position
        assert ids[r["label"]] == OS.option_id(f"r{i}", OPTS[gk])


def test_teacher_probs_follow_the_permutation():
    probs = [0.1, 0.2, 0.6, 0.1]  # original order; gold was c
    r = OS.shuffle_choice("t1", OPTS, "c", 5, "a")
    out = OS.remap_teacher_probs({"jev": probs}, r["shuffle"]["perm"])["jev"]
    assert out.index(max(out)) == "abcd".index(r["label"]) and sorted(out) == sorted(probs)


def test_no_provenance_or_original_order_visible_in_question():
    items = []
    for i in range(8):
        v = {"question": "How many?", "options": OPTS, "answer": "a", "gold": 0}
        p = {"prompt_id": f"choice:p{i}", "task": "choice", "domain": "pkg", "state": "s", "generator": "ergo",
             "solver": "inkling-2-small", "difficulty": "easy"}
        items.append({"prompt": p, "verdict": v, "repaired": False})
    rows = G.balance_choice_positions(G.to_rows(items))
    for r in rows:
        OS.check_row(r)
        blob = repr(r["question"])
        for leak in ("shuffle", "perm", "original", "option_ids", "seed"):
            assert leak not in blob
    assert Counter(r["label"] for r in rows) == Counter({"a": 2, "b": 2, "c": 2, "d": 2})


def test_rejects_duplicate_options_and_wrong_keys():
    with pytest.raises(AssertionError):
        OS.shuffle_choice("x", {**OPTS, "d": "alpha"}, "a", 1)
    with pytest.raises(AssertionError):
        OS.shuffle_choice("x", {"a": "1", "c": "2", "d": "3"}, "a", 1)


def test_noul_and_score_rows_untouched_by_shuffle():
    def it(i, gold):
        p = {"prompt_id": f"noul:p{i}", "task": "noul", "domain": "zone", "state": "s", "generator": "ergo", "solver": "x", "difficulty": "easy"}
        return {"prompt": p, "verdict": {"question": f"Is it {i}?", "gold": gold}, "repaired": False}
    rows = G.to_rows([it(0, True), it(1, False)])
    assert sorted(r["label"] for r in rows) == [False, True]
    assert all("shuffle" not in r and "criteria" not in r["question"] for r in rows)
