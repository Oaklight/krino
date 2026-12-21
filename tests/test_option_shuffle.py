"""Unit and property tests for the post-generation option shuffle.

Property tests use seeded random generation (hypothesis is not a dependency), so a
failure reproduces from the seed printed by pytest.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from data import option_shuffle as S

REPO = Path(__file__).resolve().parents[1]
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima"]


def make_row(rng: random.Random, i: int, *, n: int | None = None, scheme: str | None = None, gold: int | None = None,
             probs: str | None = None) -> dict:
    n = n or rng.randint(2, 6)
    scheme = scheme or rng.choice(["letters", "option_n", "numbers", "semantic"])
    ids = {
        "letters": list("abcdefgh"[:n]),
        "option_n": [f"option_{k}" for k in range(n)],
        "numbers": [str(k + 1) for k in range(n)],
        "semantic": [f"intent_{rng.choice(WORDS)}_{k}" for k in range(n)],
    }[scheme]
    if scheme in ("letters", "option_n", "numbers") and rng.random() < 0.3:
        rng.shuffle(ids)  # positional ids listed out of order
    texts = rng.sample([f"{w} {k}" for w in WORDS for k in range(3)], n)
    gold_i = rng.randrange(n) if gold is None else gold
    row = {"id": f"row-{i}", "state": "some state text", "source": "t", "split": "train",
           "question": {"type": "choice", "instructions": "Which value fits the record?", "criteria": dict(zip(ids, texts))},
           "label": ids[gold_i]}
    if probs == "flat":
        w = [rng.random() for _ in ids]
        row["teacher_probs"] = {k: v / sum(w) for k, v in zip(ids, w)}
    elif probs == "namespaced":
        row["teacher_probs"] = {t: {k: rng.random() for k in ids} for t in ("jev", "luna")}
    elif probs == "list":
        row["teacher_probs"] = {"jev": [rng.random() for _ in ids]}
    return row


def corpus(seed: int, count: int, **kw) -> list[dict]:
    rng = random.Random(seed)
    return [make_row(rng, i, **kw) for i in range(count)]


def gold_text(row: dict) -> str:
    return row["question"]["criteria"][row["label"]]


# -------------------------------------------------------- bijection, inverse, integrity


@pytest.mark.parametrize("probs", [None, "flat", "namespaced", "list"])
def test_permutation_is_a_bijection_and_inverse_restores_the_row_exactly(probs):
    for row in corpus(1, 400, probs=probs):
        before = copy.deepcopy(row)
        out = S.shuffle_choice_row(row, 11)
        assert row == before, "input row was mutated"
        perm = out["shuffle"]["permutation"]
        assert sorted(perm) == list(range(len(perm)))
        restored = S.unshuffle_row(out)
        assert restored == before
        assert list(restored["question"]["criteria"].items()) == list(before["question"]["criteria"].items())


def test_option_texts_and_gold_text_are_preserved():
    for row in corpus(2, 400):
        out = S.shuffle_choice_row(row, 5)
        assert sorted(out["question"]["criteria"].values()) == sorted(row["question"]["criteria"].values())
        assert gold_text(out) == gold_text(row)
        assert out["state"] == row["state"] and out["question"]["instructions"] == row["question"]["instructions"]


def test_positional_ids_are_reissued_by_position_and_semantic_ids_follow_their_text():
    rng = random.Random(3)
    for i in range(200):
        pos = make_row(rng, i, scheme=rng.choice(["letters", "option_n", "numbers"]))
        out = S.shuffle_choice_row(pos, 1)
        assert list(out["question"]["criteria"]) == S.canonical_ids(out["shuffle"]["scheme"], len(pos["question"]["criteria"]))
        sem = make_row(rng, i, scheme="semantic")
        o2 = S.shuffle_choice_row(sem, 1)
        assert o2["label"] == sem["label"], "semantic label must not change"
        assert {k: v for k, v in o2["question"]["criteria"].items()} == sem["question"]["criteria"]
        assert o2["shuffle"]["permuted_order"] == list(o2["question"]["criteria"])


# ----------------------------------------------------------------- teacher labels


def test_teacher_mass_stays_with_the_same_option_text():
    for probs in ("flat", "namespaced", "list"):
        for row in corpus(4, 300, probs=probs):
            out = S.shuffle_choice_row(row, 9)
            ids_b, ids_a = list(row["question"]["criteria"]), list(out["question"]["criteria"])
            tb, ta = row["teacher_probs"], out["teacher_probs"]
            dists = [(tb[t], ta[t]) for t in tb] if "jev" in tb else [(tb, ta)]
            for before, after in dists:
                get = (lambda d, ids, k: d[ids.index(k)]) if isinstance(before, list) else (lambda d, ids, k: d[k])
                for k_b in ids_b:
                    text = row["question"]["criteria"][k_b]
                    k_a = next(k for k, v in out["question"]["criteria"].items() if v == text)
                    assert get(before, ids_b, k_b) == get(after, ids_a, k_a)


def test_unknown_teacher_option_is_refused():
    row = corpus(5, 1, scheme="letters", n=4)[0]
    row["teacher_probs"] = {"jev": {"a": 0.5, "zz": 0.5}}
    with pytest.raises(S.ShuffleError, match="unknown options"):
        S.shuffle_choice_row(row, 1)


# --------------------------------------------------------------- determinism / seeds


def test_reproducible_for_a_seed_and_different_for_another():
    rows = corpus(6, 200, n=4, scheme="letters")
    a, _ = S.shuffle_choice_rows(rows, 123)
    b, _ = S.shuffle_choice_rows(copy.deepcopy(rows), 123)
    c, _ = S.shuffle_choice_rows(rows, 124)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    changed = sum(x["question"]["criteria"] != y["question"]["criteria"] for x, y in zip(a, c))
    assert changed > 100


def test_uniform_mode_row_result_does_not_depend_on_batch_composition():
    rows = corpus(7, 60, n=4, scheme="letters")
    batch, _ = S.shuffle_choice_rows(rows, 77, mode="uniform")
    for r, b in zip(rows, batch):
        alone = S.shuffle_choice_row(r, 77, mode="uniform")
        assert alone == b


def test_batch_order_does_not_change_balanced_result():
    rows = corpus(8, 80, n=4, scheme="letters")
    fwd, _ = S.shuffle_choice_rows(rows, 5)
    rev, _ = S.shuffle_choice_rows(list(reversed(rows)), 5)
    assert {r["id"]: r for r in fwd} == {r["id"]: r for r in rev}


def test_row_seed_is_stable_and_id_specific():
    assert S.row_seed(1, "a") == S.row_seed(1, "a")
    assert len({S.row_seed(1, f"id{i}") for i in range(1000)}) == 1000
    assert S.row_seed(1, "a") != S.row_seed(2, "a")


# ------------------------------------------------------------- balance and uniformity


def test_balanced_mode_gives_exactly_equal_gold_positions_for_100_rows():
    rows = corpus(9, 100, n=4, scheme="letters", gold=0)  # worst case: generator always put gold first
    out, skipped = S.shuffle_choice_rows(rows, 2026)
    assert skipped == []
    counts = Counter(r["shuffle"]["gold_index_after"] for r in out)
    assert counts == {0: 25, 1: 25, 2: 25, 3: 25}
    assert Counter(r["label"] for r in out) == {"a": 25, "b": 25, "c": 25, "d": 25}
    assert S.position_gate(out)["ok"] is True


def test_balanced_mode_spread_is_at_most_one_for_mixed_option_counts():
    for seed in range(10):
        rows = corpus(100 + seed, 333)
        out, _ = S.shuffle_choice_rows(rows, seed)
        by_n: dict[int, Counter] = {}
        for r in out:
            by_n.setdefault(r["shuffle"]["n_options"], Counter())[r["shuffle"]["gold_index_after"]] += 1
        for n, c in by_n.items():
            counts = [c.get(i, 0) for i in range(n)]
            assert max(counts) - min(counts) <= 1, (seed, n, counts)


def test_uniform_mode_gold_position_is_uniform_even_if_input_is_maximally_biased():
    for gold in (0, 3):
        rows = corpus(10, 4000, n=4, scheme="letters", gold=gold)
        out, _ = S.shuffle_choice_rows(rows, 31, mode="uniform")
        counts = [sum(r["shuffle"]["gold_index_after"] == i for r in out) for i in range(4)]
        assert S.chi2_uniform_p(counts) > 0.001, counts
        assert S.position_gate(out, mode="uniform")["ok"]


def test_every_arrangement_of_four_options_occurs_about_equally_often():
    base = make_row(random.Random(0), 0, n=4, scheme="letters", gold=0)
    seen: Counter = Counter()
    trials = 24 * 250
    for i in range(trials):
        r = copy.deepcopy(base)
        r["id"] = f"r{i}"
        o = S.shuffle_choice_row(r, 1)
        seen[tuple(o["question"]["criteria"].values())] += 1
    assert len(seen) == 24
    counts = list(seen.values())
    x = sum((c - trials / 24) ** 2 / (trials / 24) for c in counts)
    assert x < 52.0, x  # chi-square, 23 df: p > 0.0005


def test_balanced_mode_distractor_order_is_uniform_given_the_target():
    base = make_row(random.Random(0), 0, n=4, scheme="letters", gold=0)
    rows = []
    for i in range(24 * 200):
        r = copy.deepcopy(base)
        r["id"] = f"r{i}"
        rows.append(r)
    out, _ = S.shuffle_choice_rows(rows, 3)
    seen = Counter(tuple(o["question"]["criteria"].values()) for o in out)
    assert len(seen) == 24
    x = sum((c - 200) ** 2 / 200 for c in seen.values())
    assert x < 52.0, x


# ------------------------------------------------------------ no leakage of old order


def test_output_is_independent_of_the_input_option_order():
    """Whatever order the generator wrote, the shuffled row is identical."""
    base = make_row(random.Random(11), 0, n=4, scheme="letters", gold=0)
    texts = list(base["question"]["criteria"].values())
    gold = texts[0]
    results = set()
    for order in itertools.permutations(range(4)):
        crit = {"abcd"[k]: texts[order[k]] for k in range(4)}
        row = {**copy.deepcopy(base), "question": {**base["question"], "criteria": crit}}
        row["label"] = next(k for k, v in crit.items() if v == gold)
        out = S.shuffle_choice_row(row, 42, target=2, mode="balanced")
        results.add(json.dumps({"q": out["question"], "label": out["label"]}, sort_keys=True))
        assert out["shuffle"]["gold_index_after"] == 2
    assert len(results) == 1


def test_label_alone_does_not_reveal_old_position():
    rows = corpus(12, 2000, n=4, scheme="letters", gold=0)
    out, _ = S.shuffle_choice_rows(rows, 8, mode="uniform")
    # P(new label | old gold index) must not be concentrated: old index was always 0
    assert S.chi2_uniform_p([Counter(r["label"] for r in out)[c] for c in "abcd"]) > 0.001


def test_provenance_is_only_in_the_shuffle_block():
    row = corpus(13, 1, n=4, scheme="letters")[0]
    out = S.shuffle_choice_row(row, 1)
    stripped = {k: v for k, v in out.items() if k != "shuffle"}
    assert "original_order" not in json.dumps(stripped) and "permutation" not in json.dumps(stripped)
    assert set(out) - set(row) == {"shuffle"}


# ----------------------------------------------------------- noul / score untouched


def test_noul_and_score_rows_pass_through_unchanged_with_no_provenance():
    noul = {"id": "n1", "state": "s", "question": {"type": "noul", "instructions": "Is it?"}, "label": True}
    score = {"id": "s1", "state": "s", "question": {"type": "score", "instructions": "Level?",
             "criteria": {"0": "low", "1": "mid", "2": "high"}}, "label": 1.0, "teacher_probs": {"jev": {"0": 0.2, "1": 0.5, "2": 0.3}}}
    rows = [noul, score] + corpus(14, 8, n=4, scheme="letters")
    out, _ = S.shuffle_choice_rows(rows, 1)
    assert out[0] == noul and out[1] == score
    assert "shuffle" not in out[0] and "shuffle" not in out[1]
    assert list(out[1]["question"]["criteria"].items()) == list(score["question"]["criteria"].items())
    assert all("shuffle" in r for r in out[2:])


# -------------------------------------------------------------------- refusals/guards


@pytest.mark.parametrize("instruction", ["Which of the options is right, option b or c?", "Pick the second option.",
                                         "Is answer (a) correct?", "Choose in the order listed."])
def test_instructions_that_name_a_position_are_refused(instruction):
    row = corpus(15, 1, n=4, scheme="letters")[0]
    row["question"]["instructions"] = instruction
    with pytest.raises(S.OrderDependent):
        S.shuffle_choice_row(row, 1)


@pytest.mark.parametrize("text", ["None of the above", "Both of the above", "all of these", "a and b", "Neither of the options"])
def test_options_that_refer_to_other_options_are_refused(text):
    row = corpus(16, 1, n=4, scheme="letters")[0]
    row["question"]["criteria"]["c"] = text
    with pytest.raises(S.OrderDependent):
        S.shuffle_choice_row(row, 1)


def test_ordinary_instructions_and_options_are_not_flagged():
    row = corpus(17, 1, n=4, scheme="letters")[0]
    row["question"]["instructions"] = "Which of the following packages has the largest download size?"
    row["question"]["criteria"]["a"] = "GPL-3.0-or-later"
    assert S.order_dependent_reason(row) is None


def test_batch_skips_order_dependent_rows_and_reports_them():
    rows = corpus(18, 12, n=4, scheme="letters")
    rows[3]["question"]["criteria"]["b"] = "None of the above"
    out, skipped = S.shuffle_choice_rows(rows, 1)
    assert [s["id"] for s in skipped] == ["row-3"] and len(out) == 11
    with pytest.raises(S.OrderDependent):
        S.shuffle_choice_rows(rows, 1, on_order_dependent="raise")


def test_duplicate_texts_single_option_missing_id_and_double_shuffle_raise():
    row = corpus(19, 1, n=4, scheme="letters")[0]
    dup = copy.deepcopy(row)
    dup["question"]["criteria"]["b"] = dup["question"]["criteria"]["a"]
    with pytest.raises(S.ShuffleError, match="duplicate"):
        S.shuffle_choice_row(dup, 1)
    one = copy.deepcopy(row)
    one["question"]["criteria"] = {"a": "x"}
    one["label"] = "a"
    with pytest.raises(S.ShuffleError, match="fewer"):
        S.shuffle_choice_row(one, 1)
    noid = copy.deepcopy(row)
    del noid["id"]
    with pytest.raises(S.ShuffleError, match="no id"):
        S.shuffle_choice_row(noid, 1)
    once = S.shuffle_choice_row(row, 1)
    with pytest.raises(S.ShuffleError, match="twice"):
        S.shuffle_choice_row(once, 1)
    with pytest.raises(S.ShuffleError, match="duplicate row ids"):
        S.shuffle_choice_rows([row, copy.deepcopy(row)], 1)
    with pytest.raises(S.ShuffleError):
        S.shuffle_choice_row(row, 1, mode="nope")


def test_rows_with_no_gold_option_are_permuted_but_label_is_untouched():
    row = corpus(20, 1, n=4, scheme="letters")[0]
    row["label"] = "withheld"
    out = S.shuffle_choice_row(row, 1)
    assert out["label"] == "withheld" and out["shuffle"]["gold_index_after"] is None
    assert S.unshuffle_row(out) == row


# ------------------------------------------------- mutation checks: the checks bite


def test_check_row_shuffle_fails_when_the_label_is_not_remapped():
    row = corpus(21, 1, n=4, scheme="letters", gold=0)[0]
    for i in range(50):
        r = copy.deepcopy(row)
        r["id"] = f"m{i}"
        out = S.shuffle_choice_row(r, 3)
        if out["label"] != r["label"]:
            break
    broken = copy.deepcopy(out)
    broken["label"] = r["label"]  # forgot to remap
    with pytest.raises(S.ShuffleError, match="label no longer points"):
        S.check_row_shuffle(broken)


def test_check_row_shuffle_fails_on_tampered_criteria_or_permutation():
    out = S.shuffle_choice_row(corpus(22, 1, n=4, scheme="letters")[0], 3)
    t = copy.deepcopy(out)
    keys = list(t["question"]["criteria"])
    t["question"]["criteria"][keys[0]], t["question"]["criteria"][keys[1]] = t["question"]["criteria"][keys[1]], t["question"]["criteria"][keys[0]]
    with pytest.raises(S.ShuffleError):
        S.check_row_shuffle(t)
    p = copy.deepcopy(out)
    p["shuffle"]["permutation"][0] = p["shuffle"]["permutation"][1]
    with pytest.raises(S.ShuffleError, match="bijection"):
        S.check_row_shuffle(p)


def test_position_gate_fails_on_an_unshuffled_or_skewed_set():
    rows = corpus(23, 100, n=4, scheme="letters", gold=0)
    assert S.position_gate(rows)["ok"] is False  # never shuffled
    out, _ = S.shuffle_choice_rows(rows, 1)
    skew = copy.deepcopy(out)
    for r in skew[:30]:  # force gold into one slot while keeping each row self-consistent
        r["shuffle"]["gold_index_after"] = 0
    assert S.position_gate(skew)["ok"] is False


# --------------------------------------------------------- real-format fixture + CLI


def test_real_authored_choice_rows_shuffle_cleanly():
    path = REPO / "data" / "benchmarks" / "openjev" / "authored_holdout.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    choice = [r for r in rows if r["question"]["type"] == "choice"]
    assert len(choice) > 50
    out, skipped = S.shuffle_choice_rows(rows, 2026)
    assert len(out) + len(skipped) == len(rows)
    for r in out:
        if r["question"]["type"] == "choice":
            S.check_row_shuffle(r)
    n4 = [r for r in out if r["question"]["type"] == "choice" and r["shuffle"]["n_options"] == 4]
    counts = Counter(r["shuffle"]["gold_index_after"] for r in n4)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_cli_shuffle_then_verify_round_trip(tmp_path):
    rows = corpus(24, 100, n=4, scheme="letters", gold=0)
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run = lambda *a: subprocess.run([sys.executable, "-m", "data.option_shuffle", *a], capture_output=True, text=True, cwd=REPO)  # noqa: E731
    p = run("shuffle", "--input", str(src), "--output", str(dst), "--seed", "2026")
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["by_option_count"]["4"]["counts"] == [25, 25, 25, 25]
    assert run("verify", "--input", str(dst)).returncode == 0
    assert run("verify", "--input", str(src)).returncode == 1  # unshuffled input fails the gate
    # same seed, same bytes
    dst2 = tmp_path / "out2.jsonl"
    run("shuffle", "--input", str(src), "--output", str(dst2), "--seed", "2026")
    assert dst.read_bytes() == dst2.read_bytes()


def test_chi2_helper_matches_known_values():
    assert S.chi2_uniform_p([5, 5, 5, 5]) == pytest.approx(1.0)
    assert S.chi2_uniform_p([10, 20, 30]) == pytest.approx(0.006738, abs=1e-6)  # chi2 = 10, df = 2: exp(-5)
    # textbook critical values: chi2 = 7.815 (df 3) and 9.488 (df 4) are the 0.05 points
    assert S.chi2_uniform_p([0, 0, 0, 0]) is None
    n = 1000.0
    for df, crit in ((3, 7.815), (4, 9.488), (5, 11.070)):
        k = df + 1
        # build counts whose chi-square equals crit: put +d on one cell, spread -d/(k-1) on the others
        d = (crit * (n / k) / (1 + 1 / (k - 1))) ** 0.5
        counts = [n / k + d] + [n / k - d / (k - 1)] * (k - 1)
        assert S.chi2_uniform_p([round(c, 6) for c in counts]) == pytest.approx(0.05, abs=0.002), df
    assert S.chi2_uniform_p([0, 0]) is None
