"""Offline tests for the latency/length matrix helpers."""

from __future__ import annotations

import itertools
import random

import pytest

from model.evaluation import latency_matrix as lm
from model.evaluation import lmhead_readout as lh


def fake_enc(text: str) -> list[int]:
    """One token per whitespace-separated word, so exact lengths are checkable."""
    return [hash(w) % 100003 for w in text.split()]


# ---------------------------------------------------------------- statistics


def test_percentile_interpolates_and_checks_range():
    assert lm.percentile([1, 2, 3, 4], 50) == 2.5
    assert lm.percentile([5], 95) == 5.0
    assert lm.percentile([0, 10], 95) == pytest.approx(9.5)
    with pytest.raises(ValueError):
        lm.percentile([], 50)
    with pytest.raises(ValueError):
        lm.percentile([1], 101)


def test_summarise_flags_unreliable_p95_below_20_samples():
    s = lm.summarise(list(range(10)))
    assert s["n"] == 10 and s["p95_reliable"] is False
    assert lm.summarise(list(range(20)))["p95_reliable"] is True
    assert lm.summarise([])["n"] == 0


def test_choose_reps_is_clamped():
    assert lm.choose_reps(0.001, 60) == 20
    assert lm.choose_reps(100.0, 60) == 3
    assert lm.choose_reps(2.0, 20) == 10
    with pytest.raises(ValueError):
        lm.choose_reps(1.0, 10, min_reps=5, max_reps=2)


# ------------------------------------------------------------ exact lengths


def test_single_token_words_filters_multi_token_words():
    def enc(t):
        return [1, 2] if t.strip() == "water" else fake_enc(t)

    vocab = lm.single_token_words(enc)
    assert "water" not in vocab and "the" in vocab
    assert len(set(vocab)) == len(vocab)


def test_make_text_is_exactly_n_tokens_and_deterministic():
    vocab = lm.single_token_words(fake_enc)
    for n in (1, 16, 255, 1000):
        assert len(fake_enc(lm.make_text(n, 3, vocab))) == n
    assert lm.make_text(40, 7, vocab) == lm.make_text(40, 7, vocab)
    assert lm.make_text(40, 7, vocab) != lm.make_text(40, 8, vocab)
    with pytest.raises(ValueError):
        lm.make_text(0, 1, vocab)


@pytest.mark.parametrize("ctx,c,k", [(128, 16, 2), (1024, 64, 33), (8192, 256, 8)])
def test_cell_inputs_hit_axis_lengths_and_options_are_unique(ctx, c, k):
    vocab = lm.single_token_words(fake_enc)
    cell = lm.build_cell_inputs(vocab, ctx, c, k, seed=11)
    assert len(fake_enc(cell["state"])) + len(fake_enc(cell["instr"])) == ctx
    assert len(cell["texts"]) == k and len(set(cell["texts"])) == k
    assert all(len(fake_enc(t)) == c for t in cell["texts"])
    # Unique texts satisfy the layouts' duplicate guard.
    lh.layout_list_score(cell["state"], cell["instr"], cell["texts"], lh.stable_ids(k), list(range(k)), "tree")


def test_cell_inputs_reject_context_not_longer_than_instruction():
    vocab = lm.single_token_words(fake_enc)
    with pytest.raises(ValueError):
        lm.build_cell_inputs(vocab, lm.INSTR_TOKENS, 16, 2, seed=1)


# ----------------------------------------------------------------- planning


def test_full_grid_has_112_cells_per_arm_and_is_cheapest_first():
    plan = lm.plan_matrix(["list_score_tree"], lm.CTX_LENS, lm.OPT_LENS, lm.KS)
    assert len(plan) == 4 * 4 * 7
    ests = [c["est_tokens"] for c in plan]
    assert ests == sorted(ests)
    assert all(c["omitted"] is None for c in plan)


def test_native_cap_omits_with_a_stated_reason_and_leaves_other_arms_alone():
    plan = lm.plan_matrix(["native", "panel2"], lm.CTX_LENS, lm.OPT_LENS, lm.KS, native_token_cap=1_000_000)
    omitted = [c for c in plan if c["omitted"]]
    assert omitted and all(c["arm"] == "native" and "exceeds the native cap" in c["omitted"] for c in omitted)
    assert not [c for c in plan if c["arm"] == "panel2" and c["omitted"]]


def test_estimates_order_the_arms_as_the_cost_model_says():
    ctx, c, k = 1024, 64, 64
    native = lm.estimate_tokens("native", ctx, c, k)
    kv = lm.estimate_tokens("native_prefixkv", ctx, c, k)
    tree = lm.estimate_tokens("list_score_tree", ctx, c, k)
    full = lm.estimate_tokens("pairwise_full", ctx, c, k)
    shared = lm.estimate_tokens("pairwise_prefixkv", ctx, c, k)
    assert kv < native and tree < native
    assert shared < full
    with pytest.raises(ValueError):
        lm.estimate_tokens("bogus", 1, 1, 1)
    with pytest.raises(ValueError):
        lm.plan_matrix(["bogus"], [128], [16], [2])


# ------------------------------------------------------------------ pairwise


def _pilot_prompt(state, instr, block, x, y):
    # Copied from model/scripts/lmhead_pilot.py::arm_pairwise.
    return (
        f"State: {state}\nQuestion: {instr}\nOptions:\n{block}\n"
        f"Between {x} and {y}, the better answer is"
    )


def test_prompt_parts_join_to_the_pilot_prompt():
    block = "A. one\nB. two\nC. three"
    prefix, suffix = lm.pairwise_prompt_parts("s", "q", block, "B", "C")
    assert prefix + suffix == _pilot_prompt("s", "q", block, "B", "C")
    # Every comparison shares the prefix: only the suffix differs.
    p2, s2 = lm.pairwise_prompt_parts("s", "q", block, "C", "B")
    assert p2 == prefix and s2 != suffix


def test_comparison_pairs_are_six_for_a_shortlist_of_three():
    pairs = lm.comparison_pairs([4, 1, 7])
    assert len(pairs) == 6
    assert set(pairs) == set(itertools.permutations([4, 1, 7], 2))
    assert len(lm.comparison_pairs([2, 5])) == 2
    assert lm.comparison_pairs([2]) == []


def test_shortlist_breaks_ties_by_lower_index_and_caps_at_k():
    assert lm.shortlist([1.0, 3.0, 3.0, 0.0]) == [1, 2, 0]
    assert lm.shortlist([1.0, 2.0]) == [1, 0]


def _pilot_aggregate(base_scores, short, z_by_order):
    """The pilot's win bookkeeping, copied, with z given per ordered pair."""
    wins = {i: 0.0 for i in short}
    for a in range(len(short)):
        for b in range(a + 1, len(short)):
            i, j = short[a], short[b]
            diff = 0.0
            for x, y in ((i, j), (j, i)):
                z = z_by_order[(x, y)]
                diff += (z[0] - z[1]) * (1 if x == i else -1)
            wins[i] += diff
            wins[j] -= diff
    scores = list(base_scores)
    top = max(short, key=lambda i: (wins[i], -i))
    scores[top] = max(base_scores) + 1.0
    return scores


def test_finalize_matches_the_pilot_aggregation_on_random_margins():
    rng = random.Random(0)
    for _ in range(200):
        k = rng.randint(3, 9)
        base = [rng.uniform(-3, 3) for _ in range(k)]
        short = lm.shortlist(base)
        comps = lm.comparison_pairs(short)
        z = {c: (rng.uniform(-4, 4), rng.uniform(-4, 4)) for c in comps}
        margins = [z[c][0] - z[c][1] for c in comps]
        assert lm.finalize_pairwise(base, short, comps, margins) == _pilot_aggregate(base, short, z)


def test_finalize_requires_one_margin_per_comparison():
    with pytest.raises(ValueError):
        lm.finalize_pairwise([0.0, 1.0, 2.0], [2, 1], [(2, 1), (1, 2)], [0.5])


# ------------------------------------------------------------------- metrics


def test_gold_rank_and_top_m():
    assert lm.gold_rank([0.1, 0.9, 0.5], 1) == 0
    assert lm.gold_rank([0.1, 0.9, 0.5], 0) == 2
    assert lm.top_m_hit([0.1, 0.9, 0.5, 0.2], 3, 3) is True
    assert lm.top_m_hit([0.1, 0.9, 0.5, 0.2], 0, 3) is False
    assert lm.gold_rank([1.0, 1.0], 1) == 1  # ties go to the lower index


def test_order_agreement_counts_items_all_orders_share():
    assert lm.order_agreement([[0, 1, 2], [0, 1, 0], [0, 2, 2]]) == pytest.approx(1 / 3)
    assert lm.order_agreement([[3, 4]]) == 1.0
    with pytest.raises(ValueError):
        lm.order_agreement([[1, 2], [1]])
    assert lm.pairwise_agreement([1, 2, 3], [1, 0, 3]) == pytest.approx(2 / 3)


# ------------------------------------------------------------ token accounting


class _Tok:
    def encode(self, text: str) -> list[int]:
        return fake_enc(text)


def _spans(layout):
    spans, pos = [], 0
    for seg in layout.segments:
        n = len(fake_enc(seg.text))
        spans.append((pos, pos + n))
        pos += n
    return spans


def test_split_tokens_sums_to_total_for_every_layout():
    texts = ["alpha beta", "gamma delta epsilon", "zeta"]
    ids = lh.stable_ids(3)
    d2n = [0, 1, 2]
    for layout in (
        lh.layout_panel2("s t", "q", texts, ["A", "B", "C"], d2n),
        lh.layout_marker_causal("s t", "q", texts, ids, d2n),
        lh.layout_list_score("s t", "q", texts, ids, d2n, "causal"),
        lh.layout_list_score("s t", "q", texts, ids, d2n, "tree"),
    ):
        spans = _spans(layout)
        split = lm.split_layout_tokens(layout, spans)
        assert split["prefill_tokens"] + split["suffix_tokens"] == split["total_tokens"] == spans[-1][1]
        if layout.arm == "panel2":
            assert split["suffix_tokens"] == 0
        else:
            assert 0 < split["suffix_tokens"] < split["total_tokens"]
