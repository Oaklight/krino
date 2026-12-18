"""Offline tests for the LM-head readout layouts, ids, costs and metrics."""

from __future__ import annotations

import pytest

from model.evaluation import lmhead_readout as lh


class FakeTok:
    """A tokenizer where ASCII and CJK are one token but 'ab' is two."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text.replace(" ", "", 1) if True] if text else []


def test_panel2_capacity_is_84_and_k256_refuses_letters_only():
    assert lh.PANEL2_CODE_CAPACITY == 84
    tight = lambda t: [ord(c) for c in t] if len(t) <= 2 and all(ord(c) < 128 for c in t) else [1, 2]  # noqa: E731
    with pytest.raises(ValueError, match="single-token codes"):
        lh.select_single_token_codes(tight, 256, pool=list(lh._PANEL2_CODES))


def test_codes_extend_past_84_without_changing_the_first_84():
    enc = FakeTok().encode
    codes = lh.select_single_token_codes(enc, 512, form="bare")
    assert len(codes) == len(set(codes)) == 512
    assert codes[:84] == list(lh._PANEL2_CODES)


def test_stable_ids_unique_and_fixed_width():
    for k in (2, 8, 32, 64, 128, 255, 256, 512, 1000):
        ids = lh.stable_ids(k)
        assert len(set(ids)) == k
        assert len({len(i) for i in ids}) == 1


@pytest.mark.parametrize("k", [2, 8, 32, 64, 128, 255, 256, 512])
def test_orders_are_permutations_and_remap_is_exact(k):
    for name in lh.ORDERS:
        order = lh.display_order(name, k, seed=3)
        assert sorted(order) == list(range(k))
        shown_scores = [float(natural) for natural in order]
        natural = lh.remap_scores(shown_scores, order)
        assert natural == [float(i) for i in range(k)]
        assert lh.exact_vector_ok(natural, k)


def test_shuffle_is_deterministic_and_seeded():
    assert lh.display_order("shuffle", 50, 1) == lh.display_order("shuffle", 50, 1)
    assert lh.display_order("shuffle", 50, 1) != lh.display_order("shuffle", 50, 2)


def test_remap_rejects_non_permutation():
    with pytest.raises(ValueError):
        lh.remap_scores([1.0, 2.0], [0, 0])


TEXTS = [f"option text number {i}" for i in range(6)]
IDS = lh.stable_ids(6)


@pytest.mark.parametrize("template", lh.TEMPLATES)
def test_every_template_keeps_every_candidate_in_full(template):
    codes = list("ABCDEF")
    lay = lh.layout_panel2("S", "Q?", TEXTS, codes, [0, 1, 2, 3, 4, 5], template)
    for text in TEXTS:
        assert text in lay.text()
    assert lay.text().rstrip().endswith("Answer:")


def test_templates_differ_only_in_wording_not_candidates():
    codes = list("ABCDEF")
    texts = {
        t: lh.layout_panel2("S", "Q?", TEXTS, codes, list(range(6)), t).text()
        for t in lh.TEMPLATES
    }
    assert len(set(texts.values())) == len(lh.TEMPLATES)


def test_panel2_codes_follow_display_position_not_content():
    codes = list("ABC")
    fwd = lh.layout_panel2("S", "Q", TEXTS[:3], codes, [0, 1, 2]).text()
    rev = lh.layout_panel2("S", "Q", TEXTS[:3], codes, [2, 1, 0]).text()
    assert "A. option text number 0" in fwd
    assert "A. option text number 2" in rev


def test_causal_marker_first_slot_sees_one_candidate_last_sees_all():
    lay = lh.layout_marker_causal("S", "Q", TEXTS, IDS, list(range(6)))
    vis = lh.visible_candidates(lay)
    assert vis[0] == {0}
    assert vis[5] == set(range(6))
    aw = lh.set_awareness(lay)
    assert aw["min"] == pytest.approx(1 / 6)
    assert aw["mean"] == pytest.approx(sum(range(1, 7)) / 6 / 6)


@pytest.mark.parametrize("mask", ["causal", "tree"])
def test_list_then_score_every_slot_sees_every_candidate(mask):
    order = [3, 1, 5, 0, 2, 4]
    lay = lh.layout_list_score("S", "Q", TEXTS, IDS, order, mask)
    vis = lh.visible_candidates(lay)
    assert set(vis) == set(range(6))
    assert all(seen == set(range(6)) for seen in vis.values())
    assert lh.set_awareness(lay)["min"] == 1.0


def test_tree_mask_has_no_slot_text_between_slots():
    lay = lh.layout_list_score("S", "Q", TEXTS, IDS, list(range(6)), "tree")
    roles = [s.role for s in lay.segments]
    first = roles.index("slot")
    assert set(roles[first:]) == {"slot"}


def test_global_read_is_marked_full_awareness():
    lay = lh.layout_panel2("S", "Q", TEXTS, list("ABCDEF"), list(range(6)))
    assert lh.set_awareness(lay) == {"mean": 1.0, "min": 1.0}


def test_causal_visibility_follows_display_position_not_natural_index():
    base = lh.layout_marker_causal("S", "Q", TEXTS, IDS, list(range(6)))
    shuffled = lh.layout_marker_causal("S", "Q", TEXTS, IDS, [0, 5, 4, 3, 2, 1])
    assert lh.visible_candidates(base)[1] == {0, 1}
    assert lh.visible_candidates(shuffled)[1] == set(range(6))
    assert lh.visible_candidates(shuffled)[5] == {0, 5}


def test_budget_never_truncates():
    lh.check_budget(100, 100)
    with pytest.raises(lh.PromptTooLong, match="refusing to truncate"):
        lh.check_budget(101, 100)


@pytest.mark.parametrize("k", [2, 8, 32, 64, 128, 255, 256, 512])
def test_cost_model_scaling(k):
    native = lh.cost_model("native", k, 200, 30)
    panel = lh.cost_model("panel2", k, 200, 30)
    tree = lh.cost_model("list_score_tree", k, 200, 30)
    chain = lh.cost_model("list_score_chain", k, 200, 30)
    assert native["forwards"] == k and panel["forwards"] == 1.0
    assert tree["forwards"] == 1.0
    assert tree["seq_len"] == chain["seq_len"]
    assert tree["attn_pairs"] <= chain["attn_pairs"] * 1.0 + 1
    if k >= 32:
        assert native["tokens"] > panel["tokens"]


def test_cost_is_quadratic_in_k_for_one_forward_arms():
    a = lh.cost_model("panel2", 128, 200, 30)["attn_pairs"]
    b = lh.cost_model("panel2", 256, 200, 30)["attn_pairs"]
    assert 3.0 < b / a < 4.1


def test_max_k_for_context_k256_fits_the_reranker_window():
    # 40,960-token window, 30-token candidates, 8-token slots.
    assert lh.max_k_for_context(40960, 400, 30, 8, "list_score_tree") > 512
    assert lh.max_k_for_context(4096, 400, 30, 8, "list_score_tree") < 256


def test_pairwise_cost_is_bounded_by_shortlist():
    assert lh.pairwise_cost(4, 1000)["forwards"] == 12.0
    assert lh.pairwise_cost(4, 1000, both_orders=False)["forwards"] == 6.0


POOL = [f"distractor {i}" for i in range(2000)]


@pytest.mark.parametrize("k", [2, 8, 32, 64, 128, 255, 256, 512])
def test_build_k_item_exact_k_distinct_gold_kept(k):
    base = ["gold answer", "other"]
    texts, gold, info = lh.build_k_item(base, 0, POOL, k, seed=1)
    assert len(texts) == k and len(set(texts)) == k
    assert texts[gold] == "gold answer"
    assert info["added"] == k - 2


def test_build_k_item_never_duplicates_gold_from_pool():
    base = ["gold answer", "other"]
    pool = ["gold answer", "other"] + POOL
    texts, gold, _ = lh.build_k_item(base, 0, pool, 64, seed=2)
    assert texts.count("gold answer") == 1


def test_build_k_item_refuses_to_repeat_when_pool_is_short():
    with pytest.raises(ValueError, match="pool exhausted"):
        lh.build_k_item(["a", "b"], 0, ["x", "y"], 10, seed=0)


def test_build_k_item_long_candidates_and_abstain():
    texts, gold, _ = lh.build_k_item(["g", "o"], 0, POOL, 32, 3, long_factor=4)
    assert all(len(t.split()) >= 8 for t in texts[2:])
    texts, gold, _ = lh.build_k_item(["g", "o"], 0, POOL, 16, 3, abstain=True)
    assert texts[-1] == lh.ABSTAIN_TEXT and len(texts) == 16 and texts[gold] == "g"
    texts, gold, _ = lh.build_k_item(["g", "o"], 0, POOL, 16, 3, abstain=True, drop_gold=True)
    assert "g" not in texts and gold == 15 and texts[gold] == lh.ABSTAIN_TEXT


def test_drop_gold_requires_abstain():
    with pytest.raises(ValueError):
        lh.build_k_item(["g", "o"], 0, POOL, 8, 0, drop_gold=True)


def test_interaction_delta_ignores_changed_candidate():
    assert lh.interaction_delta([1, 2, 3], [1, 2, 9], changed=2) == 0.0
    assert lh.interaction_delta([1, 2, 3], [1.5, 2, 9], changed=2) == 0.5


def test_ece_bounds_and_perfect_calibration():
    assert lh.expected_calibration_error([1.0] * 4, [True] * 4) == 0.0
    assert lh.expected_calibration_error([0.9] * 10, [True] * 9 + [False]) == pytest.approx(0.0, abs=1e-9)
    assert lh.expected_calibration_error([1.0] * 4, [False] * 4) == 1.0


def test_wilson_and_mcnemar():
    lo, hi = lh.wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert lh.mcnemar_exact(0, 0) == 1.0
    assert lh.mcnemar_exact(10, 10) == 1.0
    assert lh.mcnemar_exact(0, 10) < 0.01


def test_argmax_first_breaks_ties_to_lowest_index():
    assert lh.argmax_first([1.0, 3.0, 3.0]) == 1
