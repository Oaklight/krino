"""Offline tests for the position-bias battery, metrics and hard gates.

Toy scorers stand in for models.  Each gate is exercised by a scorer built to
violate it, and the invariant scorers must pass, so a gate that asserts
nothing (always PASS or never FAIL) cannot pass this file.
"""

from __future__ import annotations

import random

import pytest

from model.evaluation import position_bias as pb


def make_items(scorer, k=8, n=120, seed=0, null=False, **bk):
    rng = random.Random(seed)
    items = []
    for i in range(n):
        gold = rng.randrange(k)
        runs = []
        for fam, d2n in pb.build_battery(k, gold, f"s{i}", **bk):
            runs.append(pb.Run(fam, d2n, scorer(i, gold, d2n, rng, null)))
        items.append(pb.ItemRecord(f"i{i}", k, gold, runs, {"k": str(k)}))
    return items


def _natural(d2n, display_scores):
    out = [0.0] * len(d2n)
    for slot, nat in enumerate(d2n):
        out[nat] = display_scores[slot]
    return out


def oracle(i, gold, d2n, rng, null):
    """Content-driven, order invariant, accuracy about 0.8."""
    r = random.Random(f"o{i}")
    base = [r.gauss(0, 1) for _ in d2n]
    if not null:
        base[gold] += 2.2
    return base


def first_slot(i, gold, d2n, rng, null):
    """Same content signal plus a slot-0 bonus."""
    nat = oracle(i, gold, d2n, rng, null)
    disp = [nat[n] for n in d2n]
    disp[0] += 3.0
    return _natural(d2n, disp)


def recency(i, gold, d2n, rng, null):
    nat = oracle(i, gold, d2n, rng, null)
    disp = [nat[n] + 2.0 * p / (len(d2n) - 1) for p, n in enumerate(d2n)]
    return _natural(d2n, disp)


def constant(i, gold, d2n, rng, null):
    """Invariant and useless: always the same natural candidate."""
    return [1.0 if n == 0 else 0.0 for n in range(len(d2n))]


def noisy_invariant(i, gold, d2n, rng, null):
    nat = oracle(i, gold, d2n, rng, null)
    return [v + rng.gauss(0, 0.01) for v in nat]


def gate_statuses(items, native=None):
    rep = pb.analyze(items, n_boot=60)
    return pb.evaluate_cell(rep, native), rep


# ---- battery --------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 3, 8, 32, 64, 128, 255, 256, 512])
def test_battery_orders_are_permutations_and_cover_gold_slots(k):
    gold = k // 3
    bat = pb.build_battery(k, gold, "x")
    names = [n for n, _ in bat]
    assert names[0] == "canonical" and names[1] == "reverse"
    assert len({tuple(o) for _, o in bat}) == len(bat)
    for _, order in bat:
        assert sorted(order) == list(range(k))
    slots = {pb.slot_of(o)[gold] for _, o in bat}
    assert 0 in slots and k - 1 in slots
    if k >= 8:
        assert len(slots) >= 8
        assert names.count("rand") == 10


def test_k2_has_exactly_two_orders_and_is_not_marked_insufficient_by_run_count():
    assert len(pb.build_battery(2, 0, "x")) == 2
    items = make_items(oracle, k=2, n=120)
    rep = pb.analyze(items, n_boot=30)
    assert rep["required_runs"] == 2 and rep["min_runs"] == 2
    assert pb.evaluate_cell(rep)["status"] != "INSUFFICIENT"


def test_battery_is_deterministic():
    assert pb.build_battery(64, 5, "a") == pb.build_battery(64, 5, "a")
    assert pb.build_battery(64, 5, "a") != pb.build_battery(64, 5, "b")


def test_rotation_moves_gold_slot_cyclically():
    bat = dict((n, o) for n, o in pb.build_battery(16, 3, "x", n_rotations=1))
    order = bat["rot"]
    assert order[0] != 0 and order[1:] + order[:1] != order  # a genuine shift
    assert all((order[(p + 1) % 16] - order[p]) % 16 == 1 for p in range(16))
    assert sorted(order) == list(range(16))


# ---- metrics --------------------------------------------------------------


def test_invariant_scorer_has_zero_flip_and_full_rank_agreement():
    rep = pb.analyze(make_items(noisy_invariant), n_boot=30)
    p = rep["point"]
    assert p["top1_flip"] < 0.01
    assert p["spearman"] > 0.99 and p["js_generalized"] < 1e-3


def test_slot0_bias_is_seen_by_every_slot_metric():
    p = pb.analyze(make_items(first_slot), n_boot=30)["point"]
    inv = pb.analyze(make_items(oracle), n_boot=30)["point"]
    assert p["top1_flip"] > inv["top1_flip"] + 0.15
    assert p["slot_tv"] > 0.15 > inv["slot_tv"]
    assert p["logit_bias_max"] > 0.3 > inv["logit_bias_max"]
    assert p["primacy_gap"] > 0.2 > abs(inv["primacy_gap"])


def test_gold_rank_and_accuracy_use_canonical_ids_not_display_slots():
    items = make_items(oracle)
    # Gold is a canonical id: a scorer that peaks on it is correct in every order.
    for rec in items[:10]:
        assert len({pb.argmax_first(r.scores) for r in rec.runs}) == 1
    p = pb.analyze(items, n_boot=30)["point"]
    assert 0.6 < p["accuracy"] < 0.95
    assert p["gold_rank"] < 1.0


def test_debiasing_recovers_discrimination_under_additive_prior():
    p = pb.analyze(make_items(first_slot), n_boot=30)["point"]
    assert p["debiased_accuracy"] > p["accuracy"] + 0.03


def test_off_modal_accuracy_collapses_for_a_pure_shortcut():
    def shortcut(i, gold, d2n, rng, null):
        disp = [0.0] * len(d2n)
        disp[0] = 5.0
        return _natural(d2n, disp)

    p = pb.analyze(make_items(shortcut), n_boot=30)["point"]
    assert p["off_modal_accuracy"] < 0.05
    assert p["accuracy"] < 0.3


def test_calibration_gap_metric_reports_halves():
    p = pb.analyze(make_items(first_slot), n_boot=30)["point"]
    assert 0.0 <= p["ece"] <= 1.0 and p["ece_gap"] >= 0.0


def test_bootstrap_resamples_items_not_runs():
    rep = pb.analyze(make_items(oracle, n=40), n_boot=100)
    lo, hi = rep["ci95"]["accuracy"]
    assert lo < rep["point"]["accuracy"] < hi
    assert hi - lo > 0.02  # n=40 items must give a visibly wide interval


def test_malformed_run_is_rejected():
    items = make_items(oracle, n=3)
    items[0].runs[0].scores = items[0].runs[0].scores[:-1]
    with pytest.raises(ValueError, match="malformed"):
        pb.analyze(items, n_boot=5)


# ---- gates ----------------------------------------------------------------


def test_invariant_discriminating_scorer_passes_all_hard_gates():
    cell, _ = gate_statuses(make_items(noisy_invariant, n=150), native=0.75)
    hard = {n: v["status"] for n, v in cell["gates"].items() if v["kind"] == "hard"}
    assert cell["status"] == "PASS", hard


@pytest.mark.parametrize("scorer, gate", [(first_slot, "G3_slot_tv"), (recency, "G4_logit_bias")])
def test_biased_scorers_fail_the_expected_gate(scorer, gate):
    cell, _ = gate_statuses(make_items(scorer, n=150))
    assert cell["status"] == "FAIL"
    assert cell["gates"][gate]["status"] == "FAIL"


def test_constant_scorer_is_invariant_but_fails_the_vacuity_guard():
    cell, rep = gate_statuses(make_items(constant, n=150))
    assert rep["point"]["top1_flip"] == 0.0
    assert cell["gates"]["G1_flip"]["status"] == "PASS"
    assert cell["gates"]["G6_vacuity"]["status"] == "FAIL"
    assert cell["status"] == "FAIL"


def test_native_floor_blocks_an_invariant_but_weaker_arm():
    cell, _ = gate_statuses(make_items(noisy_invariant, n=150), native=0.99)
    assert cell["gates"]["G6_vacuity"]["status"] == "FAIL"


def test_too_few_items_is_insufficient_not_pass():
    cell, _ = gate_statuses(make_items(noisy_invariant, n=20))
    assert cell["status"] == "INSUFFICIENT"


def test_ci_straddling_threshold_is_hold_not_pass():
    g = next(x for x in pb.GATES if x.name == "G1_flip")
    assert pb._status(g, 0.08, 0.05, 0.14) == "HOLD"
    assert pb._status(g, 0.08, 0.05, 0.09) == "PASS"
    assert pb._status(g, 0.12, 0.05, 0.14) == "FAIL"
    s = next(x for x in pb.GATES if x.name == "S2_spearman")
    assert pb._status(s, 0.95, 0.85, 0.99) == "HOLD"


def test_verdict_go_stop_hold_and_max_viable_k():
    def cell(s):
        return {"status": s}

    v = pb.verdict({2: cell("PASS"), 8: cell("PASS"), 32: cell("PASS")}, 32)
    assert v["verdict"] == "GO" and v["max_viable_k"] == 32
    v = pb.verdict({2: cell("PASS"), 8: cell("FAIL"), 32: cell("PASS")}, 32)
    assert v["verdict"] == "STOP" and v["max_viable_k"] == 2
    v = pb.verdict({2: cell("PASS"), 8: cell("HOLD")}, 8)
    assert v["verdict"] == "HOLD" and v["max_viable_k"] == 2
    # A missing required cell can never GO; cells above the target are ignored.
    assert pb.verdict({}, 256)["verdict"] == "HOLD"
    assert pb.verdict({2: cell("PASS"), 512: cell("FAIL")}, 256)["verdict"] == "GO"


def test_thresholds_are_the_preregistered_values():
    got = {g.name: (g.op, g.threshold, g.kind) for g in pb.GATES}
    assert got["G1_flip"] == ("<=", 0.10, "hard")
    assert got["G2_primacy"] == ("abs<=", 0.05, "hard")
    assert got["G3_slot_tv"] == ("<=", 0.10, "hard")
    assert got["G4_logit_bias"] == ("<=", 0.15, "hard")
    assert got["G5_family"] == ("<=", 0.05, "hard")
    assert got["G8_debias"] == ("<=", 0.03, "hard")
    assert (pb.MIN_ITEMS, pb.MIN_RUNS) == (100, 12)


# ---- controls -------------------------------------------------------------


def test_content_null_prior_is_slot_not_code_when_codes_are_decoupled():
    k = 8
    items = []
    rng = random.Random(1)
    for i in range(150):
        runs = []
        for fam, d2n in pb.build_battery(k, 0, f"n{i}"):
            codes = pb.random_code_assignment(k, 84, f"{i}{fam}{d2n[:2]}")
            order = sorted(range(k), key=lambda s: codes[s])
            rank_of_slot = {s: r for r, s in enumerate(order)}
            disp = [0.0] * k
            disp[0] = 3.0  # slot prior only
            scores = _natural(d2n, disp)
            runs.append(pb.Run(fam, d2n, scores, [rank_of_slot[s] for s in range(k)]))
        items.append(pb.ItemRecord(f"n{i}", k, rng.randrange(k), runs))
    res = pb.prior_decomposition(items)
    assert res["separable"] and res["dominant"] == "slot"
    assert res["slot_tv"] > 0.3 > res["code_tv"]


def test_content_null_prior_is_code_when_the_label_carries_it():
    k = 8
    items = []
    for i in range(150):
        runs = []
        for fam, d2n in pb.build_battery(k, 0, f"n{i}"):
            codes = pb.random_code_assignment(k, 84, f"{i}{fam}{d2n[:2]}")
            slot_with_best = min(range(k), key=lambda s: codes[s])
            rank_of_slot = {s: r for r, s in enumerate(sorted(range(k), key=lambda s: codes[s]))}
            disp = [0.0] * k
            disp[slot_with_best] = 3.0  # the model likes the lowest code index
            runs.append(
                pb.Run(fam, d2n, _natural(d2n, disp), [rank_of_slot[s] for s in range(k)])
            )
        items.append(pb.ItemRecord(f"n{i}", k, 0, runs))
    res = pb.prior_decomposition(items)
    assert res["dominant"] == "code" and res["code_tv"] > 0.3 > res["slot_tv"]


def test_unseparable_prior_is_reported_as_such():
    items = make_items(first_slot, null=True, n=60)
    res = pb.prior_decomposition(items)
    assert not res["separable"] and res["dominant"] == "position_or_code"


def test_hard_distractors_are_more_similar_than_random_and_never_duplicate():
    pool = [f"alpha beta {i}" for i in range(20)] + [f"zzz qqq {i}" for i in range(20)]
    texts, gold = pb.build_hard_item(["alpha beta gold", "other"], 0, pool, 12)
    assert len(texts) == len(set(texts)) == 12 and gold == 0
    assert all(t.startswith("alpha beta") for t in texts[2:])
    with pytest.raises(ValueError, match="exhausted"):
        pb.build_hard_item(["a", "b"], 0, pool, 100)
    with pytest.raises(ValueError, match="smaller"):
        pb.build_hard_item(["a", "b", "c"], 0, pool, 2)


# ---- train-time helpers ---------------------------------------------------


def test_balanced_gold_slots_are_balanced_and_orders_honor_the_slot():
    slots = pb.balanced_gold_slots(1000, 8, 0)
    counts = [slots.count(s) for s in range(8)]
    assert max(counts) - min(counts) <= 1
    for order in pb.training_orders(32, 5, 17, 6, "x")[:1]:
        assert order[17] == 5
    orders = pb.training_orders(32, 5, 17, 6, "x")
    assert len({tuple(o) for o in orders}) == len(orders) == 6


def test_randomized_ids_are_unique_fixed_width_and_not_sorted_by_position():
    ids = pb.randomized_ids(256, "e1")
    assert len(set(ids)) == 256 and len({len(i) for i in ids}) == 1
    assert ids != sorted(ids)
    assert pb.randomized_ids(256, "e1") == ids != pb.randomized_ids(256, "e2")
    with pytest.raises(ValueError):
        pb.randomized_ids(10**6, "x", width=2)


def test_random_code_assignment_respects_capacity():
    codes = pb.random_code_assignment(84, 84, "a")
    assert sorted(codes) == list(range(84))
    with pytest.raises(ValueError, match="exceed"):
        pb.random_code_assignment(85, 84, "a")


def test_consistency_loss_is_zero_iff_permutations_agree():
    same = [[1.0, 2.0, 0.5]] * 4
    assert pb.consistency_loss(same) == pytest.approx(0.0, abs=1e-12)
    assert pb.consistency_loss([[3.0, 0, 0], [0, 3.0, 0]]) > 0.1


def test_symmetric_ce_penalises_a_slot_biased_model_and_not_an_invariant_one():
    inv = [[0.0, 0.0, 4.0]] * 3  # gold=2 in canonical ids for every order
    biased = [[0.0, 0.0, 4.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]]
    assert pb.symmetric_ce(inv, 2) < pb.symmetric_ce(biased, 2) - 1.0


# ---- candidate-wise tree mask --------------------------------------------


def _roles(order, n_cand_lens):
    roles = ["context"]
    lens = [7]
    cand_ids = [None]
    for nat in order:
        roles.append("cand")
        lens.append(n_cand_lens[nat])
        cand_ids.append(nat)
    roles.append("context")
    lens.append(5)
    cand_ids.append(None)
    for nat in order:
        roles.append("slot")
        lens.append(4)
        cand_ids.append(nat)
    return roles, lens, cand_ids


@pytest.mark.parametrize("mask", ["tree", "cand_tree"])
def test_attention_spec_slots_see_prefix_candidates_and_themselves_only(mask):
    lens = {0: 3, 1: 9, 2: 5, 3: 2}
    roles, seg_lens, cand_ids = _roles([2, 0, 3, 1], lens)
    sees, start = pb.attention_spec(roles, seg_lens, mask)
    slot_idx = [i for i, r in enumerate(roles) if r == "slot"]
    cand_idx = [i for i, r in enumerate(roles) if r == "cand"]
    for i in slot_idx:
        assert set(sees[i]) == {0, *cand_idx, cand_idx[-1] + 1, i}
        assert start[i] == start[slot_idx[0]]  # slots share one position range


def test_cand_tree_is_exactly_order_equivariant_and_plain_tree_is_not():
    lens = {0: 3, 1: 9, 2: 5, 3: 2}
    spec = {}
    for name, order in (("a", [0, 1, 2, 3]), ("b", [3, 1, 0, 2])):
        roles, seg_lens, cand_ids = _roles(order, lens)
        sees, start = pb.attention_spec(roles, seg_lens, "cand_tree")
        cand_pos = {cand_ids[i]: i for i, r in enumerate(roles) if r == "cand"}
        cand_view = {
            nat: ({cand_ids[j] for j in sees[i] if roles[j] == "cand"}, start[i])
            for nat, i in cand_pos.items()
        }
        slot_view = {
            cand_ids[i]: ({cand_ids[j] for j in sees[i] if roles[j] == "cand"}, start[i])
            for i, r in enumerate(roles)
            if r == "slot"
        }
        judge = next(i for i, r in enumerate(roles) if r == "context" and i > 0)
        spec[name] = (cand_view, slot_view, start[judge])
    assert spec["a"] == spec["b"]  # candidate positions, views and slot positions identical

    plain = {}
    for name, order in (("a", [0, 1, 2, 3]), ("b", [3, 1, 0, 2])):
        roles, seg_lens, cand_ids = _roles(order, lens)
        sees, start = pb.attention_spec(roles, seg_lens, "tree")
        plain[name] = {
            cand_ids[i]: ({cand_ids[j] for j in sees[i] if roles[j] == "cand"}, start[i])
            for i, r in enumerate(roles)
            if r == "cand"
        }
    assert plain["a"] != plain["b"]


def test_attention_spec_rejects_causal_and_candidate_free_layouts():
    with pytest.raises(ValueError):
        pb.attention_spec(["context", "cand", "slot"], [1, 1, 1], "causal")
    with pytest.raises(ValueError):
        pb.attention_spec(["context", "slot"], [1, 1], "tree")
