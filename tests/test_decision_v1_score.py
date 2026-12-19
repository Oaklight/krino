"""Unified score readout: schema, collator, loss, model, inference and converter for score items."""

from __future__ import annotations

import math

import pytest

from data.decision_v1 import DecisionV1Item, DecisionV1ValidationError, score_label_kind
from data.decision_v1_convert import convert_row, convert_rows
from data.decision_v1_split import permute_item

RUBRIC = ["none", "mild", "moderate", "severe"]


def _score(value, id="s", levels=RUBRIC):
    return DecisionV1Item.score(id=id, context="ctx", levels=levels, value=value)


# ---- schema ---------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 0.0, 1, 2.5, 3, 3.0])
def test_score_value_inside_level_range_is_valid(value):
    assert _score(value).is_score


@pytest.mark.parametrize("value", [-0.01, 3.01, 4, float("nan"), float("inf"), True, "1", None])
def test_score_value_outside_range_or_not_numeric_is_rejected(value):
    with pytest.raises(DecisionV1ValidationError):
        _score(value)


def test_ordinal_boundaries_are_levels_not_fractional():
    assert score_label_kind(_score(0)) == "level"
    assert score_label_kind(_score(3.0)) == "level"
    assert score_label_kind(_score(0.4)) == "fractional"
    assert score_label_kind(_score(2.9999)) == "fractional"


def test_score_round_trips_and_legacy_items_serialize_unchanged():
    item = _score(1.5)
    assert DecisionV1Item.from_dict(item.to_dict()).target == {"type": "score", "value": 1.5}
    legacy = DecisionV1Item.noul("n", "ctx", label=False)
    assert set(legacy.to_dict()) == {"id", "context", "candidates", "target", "abstain", "metadata"}
    assert not legacy.is_score


def test_score_label_kind_rejects_non_score_item():
    with pytest.raises(ValueError):
        score_label_kind(DecisionV1Item.noul("n", "ctx"))


# ---- permutation ----------------------------------------------------------------------------


def test_score_items_cannot_be_permuted_but_choice_items_still_follow_the_permutation():
    with pytest.raises(ValueError, match="cannot be permuted"):
        permute_item(_score(1.0), [3, 2, 1, 0])
    choice = DecisionV1Item(id="c", context="x", candidates=["a", "b", "c"], target={"type": "hard_choice", "index": 2})
    moved = permute_item(choice, [2, 0, 1])
    assert moved.candidates[moved.target["index"]] == "c"


# ---- torch-dependent ------------------------------------------------------------------------

try:
    import torch

    from data.decision_v1_collate import DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN, collate_decision_v1
    from model.src.decision_v1_inference import predict_batch
    from model.src.joint_decision_model import JointDecisionModel
    from model.training.decision_v1_losses import (
        decision_v1_loss,
        expected_level,
        rps_loss,
        score_mean_loss,
        soft_distribution_loss,
    )
    from tests._decision_v1_stub import CallCountingBackbone, CausalCumsumBackbone, StubTokenizer


except ImportError:  # the torch-free tests above still run
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

def _tok():
    tok = StubTokenizer()
    tok.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return tok


def _model(causal=False):
    # CallCountingBackbone ignores context (every candidate gets the same state); the cumsum one does not.
    torch.manual_seed(0)
    backbone = (CausalCumsumBackbone if causal else CallCountingBackbone)(vocab_size=64, hidden_size=8)
    return JointDecisionModel(backbone, hidden_size=8)


def _forward(model, batch):
    return model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )


def _mixed_items():
    return [
        DecisionV1Item(id="c", context="pick", candidates=["a", "b", "c"], target={"type": "hard_choice", "index": 1}),
        DecisionV1Item.noul("n", "yes or no?", label=False),
        _score(2, id="lvl"),
        _score(1.25, id="frac"),
    ]


@needs_torch
def test_collator_marks_score_rows_and_does_not_fabricate_a_distribution_for_fractional():
    batch = collate_decision_v1(_mixed_items(), _tok())
    assert batch.score_mask.tolist() == [False, False, True, True]
    assert batch.fractional_mask.tolist() == [False, False, False, True]
    assert batch.ce_mask.tolist() == [True, True, True, False]
    assert batch.score_values.tolist()[2:] == [2.0, 1.25]
    assert batch.target_probs[2].tolist() == [0.0, 0.0, 1.0, 0.0]  # integer level: one-hot
    assert batch.target_probs[3].tolist() == [0.0, 0.0, 0.0, 0.0]  # fractional: nothing invented
    assert batch.target_probs[0].tolist() == [0.0, 1.0, 0.0, 0.0]  # choice unchanged


@needs_torch
def test_legacy_batch_without_score_fields_still_trains_through_the_loss():
    legacy = [DecisionV1Item(id="c", context="p", candidates=["a", "b"], target={"type": "hard_choice", "index": 0})]
    batch = collate_decision_v1(legacy, _tok())
    assert not batch.score_mask.any() and batch.ce_mask.all()
    stripped = type(batch)(**{**batch.__dict__, "score_mask": None, "score_values": None, "fractional_mask": None, "ce_mask": None})
    out = _forward(_model(), batch)
    assert torch.allclose(decision_v1_loss(out, batch)["total"], decision_v1_loss(out, stripped)["total"])
    assert "score_loss" not in decision_v1_loss(out, batch)


@needs_torch
def test_choice_noul_and_score_share_one_forward_and_the_same_candidate_scorer():
    model = _model()
    batch = collate_decision_v1(_mixed_items(), _tok())
    out = _forward(model, batch)
    assert model.backbone.call_count == 1
    assert [n for n, _ in model.named_children()] == ["backbone", "candidate_head", "abstention_head"]  # no extra head
    assert torch.allclose(out["cand_probs"].sum(-1), torch.ones(4), atol=1e-5)
    assert out["expected_level"].shape == (4,)


@needs_torch
def test_expected_level_is_the_probability_weighted_level_and_stays_in_range():
    logits = torch.tensor([[0.0, 0.0, 0.0, float("-inf")], [50.0, 0.0, 0.0, 0.0], [-50.0, -50.0, -50.0, 50.0]])
    mask = torch.tensor([[True, True, True, False], [True] * 4, [True] * 4])
    e = expected_level(logits, mask)
    assert math.isclose(e[0].item(), 1.0, abs_tol=1e-6)  # uniform over 3 levels; padding excluded
    assert e[1].item() == pytest.approx(0.0, abs=1e-4)  # boundary: all mass on level 0
    assert e[2].item() == pytest.approx(3.0, abs=1e-4)  # boundary: all mass on top level


@needs_torch
def test_integer_score_level_uses_the_same_cross_entropy_as_hard_choice():
    logits = torch.randn(1, 4)
    mask = torch.ones(1, 4, dtype=torch.bool)
    hard = DecisionV1Item(id="h", context="x", candidates=RUBRIC, target={"type": "hard_choice", "index": 2})
    ref = soft_distribution_loss(logits, collate_decision_v1([hard], _tok()).target_probs, mask)
    batch = collate_decision_v1([_score(2.0)], _tok())
    got = decision_v1_loss({"cand_logits": logits}, batch)
    assert torch.allclose(got["choice_loss"], ref)
    assert "score_loss" not in got


@needs_torch
def test_fractional_loss_constrains_only_the_mean_and_is_zero_when_the_mean_matches():
    mask = torch.ones(1, 4, dtype=torch.bool)
    rows = torch.ones(1, dtype=torch.bool)
    value = torch.tensor([0.5])
    spread = torch.tensor([[0.0, 0.0, -50.0, -50.0]])  # 50/50 on levels 0 and 1 -> mean 0.5
    assert score_mean_loss(spread, mask, value, rows).item() == pytest.approx(0.0, abs=1e-6)
    far = torch.tensor([[-50.0, -50.0, -50.0, 50.0]])  # mean 3.0 -> ((3 - 0.5) / 3)^2
    assert score_mean_loss(far, mask, value, rows).item() == pytest.approx((2.5 / 3) ** 2, abs=1e-4)


@needs_torch
def test_fractional_rows_are_excluded_from_ce_and_mixed_batches_backprop():
    model = _model()
    batch = collate_decision_v1(_mixed_items(), _tok())
    out = _forward(model, batch)
    losses = decision_v1_loss(out, batch)
    ce_only = soft_distribution_loss(out["cand_logits"], batch.target_probs, batch.target_mask, batch.ce_mask)
    assert torch.allclose(losses["choice_loss"], ce_only)
    assert torch.isfinite(losses["total"]) and "score_loss" in losses
    losses["total"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.candidate_head.parameters())


@needs_torch
def test_all_fractional_batch_has_zero_ce_and_finite_gradients():
    model = _model()
    batch = collate_decision_v1([_score(0.5, id="a"), _score(2.5, id="b")], _tok())
    losses = decision_v1_loss(_forward(model, batch), batch)
    assert losses["choice_loss"].item() == 0.0
    losses["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.candidate_head.parameters())


@needs_torch
def test_training_on_a_fractional_label_moves_the_expected_level_toward_it():
    torch.manual_seed(1)
    model = _model(causal=True)
    batch = collate_decision_v1([DecisionV1Item.score(id="f", context="ctx", levels=["aa", "bb", "cc", "dd"], value=2.5)], _tok())
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    start = _forward(model, batch)["expected_level"].item()
    for _ in range(400):
        opt.zero_grad()
        decision_v1_loss(_forward(model, batch), batch)["total"].backward()
        opt.step()
    end = _forward(model, batch)["expected_level"].item()
    assert abs(end - 2.5) < 0.1 < abs(start - 2.5)


@needs_torch
def test_score_order_is_meaningful_expected_level_depends_on_rubric_position():
    model = _model(causal=True).eval()
    tok = _tok()
    forward = DecisionV1Item.score(id="f", context="ctx", levels=["aa", "bbb", "c", "dddd"], value=0)
    reverse = DecisionV1Item.score(id="r", context="ctx", levels=["dddd", "c", "bbb", "aa"], value=0)
    with torch.no_grad():
        a = _forward(model, collate_decision_v1([forward], tok))
        b = _forward(model, collate_decision_v1([reverse], tok))
    # Same four descriptions in reverse order is a different rubric: level i is not level 3 - i.
    assert not torch.allclose(a["cand_probs"].flip(-1), b["cand_probs"], atol=1e-6)


@needs_torch
def test_predict_batch_reports_expected_level_for_score_items_only():
    items = [
        {"id": "c", "context": "pick", "candidates": ["a", "b"]},
        {"id": "s", "context": "rate", "candidates": RUBRIC, "task": "score"},
        _score(1.5, id="s2"),
    ]
    c, s, s2 = predict_batch(_model(), _tok(), items)
    assert "expected_level" not in c and "task" not in c
    for rec in (s, s2):
        assert rec["task"] == "score" and len(rec["level_probs"]) == 4
        assert 0.0 <= rec["expected_level"] <= 3.0
        assert rec["expected_level"] == pytest.approx(sum(i * p for i, p in enumerate(rec["level_probs"])), abs=1e-5)


# ---- converter ------------------------------------------------------------------------------


def _row(label, criteria=None, **extra):
    return {
        "id": "r1",
        "state": "the state",
        "source": "src",
        "question": {"type": "score", "instructions": "rate it", "criteria": RUBRIC if criteria is None else criteria},
        "label": label,
        **extra,
    }


def test_converter_skips_score_by_default_to_keep_the_pinned_pool():
    item, skip, _ = convert_row(_row(1.0))
    assert item is None and skip == "score_type_not_converted"


def test_converter_builds_level_and_fractional_items_and_checks_the_label():
    lvl, skip, _ = convert_row(_row(2.0), include_score=True)
    assert skip is None and lvl.target == {"type": "score", "value": 2.0}
    assert lvl.candidates == RUBRIC and lvl.metadata["label_kind"] == "level"
    assert lvl.context == "the state\n\nrate it"
    frac, _, _ = convert_row(_row(1.4), include_score=True)
    assert frac.target["value"] == 1.4 and frac.metadata["label_kind"] == "fractional"
    for bad in (4.0, -1, "n/a", None):
        assert convert_row(_row(bad), include_score=True)[1] == "label_not_in_options"
    assert convert_row(_row(0, criteria=["only"]), include_score=True)[1] == "fewer_than_two_options"
    assert convert_row(_row(0, criteria=["a", " "]), include_score=True)[1] == "empty_candidate_text"


def test_converter_stats_keep_score_rows_without_teacher_and_drop_them_when_teacher_required():
    kept, stats = convert_rows([_row(1.0)], require_teacher=False, include_score=True)
    assert [i.id for i in kept] == ["r1"] and stats["kept_by_type"] == {"score": 1}
    dropped, stats = convert_rows([_row(1.0)], require_teacher=True, include_score=True)
    assert dropped == [] and stats["dropped"] == {"no_teacher_probs": 1}


# ---- polarity and RPS -----------------------------------------------------------------------

RISK = ["negligible", "low", "high", "critical"]  # higher level = worse
QUALITY = ["poor", "fair", "good", "excellent"]  # higher level = better


@needs_torch
def test_polarity_is_recorded_validated_and_never_changes_the_label_or_the_batch():
    risk = DecisionV1Item.score("r", "ctx", RISK, 3, metadata={"score_polarity": "higher_is_worse"})
    plain = DecisionV1Item.score("r", "ctx", RISK, 3)
    a, b = collate_decision_v1([risk], _tok()), collate_decision_v1([plain], _tok())
    assert risk.target == plain.target
    assert torch.equal(a.target_probs, b.target_probs) and torch.equal(a.score_values, b.score_values)
    with pytest.raises(DecisionV1ValidationError):
        DecisionV1Item.score("r", "ctx", RISK, 3, metadata={"score_polarity": "descending"})


@needs_torch
def test_negative_polarity_rubric_keeps_level_index_equal_to_rubric_position():
    # "critical" is the worst outcome and sits at the HIGHEST level; the expected level of a model sure of
    # "critical" is 3 -- a risk score is not inverted into a quality score.
    mask = torch.ones(1, 4, dtype=torch.bool)
    sure_critical = torch.tensor([[-50.0, -50.0, -50.0, 50.0]])
    assert expected_level(sure_critical, mask).item() == pytest.approx(3.0, abs=1e-4)
    assert RISK.index("critical") == 3 and QUALITY.index("excellent") == 3  # same coordinates, opposite meaning


def test_converter_does_not_guess_polarity_but_keeps_a_stated_one():
    plain, _, _ = convert_row(_row(3, criteria=RISK), include_score=True)
    assert "score_polarity" not in plain.metadata
    stated, _, _ = convert_row(_row(3, criteria=RISK, score_polarity="higher_is_worse"), include_score=True)
    assert stated.metadata["score_polarity"] == "higher_is_worse"
    bad, skip, _ = convert_row(_row(3, criteria=RISK, score_polarity="sideways"), include_score=True)
    assert bad is None and skip == "invalid_score_polarity"


@needs_torch
def test_rps_is_zero_on_the_gold_level_and_grows_with_distance():
    mask = torch.ones(1, 4, dtype=torch.bool)
    target = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    rows = torch.ones(1, dtype=torch.bool)
    at_gold = torch.tensor([[-50.0, -50.0, -50.0, 50.0]])
    near = torch.tensor([[-50.0, -50.0, 50.0, -50.0]])
    far = torch.tensor([[50.0, -50.0, -50.0, -50.0]])
    vals = [rps_loss(x, target, mask, rows).item() for x in (at_gold, near, far)]
    assert vals[0] == pytest.approx(0.0, abs=1e-5) and vals[0] < vals[1] < vals[2]
    assert vals[2] == pytest.approx(1.0, abs=1e-4)  # normalised to [0, 1]
    assert vals[1] == pytest.approx(1 / 3, abs=1e-4)  # cross-entropy would score near and far alike


@needs_torch
def test_rps_weight_is_off_by_default_and_skips_fractional_and_non_score_rows():
    model = _model()
    batch = collate_decision_v1(_mixed_items(), _tok())
    out = _forward(model, batch)
    assert "rps_loss" not in decision_v1_loss(out, batch)
    on = decision_v1_loss(out, batch, rps_weight=2.0)
    only_lvl = rps_loss(out["cand_logits"], batch.target_probs, batch.target_mask, torch.tensor([False, False, True, False]))
    assert torch.allclose(on["rps_loss"], only_lvl)
    base = decision_v1_loss(out, batch)["total"]
    assert torch.allclose(on["total"], base + 2.0 * only_lvl)
