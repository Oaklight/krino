"""Large option sets: K = 2 ... 512 through schema, collator, model, loss, inference and the token budget."""

from __future__ import annotations

import pytest

from data.decision_v1 import DecisionV1Item
from model.src.option_budget import (
    OptionBudgetError,
    check_fits,
    max_options,
    max_uniform_option_tokens,
    option_budget,
)

KS = [2, 8, 32, 64, 128, 255, 256, 512]


def _texts(k, prefix="option"):
    return [f"{prefix} {i} " + "x" * (i % 7) for i in range(k)]  # unique, varying length


# ---- torch-free: schema and budget -----------------------------------------------------------


@pytest.mark.parametrize("k", KS)
def test_schema_accepts_k_options_for_choice_and_score(k):
    choice = DecisionV1Item("c", "ctx", _texts(k), {"type": "hard_choice", "index": k - 1})
    score = DecisionV1Item.score("s", "ctx", _texts(k), float(k - 1) - 0.5)
    assert len(choice.candidates) == len(score.candidates) == k


@pytest.mark.parametrize("k", [255, 256, 512])
def test_budget_counts_are_exact(k):
    b = option_budget(100, [10] * k)
    assert b.joint_tokens == 100 + k * 11 + 1
    assert b.pointwise_tokens == k * (100 + 10 + 1)
    assert b.shared_prefix_tokens == 100 + k * 11
    assert b.pointwise_forwards == k
    # one pass over a joint sequence vs K passes: quadratic pairs of the whole list, not K * cost-of-one
    assert b.joint_attention_pairs == b.joint_tokens * (b.joint_tokens + 1) // 2


def test_budget_hard_limits_for_a_32k_window():
    w = 32768
    assert max_options(option_tokens=16, context_tokens=2048, window=w) == (w - 2048 - 1) // 17 == 1807
    assert max_uniform_option_tokens(256, 2048, w) == (w - 2048 - 1) // 256 - 1 == 118
    # 256 options of 128 tokens do NOT fit a 32k window with a 2k context: refused, not cut.
    with pytest.raises(OptionBudgetError, match="256 options need 33025 tokens"):
        check_fits(2048, [128] * 256, w, min_context=2048)
    assert check_fits(2048, [118] * 256, w).joint_tokens <= w


def test_budget_refuses_when_only_the_context_minimum_is_missing():
    assert check_fits(0, [30] * 256, 8000, min_context=63).n_options == 256  # tail 7937 + 63 = 8000
    with pytest.raises(OptionBudgetError):
        check_fits(0, [30] * 256, 8000, min_context=64)


# ---- torch-dependent -------------------------------------------------------------------------

try:
    import torch

    from data.decision_v1_collate import DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN, collate_decision_v1
    from data.decision_v1_split import permute_item
    from model.src.decision_v1_inference import predict_batch
    from model.src.joint_decision_model import JointDecisionModel
    from model.training.decision_v1_losses import decision_v1_loss
    from tests._decision_v1_stub import CausalCumsumBackbone, StubTokenizer


except ImportError:  # the torch-free tests above still run
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

def _tok():
    tok = StubTokenizer()
    tok.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return tok


def _model(abstention=True):
    torch.manual_seed(0)
    return JointDecisionModel(CausalCumsumBackbone(vocab_size=64, hidden_size=8), hidden_size=8, abstention=abstention)


def _fwd(model, b):
    return model(b.input_ids, b.attention_mask, b.candidate_positions, b.candidate_mask, b.decision_positions)


@needs_torch
@pytest.mark.parametrize("k", KS)
def test_every_option_gets_its_own_marker_position_and_an_exact_score_vector(k):
    items = [DecisionV1Item("a", "ctx", _texts(k), {"type": "hard_choice", "index": k // 2})]
    batch = collate_decision_v1(items, _tok())
    assert batch.candidate_mask.sum().item() == k
    pos = batch.candidate_positions[0].tolist()
    assert len(set(pos)) == k and pos == sorted(pos)  # unique, ascending
    assert bool((batch.input_ids[0, pos] == _tok().convert_tokens_to_ids(DEFAULT_CEND_TOKEN)).all())
    assert batch.input_ids[0, batch.decision_positions[0]].item() == _tok().convert_tokens_to_ids(DEFAULT_DECIDE_TOKEN)
    out = _fwd(_model(), batch)
    assert out["cand_probs"].shape == (1, k)  # one probability per option: nothing summarised or dropped
    assert out["cand_probs"].sum().item() == pytest.approx(1.0, abs=1e-4)


@needs_torch
@pytest.mark.parametrize("k", [64, 256, 512])
def test_mixed_k_batch_pads_and_masks_without_leaking(k):
    items = [
        DecisionV1Item("s", "ctx", _texts(2), {"type": "hard_choice", "index": 0}),
        DecisionV1Item("l", "ctx", _texts(k), {"type": "hard_choice", "index": k - 1}),
        DecisionV1Item.score("r", "ctx", _texts(k), 0.5),
    ]
    batch = collate_decision_v1(items, _tok())
    out = _fwd(_model(), batch)
    assert out["cand_probs"][0, 2:].abs().sum().item() == 0.0  # padded slots get no mass
    assert torch.allclose(out["cand_probs"].sum(-1), torch.ones(3), atol=1e-4)
    losses = decision_v1_loss(out, batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


@needs_torch
@pytest.mark.parametrize("k", [64, 256, 512])
def test_shuffle_and_reverse_move_target_and_teacher_with_the_option(k):
    item = DecisionV1Item("a", "ctx", _texts(k), {"type": "hard_choice", "index": 7}, metadata={"teacher_probs": [1.0 / k] * k})
    gold_text = item.candidates[7]
    for perm in (list(range(k))[::-1], torch.randperm(k, generator=torch.Generator().manual_seed(k)).tolist()):
        moved = permute_item(item, perm)
        assert moved.candidates[moved.target["index"]] == gold_text
        assert sorted(moved.candidates) == sorted(item.candidates)


@needs_torch
def test_k256_candidates_that_do_not_fit_raise_and_are_never_cut():
    long = ["w " * 40 for _ in range(256)]  # 80 stub tokens each
    item = DecisionV1Item("a", "ctx", long, {"type": "hard_choice", "index": 0})
    with pytest.raises(ValueError, match="already exceeds max_length"):
        collate_decision_v1([item], _tok(), max_length=8192)
    batch = collate_decision_v1([item], _tok())  # no cap: every candidate token is present
    assert batch.attention_mask.sum().item() == 256 * 81 + len("ctx") + 1


@needs_torch
def test_adversarial_one_huge_candidate_among_many_is_kept_whole():
    cands = _texts(256)
    cands[100] = "z" * 5000
    item = DecisionV1Item("a", "ctx", cands, {"type": "hard_choice", "index": 100})
    batch = collate_decision_v1([item], _tok())
    pos = batch.candidate_positions[0].tolist()
    assert pos[100] - pos[99] - 1 == 5000  # its full text sits between the two markers


@needs_torch
def test_context_truncation_is_reported_and_can_be_made_an_error():
    item = DecisionV1Item("a", "c" * 500, _texts(64), {"type": "hard_choice", "index": 0})
    tail = sum(len(t) + 1 for t in item.candidates) + 1
    batch = collate_decision_v1([item], _tok(), max_length=tail + 100)
    assert batch.context_tokens_dropped.tolist() == [400]
    assert batch.attention_mask.sum().item() == tail + 100
    with pytest.raises(ValueError, match="only 100 fit"):
        collate_decision_v1([item], _tok(), max_length=tail + 100, on_context_overflow="error")
    zero = collate_decision_v1([item], _tok(), max_length=tail)  # no room left for any context
    assert zero.context_tokens_dropped.tolist() == [500] and zero.attention_mask.sum().item() == tail
    assert collate_decision_v1([item], _tok()).context_tokens_dropped.tolist() == [0]


@needs_torch
@pytest.mark.parametrize("k", [32, 256])
def test_abstention_is_one_global_probability_independent_of_k(k):
    items = [
        DecisionV1Item("a", "ctx", _texts(k), {"type": "hard_choice", "index": 0}, abstain=True),
        DecisionV1Item("b", "ctx", _texts(k), {"type": "hard_choice", "index": 1}),  # no label: masked
    ]
    batch = collate_decision_v1(items, _tok())
    assert batch.abstain_mask.tolist() == [True, False]
    out = _fwd(_model(), batch)
    assert out["abstain_prob"].shape == (2,)
    assert torch.allclose(out["joint_candidate_probs"].sum(-1) + out["abstain_prob"], torch.ones(2), atol=1e-4)
    assert torch.isfinite(decision_v1_loss(out, batch)["abstain_loss"])


@needs_torch
def test_predict_batch_returns_the_full_vector_and_truncation_info_at_k256():
    items = [{"id": "x", "context": "ctx", "candidates": _texts(256)}, {"id": "y", "context": "c" * 900, "candidates": _texts(256)}]
    tail = sum(len(t) + 1 for t in _texts(256)) + 1
    r = predict_batch(_model(), _tok(), items, max_length=tail + 20)
    assert [x["n_candidates"] for x in r] == [256, 256] and all(len(x["candidate_probs"]) == 256 for x in r)
    assert [x["context_tokens_dropped"] for x in r] == [0, 900 - 20]
    assert sum(r[0]["candidate_probs"]) == pytest.approx(1.0, abs=1e-4)
