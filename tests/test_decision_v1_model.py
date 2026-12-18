"""JointDecisionModel tests: shapes, masked softmax, gradients, single forward, no leakage."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN, collate_decision_v1
from model.src.joint_decision_model import JointDecisionModel, masked_softmax
from tests._decision_v1_stub import CallCountingBackbone, CausalCumsumBackbone, StubTokenizer


def _tokenizer():
    tok = StubTokenizer()
    tok.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return tok


def test_masked_softmax_sums_to_one_over_valid_entries_only():
    logits = torch.tensor([[1.0, 2.0, 3.0, 100.0], [0.5, 0.5, 100.0, 100.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    probs = masked_softmax(logits, mask)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2))
    assert bool((probs[:, -1] == 0).all())
    assert torch.allclose(probs[1, :2], torch.tensor([0.5, 0.5]))


def test_forward_produces_batch_by_nmax_probs_that_sum_to_one():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)

    items = [
        DecisionV1Item(id="a", context="c1", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(
            id="b", context="c2", candidates=["x", "y", "z"], target={"type": "hard_choice", "index": 1}
        ),
    ]
    batch = collate_decision_v1(items, tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )

    assert outputs["cand_logits"].shape == (2, 3)
    assert outputs["cand_probs"].shape == (2, 3)
    valid_sums = (outputs["cand_probs"] * batch.candidate_mask).sum(dim=-1)
    assert torch.allclose(outputs["cand_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(valid_sums, torch.ones(2), atol=1e-5)
    assert bool((outputs["cand_probs"][0, 2] == 0))  # padded candidate slot gets 0 probability


def test_one_forward_invocation_per_call():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)
    items = [DecisionV1Item(id="a", context="c", candidates=["x", "y", "z"], target={"type": "hard_choice", "index": 0})]
    batch = collate_decision_v1(items, tok)

    assert backbone.call_count == 0
    model(batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions)
    assert backbone.call_count == 1


def test_gradients_flow_to_backbone_and_heads():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)
    items = [
        DecisionV1Item(id="a", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(id="b", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 1}, abstain=True),
    ]
    batch = collate_decision_v1(items, tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )
    loss = outputs["cand_logits"].masked_fill(~batch.candidate_mask, 0.0).sum() + outputs["abstain_logit"].sum()
    loss.backward()

    assert backbone.embedding.weight.grad is not None
    assert backbone.embedding.weight.grad.abs().sum() > 0
    assert model.candidate_head.net[0].weight.grad is not None
    assert model.abstention_head.linear.weight.grad is not None


def test_abstention_head_can_be_disabled():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8, abstention=False)
    items = [DecisionV1Item(id="a", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0})]
    batch = collate_decision_v1(items, tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )
    assert "abstain_logit" not in outputs
    assert model.abstention_head is None


def test_joint_probabilities_combine_abstain_and_candidate_probs():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)
    items = [DecisionV1Item(id="a", context="c", candidates=["x", "y", "z"], target={"type": "hard_choice", "index": 0})]
    batch = collate_decision_v1(items, tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )
    q = outputs["abstain_prob"]
    total = outputs["joint_candidate_probs"].sum(dim=-1) + outputs["joint_abstain_prob"]
    assert torch.allclose(total, torch.ones(1), atol=1e-5)
    assert torch.allclose(outputs["joint_candidate_probs"].sum(dim=-1), 1.0 - q, atol=1e-5)


def test_noul_as_two_candidate_special_case_shapes_match_choice():
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)
    noul_item = DecisionV1Item.noul(id="n", context="is it red", label=True)
    choice_item = DecisionV1Item(id="c", context="pick", candidates=["x", "y", "z"], target={"type": "hard_choice", "index": 0})
    batch = collate_decision_v1([noul_item, choice_item], tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )
    # no separate noul head: row 0 is scored by the exact same candidate head/path as row 1
    assert outputs["cand_logits"].shape == (2, 3)
    assert bool(batch.candidate_mask[0].tolist() == [True, True, False])


def test_heads_match_a_non_float32_backbone_dtype():
    """A backbone loaded in bfloat16 (the common case for Qwen checkpoints,
    whose config pins a non-float32 torch_dtype) must not crash the heads
    with a dtype mismatch at the first matmul."""
    tok = _tokenizer()
    backbone = CallCountingBackbone(vocab_size=64, hidden_size=8).to(torch.bfloat16)
    model = JointDecisionModel(backbone, hidden_size=8)
    assert model.candidate_head.net[0].weight.dtype == torch.bfloat16
    assert model.abstention_head.linear.weight.dtype == torch.bfloat16

    items = [DecisionV1Item(id="a", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0})]
    batch = collate_decision_v1(items, tok)
    outputs = model(
        batch.input_ids, batch.attention_mask, batch.candidate_positions, batch.candidate_mask, batch.decision_positions
    )
    assert outputs["cand_probs"].dtype == torch.bfloat16


def test_cend_hidden_state_does_not_see_later_candidate_tokens():
    """The per-candidate [CEND] hidden state itself is causal: it is a
    function of tokens up to and including that [CEND] only. This is a
    property of the readout's candidate-local half, not of the final
    candidate logit -- the logit also mixes in the [DECIDE] state, which is
    deliberately global (it must see every candidate to support a joint
    softmax), so the logit itself legitimately changes when any candidate's
    text changes. See model/docs/decision-v1.md limitations.
    """
    tok = _tokenizer()
    backbone = CausalCumsumBackbone(vocab_size=64, hidden_size=8)

    base = DecisionV1Item(
        id="a", context="ctx", candidates=["first", "second"], target={"type": "hard_choice", "index": 0}
    )
    changed_later = DecisionV1Item(
        id="a", context="ctx", candidates=["first", "totally different text here"], target={"type": "hard_choice", "index": 0}
    )

    batch_base = collate_decision_v1([base], tok)
    batch_changed = collate_decision_v1([changed_later], tok)

    hidden_base = backbone(batch_base.input_ids, batch_base.attention_mask).hidden_states[-1]
    hidden_changed = backbone(batch_changed.input_ids, batch_changed.attention_mask).hidden_states[-1]

    pos0_base = int(batch_base.candidate_positions[0, 0])
    pos0_changed = int(batch_changed.candidate_positions[0, 0])
    assert torch.allclose(hidden_base[0, pos0_base], hidden_changed[0, pos0_changed], atol=1e-6)

    pos1_base = int(batch_base.candidate_positions[0, 1])
    pos1_changed = int(batch_changed.candidate_positions[0, 1])
    assert not torch.allclose(hidden_base[0, pos1_base], hidden_changed[0, pos1_changed], atol=1e-6)


def test_right_padding_does_not_change_a_shorter_items_outputs():
    """Batching a short item alongside a much longer one adds trailing
    padding after the short item's [DECIDE] token; that padding must not
    leak into the short item's own candidate/decision readout."""
    tok = _tokenizer()
    backbone = CausalCumsumBackbone(vocab_size=64, hidden_size=8)
    model = JointDecisionModel(backbone, hidden_size=8)

    short_item = DecisionV1Item(id="s", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0})
    long_item = DecisionV1Item(
        id="l",
        context="a very considerably longer context string than the short one",
        candidates=["x", "y", "z", "w"],
        target={"type": "hard_choice", "index": 0},
    )

    batch_alone = collate_decision_v1([short_item], tok)
    batch_with_long = collate_decision_v1([short_item, long_item], tok)
    assert batch_with_long.input_ids.shape[1] > batch_alone.input_ids.shape[1]

    out_alone = model(
        batch_alone.input_ids,
        batch_alone.attention_mask,
        batch_alone.candidate_positions,
        batch_alone.candidate_mask,
        batch_alone.decision_positions,
    )
    out_with_long = model(
        batch_with_long.input_ids,
        batch_with_long.attention_mask,
        batch_with_long.candidate_positions,
        batch_with_long.candidate_mask,
        batch_with_long.decision_positions,
    )

    n_short = int(batch_alone.candidate_mask[0].sum())
    assert torch.allclose(
        out_alone["cand_logits"][0, :n_short], out_with_long["cand_logits"][0, :n_short], atol=1e-5
    )
