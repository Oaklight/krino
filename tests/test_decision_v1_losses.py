"""Loss tests: hard/soft CE agreement, masked abstention BCE, missing-label exclusion."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from model.training.decision_v1_losses import (
    abstention_bce_loss,
    decision_v1_loss,
    hard_choice_loss,
    soft_distribution_loss,
)


def test_soft_distribution_loss_matches_hard_choice_loss_on_one_hot_targets():
    logits = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 5.0]], requires_grad=True)
    target_index = torch.tensor([0, 2])
    target_probs = F.one_hot(target_index, num_classes=3).float()
    target_mask = torch.ones_like(target_probs, dtype=torch.bool)

    hard = hard_choice_loss(logits, target_index)
    soft = soft_distribution_loss(logits, target_probs, target_mask)
    assert torch.allclose(hard, soft, atol=1e-6)


def test_soft_distribution_loss_ignores_masked_padding_slots():
    # padded slot (index 2) has -inf logit and 0 target prob/mask; it must not
    # contribute nan or a nonzero term to the loss.
    logits = torch.tensor([[1.0, 2.0, float("-inf")]])
    target_probs = torch.tensor([[0.3, 0.7, 0.0]])
    target_mask = torch.tensor([[True, True, False]])
    loss = soft_distribution_loss(logits, target_probs, target_mask)
    assert torch.isfinite(loss)

    expected = -(0.3 * F.log_softmax(logits, dim=-1)[0, 0] + 0.7 * F.log_softmax(logits, dim=-1)[0, 1])
    assert torch.allclose(loss, expected, atol=1e-5)


def test_abstention_bce_excludes_missing_labels():
    abstain_logit = torch.tensor([2.0, -2.0, 0.0])
    abstain_labels = torch.tensor([1.0, 0.0, 1.0])  # row 2's label is a placeholder, must be excluded
    abstain_mask = torch.tensor([True, True, False])

    loss_with_mask = abstention_bce_loss(abstain_logit, abstain_labels, abstain_mask)
    loss_only_labeled = F.binary_cross_entropy_with_logits(abstain_logit[:2], abstain_labels[:2])
    assert torch.allclose(loss_with_mask, loss_only_labeled, atol=1e-6)

    # flipping the excluded row's placeholder label must not move the loss at all
    abstain_labels_flipped = abstain_labels.clone()
    abstain_labels_flipped[2] = 0.0
    loss_flipped = abstention_bce_loss(abstain_logit, abstain_labels_flipped, abstain_mask)
    assert torch.allclose(loss_with_mask, loss_flipped, atol=1e-6)


def test_abstention_bce_with_no_labeled_rows_is_zero_and_finite():
    abstain_logit = torch.tensor([2.0, -2.0], requires_grad=True)
    abstain_labels = torch.tensor([1.0, 0.0])
    abstain_mask = torch.tensor([False, False])
    loss = abstention_bce_loss(abstain_logit, abstain_labels, abstain_mask)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


class _Batch:
    def __init__(self, target_probs, target_mask, abstain_labels, abstain_mask):
        self.target_probs = target_probs
        self.target_mask = target_mask
        self.abstain_labels = abstain_labels
        self.abstain_mask = abstain_mask


def test_decision_v1_loss_combines_choice_and_abstain_components():
    outputs = {
        "cand_logits": torch.tensor([[1.0, 0.0]]),
        "abstain_logit": torch.tensor([0.5]),
    }
    batch = _Batch(
        target_probs=torch.tensor([[1.0, 0.0]]),
        target_mask=torch.tensor([[True, True]]),
        abstain_labels=torch.tensor([1.0]),
        abstain_mask=torch.tensor([True]),
    )
    result = decision_v1_loss(outputs, batch, abstain_weight=2.0)
    expected_total = result["choice_loss"] + 2.0 * result["abstain_loss"]
    assert torch.allclose(result["total"], expected_total)


def test_decision_v1_loss_without_abstention_head_only_has_choice_loss():
    outputs = {"cand_logits": torch.tensor([[1.0, 0.0]])}
    batch = _Batch(
        target_probs=torch.tensor([[1.0, 0.0]]),
        target_mask=torch.tensor([[True, True]]),
        abstain_labels=torch.tensor([0.0]),
        abstain_mask=torch.tensor([False]),
    )
    result = decision_v1_loss(outputs, batch)
    assert "abstain_loss" not in result
    assert torch.allclose(result["total"], result["choice_loss"])
