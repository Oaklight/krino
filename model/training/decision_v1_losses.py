"""Losses for the joint decision-v1 model.

``target_probs``/``target_mask`` are produced by
``data.decision_v1_collate.collate_decision_v1`` for both hard-choice items
(one-hot) and soft-distribution items (the given distribution), so
``soft_distribution_loss`` is the one function the trainer calls per batch;
``hard_choice_loss`` is kept as a direct index-target entry point (and as the
reference the soft-loss unit tests check agreement against).

Abstention is a Bernoulli BCE over whichever rows actually carry a label.
Rows with ``abstain=None`` (no label) are excluded by ``abstain_mask``, never
scored as "not abstaining" -- a model must not be penalized for predicting
abstain on an item nobody annotated for abstention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def hard_choice_loss(cand_logits: torch.Tensor, target_index: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy against an index target. ``cand_logits`` must
    already have -inf at invalid (padded) candidate slots."""
    return F.cross_entropy(cand_logits, target_index)


def soft_distribution_loss(
    cand_logits: torch.Tensor,
    target_probs: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy against a (possibly non-one-hot) distribution.

    Reduces exactly to ``hard_choice_loss`` when ``target_probs`` is one-hot.
    """
    log_probs = F.log_softmax(cand_logits, dim=-1)
    log_probs = log_probs.masked_fill(~target_mask, 0.0)
    per_item = -(target_probs * log_probs).sum(dim=-1)
    return per_item.mean()


def soft_kl_loss(
    cand_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """KL(teacher || model) over valid candidates, averaged over items.

    Equals ``soft_distribution_loss`` minus the teacher entropy, so the
    gradients are identical; the value differs by a constant per item and
    reaches zero when the model matches the teacher. Zero-probability teacher
    entries contribute 0 (``0 * log 0`` is taken as 0).
    """
    log_q = F.log_softmax(cand_logits, dim=-1).masked_fill(~target_mask, 0.0)
    safe_p = teacher_probs.clamp_min(1e-12)
    log_p = torch.where(teacher_probs > 0, safe_p.log(), torch.zeros_like(safe_p))
    per_item = (
        (teacher_probs * (log_p - log_q)).masked_fill(~target_mask, 0.0).sum(dim=-1)
    )
    return per_item.mean()


def abstention_bce_loss(
    abstain_logit: torch.Tensor,
    abstain_labels: torch.Tensor,
    abstain_mask: torch.Tensor,
) -> torch.Tensor:
    """BCE over rows with a real abstain label only; missing labels are
    excluded via ``abstain_mask``, never treated as a negative."""
    if not bool(abstain_mask.any()):
        return abstain_logit.sum() * 0.0
    logits = abstain_logit[abstain_mask]
    labels = abstain_labels[abstain_mask]
    return F.binary_cross_entropy_with_logits(logits, labels)


def decision_v1_loss(
    outputs: dict[str, torch.Tensor],
    batch,
    abstain_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Combine the candidate CE and (if present) the abstention BCE.

    ``batch`` is a ``data.decision_v1_collate.DecisionV1Batch`` (or anything
    with the same field names).
    """
    choice_loss = soft_distribution_loss(outputs["cand_logits"], batch.target_probs, batch.target_mask)
    result = {"choice_loss": choice_loss, "total": choice_loss}

    if "abstain_logit" in outputs:
        abstain_loss = abstention_bce_loss(outputs["abstain_logit"], batch.abstain_labels, batch.abstain_mask)
        result["abstain_loss"] = abstain_loss
        result["total"] = choice_loss + abstain_weight * abstain_loss

    return result
