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
    row_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy against a (possibly non-one-hot) distribution.

    Reduces exactly to ``hard_choice_loss`` when ``target_probs`` is one-hot.
    ``row_mask`` (optional, [B] bool) restricts the mean to rows that have a
    distribution target; a batch with none yields a zero that still carries a
    gradient graph. ``None`` averages over every row, as before.
    """
    log_probs = F.log_softmax(cand_logits, dim=-1)
    log_probs = log_probs.masked_fill(~target_mask, 0.0)
    per_item = -(target_probs * log_probs).sum(dim=-1)
    if row_mask is None:
        return per_item.mean()
    if not bool(row_mask.any()):
        return log_probs.sum() * 0.0
    return per_item[row_mask].mean()


def expected_level(cand_logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    """E[level] = sum_i i * p_i under the softmax over the valid candidate slots. [B]"""
    masked = cand_logits.masked_fill(~target_mask, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    levels = torch.arange(cand_logits.shape[-1], device=cand_logits.device, dtype=probs.dtype)
    return (probs * levels).sum(dim=-1)


def score_mean_loss(
    cand_logits: torch.Tensor,
    target_mask: torch.Tensor,
    score_values: torch.Tensor,
    row_mask: torch.Tensor,
) -> torch.Tensor:
    """Squared error between the model's expected level and a fractional gold level.

    A fractional label is a mean; it does not determine a distribution over
    levels (an expected level of 0.5 fits 50/50 on levels 0 and 1, and
    also other spreads), so no distribution is fabricated and the loss
    constrains only the mean. The error is divided by ``n_levels - 1`` so the
    term lies in [0, 1] whatever the rubric length. Rows outside ``row_mask``
    contribute nothing; with no such row the result is a graph-carrying zero.
    """
    if not bool(row_mask.any()):
        return cand_logits.masked_fill(~target_mask, 0.0).sum() * 0.0
    span = (target_mask.sum(dim=-1) - 1).clamp_min(1).to(cand_logits.dtype)
    err = (expected_level(cand_logits, target_mask) - score_values.to(cand_logits.dtype)) / span
    return (err**2)[row_mask].mean()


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


def rps_loss(
    cand_logits: torch.Tensor,
    target_probs: torch.Tensor,
    target_mask: torch.Tensor,
    row_mask: torch.Tensor,
) -> torch.Tensor:
    """Ranked probability score between the level distribution and a level target.

    Mean over ``row_mask`` rows of sum_k (CDF_model(k) - CDF_target(k))^2 / (n - 1),
    k over the first n-1 levels. It penalises mass by how far it sits from the gold
    level, which cross-entropy does not. Needs a real distribution target, so it is
    applied to integer-level rows only, never to a fractional mean.
    """
    if not bool(row_mask.any()):
        return cand_logits.masked_fill(~target_mask, 0.0).sum() * 0.0
    probs = torch.softmax(cand_logits.masked_fill(~target_mask, float("-inf")), dim=-1)
    gap = probs.cumsum(-1) - target_probs.cumsum(-1)
    gap = gap.masked_fill(~target_mask, 0.0)  # the last real level is 0 anyway; padded slots drop out
    span = (target_mask.sum(dim=-1) - 1).clamp_min(1).to(probs.dtype)
    return ((gap**2).sum(-1) / span)[row_mask].mean()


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
    score_weight: float = 1.0,
    rps_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Combine the candidate CE, the fractional-score mean loss and (if present) the abstention BCE.

    Rows with a distribution target (hard choice, soft distribution, integer
    score level) share one cross-entropy. Fractional score rows take
    ``score_mean_loss`` instead and are excluded from the CE; the result has
    a ``score_loss`` key only when the batch carries fractional rows.
    ``rps_weight`` > 0 adds a ranked probability score on integer-level score
    rows (default off: research note 53 measured it lowering RPS while losing
    exact accuracy and quadratic-weighted kappa, so it is an opt-in arm).

    ``batch`` is a ``data.decision_v1_collate.DecisionV1Batch`` (or anything
    with the same field names).
    """
    ce_mask = getattr(batch, "ce_mask", None)
    choice_loss = soft_distribution_loss(outputs["cand_logits"], batch.target_probs, batch.target_mask, ce_mask)
    result = {"choice_loss": choice_loss, "total": choice_loss}

    fractional_mask = getattr(batch, "fractional_mask", None)
    if fractional_mask is not None and bool(fractional_mask.any()):
        score_loss = score_mean_loss(outputs["cand_logits"], batch.target_mask, batch.score_values, fractional_mask)
        result["score_loss"] = score_loss
        result["total"] = result["total"] + score_weight * score_loss

    score_mask = getattr(batch, "score_mask", None)
    if rps_weight > 0.0 and score_mask is not None:
        rps = rps_loss(outputs["cand_logits"], batch.target_probs, batch.target_mask, score_mask & batch.ce_mask)
        result["rps_loss"] = rps
        result["total"] = result["total"] + rps_weight * rps

    if "abstain_logit" in outputs:
        abstain_loss = abstention_bce_loss(outputs["abstain_logit"], batch.abstain_labels, batch.abstain_mask)
        result["abstain_loss"] = abstain_loss
        result["total"] = result["total"] + abstain_weight * abstain_loss

    return result
