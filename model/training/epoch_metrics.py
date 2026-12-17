"""Torch-free helpers for legacy trainer epoch loss reporting."""

from __future__ import annotations

from typing import Any


def summarize_legacy_train(
    total: float,
    kl_total: float,
    ce_total: float,
    *,
    loss_denominator: int,
    task_denominator: int | None = None,
) -> dict[str, Any]:
    """Average legacy train losses over rows that actually entered each term.

    ``loss_denominator`` is the count of rows whose objective was included in
    ``total`` (rows that produced a differentiable loss and reached backward /
    the optimizer step).  ``task_denominator`` defaults to the same count and
    is used for the task-only ``kl_mean``/``ce_mean`` terms, which exclude
    abstention rows.  Both denominators are clamped to at least one, matching
    the library's empty-epoch convention.
    """
    loss_den = max(1, int(loss_denominator))
    task_den = max(1, int(task_denominator if task_denominator is not None else loss_denominator))
    return {
        "train_loss": total / loss_den,
        "kl_mean": kl_total / task_den,
        "ce_mean": ce_total / task_den,
    }
