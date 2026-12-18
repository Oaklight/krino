"""Torch-free regression tests for masked-row denominators."""

from __future__ import annotations

import pytest

from model.training.epoch_metrics import summarize_legacy_train


def test_loss_denominator_excludes_masked_rows():
    metrics = summarize_legacy_train(
        1.2, 0.8, 0.4, loss_denominator=2, task_denominator=2
    )
    assert metrics["train_loss"] == pytest.approx(0.6)
    assert metrics["kl_mean"] == pytest.approx(0.4)
    assert metrics["ce_mean"] == pytest.approx(0.2)


def test_residual_task_mean_and_objective_mean_use_their_own_counts():
    # One masked row contributed zero total loss, one answerable-head row
    # contributed 0.3, and two task rows contributed 1.2.
    metrics = summarize_legacy_train(
        1.2, 0.8, 0.4, loss_denominator=2, task_denominator=2
    )
    assert metrics["train_loss"] == pytest.approx(0.6)
    assert metrics["kl_mean"] == pytest.approx(0.4)
    # If the objective included only one row, the denominator is one -- never
    # the whole order including masked/skipped rows.
    assert summarize_legacy_train(
        1.2, 0.8, 0.4, loss_denominator=1, task_denominator=2
    )["train_loss"] == pytest.approx(1.2)


def test_pairwise_skipped_rows_do_not_inflate_denominator():
    metrics = summarize_legacy_train(
        0.9, 0.6, 0.3, loss_denominator=2
    )
    assert metrics["train_loss"] == pytest.approx(0.45)
    assert metrics["kl_mean"] == pytest.approx(0.3)
    assert metrics["ce_mean"] == pytest.approx(0.15)


def test_empty_denominator_is_zero_safe():
    metrics = summarize_legacy_train(0.0, 0.0, 0.0, loss_denominator=0)
    assert metrics == {"train_loss": 0.0, "kl_mean": 0.0, "ce_mean": 0.0}
