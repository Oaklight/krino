"""Tests for the RQ3 multi-order/cross-K evaluator helpers (no model load)."""

import pytest

pytest.importorskip("torch")

from model.scripts import rq3_eval_orders_k as eo


def test_order_indices_canonical_reversed_and_deterministic_random():
    assert eo.order_indices("canonical", 5, "x") == [0, 1, 2, 3, 4]
    assert eo.order_indices("reversed", 5, "x") == [4, 3, 2, 1, 0]
    a = eo.order_indices("rand0", 5, "x")
    b = eo.order_indices("rand0", 5, "x")
    assert a == b and sorted(a) == [0, 1, 2, 3, 4]
    assert eo.order_indices("rand0", 5, "x") != eo.order_indices("rand1", 5, "x")
    with pytest.raises(ValueError):
        eo.order_indices("shuffle", 5, "x")
