"""Regression tests for the matched batched benchmark entry point."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from model.scripts import bench_candidate_local_batched as bench  # noqa: E402


class _ToyModel:
    """Two entries share a prefix graph across orders within each item."""

    def __init__(self, execution):
        self.execution = execution
        self.backbone = torch.nn.Linear(2, 2, bias=False)
        self.head = torch.nn.Linear(2, 2, bias=False)
        self.device = torch.device("cpu")

    def _scores(self, item, orders):
        prefix = self.head(self.backbone(item["x"]))
        return [prefix * float(index + 1) for index in range(len(orders))]

    def scores_many(self, item, orders, *, grad):
        return self._scores(item, orders), [{"tokens": 1} for _ in orders]

    def scores_batch_many(self, entries, *, grad):
        return [
            (self._scores(item, orders), [{"tokens": 1} for _ in orders])
            for item, orders in entries
        ]


def _entries():
    return [
        ({"x": torch.tensor([1.0, 2.0])}, [[0, 1], [1, 0]]),
        ({"x": torch.tensor([3.0, 4.0])}, [[0, 1], [1, 0]]),
    ]


def test_item_and_batched_backward_have_identical_gradients():
    entries = _entries()
    item = _ToyModel("item")
    batched = _ToyModel("batched")
    batched.backbone.load_state_dict(item.backbone.state_dict())
    batched.head.load_state_dict(item.head.state_dict())

    bench.run_once(item, entries, grad=True)
    bench.run_once(batched, entries, grad=True)

    for left, right in zip(item.backbone.parameters(), batched.backbone.parameters()):
        assert torch.allclose(left.grad, right.grad, atol=1e-7, rtol=0)
    for left, right in zip(item.head.parameters(), batched.head.parameters()):
        assert torch.allclose(left.grad, right.grad, atol=1e-7, rtol=0)


def test_even_repeat_median_averages_middle_times(monkeypatch):
    model = _ToyModel("item")
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench, "run_once", lambda *args, **kwargs: ([], []))
    values = iter([0.0, 1.0, 10.0, 13.0])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(values))

    result = bench.measure(model, _entries(), grad=False, repeats=2)

    assert result["median_s"] == 2.0
    assert result["min_s"] == 1.0


def test_build_items_uses_synthetic_content_free_pool(monkeypatch):
    captured = {}

    def fake_load_plan(*args, **kwargs):
        return [{"id": "row", "texts": ["gold"]}], {}

    def fake_pool(max_k):
        captured["max_k"] = max_k
        return [f"synthetic-{index}" for index in range(max_k)]

    def fake_cells(items, *, pool, choice_ks, seed, distractors, pool_provenance):
        captured["pool"] = pool
        captured["provenance"] = pool_provenance
        return [
            {"id": "cell", "gold": 0, "texts": ["gold", pool[0]]}
            for _ in choice_ks
        ]

    monkeypatch.setattr(bench.matched, "load_plan", fake_load_plan)
    monkeypatch.setattr(bench.matched, "synthetic_distractor_pool", fake_pool)
    monkeypatch.setattr(bench.matched, "build_eval_cells", fake_cells)
    monkeypatch.setattr(bench.pb, "training_orders", lambda *args: [[0, 1]])

    items = bench.build_items("plan", "sha", [2, 4], 1, 42)

    assert captured["max_k"] == 4
    assert captured["pool"][0] == "synthetic-0"
    assert captured["provenance"] == "synthetic_content_free"
    assert len(items) == 2
