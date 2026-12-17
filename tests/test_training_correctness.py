"""Deterministic regression tests for audited training arithmetic fixes.

These tests are tiny CPU-only models. They pin the corrected behaviour:

* batched-forward accumulation matches the per-item path in gradient scaling
  and optimizer-step count for arbitrary ``batch_backbone`` / ``accumulation_steps``;
* an accumulation window containing only skipped rows performs no optimizer
  step;
* Kendall uncertainty weighting applies one ``log_var / 2`` regularizer per
  active type per optimizer step and uses the per-type mean data term;
* evaluation can report the training objective separately from the legacy
  hard-label loss.

All tests skip when torch is unavailable; the torch-free suite covers the
metric-aggregation helpers.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from model.training.supervised import (  # noqa: E402
    _apply_uncertainty_weight,
    _eval_item,
    eval_epoch_detailed,
    train_epoch,
)


class _Item:
    def __init__(
        self,
        item_id,
        q_type="noul",
        label=True,
        n_options=2,
        teacher_probs=None,
        source="stub",
    ):
        self.id = item_id
        self.state = "state"
        self.speaker = "speaker"
        self.answer = "answer"
        self.source = source
        self.split = "train"
        self.teacher_probs = teacher_probs
        if q_type == "choice":
            criteria = {f"o{i}": f"option {i}" for i in range(n_options)}
            self.question = {
                "type": "choice",
                "instructions": "pick one",
                "criteria": criteria,
            }
        elif q_type == "score":
            self.question = {
                "type": "score",
                "instructions": "score",
                "criteria": [f"level {i}" for i in range(n_options)],
            }
        else:
            self.question = {"type": "noul", "instructions": "true?"}
        self.label = label


class _TinyHeads(nn.Module):
    """Learnable noul and choice heads; enough for both accumulation paths."""

    def __init__(self):
        super().__init__()
        self.noul = nn.Linear(1, 1)
        self.choice = nn.Linear(1, 2)

    def forward_noul(self, state, instructions, criteria=None):
        return self.noul(torch.ones(1, 1, dtype=self.noul.weight.dtype))

    def forward_choice(self, state, instructions, option_texts):
        x = torch.ones(1, 1, dtype=self.choice.weight.dtype)
        return self.choice(x).expand(1, len(option_texts)).clone()


class _FixedLogitModel(nn.Module):
    """Zero logits for every type, with one trainable scalar parameter."""

    def __init__(self, n_choice=3):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.n_choice = n_choice

    def forward_noul(self, state, instructions, criteria=None):
        return self.dummy.reshape(1, 1)

    def forward_choice(self, state, instructions, option_texts):
        return self.dummy.reshape(1, 1).expand(1, len(option_texts)) + 0.0

    def forward_score(self, state, instructions, levels):
        return self.dummy.reshape(1, 1).expand(1, len(levels)) + 0.0


class _RecordingOptimizer:
    """Optimizer shell that counts steps and keeps gradients for inspection."""

    def __init__(self, params):
        self.param_groups = [{"params": list(params), "lr": 0.1}]
        self.step_calls = 0
        self.zero_calls = 0
        self.captured_grads = {}

    def zero_grad(self, set_to_none: bool = True):
        self.zero_calls += 1
        if set_to_none:
            for p in self.param_groups[0]["params"]:
                p.grad = None
        else:
            for p in self.param_groups[0]["params"]:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)

    def step(self):
        self.step_calls += 1
        self.captured_grads = {
            id(p): None if p.grad is None else p.grad.detach().clone()
            for p in self.param_groups[0]["params"]
        }


def _state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize(
    "batch_backbone,accumulation_steps,n_items",
    [
        (16, 8, 16),
        (2, 5, 12),
        (4, 8, 19),
        (3, 4, 10),
    ],
)
def test_batch_backbone_matches_per_item_gradients_and_step_count(
    batch_backbone, accumulation_steps, n_items
):
    torch.manual_seed(7)
    base = _TinyHeads()
    items = []
    for i in range(n_items):
        if i % 3 == 2:
            items.append(_Item(f"c{i}", q_type="choice", label="o0", n_options=2))
        else:
            items.append(_Item(f"n{i}", q_type="noul", label=(i % 2 == 0)))

    per_item_model = _TinyHeads()
    per_item_model.load_state_dict(base.state_dict())
    per_item_opt = torch.optim.SGD(per_item_model.parameters(), lr=0.1, momentum=0.9)
    per_item_stats = train_epoch(
        per_item_model,
        list(items),
        per_item_opt,
        accumulation_steps=accumulation_steps,
        batch_backbone=0,
    )

    batched_model = _TinyHeads()
    batched_model.load_state_dict(base.state_dict())
    batched_opt = torch.optim.SGD(batched_model.parameters(), lr=0.1, momentum=0.9)
    batched_stats = train_epoch(
        batched_model,
        list(items),
        batched_opt,
        accumulation_steps=accumulation_steps,
        batch_backbone=batch_backbone,
    )

    expected_steps = math.ceil(n_items / accumulation_steps)
    assert per_item_stats["n_steps"] == expected_steps
    assert batched_stats["n_steps"] == expected_steps
    assert batched_stats["n_items"] == per_item_stats["n_items"] == n_items
    assert batched_stats["mean_loss"] == pytest.approx(
        per_item_stats["mean_loss"], abs=1e-6
    )
    for (name, before), after in zip(
        per_item_model.state_dict().items(), batched_model.state_dict().values()
    ):
        assert torch.allclose(
            before.detach(), after.detach(), atol=1e-6, rtol=1e-5
        ), name


@pytest.mark.parametrize("batch_backbone", [0, 2])
def test_skipped_only_accumulation_does_not_step(batch_backbone):
    model = _TinyHeads()
    log_vars = None
    optimizer = _RecordingOptimizer(
        list(model.parameters()) + (list(log_vars.values()) if log_vars else [])
    )
    before = _state(model)
    records = []
    skipped = [
        _Item(f"s{i}", q_type="choice", label="missing-label", n_options=2)
        for i in range(4)
    ]

    stats = train_epoch(
        model,
        skipped,
        optimizer,
        accumulation_steps=2,
        batch_backbone=batch_backbone,
        step_callback=records.append,
    )

    assert stats["n_items"] == 0
    assert stats["n_skipped"] == 4
    assert stats["n_steps"] == 0
    assert optimizer.step_calls == 0
    assert records == []
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_skipped_only_window_after_valid_step_does_not_update_adamw():
    model = _TinyHeads()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    records = []
    items = [
        _Item("valid", q_type="noul", label=True),
        _Item("skip0", q_type="choice", label="missing-label", n_options=2),
        _Item("skip1", q_type="choice", label="missing-label", n_options=2),
    ]

    stats = train_epoch(
        model,
        items,
        optimizer,
        accumulation_steps=2,
        batch_backbone=0,
        step_callback=records.append,
    )

    # First window has one valid + one skipped row -> one step. The second
    # window is skipped-only -> no step and no weight-decay update.
    assert stats["n_steps"] == 1
    assert [r["samples"] for r in records] == [1]


def test_uncertainty_weighting_regularizer_once_per_type_and_per_type_mean():
    model = _FixedLogitModel()
    log_vars = {
        "noul": nn.Parameter(torch.zeros(1)),
        "choice": nn.Parameter(torch.zeros(1)),
        "score": nn.Parameter(torch.zeros(1)),
    }
    optimizer = _RecordingOptimizer(
        list(model.parameters()) + list(log_vars.values())
    )
    items = [
        _Item("n", q_type="noul", label=True),
        _Item("c", q_type="choice", label="o0", n_options=3),
    ]

    train_epoch(
        model,
        items,
        optimizer,
        accumulation_steps=2,
        log_vars=log_vars,
    )

    nn_l = math.log(2.0)
    nc_l = math.log(3.0)
    # Data term is the per-type mean: mean_loss / (2 exp(log_var)); the
    # regularizer is log_var/2 once for each active type. At log_var=0:
    # d/d(log_var) = 0.5 - mean_loss/2.
    noul_grad = optimizer.captured_grads[id(log_vars["noul"])]
    choice_grad = optimizer.captured_grads[id(log_vars["choice"])]
    score_grad = optimizer.captured_grads[id(log_vars["score"])]
    assert noul_grad is not None
    assert choice_grad is not None
    assert noul_grad.item() == pytest.approx(0.5 - nn_l / 2, abs=1e-6)
    assert choice_grad.item() == pytest.approx(0.5 - nc_l / 2, abs=1e-6)
    # Score is not present in the step, so no regularizer touches it.
    assert score_grad is None or torch.count_nonzero(score_grad).item() == 0


def test_uncertainty_data_term_uses_per_type_mean_not_item_sum():
    loss = torch.tensor(2.0, requires_grad=True)
    log_var = nn.Parameter(torch.tensor([0.0]))
    two_items = _apply_uncertainty_weight(loss, log_var, count=2)
    assert two_items.item() == pytest.approx(0.5)
    one_item = _apply_uncertainty_weight(loss, log_var, count=1)
    assert one_item.item() == pytest.approx(1.0)


def test_eval_reports_training_objective_separately_from_legacy_loss():
    model = _FixedLogitModel()

    score_item = _Item("s", q_type="score", label=0, n_options=3)
    legacy, correct, details = _eval_item(
        model, score_item, score_loss="rps"
    )
    assert correct is True
    assert details is not None
    assert legacy == pytest.approx(math.log(3.0), abs=1e-6)
    assert details["objective_loss"] != pytest.approx(legacy, abs=1e-6)
    assert details["objective_loss"] == pytest.approx(5.0 / 18.0, abs=1e-6)

    choice_item = _Item(
        "c",
        q_type="choice",
        label="o0",
        n_options=2,
        teacher_probs={"o0": 0.5, "o1": 0.5},
    )
    legacy_c, correct_c, details_c = _eval_item(model, choice_item)
    assert correct_c is True
    assert details_c is not None
    assert legacy_c == pytest.approx(math.log(2.0), abs=1e-6)
    assert details_c["objective_loss"] == pytest.approx(0.0, abs=1e-6)

    stats = eval_epoch_detailed(model, [score_item, choice_item], score_loss="rps")
    agg = stats["aggregate"]
    assert agg["mean_loss"] == pytest.approx(math.log(3.0) / 2 + math.log(2.0) / 2)
    assert agg["mean_objective_loss"] == pytest.approx((5.0 / 18.0 + 0.0) / 2)
    assert stats["by_type"]["score"]["mean_objective_loss"] == pytest.approx(5.0 / 18.0)
