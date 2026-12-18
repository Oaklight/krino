"""Trainer-side observability tests (torch-only, tiny CPU models).

The torch-free schema and backfill behaviour is covered in
``tests/test_observability.py``; these tests pin the wiring into
``model.training.supervised.train_epoch`` and ``train``.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from model.training.observability import (  # noqa: E402
    RunLogger,
    build_run_meta,
    extract_series,
    read_events,
)
from model.training.supervised import train, train_epoch  # noqa: E402


class _Item:
    def __init__(self, item_id, label=True):
        self.id = item_id
        self.state = "some state"
        self.question = {"type": "noul", "instructions": "is this true?"}
        self.label = label
        self.teacher_probs = None
        self.source = "stub"
        self.split = "train"


class _TinyModel(nn.Module):
    """One linear noul head, enough to run the per-item path."""

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 1)

    def forward_noul(self, state, instructions, criteria=None):
        return self.head(torch.zeros(1, 1))

    def save_heads(self, path):
        torch.save(self.state_dict(), path)


def _token_counter(item):
    return len(item.id) * 10


def test_train_epoch_emits_step_records_with_grad_norm_lr_and_tokens():
    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    items = [_Item(f"item-{i}", i % 2 == 0) for i in range(4)]
    records = []

    stats = train_epoch(
        model,
        items,
        optimizer,
        accumulation_steps=2,
        step_callback=records.append,
        epoch=3,
        global_step_start=10,
        token_counts=_token_counter,
    )

    assert stats["n_items"] == 4
    assert stats["n_steps"] == 2
    assert stats["by_type"]["noul"]["samples"] == 4
    assert len(records) == 2
    first = records[0]
    assert first["epoch"] == 3
    assert first["step"] == 1
    assert first["global_step"] == 11
    assert first["samples"] == 2
    assert first["rows"] == 2
    assert first["loss"] is not None
    assert first["losses"]["noul"] == pytest.approx(first["loss"])
    assert first["lr"] == pytest.approx(0.05)
    assert first["grad_norm"] is not None and first["grad_norm"] >= 0.0
    assert first["tokens"]["real"] == sum(_token_counter(item) for item in items[:2])
    assert first["tokens_per_s"] is not None
    assert records[1]["global_step"] == 12


def test_train_with_logger_writes_run_steps_epochs_and_checkpoints(tmp_path):
    torch.manual_seed(0)
    model = _TinyModel()
    items = [_Item("a", True), _Item("b", False)]
    trace = tmp_path / "metrics.jsonl"
    meta = build_run_meta(
        name="tiny",
        trainer="test",
        seed=42,
        precision={"heads": "fp32"},
        optimizer={"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
        batch={
            "per_rank_rows": 1,
            "accumulation_steps": 1,
            "world_size": 1,
            "effective_batch_rows": 1,
        },
    )
    ckpt = tmp_path / "checkpoints"
    ckpt.mkdir()
    logger = RunLogger(trace, meta=meta, mode="w")
    result = train(
        model,
        items,
        items,
        epochs=2,
        lr=1e-3,
        checkpoint_dir=ckpt,
        logger=logger,
        token_counts=_token_counter,
    )
    logger.log_end("completed")
    logger.close()

    events = read_events(trace)["events"]
    kinds = [event["kind"] for event in events]
    assert kinds.count("run") == 1
    assert kinds.count("step") == 4
    assert kinds.count("epoch") == 2
    assert kinds.count("checkpoint") >= 2
    series = extract_series(events)
    assert series["meta"]["seed"] == 42
    assert len(series["steps"]) == 4
    assert len(series["epochs"]) == 2
    assert series["epochs"][0]["train"]["loss"] == pytest.approx(
        result["history"][0]["train"]["mean_loss"]
    )
    assert series["epochs"][0]["eval"]["accuracy"] is not None
    # History.json is still written with its original shape.
    assert json.loads((ckpt / "history.json").read_text())[0]["epoch"] == 1


def test_resume_leg_appends_without_losing_prior_events(tmp_path):
    torch.manual_seed(0)
    trace = tmp_path / "metrics.jsonl"
    meta = build_run_meta(name="tiny", trainer="test", seed=42)
    first = RunLogger(trace, meta=meta, mode="w")
    train(
        _TinyModel(),
        [_Item("a", True)],
        [_Item("a", True)],
        epochs=1,
        logger=first,
    )
    first.close()
    before = read_events(trace)["events"]

    resumed = RunLogger(trace, resume=True, optimizer_state="fresh")
    train(
        _TinyModel(),
        [_Item("b", False)],
        [_Item("b", False)],
        epochs=1,
        logger=resumed,
    )
    resumed.close()
    events = read_events(trace)["events"]
    assert events[: len(before)] == before
    assert events[len(before)]["kind"] == "resume"
    assert all(event["run_id"] == meta["run_id"] for event in events)
    assert [event["seq"] for event in events] == list(range(len(events)))
    assert sum(1 for event in events if event["kind"] == "run") == 1
