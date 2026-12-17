"""Tests for the torch-free training observability module.

These run on the CI interpreter (no torch, no matplotlib): the SVG renderer,
JSONL robustness, resume, backfill and run comparison are all stdlib.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from model.training.observability import (
    SCHEMA_VERSION,
    RunLogger,
    backfill_history,
    backfill_run_dir,
    build_run_meta,
    compare_runs,
    dataset_fingerprint,
    extract_series,
    file_fingerprint,
    items_fingerprint,
    last_progress,
    plot_training_curves,
    read_events,
    redact_path,
    write_backfill,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _meta(**overrides):
    values = {
        "name": "unit",
        "trainer": "unit_trainer",
        "config": {"lr": 1e-3, "epochs": 2},
        "seed": 42,
        "torch_seed": 42,
        "precision": {"backbone": "bf16", "head": "fp32"},
        "optimizer": {
            "name": "AdamW",
            "lr": 1e-3,
            "weight_decay": 0.01,
            "param_groups": [{"name": "heads", "lr": 1e-3, "params": 10}],
        },
        "scheduler": "linear_warmup+cosine",
        "max_grad_norm": 1.0,
        "batch": {
            "per_rank_rows": 8,
            "world_size": 1,
            "accumulation_steps": 1,
            "effective_batch_rows": 8,
            "batch_backbone": 0,
        },
        "dataset": {"kind": "items", "digest": "abc123", "n": 100},
    }
    values.update(overrides)
    return build_run_meta(**values)


def _write_trace(path: Path, steps: int = 3, epochs: int = 2, **meta_overrides):
    meta = _meta(**meta_overrides)
    logger = RunLogger(path, meta=meta, mode="w")
    for step in range(1, steps + 1):
        logger.log_step(
            step,
            epoch=1 if step <= steps // 2 else 2,
            global_step=step,
            loss=2.0 / step,
            losses={"choice": 1.5 / step, "noul": 2.5 / step},
            lr=1e-3 / step,
            grad_norm=4.0 / step,
            samples=8,
            rows=8,
            tokens={"real": 100 * step, "padded": 120 * step},
            elapsed_s=0.5,
            samples_per_s=16.0,
            tokens_per_s=200.0 * step,
        )
    for epoch in range(1, epochs + 1):
        logger.log_epoch(
            epoch,
            train={"loss": 2.0 / epoch, "losses": {"choice": 1.2, "noul": 2.1}},
            eval={
                "loss": 1.5 / epoch,
                "accuracy": 0.5 + 0.1 * epoch,
                "n_items": 20,
                "by_type": {
                    "choice": {"loss": 1.0, "accuracy": 0.6, "n_items": 10},
                    "noul": {"loss": 2.0, "accuracy": 0.4, "n_items": 10},
                },
            },
            lr=1e-3,
            elapsed_s=1.0,
            samples=16,
            samples_per_s=16.0,
        )
    logger.log_checkpoint("heads.pt", epoch=epochs, sha256="deadbeef", bytes=12)
    logger.log_end()
    logger.close()
    return meta


class TestMetadata:
    def test_run_header_is_complete_and_sanitized(self):
        meta = _meta()
        assert meta["schema"] == SCHEMA_VERSION
        assert meta["seed"] == 42
        assert meta["precision"]["backbone"] == "bf16"
        assert meta["optimizer"]["weight_decay"] == 0.01
        assert meta["batch"]["effective_batch_rows"] == 8
        assert meta["config_sha256"] is not None
        assert meta["git"]["commit"]
        machine = meta["machine"]
        assert "hostname" not in machine
        assert "user" not in machine
        assert "device_name" not in machine
        assert machine["device_type"] in ("cpu", "cuda")

    def test_redact_path_keeps_relative_and_basename_only(self):
        assert redact_path(REPO_ROOT / "model" / "x.py") == "model/x.py"
        assert redact_path("/srv/private/run.jsonl") == "run.jsonl"
        assert redact_path(None) is None

    def test_metadata_redacts_absolute_path_strings(self):
        meta = _meta(
            config={"items": "/srv/private/data.jsonl", "model": "Qwen/Qwen3"},
            extra={"command": "python train.py --out /srv/private/run"},
        )
        assert meta["config"]["items"] == "data.jsonl"
        assert meta["config"]["model"] == "Qwen/Qwen3"
        assert meta["extra"]["command"] == "python train.py --out /srv/private/run"
        assert "/srv/private" not in json.dumps(meta["config"])

    def test_file_fingerprint_hides_absolute_path(self, tmp_path):
        data = tmp_path / "data.jsonl"
        data.write_text("a\n")
        entry = file_fingerprint(data)
        assert entry["name"] == "data.jsonl"
        assert entry["sha256"]
        assert str(tmp_path) not in json.dumps(entry)

    def test_dataset_fingerprint_is_order_independent_and_reports_missing(
        self, tmp_path
    ):
        a = tmp_path / "a.jsonl"
        b = tmp_path / "b.jsonl"
        a.write_text("a\n")
        b.write_text("b\n")
        first = dataset_fingerprint({"a": a, "b": b})
        second = dataset_fingerprint({"b": b, "a": a})
        assert first["digest"] == second["digest"]
        assert first["complete"] is True
        missing = dataset_fingerprint({"a": a, "gone": tmp_path / "gone.jsonl"})
        assert missing["complete"] is False
        assert missing["missing"] == ["gone"]

    def test_items_fingerprint_tracks_identity(self):
        class Item:
            def __init__(self, id, q_type, label):
                self.id = id
                self.question = {"type": q_type}
                self.source = "s"
                self.split = "train"
                self.label = label

        items = [Item("1", "choice", "a"), Item("2", "noul", True)]
        first = items_fingerprint(items)
        assert first["n"] == 2
        assert first["by_type"] == {"choice": 1, "noul": 1}
        assert first["digest"] == items_fingerprint(list(reversed(items)))["digest"]
        changed = items_fingerprint(
            [Item("1", "choice", "a"), Item("2", "noul", False)]
        )
        assert changed["digest"] != first["digest"]

    def test_nan_and_inf_become_null(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        with RunLogger(log, meta=_meta(), mode="w") as logger:
            logger.log_step(1, loss=float("nan"), grad_norm=float("inf"))
        record = read_events(log)["events"][1]
        assert record["loss"] is None
        assert record["grad_norm"] is None
        for line in log.read_text().splitlines():
            json.loads(
                line,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
            )


class TestWriterAndRobustness:
    def test_round_trip_and_series(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=4, epochs=2)
        read = read_events(log)
        assert read["skipped_lines"] == []
        kinds = [event["kind"] for event in read["events"]]
        assert kinds[0] == "run"
        assert kinds[-1] == "end"
        series = extract_series(read["events"])
        assert series["meta"]["seed"] == 42
        assert len(series["steps"]) == 4
        assert len(series["epochs"]) == 2
        assert len(series["checkpoints"]) == 1
        assert series["epochs"][1]["eval"]["by_type"]["choice"]["accuracy"] == 0.6
        seqs = [event["seq"] for event in read["events"]]
        assert seqs == sorted(seqs)

    def test_torn_tail_is_repaired_on_reopen(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=2, epochs=1)
        good = log.read_text()
        with log.open("a", encoding="utf-8") as handle:
            handle.write('{"schema": "krino.train.v1", "kind": "step", "loss": 1.')
        logger = RunLogger(log, resume=True)
        assert logger.repair == {
            "repaired": True,
            "trimmed_bytes": len(
                '{"schema": "krino.train.v1", "kind": "step", "loss": 1.'
            ),
        }
        logger.log_step(3, global_step=3, loss=0.5)
        logger.close()
        read = read_events(log)
        assert read["skipped_lines"] == []
        assert log.read_text().startswith(good)
        assert read["events"][-1]["seq"] == max(e["seq"] for e in read["events"])

    def test_malformed_middle_line_is_reported_not_fatal(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=1, epochs=1)
        lines = log.read_text().splitlines()
        lines.insert(2, "{not json")
        log.write_text("\n".join(lines) + "\n")
        read = read_events(log)
        assert len(read["skipped_lines"]) == 1
        assert len(read["events"]) == len(lines) - 1

    def test_resume_appends_same_run_and_records_cursor(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        meta = _meta()
        first = RunLogger(log, meta=meta, mode="w")
        first.log_step(1, epoch=1, global_step=1, loss=1.0)
        first.log_epoch(1, train={"loss": 1.0}, eval={"loss": 0.9, "accuracy": 0.5})
        first.close()
        ckpt = tmp_path / "epoch_001.pt"
        ckpt.write_bytes(b"weights")

        resumed = RunLogger(
            log,
            meta=_meta(name="unit-resume"),
            resume=True,
            loaded_checkpoint=ckpt,
            start_epoch=1,
            start_step=1,
            optimizer_state="fresh",
        )
        assert resumed.run_id == meta["run_id"]
        resumed.log_step(2, epoch=2, global_step=2, loss=0.8)
        resumed.close()

        read = read_events(log)
        kinds = [event["kind"] for event in read["events"]]
        assert kinds.count("run") == 1
        resume = next(e for e in read["events"] if e["kind"] == "resume")
        assert resume["resume"]["previous_progress"]["last_epoch"] == 1
        assert resume["resume"]["previous_progress"]["last_global_step"] == 1
        assert resume["resume"]["loaded_checkpoint"]["name"] == "epoch_001.pt"
        assert resume["resume"]["optimizer_state"] == "fresh"
        assert last_progress(read["events"])["last_global_step"] == 2
        assert [e["seq"] for e in read["events"]] == list(range(len(read["events"])))

    def test_fresh_mode_truncates_existing_trace(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=2, epochs=1)
        with RunLogger(log, meta=_meta(), mode="w") as logger:
            logger.log_end()
        events = read_events(log)["events"]
        assert [e["kind"] for e in events] == ["run", "end"]

    def test_checkpoint_digest_is_computed(self, tmp_path):
        ckpt = tmp_path / "model.pt"
        ckpt.write_bytes(b"abc")
        log = tmp_path / "metrics.jsonl"
        with RunLogger(log, meta=_meta(), mode="w") as logger:
            logger.log_checkpoint(ckpt, epoch=1)
        record = read_events(log)["events"][-1]
        assert record["path"] == "model.pt"
        assert record["bytes"] == 3
        assert record["sha256"]


class TestBackfill:
    def test_multitask_history(self, tmp_path):
        history = [
            {
                "epoch": 1,
                "train": {
                    "mean_loss": 1.2,
                    "n_items": 100,
                    "n_skipped": 2,
                    "n_steps": 10,
                },
                "elapsed_s": 5.0,
                "lr": 1e-3,
                "gpu_mem_gb": {"train": {"peak_allocated_gb": 1.0}},
                "eval": {
                    "aggregate": {
                        "mean_loss": 1.1,
                        "accuracy": 0.55,
                        "n_items": 50,
                        "correct": 28,
                    },
                    "by_type": {
                        "choice": {
                            "mean_loss": 1.0,
                            "accuracy": 0.6,
                            "n_items": 30,
                            "correct": 18,
                        },
                        "noul": {
                            "mean_loss": 1.3,
                            "accuracy": 0.45,
                            "n_items": 20,
                            "correct": 9,
                        },
                    },
                    "by_source": {
                        "s": {
                            "mean_loss": 1.1,
                            "accuracy": 0.55,
                            "n_items": 50,
                            "type": None,
                        }
                    },
                },
            }
        ]
        path = tmp_path / "history.json"
        path.write_text(json.dumps(history))
        meta, events = backfill_history(path)
        assert meta["backfill"]["source_format"] == "multitask"
        assert meta["backfill"]["unrecoverable"]
        assert events[0]["kind"] == "run"
        epoch = events[1]
        assert epoch["train"]["loss"] == 1.2
        assert epoch["train"]["samples"] == 100
        assert epoch["eval"]["by_type"]["choice"]["loss"] == 1.0
        assert epoch["backfilled"] is True
        assert epoch["grad_norm"] if "grad_norm" in epoch else None is None
        # No step events can be invented from an epoch-only history.
        assert all(event["kind"] != "step" for event in events)
        assert epoch["samples_per_s"] == pytest.approx(20.0)

    def test_residual_listwise_history(self, tmp_path):
        path = tmp_path / "history.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "n": 999,
                        "accuracy": 0.66,
                        "corrected": 0.47,
                        "by_type": {"choice": 0.52, "noul": 0.47, "score": 0.28},
                        "epoch": 1,
                        "train_loss": 0.175,
                        "kl_mean": 0.0006,
                        "ce_mean": 0.873,
                        "alpha": {"noul": 0.0, "choice": -0.005},
                    }
                ]
            )
        )
        meta, events = backfill_history(path)
        assert meta["backfill"]["source_format"] == "residual_listwise_paiwise"
        epoch = events[1]
        assert epoch["train"]["loss"] == 0.175
        assert epoch["train"]["losses"] == {"kl_mean": 0.0006, "ce_mean": 0.873}
        assert epoch["eval"]["corrected"] == 0.47
        assert epoch["eval"]["by_type"]["score"]["accuracy"] == 0.28

    def test_panel2_payload_with_and_without_steps(self, tmp_path):
        payload = {
            "rank": 0,
            "lr": 1e-3,
            "plan_sha256": "p" * 64,
            "step_losses": [1.0, 0.8],
            "steps_run": 2,
            "composition_per_step": [
                {
                    "epoch": 1,
                    "step": 1,
                    "rows": {"choice": 4, "noul": 4},
                    "tokens": {"choice": 10, "noul": 12},
                    "tokens_total": 22,
                },
                {
                    "epoch": 1,
                    "step": 2,
                    "rows": {"choice": 4, "noul": 4},
                    "tokens": {"choice": 11, "noul": 11},
                    "tokens_total": 22,
                },
            ],
            "val_counts": {"all": [5, 10], "type:choice": [3, 5], "source:s": [5, 10]},
            "epoch_mean_loss": 0.9,
        }
        path = tmp_path / "shard_0.json"
        path.write_text(json.dumps(payload))
        meta, events = backfill_history(path)
        steps = [e for e in events if e["kind"] == "step"]
        assert len(steps) == 2
        assert steps[0]["tokens"]["real"] == 22
        assert steps[0]["lr"] is None
        assert steps[0]["grad_norm"] is None
        epoch = next(e for e in events if e["kind"] == "epoch")
        assert epoch["train"]["loss"] == pytest.approx(0.9)
        assert epoch["eval"]["accuracy"] == pytest.approx(0.5)
        assert epoch["eval"]["by_type"]["choice"]["accuracy"] == pytest.approx(0.6)

        summary = tmp_path / "shard_1.json"
        summary.write_text(
            json.dumps(
                {
                    "rank": 0,
                    "lr": 1e-3,
                    "epoch_mean_loss": 1.1,
                    "val_counts": {"all": [2, 4]},
                }
            )
        )
        _, simple_events = backfill_history(summary)
        epoch = next(e for e in simple_events if e["kind"] == "epoch")
        assert epoch["train"]["loss"] == 1.1
        assert epoch["eval"]["accuracy"] == 0.5

    def test_run_dir_combines_provenance_history_and_checkpoints(self, tmp_path):
        run = tmp_path / "run42"
        run.mkdir()
        (run / "provenance.json").write_text(
            json.dumps(
                {
                    "code_commit": "abc123",
                    "seed": 7,
                    "config": {"backbone": "m", "lr": 1e-3},
                    "plan_sha256": "plan",
                }
            )
        )
        (run / "history.json").write_text(
            json.dumps(
                [
                    {
                        "epoch": 1,
                        "accuracy": 0.6,
                        "corrected": 0.2,
                        "n": 5,
                        "train_loss": 1.0,
                        "by_type": {},
                    }
                ]
            )
        )
        (run / "steps.jsonl").write_text('{"step": 1, "loss": 1.0, "rows": 4}\n')
        (run / "checkpoint_10_shard_0.json").write_text(
            json.dumps(
                {
                    "step": 10,
                    "rank": 0,
                    "val_counts": {"all": [3, 6]},
                }
            )
        )
        meta, events = backfill_run_dir(run)
        assert meta["git"]["commit"] == "abc123"
        assert meta["seed"] == 7
        kinds = [event["kind"] for event in events]
        assert kinds.count("run") == 1
        assert kinds.count("step") == 1
        assert kinds.count("epoch") == 1
        checkpoint = next(e for e in events if e["kind"] == "checkpoint")
        assert checkpoint["extra"]["eval"]["accuracy"] == 0.5
        assert meta["backfill"]["sources"]
        out = tmp_path / "backfilled.jsonl"
        result = write_backfill(run, out)
        assert result["events"] == len(events)
        assert read_events(out)["skipped_lines"] == []

    def test_source_file_is_not_modified(self, tmp_path):
        path = tmp_path / "history.json"
        original = json.dumps(
            [{"epoch": 1, "accuracy": 0.5, "corrected": 0.1, "n": 2, "train_loss": 1.0}]
        )
        path.write_text(original)
        write_backfill(path, tmp_path / "out.jsonl")
        assert path.read_text() == original


class TestPlottingAndCli:
    def test_svg_plot_is_written_without_matplotlib(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "matplotlib", None)
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=3, epochs=2)
        result = plot_training_curves(log, out_dir=tmp_path / "plots", formats=("svg",))
        assert len(result["written"]) == 1
        svg = Path(result["written"][0]).read_text()
        assert "<svg" in svg
        assert "Training loss" in svg
        assert "Validation loss" in svg
        assert "train/loss" in svg

    def test_png_plot_when_matplotlib_available(self, tmp_path):
        pytest.importorskip("matplotlib")
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=3, epochs=2)
        result = plot_training_curves(
            log, out_dir=tmp_path / "plots", formats=("png", "svg")
        )
        png = [path for path in result["written"] if path.endswith(".png")]
        assert png
        assert Path(png[0]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_cli_plot_and_summary(self, tmp_path):
        log = tmp_path / "metrics.jsonl"
        _write_trace(log, steps=2, epochs=1)
        plot_cmd = [
            sys.executable,
            "-m",
            "model.training.observability",
            "plot",
            str(log),
            "--out-dir",
            str(tmp_path / "plots"),
            "--formats",
            "svg",
        ]
        completed = subprocess.run(
            plot_cmd, cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert completed.returncode == 0, completed.stderr
        assert (tmp_path / "plots" / "loss_curves.svg").exists()
        summary_cmd = [
            sys.executable,
            "-m",
            "model.training.observability",
            "summary",
            str(log),
        ]
        completed = subprocess.run(
            summary_cmd, cwd=REPO_ROOT, capture_output=True, text=True
        )
        assert completed.returncode == 0, completed.stderr
        payload = json.loads(completed.stdout)
        assert payload["n_steps"] == 2
        assert payload["meta"]["seed"] == 42


class TestCompare:
    def test_matched_runs_report_metric_deltas(self, tmp_path):
        base = tmp_path / "base.jsonl"
        cand = tmp_path / "cand.jsonl"
        _write_trace(base, steps=4, epochs=2)
        meta = _meta()
        with RunLogger(cand, meta=meta, mode="w") as logger:
            for step in range(1, 5):
                logger.log_step(
                    step,
                    epoch=1 if step <= 2 else 2,
                    global_step=step,
                    loss=1.5 / step,
                    lr=1e-3,
                    grad_norm=1.0,
                    samples=8,
                    rows=8,
                    elapsed_s=0.5,
                )
            for epoch in range(1, 3):
                logger.log_epoch(
                    epoch,
                    train={"loss": 1.5 / epoch},
                    eval={"loss": 1.0 / epoch, "accuracy": 0.6 + 0.1 * epoch},
                )
        report = compare_runs(base, cand)
        assert report["matched"] is True
        assert report["mismatches"] == []
        assert report["epochs"]["common"] == [1, 2]
        delta = report["epochs"]["deltas"]["1"]["eval/accuracy"]["delta"]
        assert delta == pytest.approx(0.1)
        assert report["steps"]["common"] == 4
        assert report["steps"]["last_step"]["delta_loss"] == pytest.approx(-0.125)

    def test_mismatched_seed_or_missing_metadata_is_not_matched(self, tmp_path):
        base = tmp_path / "base.jsonl"
        cand = tmp_path / "cand.jsonl"
        _write_trace(base, steps=1, epochs=1)
        _write_trace(cand, steps=1, epochs=1, seed=43)
        report = compare_runs(base, cand)
        assert report["matched"] is False
        assert any(
            m["field"] == "seed" and m["reason"] == "differs"
            for m in report["mismatches"]
        )

        # A backfilled trace has no live metadata; it must not claim a match.
        history = tmp_path / "history.json"
        history.write_text(
            json.dumps(
                [
                    {
                        "epoch": 2,
                        "accuracy": 0.7,
                        "corrected": 0.3,
                        "n": 4,
                        "train_loss": 0.9,
                    }
                ]
            )
        )
        backfilled = tmp_path / "backfilled.jsonl"
        write_backfill(history, backfilled)
        report = compare_runs(base, backfilled)
        assert report["matched"] is False
        assert any(m["reason"] == "missing" for m in report["mismatches"])

    def test_comparison_is_written_to_json(self, tmp_path):
        base = tmp_path / "a.jsonl"
        _write_trace(base, steps=1, epochs=1)
        out = tmp_path / "compare.json"
        report = compare_runs(base, base, out_path=out)
        assert json.loads(out.read_text())["matched"] is True
        assert report["epochs"]["common"] == [1]
