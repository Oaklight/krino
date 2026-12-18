"""W&B backend tests: no package, account or network required."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from model.training.observability import (
    DEFAULT_WANDB_PROJECT,
    WANDB_MODES,
    RunLogger,
    _is_secret_key,
    main,
    read_events,
    resolve_wandb_config,
    sanitize_wandb_metadata,
    wandb_dry_run,
)


class FakeSummary(dict):
    pass


class FakeRun:
    def __init__(self):
        self.logged = []
        self.summary = FakeSummary()
        self.finished = False

    def log(self, payload, step=None):
        self.logged.append((dict(payload), step))

    def finish(self):
        self.finished = True

    def log_artifact(self, *args, **kwargs):  # pragma: no cover - assertion
        raise AssertionError("artifact upload must not be called")


class FakeSettings:
    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)


class FakeWandb(types.ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.Settings = FakeSettings
        self.init_calls = []
        self.run = None
        self.init_error = None

    def init(self, **kwargs):
        self.init_calls.append(dict(kwargs))
        if self.init_error is not None:
            raise self.init_error
        self.run = FakeRun()
        return self.run

    def login(self, *args, **kwargs):  # pragma: no cover - assertion
        raise AssertionError("observability must never call wandb.login")


def _meta(**extra):
    base = {
        "run_id": "run-test",
        "name": "test",
        "config": {
            "phase": "toy",
            "max_batch_tokens": 128,
            "token_counts": {"noul": 1},
            "checkpoint": "/srv/private/model.pt",
            "api_key": "not-a-real-key",
            "auth_token": "not-a-real-token",
        },
        "config_file": "/srv/private/configs/toy.yaml",
        "config_sha256": "a" * 64,
        "dataset": {"kind": "synthetic", "digest": "b" * 64},
        "seed": 0,
        "precision": {"heads": "fp32"},
        "optimizer": {"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
        "batch": {"effective_batch_rows": 8},
        "git": {"commit": "c" * 40, "branch": "main", "dirty": False},
        "extra": {"note": "x", "password": "not-a-real-password"},
    }
    base.update(extra)
    return base


def test_resolve_wandb_config_defaults_and_precedence():
    assert resolve_wandb_config(env={}) == {
        "mode": "disabled",
        "project": DEFAULT_WANDB_PROJECT,
        "entity": None,
        "dir": None,
        "tags": [],
        "group": None,
        "run_name": None,
        "base_url": None,
        "base_url_source": "sdk_default",
    }
    assert DEFAULT_WANDB_PROJECT == "krino"
    assert WANDB_MODES == ("disabled", "offline", "online")

    env = {
        "KRINO_WANDB_MODE": "offline",
        "KRINO_WANDB_PROJECT": "env-project",
        "KRINO_WANDB_ENTITY": "env-entity",
        "KRINO_WANDB_DIR": "/srv/private/wandb",
        "KRINO_WANDB_TAGS": "a, b,,c",
    }
    resolved = resolve_wandb_config(env=env, run_name="run-1")
    assert resolved["mode"] == "offline"
    assert resolved["project"] == "env-project"
    assert resolved["entity"] == "env-entity"
    assert resolved["group"] == "run-1"
    assert resolved["tags"] == ["a", "b", "c"]

    # Explicit arguments override the environment.
    resolved = resolve_wandb_config(
        env=env, mode="online", project="cli-project", entity="cli-entity",
        dir="/srv/private/out", tags="x,y", group="g",
    )
    assert resolved["mode"] == "online"
    assert resolved["project"] == "cli-project"
    assert resolved["entity"] == "cli-entity"
    assert resolved["dir"] == "/srv/private/out"
    assert resolved["tags"] == ["x", "y"]
    assert resolved["group"] == "g"

    # Standard W&B variables are accepted for project/entity only.
    fallback = resolve_wandb_config(env={
        "WANDB_PROJECT": "std-project", "WANDB_ENTITY": "std-entity",
    })
    assert fallback["project"] == "std-project"
    assert fallback["entity"] == "std-entity"
    assert fallback["mode"] == "disabled"

    with pytest.raises(ValueError):
        resolve_wandb_config(mode="online-everything", env={})


def test_resolve_wandb_base_url_precedence_and_validation():
    env = {"WANDB_BASE_URL": "https://forge.example.test"}
    resolved = resolve_wandb_config(env=env)
    assert resolved["base_url"] == "https://forge.example.test"
    assert resolved["base_url_source"] == "wandb_env"

    env["KRINO_WANDB_BASE_URL"] = "https://krino-endpoint.example.test/"
    resolved = resolve_wandb_config(env=env)
    assert resolved["base_url"] == "https://krino-endpoint.example.test/"
    assert resolved["base_url_source"] == "krino_env"

    resolved = resolve_wandb_config(
        env=env, base_url="https://cli-endpoint.example.test"
    )
    assert resolved["base_url"] == "https://cli-endpoint.example.test"
    assert resolved["base_url_source"] == "cli"

    for bad in ("not-a-url", "ftp://example.test", "https://"):
        with pytest.raises(ValueError):
            resolve_wandb_config(env={}, base_url=bad)


def test_secret_key_detection_does_not_drop_token_counters():
    for key in ("api_key", "wandb_api_key", "auth_token", "password", "api-key"):
        assert _is_secret_key(key)
    for key in ("max_batch_tokens", "chunk_tokens", "token_counts", "tokens", "seed"):
        assert not _is_secret_key(key)


def test_sanitize_wandb_metadata_strips_secrets_and_redacts_paths():
    meta = _meta()
    meta["config"]["endpoint"] = (
        "https://user:not-a-real-password@endpoint.example.test/api?token=abc"
    )
    cleaned = sanitize_wandb_metadata(meta)
    serialized = json.dumps(cleaned, sort_keys=True)
    assert "not-a-real-password" not in serialized
    assert "token=abc" not in serialized
    assert cleaned["config"]["endpoint"] == "https://endpoint.example.test/api"
    assert "not-a-real-key" not in serialized
    assert "not-a-real-token" not in serialized
    assert "not-a-real-password" not in serialized
    assert "/srv/private" not in serialized
    assert cleaned["config"]["max_batch_tokens"] == 128
    assert cleaned["config"]["token_counts"] == {"noul": 1}
    assert cleaned["config"]["checkpoint"] == "model.pt"
    assert cleaned["config_file"] == "toy.yaml"
    assert "api_key" not in cleaned["config"]
    assert "auth_token" not in cleaned["config"]
    assert "password" not in cleaned["extra"]


def test_disabled_mode_does_not_import_or_contact_wandb(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(trace, meta=_meta(), wandb_mode="disabled") as logger:
        logger.log_step(1, global_step=1, loss=1.0, lr=1e-3, grad_norm=0.5)
        logger.log_end("completed")
    events = read_events(trace)["events"]
    assert [event["kind"] for event in events] == ["run", "step", "end"]
    assert logger.sink_notes == []


def test_offline_sink_logs_scalars_and_checkpoint_reference(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(
        trace,
        meta=_meta(),
        wandb_mode="offline",
        wandb_project="proj",
        wandb_entity="team",
        wandb_dir=tmp_path / "wandb",
        wandb_tags="tag1,tag2",
    ) as logger:
        logger.log_step(
            1,
            global_step=1,
            loss=1.5,
            losses={"noul": 0.7, "choice": 0.8},
            lr=1e-3,
            grad_norm=0.4,
            samples=4,
            rows=4,
            tokens={"real": 20, "padded": 24, "by_type": {"noul": 8}},
            elapsed_s=0.5,
            samples_per_s=8.0,
            tokens_per_s=40.0,
            memory={"peak_mb": 100.0},
        )
        logger.log_epoch(
            epoch=1,
            train={"loss": 1.4, "losses": {"noul": 0.6, "choice": 0.8}},
            eval={"loss": 1.2, "accuracy": 0.5, "by_type": {"noul": {"accuracy": 0.6}}},
            lr=1e-3,
        )
        logger.log_checkpoint(
            "/srv/private/ckpt.pt",
            epoch=1,
            step=1,
            sha256="d" * 64,
            bytes=123,
            extra={"role": "selected", "eval": {"loss": 1.2, "accuracy": 0.5}},
        )
        logger.log_end("completed", final_loss=1.2)
    assert len(fake.init_calls) == 1
    kwargs = fake.init_calls[0]
    assert kwargs["mode"] == "offline"
    assert kwargs["project"] == "proj"
    assert kwargs["entity"] == "team"
    assert kwargs["name"] == logger.run_id
    assert kwargs["anonymous"] == "never"
    assert kwargs["dir"] == str(tmp_path / "wandb")
    assert kwargs["tags"] == ["tag1", "tag2"]
    assert kwargs["config"]["config"]["max_batch_tokens"] == 128
    assert "/srv/private" not in json.dumps(kwargs, sort_keys=True)
    assert "not-a-real-key" not in json.dumps(kwargs, sort_keys=True)

    run = fake.run
    assert run.finished
    payloads = [payload for payload, _ in run.logged]
    flat = {}
    for payload in payloads:
        flat.update(payload)
    for key in (
        "train/loss", "train/noul/loss", "train/choice/loss", "lr", "grad_norm",
        "samples", "rows", "tokens/real", "tokens/padded",
        "tokens/by_type/noul", "samples_per_s", "tokens_per_s", "memory/peak_mb",
        "eval/loss", "eval/accuracy", "eval/noul/accuracy",
        "heldout/eval/loss", "heldout/eval/accuracy",
    ):
        assert key in flat, key
    assert payloads[0]["train/loss"] == 1.5  # step payload
    assert payloads[1]["train/loss"] == 1.4  # epoch payload
    ref_path = Path(run.summary["checkpoint/selected/path"]).name
    assert ref_path == "ckpt.pt"
    assert run.summary["checkpoint/selected/sha256"] == "d" * 64
    assert run.summary["checkpoint/selected/bytes"] == 123
    assert run.summary["status"] == "completed"
    assert "/srv/private" not in json.dumps(run.summary)


def test_online_mode_is_explicit_and_no_anonymous_fallback(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    with RunLogger(tmp_path / "metrics.jsonl", meta=_meta(), wandb_mode="online"):
        pass
    kwargs = fake.init_calls[0]
    assert kwargs["mode"] == "online"
    assert kwargs["anonymous"] == "never"
    assert kwargs["project"] == "krino"
    assert "entity" not in kwargs  # user's default entity only when not configured


def test_base_url_is_passed_via_settings_without_mutating_env(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_BASE_URL", "https://existing.example.test")
    with RunLogger(
        tmp_path / "metrics.jsonl",
        meta=_meta(),
        wandb_mode="online",
        wandb_base_url="https://forge.example.test/",
    ) as logger:
        logger.log_step(1, global_step=1, loss=1.0)
    kwargs = fake.init_calls[0]
    assert isinstance(kwargs["settings"], FakeSettings)
    assert kwargs["settings"].kwargs == {"base_url": "https://forge.example.test/"}
    assert "base_url" not in kwargs
    # Existing environment endpoint is not overwritten.
    assert os.environ["WANDB_BASE_URL"] == "https://existing.example.test"


def test_existing_wandb_base_url_env_is_respected_without_cli_flag(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("KRINO_WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_BASE_URL", "https://forge.example.test")
    with RunLogger(tmp_path / "metrics.jsonl", meta=_meta()) as logger:
        logger.log_step(1, global_step=1, loss=1.0)
    kwargs = fake.init_calls[0]
    assert kwargs["settings"].kwargs == {"base_url": "https://forge.example.test"}
    assert os.environ["WANDB_BASE_URL"] == "https://forge.example.test"


def test_base_url_settings_failure_is_non_fatal_and_does_not_mutate_env(
    tmp_path, monkeypatch
):
    class BrokenSettings:
        def __init__(self, **kwargs):
            raise TypeError("unexpected keyword")

    fake = FakeWandb()
    fake.Settings = BrokenSettings
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(
        trace,
        meta=_meta(),
        wandb_mode="online",
        wandb_base_url="https://forge.example.test",
    ) as logger:
        logger.log_step(1, global_step=1, loss=1.0)
        logger.log_end("completed")
    assert logger._wandb_sink is not None
    assert not logger._wandb_sink.available
    assert logger._wandb_sink.reason == "wandb settings failed: TypeError"
    assert fake.init_calls == []
    assert "WANDB_BASE_URL" not in os.environ
    assert [e["kind"] for e in read_events(trace)["events"]] == ["run", "step", "end"]


def test_env_enables_wandb_without_cli_flags(tmp_path, monkeypatch):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("KRINO_WANDB_MODE", "offline")
    monkeypatch.setenv("KRINO_WANDB_PROJECT", "env-project")
    monkeypatch.setenv("KRINO_WANDB_ENTITY", "env-team")
    with RunLogger(tmp_path / "metrics.jsonl", meta=_meta()) as logger:
        logger.log_step(1, global_step=1, loss=2.0)
    kwargs = fake.init_calls[0]
    assert kwargs["mode"] == "offline"
    assert kwargs["project"] == "env-project"
    assert kwargs["entity"] == "env-team"


def test_init_failure_is_non_fatal_and_does_not_leak_message(tmp_path, monkeypatch):
    fake = FakeWandb()
    secret_message = "credential-abc123-must-not-appear"
    fake.init_error = RuntimeError(secret_message)
    monkeypatch.setitem(sys.modules, "wandb", fake)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(trace, meta=_meta(), wandb_mode="online") as logger:
        logger.log_step(1, global_step=1, loss=3.0)
        logger.log_end("completed")
    assert logger._wandb_sink is not None
    assert not logger._wandb_sink.available
    assert logger._wandb_sink.reason == "wandb init failed: RuntimeError"
    text = trace.read_text()
    assert secret_message not in text
    assert "wandb init failed: RuntimeError" in text
    events = read_events(trace)["events"]
    assert [event["kind"] for event in events] == ["run", "step", "end"]


def test_missing_wandb_package_is_non_fatal(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(trace, meta=_meta(), wandb_mode="offline") as logger:
        logger.log_step(1, global_step=1, loss=1.0)
        logger.log_end("completed")
    assert logger._wandb_sink is not None
    assert not logger._wandb_sink.available
    assert logger._wandb_sink.reason.startswith("wandb unavailable:")
    assert [e["kind"] for e in read_events(trace)["events"]] == ["run", "step", "end"]


def test_resume_with_wandb_keeps_local_run_id_and_notes_sink(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(trace, meta=_meta(run_id="run-original"), mode="w"):
        pass
    with RunLogger(
        trace,
        meta=_meta(run_id="run-new"),
        resume=True,
        wandb_mode="offline",
    ) as logger:
        logger.log_step(1, global_step=1, loss=1.0)
        logger.log_end("completed")
    events = read_events(trace)["events"]
    assert {event["run_id"] for event in events} == {"run-original"}
    resume = next(event for event in events if event["kind"] == "resume")
    assert any("wandb" in note for note in resume["resume"]["sinks"])


def test_dry_run_is_wandb_free_and_reports_safe_payload(tmp_path, monkeypatch, capsys):
    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("KRINO_WANDB_MODE", "online")
    monkeypatch.setenv("KRINO_WANDB_ENTITY", "team")
    result = wandb_dry_run()
    assert result["dry_run"] is True
    assert result["wandb_imported"] is False
    assert result["network_used"] is False
    assert result["artifact_uploads"] is False
    assert result["mode"] == "online"
    assert result["entity"] == "team"
    assert result["project"] == "krino"
    assert result["base_url"] is None
    assert result["base_url_source"] == "sdk_default"
    assert result["missing_metadata"] == []
    assert result["n_steps"] == 1
    assert result["n_epochs"] == 1
    assert result["heldout_metric_points"] == 2
    assert "train/noul/loss" in result["sample_step_keys"]
    assert "eval/noul/accuracy" in result["sample_epoch_keys"]
    assert result["checkpoint_references"][0]["path"] == "ckpt.pt"
    assert fake.init_calls == []
    text = json.dumps(result)
    assert "/srv/private" not in text
    assert "not-a-real" not in text

    assert main(["wandb-dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["dry_run"] is True
    assert fake.init_calls == []


def test_dry_run_reports_trace_missing_metadata_and_env_override(tmp_path, monkeypatch):
    trace = tmp_path / "metrics.jsonl"
    with RunLogger(trace, meta={"run_id": "r1"}, mode="w") as logger:
        logger.log_step(1, global_step=1, loss=1.0)
        logger.log_end("completed")
    monkeypatch.setenv("KRINO_WANDB_MODE", "disabled")
    result = wandb_dry_run(trace, mode="offline", project="cli", dir="/srv/private/d")
    assert result["mode"] == "offline"
    assert result["project"] == "cli"
    assert result["dir"] == "d"
    assert result["base_url"] is None
    assert result["base_url_source"] == "sdk_default"
    assert result["trace"] == "metrics.jsonl"
    assert "git" in result["missing_metadata"]
    assert "config_sha256" in result["missing_metadata"]
    assert "train/loss" in result["sample_step_keys"]


def test_dry_run_reports_effective_base_url_and_redacts_credentials(
    monkeypatch, capsys
):
    monkeypatch.setenv("WANDB_BASE_URL", "https://forge.example.test")
    monkeypatch.delenv("KRINO_WANDB_BASE_URL", raising=False)
    assert main(["wandb-dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["base_url"] == "https://forge.example.test"
    assert result["base_url_source"] == "wandb_env"

    assert main([
        "wandb-dry-run",
        "--wandb-base-url",
        "https://user:not-a-real-password@forge.example.test/api?token=abc",
    ]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["base_url"] == "https://forge.example.test/api"
    assert cli_result["base_url_source"] == "cli"
    assert "not-a-real-password" not in json.dumps(cli_result)
    assert "token=abc" not in json.dumps(cli_result)
