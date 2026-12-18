"""Torch-free training observability: canonical JSONL metrics, plots, comparison.

The run trace is an append-only JSONL file (by convention ``metrics.jsonl``)
with one event per line and a stable envelope::

    {"schema": "krino.train.v1", "run_id": "...", "kind": "step", "seq": 12,
     "timestamp": "2026-12-17T00:00:00Z", ...}

Event kinds:

* ``run`` -- the metadata header: git commit, config digest, dataset
  fingerprint, seed, precision, optimizer, weight decay, batch size,
  effective rows/tokens, sanitized machine metadata.
* ``resume`` -- appended when a run continues from a checkpoint; records the
  previous progress and whether the optimizer state was restored or cold.
* ``step`` -- one optimizer step: total loss, per-task/component losses, LR,
  gradient norm, rows/samples, tokens (real and padded), throughput.
* ``epoch`` -- epoch aggregates for train and validation, with per-type and
  per-source breakdowns where the trainer produces them.
* ``checkpoint`` -- checkpoint path, sha256 and byte size.
* ``end`` -- terminal status.

The module has no torch dependency so its unit tests run on the CI
interpreter.  Trainers import it and pass plain dicts.  TensorBoard and W&B
are optional sinks; a missing package is recorded, never fatal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit

SCHEMA_VERSION = "krino.train.v1"
EVENT_KINDS = ("run", "resume", "step", "epoch", "checkpoint", "end")
DEFAULT_TRACE_NAME = "metrics.jsonl"

_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Small helpers: time, paths, JSON safety
# ---------------------------------------------------------------------------


def utc_now() -> str:
    """Current UTC time as an ISO-8601 string with a trailing Z."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def redact_path(path: str | Path | None, root: str | Path | None = None) -> str | None:
    """Return a repository-relative or basename path, never an absolute one.

    Run traces may be copied into a public repository, and operator paths are
    private.  A path under ``root`` becomes POSIX-relative; any other path
    keeps only its final component.
    """
    if path is None:
        return None
    path = Path(path)
    base = Path(root).resolve() if root is not None else _REPO_ROOT
    try:
        return path.resolve().relative_to(base).as_posix()
    except (ValueError, OSError):
        return path.name


def _redact_url(value: str | None) -> str | None:
    """Display a URL without userinfo, query or fragment (possible secrets)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "://" not in text:
        return text if not text.startswith("/") else redact_path(text)
    try:
        parts = urlsplit(text)
    except ValueError:
        return "[redacted-url]"
    if not parts.scheme or not parts.hostname:
        return "[redacted-url]"
    netloc = parts.hostname
    if ":" in netloc and not netloc.startswith("["):
        netloc = f"[{netloc}]"
    try:
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
    except ValueError:
        return "[redacted-url]"
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _redact_strings(value: Any) -> Any:
    """Redact absolute-path strings and URL secrets inside metadata payloads."""
    if isinstance(value, str):
        if value.startswith("/"):
            return redact_path(value)
        if value.startswith(("http://", "https://")):
            return _redact_url(value)
        return value
    if isinstance(value, Mapping):
        return {str(key): _redact_strings(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_redact_strings(item) for item in value]
    return value


def json_safe(value: Any) -> Any:
    """Recursively convert a value to JSON-safe primitives.

    ``NaN`` and ``±inf`` become ``None`` instead of producing invalid JSON,
    and PyTorch/NumPy scalars are unwrapped through ``item()``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return redact_path(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in blocks so large checkpoints are not held."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def file_fingerprint(
    path: str | Path, *, root: str | Path | None = None
) -> dict[str, Any]:
    """Name, digest and size of a file, with the path redacted."""
    path = Path(path)
    entry: dict[str, Any] = {"name": redact_path(path, root)}
    try:
        entry["sha256"] = file_sha256(path)
        entry["bytes"] = path.stat().st_size
    except OSError as error:
        entry["sha256"] = None
        entry["bytes"] = None
        entry["error"] = type(error).__name__
    return entry


def dataset_fingerprint(
    files: Mapping[str, str | Path] | Iterable[str | Path],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Content fingerprint of the input files a run trains on.

    The digest is order-independent and covers each file's redacted name and
    sha256.  A missing file is kept in the payload as ``missing`` rather than
    silently disappearing from the fingerprint.
    """
    if isinstance(files, Mapping):
        entries = [(str(name), Path(path)) for name, path in files.items()]
    else:
        entries = [(Path(path).name, Path(path)) for path in files]
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for name, path in sorted(entries, key=lambda pair: pair[0]):
        record = file_fingerprint(path, root=root)
        record["key"] = name
        if record.get("sha256") is None:
            missing.append(name)
        records.append(record)
    digest = hashlib.sha256()
    for record in records:
        if record.get("sha256"):
            digest.update(f"{record['key']}:{record['sha256']}\n".encode())
    return {
        "kind": "files",
        "files": records,
        "missing": missing,
        "complete": not missing,
        "digest": digest.hexdigest() if records else None,
    }


def items_fingerprint(items: Iterable[Any]) -> dict[str, Any]:
    """Selection fingerprint for an in-memory item list.

    Hashes the canonical identity fields (id, type, source, split, label) so
    two runs can be checked for the same rows without re-reading the corpus.
    It is not a content hash of every token.
    """
    digest = hashlib.sha256()
    n = 0
    by_type: dict[str, int] = {}
    records: list[str] = []
    for item in items:
        question = getattr(item, "question", {}) or {}
        q_type = question.get("type", "noul")
        by_type[q_type] = by_type.get(q_type, 0) + 1
        record = {
            "id": getattr(item, "id", None),
            "type": q_type,
            "source": getattr(item, "source", None),
            "split": getattr(item, "split", None),
            "label": json_safe(getattr(item, "label", None)),
        }
        records.append(json.dumps(record, sort_keys=True, default=str))
        n += 1
    for record in sorted(records):
        digest.update(record.encode())
        digest.update(b"\n")
    return {"kind": "items", "n": n, "by_type": by_type, "digest": digest.hexdigest()}


# ---------------------------------------------------------------------------
# Provenance and sanitized machine metadata
# ---------------------------------------------------------------------------


def _git_output(root: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip()


def git_provenance(root: str | Path | None = None) -> dict[str, Any]:
    """Commit, branch and dirty flag of the checkout the run executes from."""
    base = Path(root).resolve() if root is not None else _REPO_ROOT
    commit = _git_output(base, ["rev-parse", "HEAD"])
    branch = _git_output(base, ["rev-parse", "--abbrev-ref", "HEAD"])
    status = _git_output(base, ["status", "--porcelain", "--untracked-files=no"])
    return {
        "commit": commit or "unresolved",
        "branch": branch or "unresolved",
        "dirty": None if status is None else bool(status),
    }


def sanitize_machine_info(*, include_gpu_name: bool = False) -> dict[str, Any]:
    """Machine metadata safe to keep in a trace.

    Records interpreter and library versions, accelerator count and rounded
    memory, and CPU count.  Hostnames, usernames, home paths and exact GPU
    model names are excluded by default; ``include_gpu_name`` opts into the
    device name for operator-local logs.
    """
    info: dict[str, Any] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "device_type": "cpu",
        "device_count": 0,
        "device_memory_gb": None,
        "torch_version": None,
        "transformers_version": None,
        "cuda_available": False,
    }
    try:
        import torch  # lazy: tests and CI run without it
    except Exception:  # noqa: BLE001 - a broken install must not fail a run
        return info
    info["torch_version"] = str(getattr(torch, "__version__", None))
    try:
        import transformers

        info["transformers_version"] = str(getattr(transformers, "__version__", None))
    except Exception:  # noqa: BLE001
        pass
    try:
        available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        available = False
    info["cuda_available"] = available
    if available:
        try:
            info["device_type"] = "cuda"
            info["device_count"] = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            info["device_memory_gb"] = round(props.total_memory / (1024**3), 1)
            if include_gpu_name:
                info["device_name"] = str(torch.cuda.get_device_name(0))
        except Exception:  # noqa: BLE001
            pass
    return info


def build_run_meta(
    *,
    run_id: str | None = None,
    name: str | None = None,
    trainer: str | None = None,
    config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    dataset: Mapping[str, Any] | None = None,
    seed: int | None = None,
    torch_seed: int | None = None,
    precision: Any = None,
    optimizer: Mapping[str, Any] | None = None,
    scheduler: Any = None,
    max_grad_norm: float | None = None,
    batch: Mapping[str, Any] | None = None,
    world_size: int = 1,
    rank: int = 0,
    tags: Iterable[str] | None = None,
    git_root: str | Path | None = None,
    git: Mapping[str, Any] | None = None,
    machine: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the canonical ``run`` metadata header."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    label = name or trainer or "run"
    meta: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "run_id": run_id or f"{label}-{stamp}-{uuid.uuid4().hex[:6]}",
        "name": name,
        "trainer": trainer,
        "created_at": utc_now(),
        "git": json_safe(dict(git)) if git is not None else git_provenance(git_root),
        "config": dict(config) if config is not None else None,
        "config_file": None,
        "config_sha256": None,
        "dataset": dict(dataset) if dataset is not None else None,
        "seed": seed,
        "torch_seed": torch_seed,
        "precision": json_safe(precision),
        "optimizer": json_safe(optimizer),
        "scheduler": json_safe(scheduler),
        "max_grad_norm": max_grad_norm,
        "batch": json_safe(batch),
        "world_size": world_size,
        "rank": rank,
        "tags": list(tags) if tags else [],
        "machine": json_safe(machine)
        if machine is not None
        else sanitize_machine_info(),
        "extra": json_safe(extra) if extra is not None else {},
    }
    if config_path is not None:
        path = Path(config_path)
        meta["config_file"] = file_fingerprint(path, root=git_root)
        if meta["config_file"].get("sha256"):
            meta["config_sha256"] = meta["config_file"]["sha256"]
    if meta["config_sha256"] is None and config is not None:
        canonical = json.dumps(
            json_safe(dict(config)), sort_keys=True, default=str, allow_nan=False
        ).encode("utf-8")
        meta["config_sha256"] = hashlib.sha256(canonical).hexdigest()
    for key in ("config", "dataset", "extra"):
        if meta[key] is not None:
            meta[key] = _redact_strings(meta[key])
    return json_safe(meta)


# ---------------------------------------------------------------------------
# Optional metric sinks
# ---------------------------------------------------------------------------


def _flatten(prefix: str, value: Any) -> Iterable[tuple[str, float]]:
    """Yield ``(key, float)`` pairs for numeric leaves of a nested metric dict."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            yield prefix, float(value)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _flatten(f"{prefix}/{key}" if prefix else str(key), item)


class TensorBoardSink:
    """Optional TensorBoard scalar sink; a missing package is a no-op."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = str(log_dir)
        self.available = False
        self.reason: str | None = None
        self._writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore

            self._writer = SummaryWriter(log_dir=self.log_dir)
            self.available = True
        except Exception as error:  # noqa: BLE001
            self.reason = f"tensorboard unavailable: {type(error).__name__}"

    def add(self, event: Mapping[str, Any]) -> None:
        if not self.available or self._writer is None:
            return
        kind = event.get("kind")
        if kind == "step" and event.get("global_step") is not None:
            step = int(event["global_step"])
            scalars: dict[str, Any] = {}
            if event.get("loss") is not None:
                scalars["train/loss"] = event["loss"]
            for key, value in (event.get("losses") or {}).items():
                scalars[f"train/{key}/loss"] = value
            for key in ("lr", "grad_norm", "samples_per_s", "tokens_per_s"):
                if event.get(key) is not None:
                    scalars[key] = event[key]
            for key, value in _flatten("", scalars):
                self._writer.add_scalar(key, value, step)
        elif kind == "epoch":
            step = int(event.get("epoch", 0))
            scalars = {}
            for split in ("train", "eval"):
                block = event.get(split)
                if isinstance(block, Mapping):
                    for key, value in _flatten(split, block):
                        scalars[key] = value
            for key in ("lr", "samples_per_s", "tokens_per_s"):
                if event.get(key) is not None:
                    scalars[key] = event[key]
            for key, value in _flatten("", scalars):
                self._writer.add_scalar(key, value, step)

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:  # noqa: BLE001
                pass
            self._writer = None


WANDB_MODES = ("disabled", "offline", "online")
DEFAULT_WANDB_PROJECT = "krino"
_SECRET_KEY_NAMES = {
    "token", "secret", "password", "passwd", "credential", "credentials",
    "api_key", "apikey", "private_key", "access_key", "auth_header",
    "authorization", "bearer", "wandb_api_key",
}
_SECRET_KEY_SUFFIXES = (
    "_token", "_secret", "_password", "_passwd", "_credential", "_credentials",
)
_SECRET_KEY_SUBSTRINGS = (
    "password", "secret", "credential", "api_key", "apikey", "private_key",
    "access_key",
)


def _is_secret_key(key: str) -> bool:
    """Whether a metadata key name looks like a credential or secret."""
    lowered = str(key).strip().lower().replace("-", "_")
    if lowered in _SECRET_KEY_NAMES:
        return True
    return lowered.endswith(_SECRET_KEY_SUFFIXES) or any(
        marker in lowered for marker in _SECRET_KEY_SUBSTRINGS
    )


def _strip_secrets(value: Any) -> Any:
    """Drop credential-like keys recursively; values are never inspected."""
    if isinstance(value, Mapping):
        return {
            str(key): _strip_secrets(item)
            for key, item in value.items()
            if not _is_secret_key(str(key))
        }
    if isinstance(value, (list, tuple, set)):
        return [_strip_secrets(item) for item in value]
    return value


def resolve_wandb_config(
    *,
    mode: str | None = None,
    project: str | None = None,
    entity: str | None = None,
    dir: str | Path | None = None,
    tags: Iterable[str] | str | None = None,
    group: str | None = None,
    run_name: str | None = None,
    base_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve W&B settings from CLI > environment > defaults.

    Default mode is ``disabled`` so no network call or wandb import happens
    unless explicitly configured.  API keys are never read, stored or logged
    here; the wandb client handles authentication through its own login store
    when online mode is explicitly requested.
    """
    source = os.environ if env is None else env
    resolved_mode = mode if mode is not None else source.get("KRINO_WANDB_MODE")
    resolved_mode = str(resolved_mode or "disabled").strip().lower()
    if resolved_mode not in WANDB_MODES:
        raise ValueError(
            f"unknown W&B mode {resolved_mode!r}; expected one of {WANDB_MODES}"
        )
    resolved_project = (
        project
        if project is not None
        else source.get("KRINO_WANDB_PROJECT")
        or source.get("WANDB_PROJECT")
        or DEFAULT_WANDB_PROJECT
    )
    resolved_entity = (
        entity
        if entity is not None
        else source.get("KRINO_WANDB_ENTITY")
        or source.get("WANDB_ENTITY")
        or None
    )
    resolved_dir = (
        dir if dir is not None else source.get("KRINO_WANDB_DIR") or None
    )
    resolved_group = (
        group
        if group is not None
        else source.get("KRINO_WANDB_GROUP") or run_name
    )
    raw_tags = tags if tags is not None else source.get("KRINO_WANDB_TAGS")
    if isinstance(raw_tags, str):
        tag_list = [part.strip() for part in raw_tags.split(",") if part.strip()]
    elif raw_tags is None:
        tag_list = []
    else:
        tag_list = [str(part) for part in raw_tags if str(part).strip()]
    if base_url is not None:
        resolved_base_url, base_url_source = base_url, "cli"
    elif source.get("KRINO_WANDB_BASE_URL"):
        resolved_base_url, base_url_source = (
            source.get("KRINO_WANDB_BASE_URL"), "krino_env"
        )
    elif source.get("WANDB_BASE_URL"):
        resolved_base_url, base_url_source = (
            source.get("WANDB_BASE_URL"), "wandb_env"
        )
    else:
        resolved_base_url, base_url_source = None, "sdk_default"
    resolved_base_url = str(resolved_base_url).strip() if resolved_base_url else None
    if resolved_base_url:
        parsed = urlsplit(resolved_base_url)
        try:
            valid_url = parsed.scheme in ("http", "https") and bool(parsed.hostname)
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError("invalid W&B base URL; expected an http(s) URL")
    return {
        "mode": resolved_mode,
        "project": str(resolved_project) if resolved_project else DEFAULT_WANDB_PROJECT,
        "entity": str(resolved_entity) if resolved_entity else None,
        "dir": resolved_dir,
        "tags": tag_list,
        "group": str(resolved_group) if resolved_group else None,
        "run_name": run_name,
        "base_url": resolved_base_url,
        "base_url_source": base_url_source,
    }


def add_wandb_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add optional W&B CLI flags to a trainer parser.

    Mode defaults to ``disabled`` (or ``KRINO_WANDB_MODE``); online mode is
    only used when the caller explicitly selects it.
    """
    group = parser.add_argument_group("training observability (optional)")
    group.add_argument(
        "--wandb-mode",
        choices=WANDB_MODES,
        default=None,
        help="W&B mirror mode (default: KRINO_WANDB_MODE or disabled; "
        "JSONL remains the source of truth)",
    )
    group.add_argument(
        "--wandb-project",
        default=None,
        help="W&B project (default: KRINO_WANDB_PROJECT/WANDB_PROJECT or 'krino')",
    )
    group.add_argument(
        "--wandb-entity",
        default=None,
        help="W&B entity (default: KRINO_WANDB_ENTITY/WANDB_ENTITY or user default)",
    )
    group.add_argument(
        "--wandb-dir",
        type=Path,
        default=None,
        help="Local W&B directory for offline files",
    )
    group.add_argument(
        "--wandb-tags",
        default=None,
        help="Comma-separated W&B tags",
    )
    group.add_argument(
        "--wandb-base-url",
        default=None,
        help="W&B-compatible API endpoint (default: KRINO_WANDB_BASE_URL, "
        "then WANDB_BASE_URL, then the SDK default; never written to env)",
    )
    return parser


def sanitize_wandb_metadata(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Reduce run metadata to a safe W&B config payload.

    Removes credential-like fields, redacts absolute paths and converts
    non-finite/foreign values.  No files, datasets or artifacts are uploaded.
    """
    if not meta:
        return {}
    cleaned = _strip_secrets(dict(meta))
    cleaned = _redact_strings(cleaned)
    return json_safe(cleaned)


def _put_numeric(payload: dict[str, Any], key: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    if math.isfinite(float(value)):
        payload[key] = float(value)


def _step_metrics(event: Mapping[str, Any]) -> dict[str, float]:
    """Scalar W&B metric payload for one canonical step event."""
    payload: dict[str, float] = {}
    _put_numeric(payload, "train/loss", event.get("loss"))
    for name, value in (event.get("losses") or {}).items():
        _put_numeric(payload, f"train/{name}/loss", value)
    for key in (
        "lr", "grad_norm", "samples", "rows", "elapsed_s",
        "samples_per_s", "tokens_per_s",
    ):
        _put_numeric(payload, key, event.get(key))
    tokens = event.get("tokens")
    if isinstance(tokens, Mapping):
        for key, value in tokens.items():
            if key == "by_type" and isinstance(value, Mapping):
                for name, item in value.items():
                    _put_numeric(payload, f"tokens/by_type/{name}", item)
            elif not isinstance(value, Mapping):
                _put_numeric(payload, f"tokens/{key}", value)
    memory = event.get("memory")
    if isinstance(memory, Mapping):
        for key, value in _flatten("memory", memory):
            payload[key] = value
    return payload


def _epoch_metrics(event: Mapping[str, Any]) -> dict[str, float]:
    """Scalar W&B metric payload for one canonical epoch event."""
    payload: dict[str, float] = {}
    train = event.get("train")
    if isinstance(train, Mapping):
        for key in ("loss", "accuracy", "corrected", "n_items", "samples", "skipped", "steps"):
            _put_numeric(payload, f"train/{key}", train.get(key))
        for name, value in (train.get("losses") or {}).items():
            _put_numeric(payload, f"train/{name}/loss", value)
        for name, block in (train.get("by_type") or {}).items():
            if isinstance(block, Mapping):
                for key, value in _flatten(f"train/by_type/{name}", block):
                    payload[key] = value
    eval_block = event.get("eval")
    if isinstance(eval_block, Mapping):
        for key in ("loss", "accuracy", "corrected", "n_items", "correct", "rps", "mae"):
            _put_numeric(payload, f"eval/{key}", eval_block.get(key))
        for container in ("by_type", "by_source", "by_source_type"):
            for name, block in (eval_block.get(container) or {}).items():
                if isinstance(block, Mapping):
                    for key, value in _flatten(f"eval/{container}/{name}", block):
                        payload[key] = value
        known = {
            "loss", "accuracy", "corrected", "n_items", "correct", "rps", "mae",
            "by_type", "by_source", "by_source_type", "extra",
        }
        for key, value in eval_block.items():
            if key not in known:
                _put_numeric(payload, f"eval/{key}", value)
    for key in ("lr", "elapsed_s", "samples", "samples_per_s", "tokens_per_s"):
        _put_numeric(payload, key, event.get(key))
    tokens = event.get("tokens")
    if isinstance(tokens, Mapping):
        for key, value in tokens.items():
            if key == "by_type" and isinstance(value, Mapping):
                for name, item in value.items():
                    _put_numeric(payload, f"tokens/by_type/{name}", item)
            elif not isinstance(value, Mapping):
                _put_numeric(payload, f"tokens/{key}", value)
    return payload


def _checkpoint_metrics(event: Mapping[str, Any]) -> dict[str, float]:
    """Heldout metrics attached to a checkpoint event, if any."""
    payload: dict[str, float] = {}
    extra = event.get("extra")
    if not isinstance(extra, Mapping):
        return payload
    for key in ("eval", "jevbench"):
        block = extra.get(key)
        if isinstance(block, Mapping):
            for name, value in _flatten(f"heldout/{key}", block):
                payload[name] = value
    return payload


class WandbSink:
    """Opt-in W&B mirror of the local JSONL trace.

    Disabled by default; offline mode writes only local W&B files and online
    mode requires an explicit user choice and prior secure login.  The JSONL
    trace remains the source of truth.  Only scalar metrics, sanitized run
    metadata and checkpoint references (name/sha256/bytes) are sent; files and
    datasets are never uploaded, and credentials are never read or logged here.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        meta: Mapping[str, Any] | None = None,
    ):
        self.config = dict(config)
        self.mode = str(self.config.get("mode", "disabled"))
        self.available = False
        self.reason: str | None = None
        self._run = None
        if self.mode == "disabled":
            self.reason = "wandb disabled"
            return
        try:
            import wandb  # type: ignore
        except Exception as error:  # noqa: BLE001
            self.reason = f"wandb unavailable: {type(error).__name__}"
            return
        safe_meta = sanitize_wandb_metadata(meta)
        kwargs: dict[str, Any] = {
            "project": self.config.get("project") or DEFAULT_WANDB_PROJECT,
            "name": self.config.get("run_name") or self.config.get("group"),
            "mode": self.mode,
            "reinit": True,
            "config": safe_meta,
            "anonymous": "never",
        }
        if self.config.get("entity"):
            kwargs["entity"] = self.config["entity"]
        if self.config.get("dir"):
            kwargs["dir"] = str(self.config["dir"])
        if self.config.get("group"):
            kwargs["group"] = self.config["group"]
        if self.config.get("tags"):
            kwargs["tags"] = list(self.config["tags"])
        base_url = self.config.get("base_url")
        if base_url:
            settings_cls = getattr(wandb, "Settings", None)
            settings = None
            settings_error = None
            if settings_cls is not None:
                try:
                    settings = settings_cls(base_url=str(base_url))
                except Exception as error:  # noqa: BLE001
                    settings = None
                    settings_error = type(error).__name__
            if settings is not None:
                kwargs["settings"] = settings
            else:
                # If the SDK has no usable Settings(base_url=...), rely only on
                # an already matching environment endpoint; never mutate env.
                env_url = os.environ.get("WANDB_BASE_URL", "").strip().rstrip("/")
                wanted_url = str(base_url).strip().rstrip("/")
                if env_url != wanted_url:
                    self.reason = (
                        f"wandb settings failed: {settings_error}"
                        if settings_error
                        else "wandb settings unavailable for base_url"
                    )
                    return
        try:
            run = wandb.init(**kwargs)
        except Exception as error:  # noqa: BLE001 - type only, never the message
            self.reason = f"wandb init failed: {type(error).__name__}"
            return
        if run is None:
            self.reason = "wandb init returned no run"
            return
        self._run = run
        self.available = True

    def _update_summary(self, payload: Mapping[str, Any]) -> None:
        if self._run is None or not payload:
            return
        summary = getattr(self._run, "summary", None)
        if summary is not None and hasattr(summary, "update"):
            try:
                summary.update(dict(payload))
            except Exception:  # noqa: BLE001
                pass

    def _log(self, payload: Mapping[str, Any], step: int | None = None) -> None:
        if not payload or self._run is None:
            return
        if step is not None:
            self._run.log(dict(payload), step=step)
        else:
            self._run.log(dict(payload))

    def add(self, event: Mapping[str, Any]) -> None:
        if not self.available or self._run is None:
            return
        kind = event.get("kind")
        if kind == "step":
            step = event.get("global_step", event.get("step"))
            self._log(_step_metrics(event), int(step) if isinstance(step, (int, float)) else None)
        elif kind == "epoch":
            epoch = event.get("epoch")
            self._log(_epoch_metrics(event), int(epoch) if isinstance(epoch, (int, float)) else None)
        elif kind == "checkpoint":
            heldout = _checkpoint_metrics(event)
            ref_step = event.get("step", event.get("epoch"))
            self._log(
                heldout,
                int(ref_step) if isinstance(ref_step, (int, float)) else None,
            )
            role = (event.get("extra") or {}).get("role") or "checkpoint"
            path = event.get("path")
            summary = {
                f"checkpoint/{role}/path": redact_path(path) if path is not None else None,
                f"checkpoint/{role}/sha256": event.get("sha256"),
                f"checkpoint/{role}/bytes": event.get("bytes"),
                f"checkpoint/{role}/step": event.get("step"),
                f"checkpoint/{role}/epoch": event.get("epoch"),
            }
            self._update_summary({k: v for k, v in summary.items() if v is not None})
        elif kind == "end":
            summary: dict[str, Any] = {"status": event.get("status")}
            extra = event.get("extra")
            if isinstance(extra, Mapping):
                for key, value in _flatten("final", extra):
                    summary[key] = value
            self._update_summary(summary)

    def close(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:  # noqa: BLE001
                pass
            self._run = None


# ---------------------------------------------------------------------------
# Trace writer
# ---------------------------------------------------------------------------


def _repair_partial_tail(path: Path) -> dict[str, Any]:
    """Trim a torn final line left by an interrupted write.

    A writer that died mid-line leaves bytes that do not end in a newline.
    Appending to that file would turn the torn record and the next record
    into one unparseable line, so the partial tail is cut back to the last
    newline.  Returns what was repaired for the resume record.
    """
    if not path.exists():
        return {"repaired": False, "trimmed_bytes": 0}
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return {"repaired": False, "trimmed_bytes": 0}
    cut = data.rfind(b"\n") + 1
    trimmed = len(data) - cut
    with path.open("r+b") as handle:
        handle.truncate(cut)
    return {"repaired": True, "trimmed_bytes": trimmed}


def read_events(path: str | Path) -> dict[str, Any]:
    """Read a JSONL trace, tolerating and reporting malformed lines."""
    path = Path(path)
    events: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    if not path.exists():
        return {"events": events, "skipped_lines": skipped, "path": str(path)}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                skipped.append({"line": line_no, "error": str(error)})
                continue
            if not isinstance(record, dict):
                skipped.append({"line": line_no, "error": "record is not an object"})
                continue
            events.append(record)
    return {"events": events, "skipped_lines": skipped, "path": str(path)}


def last_progress(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Resume cursor: last epoch, last local/global step and run id."""
    progress: dict[str, Any] = {
        "run_id": None,
        "last_epoch": None,
        "last_step": None,
        "last_global_step": None,
        "n_events": 0,
    }
    for event in events:
        progress["n_events"] += 1
        if event.get("run_id"):
            progress["run_id"] = progress["run_id"] or event["run_id"]
        kind = event.get("kind")
        if kind == "step":
            if event.get("step") is not None:
                progress["last_step"] = event["step"]
            if event.get("global_step") is not None:
                progress["last_global_step"] = event["global_step"]
            if event.get("epoch") is not None:
                progress["last_epoch"] = max(
                    progress["last_epoch"] or 0, int(event["epoch"])
                )
        elif kind == "epoch" and event.get("epoch") is not None:
            progress["last_epoch"] = max(
                progress["last_epoch"] or 0, int(event["epoch"])
            )
    return progress


class RunLogger:
    """Append-only canonical trace writer with optional external sinks.

    Opening an existing trace in append mode reuses its ``run_id`` and
    assigns continuing ``seq`` numbers.  Pass ``resume=True`` (and optional
    checkpoint details) to append a ``resume`` event.  ``mode="w"`` starts a
    fresh trace.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        meta: Mapping[str, Any] | None = None,
        mode: str = "a",
        resume: bool = False,
        loaded_checkpoint: str | Path | None = None,
        start_epoch: int | None = None,
        start_step: int | None = None,
        optimizer_state: str = "unknown",
        tensorboard_dir: str | Path | None = None,
        wandb_mode: str | None = None,
        wandb_project: str | None = None,
        wandb_entity: str | None = None,
        wandb_dir: str | Path | None = None,
        wandb_tags: Iterable[str] | str | None = None,
        wandb_base_url: str | None = None,
        fsync: bool = False,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self.sinks: list[Any] = []
        sink_notes: list[str] = []
        repair = {"repaired": False, "trimmed_bytes": 0}
        if mode == "w":
            with self.path.open("w", encoding="utf-8"):
                pass
        else:
            repair = _repair_partial_tail(self.path)
        existing = read_events(self.path)["events"] if mode != "w" else []
        progress = last_progress(existing)
        # On resume the existing trace owns the identifier; a fresh trace
        # takes the caller's run_id (or generates one).
        self.run_id = progress.get("run_id") or (
            meta.get("run_id") if meta is not None and meta.get("run_id") else None
        )
        if not self.run_id:
            self.run_id = f"run-{uuid.uuid4().hex[:8]}"
        self._seq = max((int(e.get("seq", -1)) for e in existing), default=-1) + 1
        self._handle = self.path.open("a", encoding="utf-8")
        self.meta = None
        self.sink_notes = sink_notes
        self.repair = repair
        self.wandb_config = resolve_wandb_config(
            mode=wandb_mode,
            project=wandb_project,
            entity=wandb_entity,
            dir=wandb_dir,
            tags=wandb_tags,
            run_name=self.run_id,
            base_url=wandb_base_url,
        )
        self._wandb_sink: WandbSink | None = None
        if tensorboard_dir is not None:
            sink = TensorBoardSink(tensorboard_dir)
            if not sink.available:
                sink_notes.append(sink.reason or "tensorboard unavailable")
            self.sinks.append(sink)

        has_run = any(event.get("kind") == "run" for event in existing)
        existing_meta = next(
            (event.get("meta") for event in existing if event.get("kind") == "run"),
            None,
        )
        effective_meta = meta if meta is not None else existing_meta
        if resume or (existing and has_run) or meta is not None:
            self._start_wandb(effective_meta)
        if resume or (existing and has_run):
            resume_payload = {
                "previous_events": len(existing),
                "previous_progress": progress,
                "loaded_checkpoint": file_fingerprint(loaded_checkpoint)
                if loaded_checkpoint is not None
                else None,
                "start_epoch": start_epoch,
                "start_step": start_step,
                "optimizer_state": optimizer_state,
                "repaired_tail": repair,
                "meta": dict(meta) if meta is not None else None,
                "sinks": sink_notes,
            }
            self._write({"kind": "resume", "resume": json_safe(resume_payload)})
        elif meta is not None and not has_run:
            self.log_run(meta)
        elif meta is not None and has_run:
            # Existing trace without an explicit resume flag: keep its header.
            self._write(
                {
                    "kind": "resume",
                    "resume": json_safe(
                        {
                            "previous_events": len(existing),
                            "previous_progress": progress,
                            "loaded_checkpoint": None,
                            "optimizer_state": "unknown",
                            "meta": dict(meta),
                            "sinks": sink_notes,
                        }
                    ),
                }
            )

    # -- envelope and sinks ------------------------------------------------

    def _start_wandb(self, meta: Mapping[str, Any] | None) -> None:
        """Start the optional W&B mirror once, after run metadata is known."""
        if self.wandb_config["mode"] == "disabled" or self._wandb_sink is not None:
            return
        sink = WandbSink(self.wandb_config, meta)
        self._wandb_sink = sink
        if not sink.available:
            self.sink_notes.append(sink.reason or "wandb unavailable")
        self.sinks.append(sink)

    def _emit(self, record: dict[str, Any]) -> dict[str, Any]:
        envelope = {
            "schema": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seq": self._seq,
            "timestamp": utc_now(),
            **json_safe(record),
        }
        self._seq += 1
        line = json.dumps(envelope, sort_keys=True, allow_nan=False)
        self._handle.write(line + "\n")
        self._handle.flush()
        if self.fsync:
            os.fsync(self._handle.fileno())
        for sink in self.sinks:
            try:
                sink.add(envelope)
            except Exception:  # noqa: BLE001 - logging must not stop training
                pass
        return envelope

    def _write(self, record: dict[str, Any]) -> dict[str, Any]:
        return self._emit(record)

    def log_run(self, meta: Mapping[str, Any]) -> dict[str, Any]:
        """Write the metadata header event."""
        payload = dict(meta)
        if not payload.get("run_id"):
            payload["run_id"] = self.run_id
        self.run_id = str(payload["run_id"])
        self.meta = payload
        self._start_wandb(payload)
        return self._emit({"kind": "run", "meta": payload, "sinks": self.sink_notes})

    def ensure_run(self, meta: Mapping[str, Any] | None = None) -> None:
        """Write a run header if the trace has none yet."""
        if self.meta is not None:
            return
        existing = read_events(self.path)["events"]
        for event in existing:
            if event.get("kind") == "run":
                self.meta = event.get("meta") or {}
                self._start_wandb(self.meta)
                return
        self.log_run(meta or {"run_id": self.run_id})

    def log_step(
        self,
        step: int | None = None,
        *,
        epoch: int | None = None,
        global_step: int | None = None,
        loss: float | None = None,
        losses: Mapping[str, Any] | None = None,
        lr: float | None = None,
        grad_norm: float | None = None,
        samples: int | None = None,
        rows: int | None = None,
        tokens: Mapping[str, Any] | int | None = None,
        elapsed_s: float | None = None,
        samples_per_s: float | None = None,
        tokens_per_s: float | None = None,
        memory: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one optimizer-step record."""
        if tokens is not None and not isinstance(tokens, Mapping):
            tokens = {"real": tokens}
        record = {
            "kind": "step",
            "step": step,
            "global_step": global_step if global_step is not None else step,
            "epoch": epoch,
            "loss": loss,
            "losses": dict(losses) if losses is not None else {},
            "lr": lr,
            "grad_norm": grad_norm,
            "samples": samples,
            "rows": rows,
            "tokens": dict(tokens) if tokens is not None else None,
            "elapsed_s": elapsed_s,
            "samples_per_s": samples_per_s,
            "tokens_per_s": tokens_per_s,
            "memory": dict(memory) if memory is not None else None,
            "extra": dict(extra) if extra is not None else {},
        }
        return self._emit(record)

    def log_epoch(
        self,
        epoch: int,
        *,
        train: Mapping[str, Any] | None = None,
        eval: Mapping[str, Any] | None = None,
        lr: float | None = None,
        elapsed_s: float | None = None,
        samples: int | None = None,
        tokens: Mapping[str, Any] | int | None = None,
        samples_per_s: float | None = None,
        tokens_per_s: float | None = None,
        checkpoint: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one epoch record with train and validation aggregates."""
        if tokens is not None and not isinstance(tokens, Mapping):
            tokens = {"real": tokens}
        record = {
            "kind": "epoch",
            "epoch": epoch,
            "train": json_safe(dict(train)) if train is not None else None,
            "eval": json_safe(dict(eval)) if eval is not None else None,
            "lr": lr,
            "elapsed_s": elapsed_s,
            "samples": samples,
            "tokens": json_safe(tokens) if tokens is not None else None,
            "samples_per_s": samples_per_s,
            "tokens_per_s": tokens_per_s,
            "checkpoint": json_safe(checkpoint) if checkpoint is not None else None,
            "extra": json_safe(extra) if extra is not None else {},
        }
        return self._emit(record)

    def log_checkpoint(
        self,
        path: str | Path | None = None,
        *,
        epoch: int | None = None,
        step: int | None = None,
        sha256: str | None = None,
        bytes: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a checkpoint record with its digest."""
        payload: dict[str, Any] = {
            "kind": "checkpoint",
            "epoch": epoch,
            "step": step,
            "path": redact_path(path) if path is not None else None,
            "sha256": sha256,
            "bytes": bytes,
            "extra": json_safe(extra) if extra is not None else {},
        }
        if path is not None and (sha256 is None or bytes is None):
            fp = file_fingerprint(path)
            payload["path"] = fp.get("name") or payload["path"]
            payload["sha256"] = payload["sha256"] or fp.get("sha256")
            payload["bytes"] = (
                payload["bytes"] if payload["bytes"] is not None else fp.get("bytes")
            )
        return self._emit(payload)

    def log_end(self, status: str = "completed", **extra: Any) -> dict[str, Any]:
        """Append a terminal status record."""
        return self._emit({"kind": "end", "status": status, "extra": json_safe(extra)})

    def close(self) -> None:
        for sink in self.sinks:
            try:
                sink.close()
            except Exception:  # noqa: BLE001
                pass
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_trace_atomic(path: str | Path, events: Iterable[Mapping[str, Any]]) -> None:
    """Write a whole trace atomically (temp file then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for event in events:
                handle.write(
                    json.dumps(json_safe(dict(event)), sort_keys=True, allow_nan=False)
                )
                handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Backfill of existing logs
# ---------------------------------------------------------------------------

# What an epoch-level history cannot give back.  Kept as data so docs, tests
# and the backfilled metadata all state the same limits.
BACKFILL_LIMITS: dict[str, list[str]] = {
    "multitask": [
        "per-step losses (history is written once at the end of the run)",
        "per-type training losses (only the mixed train mean is stored)",
        "gradient norms",
        "per-step learning rate and scheduler state",
        "token counts and throughput beyond train items / elapsed_s",
        "precision, optimizer name, weight decay and scheduler config",
        "git commit and dataset fingerprint unless supplied externally",
        "checkpoint contents and optimizer state",
    ],
    "supervised": [
        "per-step losses",
        "per-type training losses",
        "gradient norms",
        "token counts",
        "precision and optimizer settings",
        "git commit and dataset fingerprint",
    ],
    "residual_listwise_paiwise": [
        "per-step losses",
        "per-type training loss",
        "validation loss (only accuracy / corrected accuracy by type)",
        "gradient norms",
        "tokens and throughput",
        "learning-rate schedule (none used; AdamW default weight decay not recorded)",
        "precision, git commit and dataset fingerprint unless in provenance.json",
    ],
    "judgement": [
        "gradient norms",
        "per-prompt loss",
        "tokens",
        "separate step records unless --log-steps wrote steps.jsonl",
        "precision is in provenance.json, not history.json",
    ],
    "set_head": [
        "validation accuracy by subset size",
        "gradient norms",
        "tokens",
        "per-step losses",
        "git commit",
    ],
    "judgement_head": [
        "per-step losses",
        "gradient norms",
        "tokens",
    ],
    "panel2_payload": [
        "per-step learning rate (warmup is applied to optimizer but not logged)",
        "gradient norms (clip threshold is a hardcoded literal)",
        "per-type training loss (composition_per_step has counts and tokens only)",
        "validation loss (evaluate() returns accuracy counts and ECE bins)",
        "Adam optimizer state and shuffle/seed (seed 42 is hardcoded, not an arg)",
        "token throughput per step unless --phase-profile ran",
        "git commit and dataset fingerprint beyond plan_sha256",
    ],
    "steps_jsonl": [
        "per-type losses",
        "learning rate",
        "gradient norms",
        "tokens",
        "validation metrics unless history.json is present",
    ],
}


def _canonical_eval(eval_block: Any) -> dict[str, Any] | None:
    """Normalise the many eval shapes into {loss, accuracy, n_items, ...}."""
    if not isinstance(eval_block, Mapping):
        return None
    if "aggregate" in eval_block and isinstance(eval_block["aggregate"], Mapping):
        agg = eval_block["aggregate"]
        out: dict[str, Any] = {
            "loss": agg.get("mean_loss"),
            "accuracy": agg.get("accuracy"),
            "n_items": agg.get("n_items"),
            "correct": agg.get("correct"),
        }
        if "rps" in agg:
            out["rps"] = agg.get("rps")
            out["mae"] = agg.get("mae")
        by_type = {}
        for name, metrics in (eval_block.get("by_type") or {}).items():
            if isinstance(metrics, Mapping):
                by_type[name] = {
                    "loss": metrics.get("mean_loss"),
                    "accuracy": metrics.get("accuracy"),
                    "n_items": metrics.get("n_items"),
                    "correct": metrics.get("correct"),
                }
                if "rps" in metrics:
                    by_type[name]["rps"] = metrics.get("rps")
                    by_type[name]["mae"] = metrics.get("mae")
        out["by_type"] = by_type
        by_source = {}
        for name, metrics in (eval_block.get("by_source") or {}).items():
            if isinstance(metrics, Mapping):
                by_source[name] = {
                    "loss": metrics.get("mean_loss"),
                    "accuracy": metrics.get("accuracy"),
                    "n_items": metrics.get("n_items"),
                    "type": metrics.get("type"),
                }
        out["by_source"] = by_source
        if "by_source_type" in eval_block:
            out["by_source_type"] = eval_block["by_source_type"]
        return out
    out = {}
    if "mean_loss" in eval_block:
        out["loss"] = eval_block.get("mean_loss")
    if "loss" in eval_block:
        out["loss"] = eval_block.get("loss")
    if "accuracy" in eval_block:
        out["accuracy"] = eval_block.get("accuracy")
    if "n_items" in eval_block:
        out["n_items"] = eval_block.get("n_items")
    if "correct" in eval_block:
        out["correct"] = eval_block.get("correct")
    for key, value in eval_block.items():
        if key not in {"mean_loss", "loss", "accuracy", "n_items", "correct"}:
            out.setdefault("extra", {})[key] = value
    return out or None


def normalize_epoch_event(
    entry: Mapping[str, Any], source_format: str | None = None
) -> dict[str, Any]:
    """Canonical epoch event fields for one trainer metrics dict (live use)."""
    fmt = source_format or _classify_history([dict(entry)])
    return _normalize_epoch_entry(entry, fmt)


def _classify_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "generic"
    first = history[0]
    if not isinstance(first, Mapping):
        return "generic"
    if "train" in first and isinstance(first["train"], Mapping):
        if isinstance(first.get("eval"), Mapping) and "aggregate" in first["eval"]:
            return "multitask"
        if "n_steps" in first["train"]:
            return "multitask"
        return "supervised"
    if "train_nll" in first:
        return "set_head"
    if "mean_yes_train_probe" in first:
        return "judgement_head"
    if (
        "train_loss" in first
        and isinstance(first.get("eval"), Mapping)
        and (
            "gold_options" in first["eval"]
            or "gold_positive_yes" in first["eval"]
            or "mean_yes_all" in first["eval"]
        )
    ):
        return "judgement"
    if "train_loss" in first and (
        "corrected" in first or "kl_mean" in first or "missed_shortlist" in first
    ):
        return "residual_listwise_paiwise"
    return "generic"


def _normalize_epoch_entry(
    entry: Mapping[str, Any], source_format: str
) -> dict[str, Any]:
    epoch = entry.get("epoch")
    event: dict[str, Any] = {"kind": "epoch", "epoch": epoch}
    extra: dict[str, Any] = {}
    if source_format in ("multitask", "supervised"):
        train = entry.get("train") or {}
        event["train"] = {
            "loss": train.get("mean_loss"),
            "samples": train.get("n_items"),
            "skipped": train.get("n_skipped"),
            "steps": train.get("n_steps"),
        }
        event["eval"] = _canonical_eval(entry.get("eval"))
        event["lr"] = entry.get("lr")
        event["elapsed_s"] = entry.get("elapsed_s")
        for key in ("log_vars", "gpu_mem_gb", "loss_config", "best"):
            if key in entry:
                extra[key] = entry[key]
    elif source_format == "residual_listwise_paiwise":
        train = {
            "loss": entry.get("train_loss"),
            "losses": {
                key: entry[key]
                for key in ("kl_mean", "ce_mean", "kl_ce_ratio", "train_loss_task")
                if key in entry
            },
            "samples": entry.get("task_rows", entry.get("n")),
            "masked_rows": entry.get("masked_rows"),
        }
        eval_block: dict[str, Any] = {
            "accuracy": entry.get("accuracy"),
            "corrected": entry.get("corrected"),
            "n_items": entry.get("n"),
            "by_type": {
                t: {"accuracy": value}
                for t, value in (entry.get("by_type") or {}).items()
            },
        }
        if entry.get("missed_shortlist") is not None:
            eval_block["missed_shortlist"] = entry["missed_shortlist"]
        event["train"] = train
        event["eval"] = eval_block
        for key in (
            "alpha",
            "kl_mean",
            "ce_mean",
            "kl_ce_ratio",
            "task_rows",
            "masked_rows",
            "missed_shortlist",
        ):
            if key in entry:
                extra[key] = entry[key]
    elif source_format == "judgement":
        event["train"] = {
            "loss": entry.get("train_loss"),
            "rows": entry.get("rows"),
            "trainable_rows_per_rank": entry.get("trainable_rows_per_rank"),
            "prompts": entry.get("prompts"),
            "masked_rows": entry.get("masked_rows"),
        }
        eval_block = dict(entry.get("eval") or {})
        eval_block.setdefault("n_items", eval_block.get("n"))
        event["eval"] = eval_block
        event["samples"] = entry.get("rows")
        event["samples_per_s"] = entry.get("rows_per_s")
        for key in ("scale", "bias", "world_size"):
            if key in entry:
                extra[key] = entry[key]
    elif source_format == "set_head":
        event["train"] = {"loss": entry.get("train_nll")}
        event["eval"] = {
            "loss": entry.get("eval_nll"),
            "accuracy": entry.get("eval_accuracy"),
        }
    elif source_format == "judgement_head":
        event["train"] = {"loss": entry.get("train_loss")}
        eval_block = {
            key: value
            for key, value in entry.items()
            if key not in ("epoch", "train_loss", "mean_yes_train_probe")
        }
        event["eval"] = eval_block or None
        if "mean_yes_train_probe" in entry:
            extra["mean_yes_train_probe"] = entry["mean_yes_train_probe"]
    else:
        event["train"] = {
            "loss": entry.get("train_loss", entry.get("loss")),
        }
        if "eval" in entry:
            event["eval"] = _canonical_eval(entry.get("eval"))
        elif "eval_loss" in entry or "eval_accuracy" in entry or "accuracy" in entry:
            event["eval"] = {
                "loss": entry.get("eval_loss"),
                "accuracy": entry.get("eval_accuracy", entry.get("accuracy")),
            }
        else:
            event["eval"] = None
        event["lr"] = entry.get("lr")
        event["elapsed_s"] = entry.get("elapsed_s")
        known = {
            "epoch",
            "train",
            "train_loss",
            "eval",
            "eval_loss",
            "eval_accuracy",
            "accuracy",
            "lr",
            "elapsed_s",
            "loss",
        }
        for key, value in entry.items():
            if key not in known:
                extra[key] = value
    if extra:
        event["extra"] = extra
    event["backfilled"] = True
    event["source_format"] = source_format
    return event


def _events_from_payload(
    payload: Mapping[str, Any], *, run_id: str
) -> list[dict[str, Any]]:
    """Convert a ``train_panel2_lora`` shard payload into trace events."""
    events: list[dict[str, Any]] = []
    losses = payload.get("step_losses") or []
    composition = payload.get("composition_per_step") or []
    for index, loss in enumerate(losses):
        comp = composition[index] if index < len(composition) else {}
        tokens = comp.get("tokens")
        rows = sum((comp.get("rows") or {}).values()) or None
        events.append(
            {
                "kind": "step",
                "step": comp.get("step", index + 1),
                "global_step": comp.get("step", index + 1),
                "epoch": comp.get("epoch"),
                "loss": loss,
                "losses": {},
                "lr": None,
                "grad_norm": None,
                "samples": rows,
                "rows": rows,
                "tokens": {
                    "real": comp.get("tokens_total"),
                    "by_type": tokens,
                }
                if comp
                else None,
                "elapsed_s": None,
                "samples_per_s": None,
                "tokens_per_s": None,
                "backfilled": True,
                "source_format": "panel2_payload",
            }
        )
    counts = payload.get("val_counts") or {}
    all_counts = counts.get("all") or []
    eval_block: dict[str, Any] = {}
    if isinstance(all_counts, list) and len(all_counts) >= 2:
        eval_block["correct"] = all_counts[0]
        eval_block["n_items"] = all_counts[1]
        eval_block["accuracy"] = (
            all_counts[0] / all_counts[1] if all_counts[1] else None
        )
    by_type = {}
    for key, value in counts.items():
        if key.startswith("type:") and isinstance(value, list) and len(value) >= 2:
            by_type[key.split(":", 1)[1]] = {
                "correct": value[0],
                "n_items": value[1],
                "accuracy": value[0] / value[1] if value[1] else None,
            }
    if by_type:
        eval_block["by_type"] = by_type
    by_source = {}
    for key, value in counts.items():
        if key.startswith("source:") and isinstance(value, list) and len(value) >= 2:
            by_source[key.split(":", 1)[1]] = {
                "correct": value[0],
                "n_items": value[1],
                "accuracy": value[0] / value[1] if value[1] else None,
            }
    if by_source:
        eval_block["by_source"] = by_source
    by_epoch: dict[int, list[float]] = {}
    for event in events:
        epoch = event.get("epoch")
        if epoch is not None and event.get("loss") is not None:
            by_epoch.setdefault(int(epoch), []).append(event["loss"])
    for epoch in sorted(by_epoch):
        values = by_epoch[epoch]
        events.append(
            {
                "kind": "epoch",
                "epoch": epoch,
                "train": {"loss": sum(values) / len(values), "steps": len(values)},
                "eval": eval_block or None,
                "lr": None,
                "elapsed_s": None,
                "backfilled": True,
                "source_format": "panel2_payload",
            }
        )
    if not by_epoch and payload.get("epoch_mean_loss") is not None:
        events.append(
            {
                "kind": "epoch",
                "epoch": payload.get("epochs", 1),
                "train": {"loss": payload.get("epoch_mean_loss")},
                "eval": eval_block or None,
                "backfilled": True,
                "source_format": "panel2_payload",
            }
        )
    return events


def backfill_history(
    history_path: str | Path,
    *,
    meta: Mapping[str, Any] | None = None,
    source_format: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert an existing history.json or payload JSON to canonical events.

    Returns ``(run_meta, events)``.  The source file is never modified.
    Unavailable series are absent or null and are listed under
    ``meta["backfill"]["unrecoverable"]``.
    """
    path = Path(history_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    run_id = f"backfill-{path.parent.name or path.stem}"
    events: list[dict[str, Any]] = []
    if isinstance(raw, Mapping) and (
        "step_losses" in raw or "epoch_mean_loss" in raw or "val_counts" in raw
    ):
        fmt = "panel2_payload"
        events = _events_from_payload(raw, run_id=run_id)
        base_meta = dict(meta or {})
        base_meta["run_id"] = base_meta.get("run_id") or run_id
        base_meta.setdefault("trainer", "train_panel2_lora")
        base_meta.setdefault("seed", 42)
        base_meta.setdefault("precision", "bfloat16")
        base_meta.setdefault(
            "optimizer",
            {
                "name": "AdamW",
                "lr": raw.get("lr"),
                "weight_decay": 0.01,
            },
        )
        base_meta.setdefault(
            "dataset",
            {
                "plan_sha256": raw.get("plan_sha256"),
                "eval_plan_sha256": raw.get("eval_plan_sha256"),
            },
        )
        base_meta.setdefault("extra", {})
        base_meta["extra"] = {
            **base_meta["extra"],
            "plan_sha256": raw.get("plan_sha256"),
            "weights_sha256": raw.get("weights_sha256"),
            "eval_plan_sha256": raw.get("eval_plan_sha256"),
            "optimizer_state": raw.get("optimizer_state"),
        }
        base_meta["backfill"] = {
            "source_format": fmt,
            "source_file": file_fingerprint(path),
            "unrecoverable": BACKFILL_LIMITS.get(fmt, []),
            "derived_fields": [
                "epoch.train.loss from step_losses; eval accuracy from val_counts"
            ],
        }
        meta = base_meta
    elif isinstance(raw, list):
        fmt = source_format or _classify_history(raw)
        events = [
            _normalize_epoch_entry(entry, fmt)
            for entry in raw
            if isinstance(entry, Mapping)
        ]
        for event in events:
            elapsed = event.get("elapsed_s")
            samples = (event.get("train") or {}).get("samples")
            if event.get("samples_per_s") is None and elapsed and samples:
                event["samples_per_s"] = samples / elapsed
        base_meta = dict(meta or {})
        base_meta["run_id"] = base_meta.get("run_id") or run_id
        base_meta.setdefault("trainer", fmt)
        base_meta["backfill"] = {
            "source_format": fmt,
            "source_file": file_fingerprint(path),
            "unrecoverable": BACKFILL_LIMITS.get(fmt, []),
            "derived_fields": [
                "samples_per_s = train items / elapsed_s where both exist"
            ],
        }
        meta = base_meta
    else:
        raise ValueError(f"{path}: unrecognized history format")
    meta = json_safe(meta)
    numbered: list[dict[str, Any]] = [
        {
            "schema": SCHEMA_VERSION,
            "run_id": meta["run_id"],
            "kind": "run",
            "seq": 0,
            "timestamp": utc_now(),
            "meta": meta,
        }
    ]
    for seq, event in enumerate(events, 1):
        record = dict(event)
        record.pop("run_id", None)
        record.pop("seq", None)
        record.pop("schema", None)
        numbered.append(
            {
                "schema": SCHEMA_VERSION,
                "run_id": meta["run_id"],
                "seq": seq,
                "timestamp": utc_now(),
                **record,
            }
        )
    return meta, numbered


def backfill_run_dir(
    run_dir: str | Path,
    *,
    meta: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Backfill every recognized artifact in a run directory into one trace."""
    directory = Path(run_dir)
    base_meta: dict[str, Any] = dict(meta or {})
    provenance_file = directory / "provenance.json"
    if provenance_file.exists():
        try:
            prov = json.loads(provenance_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prov = {}
        if prov:
            base_meta.setdefault(
                "git",
                {
                    "commit": prov.get("code_commit"),
                    "branch": None,
                    "dirty": None,
                },
            )
            config = prov.get("config")
            if config is not None:
                base_meta.setdefault("config", config)
            base_meta.setdefault(
                "seed",
                prov.get("seed")
                or (config.get("seed") if isinstance(config, Mapping) else None),
            )
            base_meta.setdefault(
                "dataset",
                {
                    key: prov[key]
                    for key in (
                        "plan_sha256",
                        "corpus_sha256",
                        "split_selection_sha256",
                        "trained_selection_sha256",
                    )
                    if key in prov
                },
            )
            base_meta.setdefault("extra", {})
            base_meta["extra"] = dict(base_meta["extra"])
            base_meta["extra"].setdefault("provenance", prov)
    config_path = directory / "config.json"
    if config_path.exists():
        base_meta.setdefault("config_file", file_fingerprint(config_path))

    combined_events: list[dict[str, Any]] = []
    run_id = f"backfill-{directory.name}"
    meta_final: dict[str, Any] = {"run_id": run_id, **base_meta}
    sources: list[dict[str, Any]] = []
    unrecoverable: list[str] = []

    history_path = directory / "history.json"
    if history_path.exists():
        _, events = backfill_history(history_path, meta={"run_id": run_id})
        event_meta = events[0].get("meta", {})
        if isinstance(event_meta.get("backfill"), Mapping):
            sources.append(event_meta["backfill"]["source_file"])
            unrecoverable.extend(event_meta["backfill"].get("unrecoverable", []))
        combined_events.extend(events[1:])
    for shard in sorted(directory.glob("shard_*.json")):
        payload = json.loads(shard.read_text(encoding="utf-8"))
        if "step_losses" not in payload:
            continue
        _, events = backfill_history(shard, meta={"run_id": run_id})
        sources.append(file_fingerprint(shard))
        unrecoverable.extend(BACKFILL_LIMITS.get("panel2_payload", []))
        for event in events[1:]:
            extra = dict(event.get("extra") or {})
            extra["shard_rank"] = payload.get("rank")
            event["extra"] = extra
            combined_events.append(event)
        meta_final.setdefault(
            "dataset",
            {
                "plan_sha256": payload.get("plan_sha256"),
                "eval_plan_sha256": payload.get("eval_plan_sha256"),
            },
        )
        meta_final.setdefault(
            "optimizer",
            {
                "name": "AdamW",
                "lr": payload.get("lr"),
                "weight_decay": 0.01,
            },
        )
        meta_final.setdefault("seed", 42)
        meta_final.setdefault("precision", "bfloat16")
        meta_final.setdefault("extra", {})
        meta_final["extra"] = {
            **meta_final["extra"],
            "optimizer_state": payload.get("optimizer_state"),
            "weights_sha256": payload.get("weights_sha256"),
        }
    for checkpoint in sorted(directory.glob("checkpoint_*_shard_*.json")):
        try:
            cp = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        counts = cp.get("val_counts") or {}
        all_counts = counts.get("all") or []
        eval_block = {}
        if isinstance(all_counts, list) and len(all_counts) >= 2:
            eval_block = {
                "correct": all_counts[0],
                "n_items": all_counts[1],
                "accuracy": all_counts[0] / all_counts[1] if all_counts[1] else None,
            }
        if eval_block:
            combined_events.append(
                {
                    "kind": "checkpoint",
                    "epoch": None,
                    "step": cp.get("step"),
                    "path": None,
                    "sha256": cp.get("weights_sha256"),
                    "bytes": cp.get("weights_bytes"),
                    "extra": {
                        "eval": eval_block,
                        "source_format": "validation_checkpoint",
                        "rank": cp.get("rank"),
                    },
                    "backfilled": True,
                }
            )
        sources.append(file_fingerprint(checkpoint))
    steps_path = directory / "steps.jsonl"
    if steps_path.exists():
        read = read_events(steps_path)
        for record in read["events"]:
            combined_events.append(
                {
                    "kind": "step",
                    "step": record.get("step"),
                    "global_step": record.get("step"),
                    "epoch": None,
                    "loss": record.get("loss"),
                    "losses": {},
                    "lr": None,
                    "grad_norm": None,
                    "samples": record.get("rows"),
                    "rows": record.get("rows"),
                    "tokens": None,
                    "elapsed_s": None,
                    "backfilled": True,
                    "source_format": "steps_jsonl",
                }
            )
        sources.append(file_fingerprint(steps_path))
        unrecoverable.extend(BACKFILL_LIMITS.get("steps_jsonl", []))

    seen_limits: set[str] = set()
    limits = []
    for item in unrecoverable:
        if item not in seen_limits:
            seen_limits.add(item)
            limits.append(item)
    meta_final["backfill"] = {
        "source_format": "run_dir",
        "sources": sources,
        "unrecoverable": limits,
    }
    meta_final = json_safe(meta_final)
    events_sorted = sorted(
        combined_events,
        key=lambda event: (
            event.get("epoch") if event.get("epoch") is not None else 10**9,
            event.get("step") if event.get("step") is not None else 0,
            0 if event.get("kind") == "step" else 1,
        ),
    )
    numbered: list[dict[str, Any]] = [
        {
            "schema": SCHEMA_VERSION,
            "run_id": run_id,
            "kind": "run",
            "seq": 0,
            "timestamp": utc_now(),
            "meta": meta_final,
        }
    ]
    for seq, event in enumerate(events_sorted, 1):
        record = dict(event)
        record.pop("run_id", None)
        record.pop("seq", None)
        record.pop("schema", None)
        numbered.append(
            {
                "schema": SCHEMA_VERSION,
                "run_id": run_id,
                "seq": seq,
                "timestamp": utc_now(),
                **record,
            }
        )
    return meta_final, numbered


def write_backfill(
    source: str | Path,
    output: str | Path,
    *,
    source_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Backfill a history file, payload, or run directory into JSONL."""
    source_path = Path(source)
    if source_path.is_dir():
        meta, events = backfill_run_dir(source_path, meta=source_meta)
    else:
        meta, events = backfill_history(source_path, meta=source_meta)
    write_trace_atomic(output, events)
    return {"output": str(output), "meta": meta, "events": len(events)}


# ---------------------------------------------------------------------------
# Series extraction (shared by plotting and comparison)
# ---------------------------------------------------------------------------


def resolve_trace(path: str | Path) -> Path:
    """Resolve a trace file, or the canonical trace inside a run directory."""
    path = Path(path)
    if path.is_dir():
        for name in (DEFAULT_TRACE_NAME, "metrics_rank0.jsonl"):
            candidate = path / name
            if candidate.exists():
                return candidate
        candidates = sorted(path.glob("metrics_rank*.jsonl"))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(f"{path}: no metrics JSONL found")
    return path


def extract_series(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Turn canonical events into the meta, step and epoch series."""
    meta: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    epochs: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("kind")
        if kind == "run" and not meta:
            meta = dict(event.get("meta") or {})
        elif kind == "step":
            steps.append(
                {
                    "x": event.get("global_step", event.get("step")),
                    "step": event.get("step"),
                    "global_step": event.get("global_step", event.get("step")),
                    "epoch": event.get("epoch"),
                    "loss": event.get("loss"),
                    "losses": event.get("losses") or {},
                    "lr": event.get("lr"),
                    "grad_norm": event.get("grad_norm"),
                    "samples": event.get("samples"),
                    "rows": event.get("rows"),
                    "tokens": event.get("tokens"),
                    "elapsed_s": event.get("elapsed_s"),
                    "samples_per_s": event.get("samples_per_s"),
                    "tokens_per_s": event.get("tokens_per_s"),
                    "memory": event.get("memory"),
                    "backfilled": bool(event.get("backfilled")),
                }
            )
        elif kind == "epoch":
            epochs.append(
                {
                    "x": event.get("epoch"),
                    "epoch": event.get("epoch"),
                    "train": event.get("train"),
                    "eval": event.get("eval"),
                    "lr": event.get("lr"),
                    "elapsed_s": event.get("elapsed_s"),
                    "samples": event.get("samples"),
                    "tokens": event.get("tokens"),
                    "samples_per_s": event.get("samples_per_s"),
                    "tokens_per_s": event.get("tokens_per_s"),
                    "checkpoint": event.get("checkpoint"),
                    "extra": event.get("extra") or {},
                    "backfilled": bool(event.get("backfilled")),
                }
            )
        elif kind == "checkpoint":
            checkpoints.append(dict(event))
    return {"meta": meta, "steps": steps, "epochs": epochs, "checkpoints": checkpoints}


def _series_points(series: Mapping[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """Flatten a series dict into named x/y point lists for plotting/comparison."""
    out: dict[str, list[tuple[float, float]]] = {}

    def add(name: str, x: Any, y: Any) -> None:
        if x is None or y is None or isinstance(y, bool):
            return
        if not isinstance(y, (int, float)) or not math.isfinite(float(y)):
            return
        out.setdefault(name, []).append((float(x), float(y)))

    for step in series["steps"]:
        x = step.get("x")
        add("train/loss", x, step.get("loss"))
        for name, value in (step.get("losses") or {}).items():
            add(f"train/{name}/loss", x, value)
        for key in ("lr", "grad_norm", "samples_per_s", "tokens_per_s"):
            add(f"step/{key}", x, step.get(key))
    for epoch in series["epochs"]:
        x = epoch.get("epoch")
        train = epoch.get("train")
        if isinstance(train, Mapping):
            add("train/epoch_loss", x, train.get("loss"))
            for name, value in (train.get("losses") or {}).items():
                add(f"train/{name}/loss", x, value)
        eval_block = epoch.get("eval")
        if isinstance(eval_block, Mapping):
            add("eval/loss", x, eval_block.get("loss"))
            add("eval/accuracy", x, eval_block.get("accuracy"))
            for name, metrics in (eval_block.get("by_type") or {}).items():
                if isinstance(metrics, Mapping):
                    add(f"eval/{name}/loss", x, metrics.get("loss"))
                    add(f"eval/{name}/accuracy", x, metrics.get("accuracy"))
        for key in ("lr", "samples_per_s", "tokens_per_s"):
            add(f"epoch/{key}", x, epoch.get(key))
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_SVG_COLORS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
    "#bcbd22",
    "#7f7f7f",
)


def _panel_svg(
    x0: float,
    y0: float,
    width: float,
    height: float,
    series_list: list[tuple[str, list[tuple[float, float]]]],
    title: str,
) -> str:
    """One line-chart panel as SVG elements."""
    plot_x, plot_y = x0 + 60, y0 + 30
    plot_w, plot_h = width - 90, height - 80
    parts = [
        f'<text x="{x0 + width / 2:.1f}" y="{y0 + 18:.1f}" '
        f'text-anchor="middle" font-size="14" font-family="sans-serif">{title}</text>'
    ]
    xs = [x for _, points in series_list for x, _ in points]
    ys = [y for _, points in series_list for _, y in points]
    if not xs or not ys:
        parts.append(
            f'<text x="{x0 + width / 2:.1f}" y="{y0 + height / 2:.1f}" '
            'text-anchor="middle" font-size="12" fill="#666">no data</text>'
        )
        return "".join(parts)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max == x_min:
        x_max = x_min + 1.0
    if y_max == y_min:
        y_max = y_min + (abs(y_min) * 0.1 or 1.0)
    pad = (y_max - y_min) * 0.08
    y_min -= pad
    y_max += pad

    def sx(value: float) -> float:
        return plot_x + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return plot_y + plot_h - (value - y_min) / (y_max - y_min) * plot_h

    parts.append(
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_w}" height="{plot_h}" '
        'fill="none" stroke="#333" stroke-width="1"/>'
    )
    for tick in range(5):
        frac = tick / 4
        xv = x_min + frac * (x_max - x_min)
        yv = y_min + frac * (y_max - y_min)
        px, py = sx(xv), sy(yv)
        parts.append(
            f'<line x1="{px:.1f}" y1="{plot_y + plot_h}" x2="{px:.1f}" '
            f'y2="{plot_y + plot_h + 4}" stroke="#333"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{plot_y + plot_h + 18}" text-anchor="middle" '
            f'font-size="10" font-family="sans-serif">{xv:.3g}</text>'
        )
        parts.append(
            f'<line x1="{plot_x - 4}" y1="{py:.1f}" x2="{plot_x}" y2="{py:.1f}" '
            'stroke="#333"/>'
        )
        parts.append(
            f'<text x="{plot_x - 8}" y="{py + 3:.1f}" text-anchor="end" '
            f'font-size="10" font-family="sans-serif">{yv:.4g}</text>'
        )
    for index, (name, points) in enumerate(series_list):
        color = _SVG_COLORS[index % len(_SVG_COLORS)]
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in points)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" '
            f'points="{coords}"/>'
        )
        lx = plot_x + 8 + (index % 4) * 190
        ly = plot_y + 16 + (index // 4) * 16
        parts.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{lx + 23}" y="{ly}" font-size="11" '
            f'font-family="sans-serif">{name}</text>'
        )
    return "".join(parts)


def _write_loss_svg(
    points: Mapping[str, list[tuple[float, float]]], path: Path
) -> None:
    """Stdlib SVG fallback: train-loss and eval/accuracy panels."""
    train_series = [
        (name, values)
        for name, values in sorted(points.items())
        if name.startswith("train/") and name.endswith("loss") and values
    ]
    if train_series:
        # Prefer the step-level total when present; keep epoch fallback only
        # if step losses are absent.
        has_step = any(name == "train/loss" for name, _ in train_series)
        if has_step:
            train_series = [
                (name, values)
                for name, values in train_series
                if name != "train/epoch_loss"
            ]
    eval_loss = [
        (name, values)
        for name, values in sorted(points.items())
        if name.startswith("eval/") and name.endswith("loss") and values
    ]
    if eval_loss:
        eval_series = eval_loss
        eval_title = "Validation loss"
    else:
        eval_series = [
            (name, values)
            for name, values in sorted(points.items())
            if name.startswith("eval/") and name.endswith("accuracy") and values
        ]
        eval_title = "Validation accuracy"
    width, height = 960, 340
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height * 2}" '
        f'viewBox="0 0 {width} {height * 2}" role="img">',
        f'<rect width="{width}" height="{height * 2}" fill="white"/>',
        _panel_svg(0, 0, width, height, train_series, "Training loss"),
        _panel_svg(0, height, width, height, eval_series, eval_title),
        "</svg>",
    ]
    path.write_text("".join(body), encoding="utf-8")


def _plot_with_matplotlib(
    points: Mapping[str, list[tuple[float, float]]],
    outputs: dict[str, Path],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_series = [
        (name, values)
        for name, values in sorted(points.items())
        if name.startswith("train/") and name.endswith("loss") and values
    ]
    if any(name == "train/loss" for name, _ in train_series):
        train_series = [
            (name, values)
            for name, values in train_series
            if name != "train/epoch_loss"
        ]
    eval_loss = [
        (name, values)
        for name, values in sorted(points.items())
        if name.startswith("eval/") and name.endswith("loss") and values
    ]
    eval_accuracy = [
        (name, values)
        for name, values in sorted(points.items())
        if name.startswith("eval/") and name.endswith("accuracy") and values
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, values in train_series:
        axes[0].plot([x for x, _ in values], [y for _, y in values], label=name)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("step / epoch")
    axes[0].set_ylabel("loss")
    if train_series:
        axes[0].legend(fontsize=8)
    if eval_loss or eval_accuracy:
        for name, values in eval_loss or eval_accuracy:
            axes[1].plot([x for x, _ in values], [y for _, y in values], label=name)
        axes[1].set_title("Validation loss" if eval_loss else "Validation accuracy")
        axes[1].set_xlabel("epoch")
        axes[1].legend(fontsize=8)
    else:
        axes[1].text(0.5, 0.5, "no validation metrics", ha="center", va="center")
    fig.tight_layout()
    for fmt, path in outputs.items():
        fig.savefig(path, format="png" if fmt == "png" else "svg", dpi=120)
    plt.close(fig)

    diag_series = [
        (name, values)
        for name, values in sorted(points.items())
        if name.split("/")[-1] in ("lr", "grad_norm", "samples_per_s", "tokens_per_s")
        and values
    ]
    if diag_series:
        fig, axes = plt.subplots(
            len(diag_series), 1, figsize=(9, max(2.4, 2.0 * len(diag_series)))
        )
        if len(diag_series) == 1:
            axes = [axes]
        for axis, (name, values) in zip(axes, diag_series):
            axis.plot([x for x, _ in values], [y for _, y in values], label=name)
            axis.set_ylabel(name.split("/")[-1])
            axis.set_xlabel("step / epoch")
            axis.legend(fontsize=8)
        fig.tight_layout()
        for fmt, path in outputs.items():
            diag_path = path.with_name(path.stem + "_diagnostics" + path.suffix)
            fig.savefig(diag_path, format="png" if fmt == "png" else "svg", dpi=120)
        plt.close(fig)


def plot_training_curves(
    trace_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    prefix: str = "loss_curves",
    formats: Iterable[str] = ("png", "svg"),
) -> dict[str, Any]:
    """Write loss-curve plots (and diagnostics) as PNG and/or SVG.

    Matplotlib is used when installed; without it an SVG loss plot is still
    written by the stdlib renderer and PNG is reported as skipped.
    """
    trace = resolve_trace(trace_path)
    events = read_events(trace)["events"]
    series = extract_series(events)
    points = _series_points(series)
    out = Path(out_dir) if out_dir is not None else trace.parent
    out.mkdir(parents=True, exist_ok=True)
    wanted = [fmt.lower().lstrip(".") for fmt in formats]
    for fmt in wanted:
        if fmt not in ("png", "svg"):
            raise ValueError(f"unsupported plot format {fmt!r}")
    written: list[str] = []
    skipped: list[str] = []
    try:
        import matplotlib  # noqa: F401

        have_matplotlib = True
    except Exception:  # noqa: BLE001
        have_matplotlib = False
    if have_matplotlib:
        outputs = {fmt: out / f"{prefix}.{fmt}" for fmt in wanted}
        _plot_with_matplotlib(points, outputs)
        written.extend(str(path) for path in outputs.values())
        if any(
            name.split("/")[-1] in ("lr", "grad_norm", "samples_per_s", "tokens_per_s")
            for name in points
        ):
            written.extend(
                str(path.with_name(path.stem + "_diagnostics" + path.suffix))
                for path in outputs.values()
            )
    else:
        if "svg" in wanted:
            svg_path = out / f"{prefix}.svg"
            _write_loss_svg(points, svg_path)
            written.append(str(svg_path))
        if "png" in wanted:
            skipped.append("png (matplotlib unavailable)")
    return {
        "trace": str(trace),
        "written": written,
        "skipped": skipped,
        "series": sorted(points),
    }


# ---------------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------------

_MATCH_FIELDS = (
    "seed",
    "torch_seed",
    "precision",
    "optimizer.name",
    "optimizer.lr",
    "optimizer.weight_decay",
    "dataset.digest",
    "config_sha256",
    "world_size",
    "batch.effective_batch_rows",
    "batch.accumulation_steps",
    "batch.batch_backbone",
    "max_grad_norm",
)


def _dig(mapping: Any, dotted: str) -> Any:
    current = mapping
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _epoch_metrics(epoch: Mapping[str, Any]) -> dict[str, float]:
    """Flatten one epoch record into comparable scalar metrics."""
    metrics: dict[str, float] = {}
    train = epoch.get("train")
    if isinstance(train, Mapping):
        if train.get("loss") is not None:
            metrics["train/loss"] = float(train["loss"])
        for key, value in (train.get("losses") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"train/{key}"] = float(value)
    eval_block = epoch.get("eval")
    if isinstance(eval_block, Mapping):
        if eval_block.get("loss") is not None:
            metrics["eval/loss"] = float(eval_block["loss"])
        if eval_block.get("accuracy") is not None:
            metrics["eval/accuracy"] = float(eval_block["accuracy"])
        for name, block in (eval_block.get("by_type") or {}).items():
            if not isinstance(block, Mapping):
                continue
            for key in ("loss", "accuracy"):
                if block.get(key) is not None:
                    metrics[f"eval/{name}/{key}"] = float(block[key])
    if epoch.get("lr") is not None:
        metrics["lr"] = float(epoch["lr"])
    if epoch.get("elapsed_s") is not None:
        metrics["elapsed_s"] = float(epoch["elapsed_s"])
    return metrics


def compare_runs(
    baseline: str | Path,
    candidate: str | Path,
    *,
    out_path: str | Path | None = None,
    match_fields: Iterable[str] = _MATCH_FIELDS,
) -> dict[str, Any]:
    """Compare a candidate trace against a baseline at matched epochs/steps.

    Metadata fields that decide whether the runs are matched (seed, precision,
    optimizer, dataset digest, batch size) are checked first.  A field missing
    on either side counts as unconfirmed, not as a match.
    """
    base_trace = resolve_trace(baseline)
    cand_trace = resolve_trace(candidate)
    base_series = extract_series(read_events(base_trace)["events"])
    cand_series = extract_series(read_events(cand_trace)["events"])
    base_meta = base_series["meta"]
    cand_meta = cand_series["meta"]

    mismatches: list[dict[str, Any]] = []
    unrecorded: list[str] = []
    for field in match_fields:
        base_value = _dig(base_meta, field)
        cand_value = _dig(cand_meta, field)
        if base_value is None and cand_value is None:
            unrecorded.append(field)
        elif base_value is None or cand_value is None:
            mismatches.append(
                {
                    "field": field,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "reason": "missing",
                }
            )
        elif base_value != cand_value:
            mismatches.append(
                {
                    "field": field,
                    "baseline": base_value,
                    "candidate": cand_value,
                    "reason": "differs",
                }
            )
    matched = not mismatches

    base_epochs = {
        epoch["epoch"]: _epoch_metrics(epoch)
        for epoch in base_series["epochs"]
        if epoch.get("epoch") is not None
    }
    cand_epochs = {
        epoch["epoch"]: _epoch_metrics(epoch)
        for epoch in cand_series["epochs"]
        if epoch.get("epoch") is not None
    }
    common_epochs = sorted(set(base_epochs) & set(cand_epochs))
    epoch_deltas: dict[str, Any] = {}
    for epoch in common_epochs:
        b_metrics = base_epochs[epoch]
        c_metrics = cand_epochs[epoch]
        entry = {}
        for metric in sorted(set(b_metrics) & set(c_metrics)):
            delta = c_metrics[metric] - b_metrics[metric]
            entry[metric] = {
                "baseline": b_metrics[metric],
                "candidate": c_metrics[metric],
                "delta": delta,
            }
        epoch_deltas[str(epoch)] = entry
    only_in_candidate = sorted(set(cand_epochs) - set(base_epochs))
    only_in_baseline = sorted(set(base_epochs) - set(cand_epochs))

    base_steps = {
        step.get("global_step", step.get("step")): step
        for step in base_series["steps"]
        if step.get("global_step", step.get("step")) is not None
    }
    cand_steps = {
        step.get("global_step", step.get("step")): step
        for step in cand_series["steps"]
        if step.get("global_step", step.get("step")) is not None
    }
    common_steps = sorted(set(base_steps) & set(cand_steps))
    steps_report: dict[str, Any] = {"common": len(common_steps)}
    if common_steps:
        loss_deltas = []
        for step_id in common_steps:
            base_loss = base_steps[step_id].get("loss")
            cand_loss = cand_steps[step_id].get("loss")
            if base_loss is not None and cand_loss is not None:
                loss_deltas.append((step_id, cand_loss - base_loss))
        if loss_deltas:
            steps_report["first_step"] = {
                "step": loss_deltas[0][0],
                "delta_loss": loss_deltas[0][1],
            }
            steps_report["last_step"] = {
                "step": loss_deltas[-1][0],
                "delta_loss": loss_deltas[-1][1],
            }
            steps_report["mean_delta_loss"] = sum(
                delta for _, delta in loss_deltas
            ) / len(loss_deltas)
        steps_report["missing_in_candidate"] = sorted(set(base_steps) - set(cand_steps))
        steps_report["only_in_candidate"] = sorted(set(cand_steps) - set(base_steps))

    def best(epochs: dict[int, dict[str, float]]) -> dict[str, Any] | None:
        scored = [
            (epoch, metrics)
            for epoch, metrics in epochs.items()
            if "eval/loss" in metrics or "eval/accuracy" in metrics
        ]
        if not scored:
            return None
        if any("eval/loss" in metrics for _, metrics in scored):
            epoch, metrics = min(
                scored, key=lambda pair: pair[1].get("eval/loss", float("inf"))
            )
            return {
                "epoch": epoch,
                "metric": "eval/loss",
                "value": metrics.get("eval/loss"),
            }
        epoch, metrics = max(
            scored, key=lambda pair: pair[1].get("eval/accuracy", float("-inf"))
        )
        return {
            "epoch": epoch,
            "metric": "eval/accuracy",
            "value": metrics.get("eval/accuracy"),
        }

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kind": "comparison",
        "baseline": {"trace": str(base_trace), "meta": base_meta},
        "candidate": {"trace": str(cand_trace), "meta": cand_meta},
        "matched": matched,
        "mismatches": mismatches,
        "unrecorded": unrecorded,
        "epochs": {
            "common": common_epochs,
            "deltas": epoch_deltas,
            "only_in_baseline": only_in_baseline,
            "only_in_candidate": only_in_candidate,
            "best_baseline": best(base_epochs),
            "best_candidate": best(cand_epochs),
        },
        "steps": steps_report,
        "notes": (
            []
            if matched
            else [
                "runs are not confirmed as matched: "
                + ", ".join(sorted({m["field"] for m in mismatches}))
            ]
        ),
    }
    if out_path is not None:
        _atomic_write_json(Path(out_path), report)
    return report


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                json_safe(dict(payload)),
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# W&B dry run
# ---------------------------------------------------------------------------


def wandb_dry_run(
    trace: str | Path | None = None,
    *,
    mode: str | None = None,
    project: str | None = None,
    entity: str | None = None,
    dir: str | Path | None = None,
    tags: Iterable[str] | str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Validate the optional W&B payload without importing wandb or networking.

    Reads a trace if given, otherwise builds a synthetic sample envelope so the
    login/connectivity smoke test can run before any GPU experiment.
    """
    config = resolve_wandb_config(
        mode=mode, project=project, entity=entity, dir=dir, tags=tags,
        base_url=base_url, run_name="wandb-dry-run",
    )
    notes: list[str] = []
    if config.get("base_url") is None:
        notes.append(
            "no base URL configured; the W&B SDK default endpoint applies"
        )

    def synthetic_events() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        meta = build_run_meta(
            run_id="wandb-dry-run",
            name="wandb-dry-run",
            trainer="observability.wandb_dry_run",
            config={"dry_run": True, "tokenizer": "/srv/private/tokenizer.json"},
            dataset={"kind": "synthetic", "digest": "0" * 64, "n_items": 2},
            seed=0,
            precision={"heads": "fp32"},
            optimizer={"name": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
            batch={"per_rank_rows": 2, "world_size": 1, "effective_batch_rows": 2},
            max_grad_norm=1.0,
            extra={"note": "synthetic"},
        )
        events = [
            {"kind": "run", "run_id": "wandb-dry-run", "meta": meta},
            {"kind": "step", "global_step": 1, "loss": 1.25, "losses": {"noul": 0.7},
             "lr": 1e-3, "grad_norm": 0.5, "samples": 2, "rows": 2,
             "tokens": {"real": 12, "padded": 16}, "elapsed_s": 0.1,
             "samples_per_s": 20.0, "tokens_per_s": 120.0,
             "memory": {"peak_mb": 128.0}},
            {"kind": "epoch", "epoch": 1, "lr": 1e-3,
             "train": {"loss": 1.2, "losses": {"noul": 0.65}},
             "eval": {"loss": 1.1, "accuracy": 0.5, "by_type": {"noul": {"accuracy": 0.5}}}},
            {"kind": "checkpoint", "path": "/srv/private/ckpt.pt", "step": 1,
             "epoch": 1, "sha256": "0" * 64, "bytes": 10,
             "extra": {"role": "selected", "eval": {"loss": 1.1, "accuracy": 0.5}}},
            {"kind": "end", "status": "smoke"},
        ]
        return events, meta

    if trace is None:
        events, meta = synthetic_events()
        events = [json_safe(event) for event in events]
        source = "synthetic"
    else:
        resolved = resolve_trace(trace)
        events = read_events(resolved)["events"]
        series = extract_series(events)
        meta = series.get("meta") or {}
        if not meta:
            notes.append("trace has no run metadata event")
        source = str(resolved)
        source = redact_path(source)

    safe_meta = sanitize_wandb_metadata(meta)
    required = ("git", "config_sha256", "dataset", "seed", "precision", "optimizer", "batch")
    missing = [key for key in required if safe_meta.get(key) in (None, {}, [])]
    step_events = [event for event in events if event.get("kind") == "step"]
    epoch_events = [event for event in events if event.get("kind") == "epoch"]
    checkpoint_events = [event for event in events if event.get("kind") == "checkpoint"]
    sample_step = next((_step_metrics(event) for event in step_events if _step_metrics(event)), {})
    sample_epoch = next((_epoch_metrics(event) for event in epoch_events if _epoch_metrics(event)), {})
    heldout_points = sum(len(_checkpoint_metrics(event)) for event in checkpoint_events)
    checkpoint_refs = []
    for event in checkpoint_events:
        extra = event.get("extra") if isinstance(event.get("extra"), Mapping) else {}
        checkpoint_refs.append({
            "path": redact_path(event["path"]) if event.get("path") is not None else None,
            "role": extra.get("role"),
            "step": event.get("step"),
            "epoch": event.get("epoch"),
            "sha256": event.get("sha256"),
            "bytes": event.get("bytes"),
        })
    config_out = dict(config)
    if config_out.get("dir") is not None:
        config_out["dir"] = redact_path(config_out["dir"])
    return {
        "dry_run": True,
        "wandb_imported": False,
        "network_used": False,
        "mode": config["mode"],
        "project": config["project"],
        "entity": config["entity"],
        "base_url": _redact_url(config.get("base_url")),
        "base_url_source": config["base_url_source"],
        "dir": config_out.get("dir"),
        "tags": config["tags"],
        "trace": source,
        "n_steps": len(step_events),
        "n_epochs": len(epoch_events),
        "n_checkpoints": len(checkpoint_events),
        "heldout_metric_points": heldout_points,
        "sample_step_keys": sorted(sample_step),
        "sample_epoch_keys": sorted(sample_epoch),
        "metadata_keys": sorted(safe_meta),
        "missing_metadata": missing,
        "checkpoint_references": checkpoint_refs,
        "artifact_uploads": False,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m model.training.observability",
        description="Plot, compare and backfill Krino training traces.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plot = commands.add_parser("plot", help="plot loss curves from a trace")
    plot.add_argument("trace")
    plot.add_argument("--out-dir", default=None)
    plot.add_argument("--prefix", default="loss_curves")
    plot.add_argument("--formats", default="png,svg")
    compare = commands.add_parser("compare", help="compare candidate vs baseline trace")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--out", default=None)
    backfill = commands.add_parser("backfill", help="convert old logs to JSONL")
    backfill.add_argument("source", help="history.json, shard JSON, or run directory")
    backfill.add_argument("--output", required=True)
    summary = commands.add_parser("summary", help="print trace metadata and counts")
    summary.add_argument("trace")
    dry = commands.add_parser(
        "wandb-dry-run",
        help="validate W&B payload/config without importing wandb or using network",
    )
    dry.add_argument(
        "--trace",
        default=None,
        help="optional existing trace; omit to use a synthetic payload",
    )
    add_wandb_arguments(dry)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.command == "plot":
        result = plot_training_curves(
            args.trace,
            out_dir=args.out_dir,
            prefix=args.prefix,
            formats=[item for item in args.formats.split(",") if item],
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "compare":
        report = compare_runs(args.baseline, args.candidate, out_path=args.out)
        print(
            json.dumps(
                {
                    "matched": report["matched"],
                    "mismatches": report["mismatches"],
                    "epochs": report["epochs"]["common"],
                    "steps": report["steps"],
                    "best_baseline": report["epochs"]["best_baseline"],
                    "best_candidate": report["epochs"]["best_candidate"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "backfill":
        result = write_backfill(args.source, args.output)
        print(
            json.dumps(
                {
                    "output": result["output"],
                    "events": result["events"],
                    "unrecoverable": result["meta"]
                    .get("backfill", {})
                    .get("unrecoverable", []),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "wandb-dry-run":
        result = wandb_dry_run(
            args.trace,
            mode=args.wandb_mode,
            project=args.wandb_project,
            entity=args.wandb_entity,
            dir=args.wandb_dir,
            tags=args.wandb_tags,
            base_url=args.wandb_base_url,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "summary":
        trace = resolve_trace(args.trace)
        read = read_events(trace)
        series = extract_series(read["events"])
        print(
            json.dumps(
                {
                    "trace": str(trace),
                    "meta": series["meta"],
                    "n_steps": len(series["steps"]),
                    "n_epochs": len(series["epochs"]),
                    "n_checkpoints": len(series["checkpoints"]),
                    "skipped_lines": len(read["skipped_lines"]),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
