"""Persistent authorized-model routing with circuit breaking and no DeepSeek."""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

DEEPSEEK = re.compile(r"(?:^|[-_:/])deepseek(?:[-_:/]|$)|deepseek-v", re.I)
DEFAULT_MODELS = ("ergo", "inkling-2-small", "muse-spark-open", "nemo"+"chonk-flash", "nemo"+"chonk-nano")


class ProviderRouter:
    def __init__(self, state_path: str | Path, models: list[str] | tuple[str, ...] = DEFAULT_MODELS,
                 failure_threshold: int = 5, cooldown_s: float = 60.0,
                 clock: Callable[[], float] = time.time):
        if failure_threshold <= 0 or cooldown_s < 0:
            raise ValueError("failure_threshold must be positive and cooldown non-negative")
        self.path = Path(state_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = Path(str(self.path)+".lock")
        self.models = tuple(models)
        if not self.models:
            raise ValueError("at least one authorized model is required")
        for model in self.models:
            if DEEPSEEK.search(model):
                raise ValueError(f"DeepSeek model is forbidden: {model}")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock

    def _load(self) -> dict[str, Any]:
        try:
            state = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {"schema":"krino.v3.provider_router/v1", "models":{}}
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"corrupt provider state: {exc}") from exc
        if state.get("schema") != "krino.v3.provider_router/v1" or not isinstance(state.get("models"), dict):
            raise RuntimeError("invalid provider state schema")
        return state

    def _save(self, state: dict[str, Any]) -> None:
        temporary = self.path.with_name(self.path.name+f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(state, indent=1, sort_keys=True)+"\n")
        os.replace(temporary, self.path)

    def choose(self, index: int) -> str:
        handle = open(self.lock_path, "w")
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            state = self._load(); now = self.clock()
            healthy = []
            for model in self.models:
                if DEEPSEEK.search(model):
                    continue
                record = state["models"].get(model, {})
                if float(record.get("open_until", 0)) <= now:
                    healthy.append(model)
            if not healthy:
                raise RuntimeError("all authorized providers are circuit-open")
            return healthy[index % len(healthy)]
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN); handle.close()

    def record(self, model: str, status: str) -> dict[str, Any]:
        if DEEPSEEK.search(model):
            raise ValueError(f"DeepSeek model is forbidden: {model}")
        handle = open(self.lock_path, "w")
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            state = self._load(); now = self.clock()
            record = state["models"].setdefault(model, {"consecutive_failures":0, "open_until":0.0,
                                                         "successes":0, "failures":0, "last_status":""})
            if status == "ok":
                record.update(consecutive_failures=0, open_until=0.0, last_status=status)
                record["successes"] = int(record.get("successes", 0)) + 1
            else:
                record["failures"] = int(record.get("failures", 0)) + 1
                record["consecutive_failures"] = int(record.get("consecutive_failures", 0)) + 1
                record["last_status"] = status
                if int(record["consecutive_failures"]) >= self.failure_threshold:
                    record["open_until"] = now + self.cooldown_s
            state["models"][model] = record
            self._save(state)
            return dict(record)
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN); handle.close()
