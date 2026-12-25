"""Cross-process, fail-closed token bucket for shared gateway traffic."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
from pathlib import Path
from typing import Callable


class SharedLimitError(RuntimeError):
    pass


class SharedRateLimiter:
    """A token bucket whose configuration is bound to its shared state file."""

    def __init__(self, path: str | Path, rate_per_s: float, burst: float | None = None,
                 clock: Callable[[], float] = time.time):
        if rate_per_s <= 0:
            raise SharedLimitError(f"rate_per_s must be positive, got {rate_per_s!r}")
        self.path = Path(path)
        self.rate = float(rate_per_s)
        self.burst = float(burst if burst is not None else max(1.0, rate_per_s))
        if self.burst < 1.0:
            raise SharedLimitError(f"burst must be at least 1, got {self.burst!r}")
        self._clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = Path(str(self.path) + ".lock")

    def _read(self) -> tuple[float, float, float | None, float | None]:
        if not self.path.exists():
            return self.burst, self._clock(), None, None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            tokens, ts = float(raw["tokens"]), float(raw["ts"])
            if tokens < 0 or ts < 0:
                raise ValueError("negative bucket state")
            rate = float(raw["rate"]) if "rate" in raw else None
            burst = float(raw["burst"]) if "burst" in raw else None
            return tokens, ts, rate, burst
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise SharedLimitError(f"corrupt or unreadable limiter state {self.path}: {exc}") from exc

    def _write(self, tokens: float, ts: float) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"tokens": tokens, "ts": ts, "rate": self.rate, "burst": self.burst}) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def try_take(self) -> float:
        """Take one token; return zero on success or the seconds until the next token."""
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            tokens, ts, stored_rate, stored_burst = self._read()
            if stored_rate is not None and stored_rate != self.rate:
                raise SharedLimitError(f"rate mismatch: state={stored_rate}, caller={self.rate}")
            if stored_burst is not None and stored_burst != self.burst:
                raise SharedLimitError(f"burst mismatch: state={stored_burst}, caller={self.burst}")
            now = self._clock()
            tokens = min(self.burst, tokens + max(0.0, now - ts) * self.rate)
            if tokens >= 1.0:
                self._write(tokens - 1.0, now)
                return 0.0
            self._write(tokens, now)
            return max(0.0, (1.0 - tokens) / self.rate)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    async def acquire(self) -> None:
        while True:
            wait = self.try_take()
            if wait == 0.0:
                return
            await asyncio.sleep(min(max(wait, 0.005), 1.0))
