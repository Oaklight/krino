"""Cross-process request-rate limiter for ALCF gateway traffic (stdlib only).

The Rosetta gateway egresses from one address, and ALCF documents 50 req/s per IP
and 20 req/s per caller.  Every generator process that shares the gateway must
draw from one bucket, so the bucket state lives in a small file protected by an
exclusive ``flock``.  A process that cannot take a token waits and retries; the
wait is bounded by the refill rate, never by a fixed long sleep.

The file is a token bucket, ``{"tokens": float, "ts": float}``.  ``ts`` uses
``time.time()`` because separate processes must share one clock.  An absent or
corrupt file is treated as a full bucket, so a crash cannot wedge the fleet.
"""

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
    """Token bucket shared by every process that opens the same state file."""

    def __init__(self, path: str | Path, rate_per_s: float, burst: float | None = None,
                 clock: Callable[[], float] = time.time) -> None:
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

    def _read(self) -> tuple[float, float]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return float(raw["tokens"]), float(raw["ts"])
        except (OSError, ValueError, KeyError, TypeError):
            return self.burst, self._clock()

    def _write(self, tokens: float, ts: float) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"tokens": tokens, "ts": ts}) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def try_take(self) -> float:
        """Take one token.  Return 0.0 on success, else the seconds to wait."""
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            tokens, ts = self._read()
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
