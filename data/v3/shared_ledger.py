"""Atomic shared reservations with unique namespaces and releasable model phases."""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from typing import Any, Callable


class LedgerError(RuntimeError):
    pass


class ReservationLedger:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self._clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = Path(str(self.path) + ".lock")

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"schema": "krino.v3.shared_reservation_ledger/v2", "reservations": []}
        except (OSError, ValueError) as exc:
            raise LedgerError(f"unreadable ledger {self.path}: {exc}") from exc
        if not isinstance(data.get("reservations"), list):
            raise LedgerError(f"ledger {self.path} has no reservations list")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _locked(self) -> int:
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd

    def _unlock(self, fd: int) -> None:
        try: fcntl.flock(fd, fcntl.LOCK_UN)
        finally: os.close(fd)

    def reserve(self, *, round: str, prefix: str, prompt_ids_sha256: str, models: list[str], owner: str,
                prompts: int, shards: int, exclusions_sha256: str | None = None,
                phase: str = "generation") -> dict[str, Any]:
        if not round or not prefix or not prompt_ids_sha256 or not phase:
            raise LedgerError("round, prefix, prompt_ids_sha256 and phase are required")
        if prompts < 0 or shards <= 0:
            raise LedgerError("prompts must be non-negative and shards positive")
        fd = self._locked()
        try:
            data = self._load(); taken = data["reservations"]
            for old in taken:
                # Completed historical reservations never block a new round, but active duplicates do.
                if old.get("status") == "released":
                    continue
                if old.get("round") == round:
                    raise LedgerError(f"round {round!r} already reserved by {old.get('owner')!r}")
                if old.get("prefix") == prefix:
                    raise LedgerError(f"prefix {prefix!r} already reserved by {old.get('owner')!r}")
                if old.get("prompt_ids_sha256") == prompt_ids_sha256:
                    raise LedgerError(f"prompt set already reserved by {old.get('owner')!r}")
                if old.get("phase") == phase and set(old.get("models", [])) & set(models):
                    raise LedgerError(f"model phase {phase!r} already reserved by {old.get('owner')!r}")
            entry = {"round": round, "prefix": prefix, "prompt_ids_sha256": prompt_ids_sha256,
                     "exclusions_sha256": exclusions_sha256, "models": sorted(models), "owner": owner,
                     "prompts": int(prompts), "shards": int(shards), "phase": phase, "status": "active",
                     "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock()))}
            taken.append(entry); self._write(data)
            return entry
        finally:
            self._unlock(fd)

    def release(self, *, round: str, owner: str) -> dict[str, Any]:
        fd = self._locked()
        try:
            data = self._load()
            matches = [entry for entry in data["reservations"]
                       if entry.get("round") == round and entry.get("owner") == owner and entry.get("status") == "active"]
            if len(matches) != 1:
                raise LedgerError(f"expected one active reservation for {round!r}/{owner!r}, got {len(matches)}")
            matches[0]["status"] = "released"
            matches[0]["released"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._clock()))
            self._write(data)
            return matches[0]
        finally:
            self._unlock(fd)

    def entries(self) -> list[dict[str, Any]]:
        fd = self._locked()
        try: return list(self._load()["reservations"])
        finally: self._unlock(fd)
