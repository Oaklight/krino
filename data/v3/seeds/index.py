"""Deterministic, append-only seed identity index for nonoverlapping production."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .run import seed_identity
from .schema import validate_seed


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def identity(seed: dict[str, Any]) -> str:
    return seed_identity(seed["source_name"], seed["label"], seed["attrs"])


class SeedIndex:
    """Content-addressed seed catalog plus an idempotent batch-usage ledger."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.catalog_path = self.root/"catalog.json"
        self.usage_path = self.root/"usage.jsonl"
        self.state_path = self.root/"state.json"
        self.lock_path = self.root/"index.lock"

    def _locked(self):
        handle = open(self.lock_path, "w")
        fcntl.flock(handle, fcntl.LOCK_EX)
        return handle

    def load_catalog(self, paths: Iterable[str | Path]) -> dict[str, dict[str, Any]]:
        catalog: dict[str, dict[str, Any]] = {}
        for path in paths:
            for seed in read_jsonl(Path(path)):
                errors = validate_seed(seed)
                if errors:
                    raise ValueError(f"invalid seed {seed.get('seed_id')}: {errors}")
                key = identity(seed)
                previous = catalog.get(key)
                if previous and previous["record_sha256"] != seed["record_sha256"]:
                    raise ValueError(f"conflicting seed identity: {key}")
                catalog[key] = seed
        return catalog

    def save_catalog(self, catalog: dict[str, dict[str, Any]]) -> str:
        ordered = [catalog[key] for key in sorted(catalog)]
        atomic_json(self.catalog_path, {
            "schema":"krino.v3.seed_identity_catalog/v1",
            "seeds":ordered,
            "catalog_sha256":hashlib.sha256("".join(seed["record_sha256"] for seed in ordered).encode()).hexdigest(),
        })
        return self.catalog_path.read_text()

    def used_identities(self) -> set[str]:
        used = set()
        if not self.usage_path.exists():
            return used
        seen = set()
        for row in read_jsonl(self.usage_path):
            key = (row["batch_id"], row["identity"])
            if key in seen:
                raise ValueError(f"duplicate usage ledger entry: {key}")
            seen.add(key)
            used.add(row["identity"])
        return used

    def fresh(self, catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        used = self.used_identities()
        return [catalog[key] for key in sorted(catalog) if key not in used]

    def mark_used(self, batch_id: str, seeds: Iterable[dict[str, Any]]) -> dict[str, Any]:
        handle = self._locked()
        try:
            used = self.used_identities()
            existing = {(row["batch_id"], row["identity"]) for row in read_jsonl(self.usage_path)} if self.usage_path.exists() else set()
            previous_state = self.state_path.read_bytes() if self.state_path.exists() else b""
            additions = []
            for seed in sorted(seeds, key=identity):
                key = identity(seed)
                if (batch_id, key) in existing:
                    continue
                if key in used:
                    raise ValueError(f"seed identity already used: {key}")
                additions.append({"batch_id":batch_id, "identity":key, "seed_id":seed["seed_id"],
                                  "record_sha256":seed["record_sha256"], "source_name":seed["source_name"],
                                  "used_at":time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                used.add(key)
            with self.usage_path.open("a", encoding="utf-8") as usage_handle:
                for row in additions:
                    usage_handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+"\n")
                usage_handle.flush(); os.fsync(usage_handle.fileno())
            state = {"schema":"krino.v3.seed_usage_state/v1", "batch_id":batch_id,
                     "used_identities":len(used), "added":len(additions),
                     "by_source":dict(Counter(row["source_name"] for row in additions)),
                     "previous_state_sha256":hashlib.sha256(previous_state).hexdigest(),
                     "usage_sha256":hashlib.sha256(self.usage_path.read_bytes()).hexdigest(),
                     "created":time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            atomic_json(self.state_path, state)
            return state
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN); handle.close()
