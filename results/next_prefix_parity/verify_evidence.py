"""Verify public artifact hashes and artifact-to-ledger timestamp mappings."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/next_prefix_parity")
ledger_rows = json.loads((root / "run_ledger.json").read_text())
runs = {}
for row in ledger_rows:
    runs.setdefault(row["run_id"], {})[row["action"]] = row


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


intervals = {}
for run_id, actions in runs.items():
    if set(actions) != {"start", "end"}:
        raise AssertionError(f"{run_id}: incomplete ledger interval")
    intervals[run_id] = (
        timestamp(actions["start"]["timestamp_utc"]),
        timestamp(actions["end"]["timestamp_utc"]),
        actions["end"].get("rc"),
    )

checked = 0
mapped_files = set()
for path in sorted(root.iterdir()):
    if (
        not path.is_file()
        or path.suffix not in {".json", ".jsonl"}
        or path.name in {"summary.json", "run_ledger.json"}
    ):
        continue
    records = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.suffix == ".jsonl"
        else [json.loads(path.read_text())]
    )
    for record in records:
        if record.get("meta") is True:
            # Matrix JSONL stores provenance at the top level, unlike the JSON
            # diagnostics that nest it under a meta object.
            meta = record
        else:
            meta = record.get("meta")
        if not isinstance(meta, dict) or "run_id" not in meta:
            continue
        run_id = meta["run_id"]
        start = meta.get("started_unix")
        finish = meta.get("finished_unix", meta.get("started_unix"))
        if start is None and "started" in meta:
            start = timestamp(meta["started"])
            finish_record = next(
                (item for item in records if item.get("meta_end") is True), {}
            )
            finish = timestamp(finish_record.get("finished", meta["started"]))
        if start is None:
            raise AssertionError(
                f"{path.name}: run {run_id} has no comparable timestamps"
            )
        candidates = [
            candidate
            for candidate, (begin, end, rc) in intervals.items()
            if begin <= start and finish <= end and rc == 0
        ]
        assert candidates == [run_id], (
            f"{path.name}: expected unique successful {run_id}, got {candidates}"
        )
        checked += 1
        mapped_files.add(path.name)

manifest_names = set()
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    manifest_names.add(name)
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    assert actual == expected, f"{name}: hash mismatch"
actual_names = {
    path.name for path in root.iterdir() if path.is_file() and path.name != "SHA256SUMS"
}
assert manifest_names == actual_names, (manifest_names, actual_names)
evidence_names = {
    path.name
    for path in root.iterdir()
    if path.suffix in {".json", ".jsonl"}
    and path.name not in {"summary.json", "run_ledger.json"}
}
assert mapped_files == evidence_names, (mapped_files, evidence_names)
print(f"validated {checked} artifact run mappings and all public hashes")
