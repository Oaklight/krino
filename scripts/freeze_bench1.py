#!/usr/bin/env python3
"""Freeze Public Bench1 and Krino Bench1 independently from committed assets.

No prior machine-readable Bench1 roster exists in the repository, so this
script defines Bench1 as the disjoint union of the committed evaluation assets
in two independent sets:

* ``public_bench1``: public evaluation assets -- JevBench easy/hard/original
  (231 items) + openjev authored144 (144 items);
* ``krino_bench1``: Krino-owned evaluation assets -- dev_800 (828 items),
  openjev authored_holdout (255 items), and the frozen held-out 6,424 ids /
  928 clusters from :file:`model/experiments/canonical/heldout_6400.json`.

The two sets are frozen independently in one manifest, with per-component and
per-set SHA-256 values, id/state/group digests, and counts.  A companion
exclusions file carries the deterministic id, normalized-state, state-key, and
group keys used by the training sample ladder; its SHA-256 is recorded in the
manifest.  Components may overlap inside a set (dev_800 was built from held-out
clusters and authored holdout); the public and Krino sets must not overlap.

Usage:
    python scripts/freeze_bench1.py --input-root <mirrored repo tree> \
        --out-manifest /shared/canonical-v3/bench1/bench1_freeze.json \
        --out-exclusions /shared/canonical-v3/bench1/bench1_exclusions.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = "krino-bench1-freeze/v1"
NON_WORD = re.compile(r"[\W_]+", re.UNICODE)

PUBLIC_COMPONENTS = (
    ("jevbench_easy", "data/benchmarks/jevbench/easy.jsonl", "jsonl"),
    ("jevbench_hard", "data/benchmarks/jevbench/hard.jsonl", "jsonl"),
    ("jevbench_original", "data/benchmarks/jevbench/original.jsonl", "jsonl"),
    ("openjev_authored144", "data/benchmarks/openjev/authored144.jsonl", "jsonl"),
)
KRINO_COMPONENTS = (
    ("dev_800", "data/benchmarks/dev/dev_800.jsonl", "jsonl"),
    (
        "openjev_authored_holdout",
        "data/benchmarks/openjev/authored_holdout.jsonl",
        "jsonl",
    ),
    (
        "heldout_6400",
        "model/experiments/canonical/heldout_6400.json",
        "heldout_json",
    ),
)


def normalize_state(text: Any) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    return NON_WORD.sub(" ", value).strip()


def state_key(text: Any) -> str:
    return hashlib.blake2b(
        normalize_state(text).encode("utf-8"), digest_size=16
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_lines(values: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(set(values))).encode("utf-8")).hexdigest()


def load_component(path: Path, kind: str) -> list[dict[str, Any]]:
    if kind == "jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not isinstance(ids, list):
        raise SystemExit(f"{path}: heldout JSON must contain an ids list")
    return [{"id": str(value), "state": "", "group": None} for value in ids]


def component_record(
    component_id: str, rel_path: str, kind: str, path: Path
) -> tuple[dict[str, Any], set[str], set[str], set[str], set[str]]:
    rows = load_component(path, kind)
    ids = {str(row.get("id")) for row in rows if row.get("id") is not None}
    states = {
        normalize_state(row.get("state"))
        for row in rows
        if str(row.get("state") or "").strip()
    }
    state_keys = {state_key(row.get("state")) for row in rows if row.get("state")}
    groups = {
        str(row.get("group"))
        for row in rows
        if row.get("group") is not None and str(row.get("group"))
    }
    entry = {
        "id": component_id,
        "path": rel_path,
        "kind": kind,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": len(rows),
        "unique_ids": len(ids),
        "unique_states": len(states),
        "ids_sha256": sha256_lines(ids),
        "states_sha256": sha256_lines(states),
        "state_keys_sha256": sha256_lines(state_keys),
        "groups_sha256": sha256_lines(groups),
    }
    return entry, ids, states, state_keys, groups


def freeze_set(
    name: str,
    role: str,
    components: tuple[tuple[str, str, str], ...],
    input_root: Path,
) -> tuple[dict[str, Any], dict[str, set[str]], dict[str, set[str]]]:
    entries = []
    all_ids: set[str] = set()
    all_states: set[str] = set()
    all_keys: set[str] = set()
    all_groups: set[str] = set()
    for component_id, rel_path, kind in components:
        path = input_root / rel_path
        if not path.is_file():
            raise SystemExit(f"missing Bench1 component: {path}")
        entry, ids, states, keys, groups = component_record(
            component_id, rel_path, kind, path
        )
        entries.append(entry)
        all_ids |= ids
        all_states |= states
        all_keys |= keys
        all_groups |= groups
    block = {
        "name": name,
        "role": role,
        "components": entries,
        "rows_total_component_sum": sum(entry["rows"] for entry in entries),
        "unique_ids": len(all_ids),
        "unique_states": len(all_states),
        "unique_state_keys": len(all_keys),
        "unique_groups": len(all_groups),
        "ids_sha256": sha256_lines(all_ids),
        "states_sha256": sha256_lines(all_states),
        "state_keys_sha256": sha256_lines(all_keys),
        "groups_sha256": sha256_lines(all_groups),
    }
    return (
        block,
        {"ids": all_ids, "states": all_states, "state_keys": all_keys, "groups": all_groups},
        {},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--out-exclusions", type=Path, required=True)
    args = parser.parse_args(argv)

    public, public_sets, _ = freeze_set(
        "public_bench1",
        "public evaluation assets; never sampled into training",
        PUBLIC_COMPONENTS,
        args.input_root,
    )
    krino, krino_sets, _ = freeze_set(
        "krino_bench1",
        "Krino-owned evaluation/held-out assets; never sampled into training",
        KRINO_COMPONENTS,
        args.input_root,
    )
    public_ids, public_states, public_groups = (
        public_sets["ids"],
        public_sets["states"],
        public_sets["groups"],
    )
    krino_ids, krino_states, krino_groups = (
        krino_sets["ids"],
        krino_sets["states"],
        krino_sets["groups"],
    )
    overlap_ids = public_ids & krino_ids
    overlap_states = public_states & krino_states
    overlap_groups = public_groups & krino_groups

    all_ids = public_ids | krino_ids
    all_states = public_states | krino_states
    all_state_keys = public_sets["state_keys"] | krino_sets["state_keys"]
    all_groups = public_groups | krino_groups
    exclusions = {
        "schema": "krino-bench1-exclusions/v1",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "public_bench1": {
            "ids": sorted(public_ids),
            "states": sorted(public_states),
            "state_keys": sorted(public_sets["state_keys"]),
            "groups": sorted(public_groups),
        },
        "krino_bench1": {
            "ids": sorted(krino_ids),
            "states": sorted(krino_states),
            "state_keys": sorted(krino_sets["state_keys"]),
            "groups": sorted(krino_groups),
        },
        "union": {
            "ids": sorted(all_ids),
            "states": sorted(all_states),
            "state_keys": sorted(all_state_keys),
            "groups": sorted(all_groups),
            "ids_sha256": sha256_lines(all_ids),
            "states_sha256": sha256_lines(all_states),
            "state_keys_sha256": sha256_lines(all_state_keys),
            "groups_sha256": sha256_lines(all_groups),
        },
    }
    args.out_exclusions.parent.mkdir(parents=True, exist_ok=True)
    tmp_excl = args.out_exclusions.with_name(
        args.out_exclusions.name + f".tmp.{os.getpid()}"
    )
    tmp_excl.write_text(
        json.dumps(exclusions, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.chmod(tmp_excl, 0o644)
    os.replace(tmp_excl, args.out_exclusions)
    excl_sha = sha256_file(args.out_exclusions)

    manifest = {
        "schema": SCHEMA,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "definition_note": (
            "No machine-readable Bench1 roster existed in the repository; "
            "Public Bench1 and Krino Bench1 are frozen here from committed "
            "evaluation assets. Both are excluded from training sampling and "
            "from all their id/state/group/near-duplicate derivatives."
        ),
        "sets": {"public_bench1": public, "krino_bench1": krino},
        "overlap": {
            "public_vs_krino_ids": len(overlap_ids),
            "public_vs_krino_states": len(overlap_states),
            "public_vs_krino_groups": len(overlap_groups),
            "overlap_samples": sorted(overlap_ids)[:10],
        },
        "exclusions": {
            "name": args.out_exclusions.name,
            "sha256": excl_sha,
            "union_ids": len(all_ids),
            "union_states": len(all_states),
            "union_state_keys": len(all_state_keys),
            "union_groups": len(all_groups),
        },
    }
    if overlap_ids or overlap_states:
        raise SystemExit(
            "Public Bench1 and Krino Bench1 are not independent: "
            f"ids={len(overlap_ids)} states={len(overlap_states)}"
        )
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = args.out_manifest.with_name(
        args.out_manifest.name + f".tmp.{os.getpid()}"
    )
    tmp_manifest.write_text(
        json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.chmod(tmp_manifest, 0o644)
    os.replace(tmp_manifest, args.out_manifest)
    manifest_sha = sha256_file(args.out_manifest)
    sha_path = args.out_manifest.with_name(args.out_manifest.name + ".sha256")
    sha_path.write_text(
        f"{manifest_sha}  {args.out_manifest.name}\n", encoding="utf-8"
    )
    os.chmod(sha_path, 0o644)
    print(
        json.dumps(
            {
                "manifest": str(args.out_manifest),
                "manifest_sha256": manifest_sha,
                "exclusions": str(args.out_exclusions),
                "exclusions_sha256": excl_sha,
                "public_unique_ids": public["unique_ids"],
                "krino_unique_ids": krino["unique_ids"],
                "public_vs_krino_overlap_ids": len(overlap_ids),
                "public_vs_krino_overlap_states": len(overlap_states),
            },
            indent=1,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
