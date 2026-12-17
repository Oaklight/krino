#!/usr/bin/env python3
"""Validate the Krino dataset lock and manifests.

Checks the invariants that make the data reproducible without touching the
network or any corpus:

* ``data/hf.lock`` has unique repository-relative paths under
  ``data/benchmarks/``, 64-hex sha256 values and positive byte sizes;
* ``data/licence_manifest.json`` uses known verdicts and build names and lists
  each group in that build's ``included_in``;
* an optional ``derived/manifest.json`` agrees with the lock on every entry it
  lists and does not leave locked derived files uncovered;
* ``research/54-dataset-inventory.json`` is structurally valid and every file it
  maps to a lock remote carries that remote's sha256 and bytes.

Exit status is 0 when there are no errors. Warnings (for example an incomplete
derived manifest) are printed but exit 0 unless ``--strict`` is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK = "data/hf.lock"
DEFAULT_LICENCE = "data/licence_manifest.json"
DEFAULT_INVENTORY = "research/54-dataset-inventory.json"

HEX_RE = re.compile(r"^[0-9a-f]+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VERDICTS = frozenset({"permissive", "restrictive", "unresolved"})
INVENTORY_SCHEMA = "krino-dataset-inventory/v1"


def load_json(path: Path) -> Any:
    """Read one JSON file and fail with a readable message on parse errors."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"missing file: {path}") from None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid JSON in {path}: {exc}") from None


def is_safe_relative(path: str) -> bool:
    """Whether ``path`` is a non-empty relative path without traversal."""
    if not isinstance(path, str) or not path or path.startswith("/"):
        return False
    return ".." not in Path(path).parts and "\\" not in path


def check_hf_lock(lock: Any) -> list[str]:
    """Return error messages for an invalid or incomplete hf.lock."""
    errors: list[str] = []
    if not isinstance(lock, dict):
        return ["hf.lock must be a JSON object"]
    for field in ("repo", "repo_type", "revision", "files"):
        if not lock.get(field):
            errors.append(f"hf.lock is missing {field!r}")
    revision = lock.get("revision")
    if isinstance(revision, str) and (
        len(revision) != 40 or not HEX_RE.match(revision)
    ):
        errors.append(f"hf.lock revision is not a 40-hex commit: {revision!r}")
    files = lock.get("files")
    if not isinstance(files, dict) or not files:
        errors.append("hf.lock files must be a non-empty object")
        return errors
    seen_local: set[str] = set()
    for remote, spec in files.items():
        if not is_safe_relative(remote):
            errors.append(f"hf.lock remote path is unsafe: {remote!r}")
        if not isinstance(spec, dict):
            errors.append(f"{remote}: spec must be an object")
            continue
        for field in ("local", "sha256", "bytes"):
            if field not in spec:
                errors.append(f"{remote}: missing {field!r}")
        local = spec.get("local")
        if not isinstance(local, str) or not local.startswith("data/benchmarks/"):
            errors.append(
                f"{remote}: local path must be under data/benchmarks/: {local!r}"
            )
        elif not is_safe_relative(local):
            errors.append(f"{remote}: local path is unsafe: {local!r}")
        elif local in seen_local:
            errors.append(f"{remote}: duplicate local path {local!r}")
        else:
            seen_local.add(local)
        sha = spec.get("sha256")
        if not isinstance(sha, str) or not SHA256_RE.match(sha):
            errors.append(f"{remote}: sha256 is not 64 lowercase hex: {sha!r}")
        size = spec.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            errors.append(f"{remote}: bytes must be a positive integer: {size!r}")
    return errors


def check_licence_manifest(licence: Any) -> list[str]:
    """Return error messages for an invalid licence manifest."""
    errors: list[str] = []
    if not isinstance(licence, dict):
        return ["licence manifest must be a JSON object"]
    builds = licence.get("builds")
    if (
        not isinstance(builds, list)
        or not builds
        or not all(isinstance(b, str) and b for b in builds)
    ):
        return ["licence manifest builds must be a non-empty list of names"]
    if len(set(builds)) != len(builds):
        errors.append("licence manifest builds contains duplicate names")
    groups = licence.get("groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("licence manifest groups must be a non-empty object")
        return errors
    for name, group in groups.items():
        if not isinstance(group, dict):
            errors.append(f"licence group {name}: must be an object")
            continue
        verdict = group.get("verdict")
        if verdict not in VERDICTS:
            errors.append(f"licence group {name}: unknown verdict {verdict!r}")
        included = group.get("included_in")
        if not isinstance(included, list) or not included:
            errors.append(f"licence group {name}: included_in must be a non-empty list")
            continue
        unknown = [b for b in included if b not in builds]
        if unknown:
            errors.append(
                f"licence group {name}: unknown builds in included_in: {unknown}"
            )
        for field in ("evidence", "note"):
            if not isinstance(group.get(field), str) or not group.get(field):
                errors.append(f"licence group {name}: missing {field!r}")
    return errors


def compare_derived_manifest(derived: Any, lock: Any) -> tuple[list[str], list[str]]:
    """Compare a derived manifest against the lock.

    Returns ``(errors, warnings)``. A manifest entry that is absent from the
    lock or disagrees with it is an error. A locked ``derived/`` entry that the
    manifest omits is a warning: the manifest is allowed to cover a subset.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(derived, dict) or not isinstance(derived.get("files"), list):
        return ["derived manifest must have a files list"], warnings
    files = lock.get("files") if isinstance(lock, dict) else {}
    if not isinstance(files, dict):
        files = {}
    seen: set[str] = set()
    for entry in derived["files"]:
        if not isinstance(entry, dict):
            errors.append("derived manifest entry must be an object")
            continue
        remote = entry.get("remote")
        if not isinstance(remote, str) or not remote:
            errors.append("derived manifest entry has no remote path")
            continue
        if remote in seen:
            errors.append(f"derived manifest has duplicate remote: {remote}")
        seen.add(remote)
        spec = files.get(remote)
        if spec is None:
            errors.append(f"derived manifest remote is not in hf.lock: {remote}")
            continue
        if entry.get("sha256") != spec.get("sha256"):
            errors.append(f"derived manifest sha256 differs from hf.lock: {remote}")
        if entry.get("bytes") != spec.get("bytes"):
            errors.append(f"derived manifest bytes differ from hf.lock: {remote}")
    for remote in files:
        if remote.startswith("derived/") and remote not in seen:
            warnings.append(f"derived file not covered by derived manifest: {remote}")
    return errors, warnings


def check_inventory(inventory: Any, lock: Any) -> tuple[list[str], list[str]]:
    """Validate the inventory manifest against the HF lock.

    Returns ``(errors, warnings)``. Every inventory file with an
    ``hf_remote`` that exists in the lock must carry the lock's sha256 and
    bytes, and must say ``in_hf_lock: true``. A remote outside the lock must
    carry ``in_hf_lock: false`` and a sha256 or an explicit null as recorded.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(inventory, dict):
        return ["inventory must be a JSON object"], warnings
    if inventory.get("schema") != INVENTORY_SCHEMA:
        errors.append(f"inventory schema must be {INVENTORY_SCHEMA!r}")
    for field in ("source_of_truth", "datasets", "evaluation_assets"):
        if field not in inventory:
            errors.append(f"inventory missing {field!r}")
    lock_files = lock.get("files") if isinstance(lock, dict) else {}
    if not isinstance(lock_files, dict):
        lock_files = {}
    datasets = inventory.get("datasets")
    if isinstance(datasets, list):
        for dataset in datasets:
            if not isinstance(dataset, dict) or not dataset.get("id"):
                errors.append("inventory dataset without id")
                continue
            ds_id = dataset["id"]
            files = dataset.get("files")
            if files is None and dataset.get("lock_entries"):
                continue
            if not isinstance(files, list):
                errors.append(f"{ds_id}: files must be a list")
                continue
            for entry in files:
                if not isinstance(entry, dict):
                    errors.append(f"{ds_id}: file entry must be an object")
                    continue
                path = entry.get("path")
                if not isinstance(path, str) or not is_safe_relative(path):
                    errors.append(f"{ds_id}: unsafe or missing path {path!r}")
                remote = entry.get("hf_remote")
                if remote is None:
                    continue
                spec = lock_files.get(remote)
                if spec is None:
                    if entry.get("in_hf_lock") is True:
                        errors.append(
                            f"{ds_id}: {remote} marked in_hf_lock but absent from hf.lock"
                        )
                    continue
                if entry.get("in_hf_lock") is not True:
                    errors.append(
                        f"{ds_id}: {remote} is in hf.lock but not marked in_hf_lock"
                    )
                for field in ("sha256", "bytes"):
                    if entry.get(field) != spec.get(field):
                        errors.append(f"{ds_id}: {remote} {field} differs from hf.lock")
    else:
        errors.append("inventory datasets must be a list")
    evals = inventory.get("evaluation_assets")
    if isinstance(evals, list):
        for entry in evals:
            if not isinstance(entry, dict):
                errors.append("inventory evaluation asset must be an object")
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not is_safe_relative(path):
                errors.append(f"evaluation asset unsafe or missing path {path!r}")
            sha = entry.get("sha256")
            if not isinstance(sha, str) or not SHA256_RE.match(sha):
                errors.append(f"evaluation asset {entry.get('id')}: bad sha256")
    else:
        errors.append("inventory evaluation_assets must be a list")
    return errors, warnings


def verify_local_inventory(
    inventory: dict[str, Any], repo_root: Path
) -> tuple[list[str], list[str], dict[str, int]]:
    """Verify every inventory file that exists locally.

    Files absent from this checkout are skipped and counted, because the
    corpora live on the host mirrors by design. A present file whose size or
    sha256 disagrees with the inventory is an error.
    """
    errors: list[str] = []
    warnings: list[str] = []
    counts = {"verified": 0, "skipped_missing": 0}
    candidates: list[tuple[str, dict[str, Any]]] = []
    for dataset in inventory.get("datasets") or []:
        for entry in dataset.get("files") or []:
            candidates.append((dataset.get("id", "?"), entry))
    for entry in inventory.get("evaluation_assets") or []:
        candidates.append((entry.get("id", "?"), entry))
    for label, entry in candidates:
        rel = entry.get("path")
        if not isinstance(rel, str) or not is_safe_relative(rel):
            continue
        path = repo_root / rel
        if not path.is_file():
            counts["skipped_missing"] += 1
            continue
        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        if expected_sha is None:
            warnings.append(
                f"{label}: local file present but no sha256 recorded: {rel}"
            )
            continue
        data = path.read_bytes()
        if expected_bytes is not None and len(data) != expected_bytes:
            errors.append(f"{label}: local size mismatch for {rel}")
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_sha:
            errors.append(f"{label}: local sha256 mismatch for {rel}")
        else:
            counts["verified"] += 1
    return errors, warnings, counts


def run_checks(
    lock: Any,
    licence: Any,
    inventory: Any,
    derived: Any | None = None,
    repo_root: Path | None = None,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Run every check and return ``(errors, warnings, local_counts)``."""
    errors = check_hf_lock(lock)
    errors.extend(check_licence_manifest(licence))
    inv_errors, inv_warnings = check_inventory(inventory, lock)
    errors.extend(inv_errors)
    warnings = list(inv_warnings)
    if derived is not None:
        d_errors, d_warnings = compare_derived_manifest(derived, lock)
        errors.extend(d_errors)
        warnings.extend(d_warnings)
    counts = {"verified": 0, "skipped_missing": 0}
    if repo_root is not None and isinstance(inventory, dict):
        l_errors, l_warnings, counts = verify_local_inventory(inventory, repo_root)
        errors.extend(l_errors)
        warnings.extend(l_warnings)
    return errors, warnings, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / DEFAULT_LOCK)
    parser.add_argument(
        "--licence-manifest", type=Path, default=REPO_ROOT / DEFAULT_LICENCE
    )
    parser.add_argument("--inventory", type=Path, default=REPO_ROOT / DEFAULT_INVENTORY)
    parser.add_argument(
        "--derived-manifest",
        type=Path,
        default=None,
        help="downloaded derived/manifest.json to compare with the lock",
    )
    parser.add_argument(
        "--verify-local",
        action="store_true",
        help="hash inventory files that exist in this checkout",
    )
    parser.add_argument(
        "--strict", action="store_true", help="treat warnings as errors"
    )
    args = parser.parse_args(argv)

    lock = load_json(args.lock)
    licence = load_json(args.licence_manifest)
    inventory = load_json(args.inventory)
    derived = load_json(args.derived_manifest) if args.derived_manifest else None
    errors, warnings, counts = run_checks(
        lock,
        licence,
        inventory,
        derived=derived,
        repo_root=REPO_ROOT if args.verify_local else None,
    )
    for message in errors:
        print(f"ERROR: {message}")
    for message in warnings:
        print(f"WARNING: {message}")
    if args.verify_local:
        print(
            f"local files: {counts['verified']} verified, "
            f"{counts['skipped_missing']} skipped (absent)"
        )
    print(f"{len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors or (args.strict and warnings) else 0


if __name__ == "__main__":
    sys.exit(main())
