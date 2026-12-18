"""Tests for the dataset manifest checker (offline, no corpora required)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from scripts import check_dataset_inventory as check

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    return json.loads((REPO_ROOT / name).read_text(encoding="utf-8"))


def _lock(**overrides):
    spec = {
        "local": "data/benchmarks/demo.jsonl",
        "sha256": "a" * 64,
        "bytes": 10,
    }
    spec.update(overrides)
    return {
        "repo": "oaklight/demo",
        "repo_type": "dataset",
        "revision": "b" * 40,
        "files": {
            "derived/demo.jsonl": spec,
            "derived/extra.jsonl": dict(spec, local="data/benchmarks/extra.jsonl"),
        },
    }


def _licence():
    return {
        "builds": ["full", "narrow"],
        "groups": {
            "demo": {
                "verdict": "permissive",
                "evidence": "https://example.invalid",
                "note": "MIT",
                "included_in": ["full", "narrow"],
            }
        },
    }


def _inventory(remote: str = "derived/demo.jsonl"):
    return {
        "schema": check.INVENTORY_SCHEMA,
        "source_of_truth": {},
        "datasets": [
            {
                "id": "demo",
                "files": [
                    {
                        "path": "data/benchmarks/demo.jsonl",
                        "hf_remote": remote,
                        "sha256": "a" * 64,
                        "bytes": 10,
                        "in_hf_lock": True,
                    }
                ],
            }
        ],
        "evaluation_assets": [
            {
                "id": "eval",
                "path": "data/benchmarks/eval.jsonl",
                "sha256": "c" * 64,
                "bytes": 3,
            }
        ],
    }


def test_repository_manifests_are_valid():
    errors, warnings, counts = check.run_checks(
        _load("data/hf.lock"),
        _load("data/licence_manifest.json"),
        _load("research/54-dataset-inventory.json"),
        repo_root=REPO_ROOT,
    )
    assert errors == []
    assert warnings == []
    assert counts["verified"] >= 7
    assert counts["skipped_missing"] > 0


def test_hf_lock_rejects_duplicate_local_path_and_bad_fields():
    lock = _lock()
    lock["files"]["other.jsonl"] = dict(lock["files"]["derived/demo.jsonl"])
    lock["files"]["derived/demo.jsonl"]["sha256"] = "not-a-hash"
    lock["files"]["derived/demo.jsonl"]["bytes"] = 0
    errors = check.check_hf_lock(lock)
    text = "\n".join(errors)
    assert "duplicate local path" in text
    assert "sha256 is not 64 lowercase hex" in text
    assert "bytes must be a positive integer" in text


def test_hf_lock_rejects_bad_revision_and_unsafe_paths():
    lock = _lock()
    lock["revision"] = "xyz"
    lock["files"]["../escape.jsonl"] = lock["files"].pop("derived/extra.jsonl")
    lock["files"]["../escape.jsonl"]["local"] = "/etc/passwd"
    errors = check.check_hf_lock(lock)
    text = "\n".join(errors)
    assert "40-hex commit" in text
    assert "remote path is unsafe" in text
    assert "under data/benchmarks/" in text


def test_licence_manifest_rejects_unknown_verdict_and_build():
    licence = _licence()
    licence["groups"]["demo"]["verdict"] = "maybe"
    licence["groups"]["demo"]["included_in"] = ["full", "missing-build"]
    errors = check.check_licence_manifest(licence)
    text = "\n".join(errors)
    assert "unknown verdict" in text
    assert "unknown builds in included_in" in text


def test_derived_manifest_agreement_and_uncovered_warning():
    lock = _lock()
    derived = {
        "files": [{"remote": "derived/demo.jsonl", "sha256": "a" * 64, "bytes": 10}]
    }
    errors, warnings = check.compare_derived_manifest(derived, lock)
    assert errors == []
    assert any("derived/extra.jsonl" in w for w in warnings)
    derived["files"][0]["sha256"] = "f" * 64
    derived["files"].append(
        {"remote": "derived/absent.jsonl", "sha256": "a" * 64, "bytes": 1}
    )
    errors, _ = check.compare_derived_manifest(derived, lock)
    text = "\n".join(errors)
    assert "sha256 differs" in text
    assert "not in hf.lock" in text


def test_inventory_rejects_hash_and_lock_marker_mismatch():
    lock = _lock()
    inventory = _inventory()
    inventory["datasets"][0]["files"][0]["sha256"] = "d" * 64
    inventory["datasets"][0]["files"][0]["in_hf_lock"] = False
    errors, _ = check.check_inventory(inventory, lock)
    text = "\n".join(errors)
    assert "differs from hf.lock" in text
    assert "is in hf.lock but not marked" in text


def test_inventory_rejects_unsafe_paths_and_remote_outside_lock():
    lock = _lock()
    inventory = _inventory(remote="teacher_labels/missing.jsonl")
    inventory["evaluation_assets"][0]["path"] = "../outside.jsonl"
    errors, _ = check.check_inventory(inventory, lock)
    assert any("unsafe or missing path" in e for e in errors)
    assert any("marked in_hf_lock" in e for e in errors)


def test_verify_local_detects_modified_file(tmp_path: Path):
    (tmp_path / "data" / "benchmarks").mkdir(parents=True)
    good = tmp_path / "data/benchmarks/eval.jsonl"
    good.write_bytes(b"abc")
    inventory = _inventory(remote="teacher_labels/missing.jsonl")
    inventory["evaluation_assets"][0]["sha256"] = hashlib.sha256(b"abc").hexdigest()
    errors, warnings, counts = check.verify_local_inventory(inventory, tmp_path)
    assert errors == []
    assert warnings == []
    assert counts == {"verified": 1, "skipped_missing": 1}

    good.write_bytes(b"abd")
    errors, _, _ = check.verify_local_inventory(inventory, tmp_path)
    assert any("local sha256 mismatch" in e for e in errors)


def test_cli_exit_codes(tmp_path: Path):
    lock = _lock()
    licence = _licence()
    inventory = _inventory()
    lock_path = tmp_path / "hf.lock"
    licence_path = tmp_path / "licence.json"
    inventory_path = tmp_path / "inventory.json"
    derived_path = tmp_path / "derived.json"
    lock_path.write_text(json.dumps(lock))
    licence_path.write_text(json.dumps(licence))
    inventory_path.write_text(json.dumps(inventory))
    derived_path.write_text(
        json.dumps(
            {
                "files": [
                    {"remote": "derived/demo.jsonl", "sha256": "a" * 64, "bytes": 10}
                ]
            }
        )
    )
    args = [
        "--lock",
        str(lock_path),
        "--licence-manifest",
        str(licence_path),
        "--inventory",
        str(inventory_path),
    ]
    assert check.main(args) == 0
    # the fixture lock has an uncovered synthetic file -> strict turns the warning into exit 1
    assert check.main(args + ["--derived-manifest", str(derived_path)]) == 0
    assert check.main(args + ["--derived-manifest", str(derived_path), "--strict"]) == 1
    bad = copy.deepcopy(licence)
    bad["groups"]["demo"]["verdict"] = "nope"
    licence_path.write_text(json.dumps(bad))
    assert check.main(args) == 1


def test_complete_derived_manifest_and_lock_scope():
    from scripts import build_derived_manifest as build

    lock = _load("data/hf.lock")
    lock_sha = hashlib.sha256((REPO_ROOT / "data/hf.lock").read_bytes()).hexdigest()
    derived = _load("data/derived.manifest.json")
    scope = _load("data/lock.scope.json")
    assert derived["schema"] == build.DERIVED_SCHEMA
    assert derived["complete"] is True
    expected = sorted(k for k in lock["files"] if k.startswith("derived/"))
    got = [entry["remote"] for entry in derived["files"]]
    assert got == expected
    assert len(got) == 39
    for entry in derived["files"]:
        spec = lock["files"][entry["remote"]]
        assert entry["sha256"] == spec["sha256"]
        assert entry["bytes"] == spec["bytes"]
        assert entry["local"] == spec["local"]
    errors, warnings = check.compare_derived_manifest(derived, lock)
    assert errors == [] and warnings == []

    assert scope["schema"] == build.SCOPE_SCHEMA
    assert scope["lock_sha256"] == lock_sha
    assert scope["entries"] == 273 == len(scope["files"]) == len(lock["files"])
    assert scope["remote_not_locked_count"] == 7 == len(scope["remote_not_locked"])
    pairs = [
        (entry["remote"], entry["sha256"], entry["bytes"]) for entry in scope["files"]
    ]
    assert scope["entries_sha256"] == build._canonical_sha(pairs)
    assert {entry["remote"] for entry in scope["files"]} == set(lock["files"])
