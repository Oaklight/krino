"""Offline tests for the manifest-driven two-way storage sync."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data import storage_sync as ss


def _store(tmp_path: Path, name: str, site: str) -> ss.LocalStore:
    return ss.LocalStore(tmp_path / name, site)


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _register(store: ss.LocalStore, logical: str, path: Path, **extra):
    spec = {"source": str(path)}
    spec.update(extra)
    return ss.register_files(store, {logical: spec})


def _manifest_files(store: ss.LocalStore) -> dict:
    return json.loads((store.root / store.manifest_rel()).read_text())["files"]


def test_validate_manifest_rejects_unsafe_and_bad_fields():
    good = ss.make_manifest("a", {"data/x": {"sha256": "a" * 64, "bytes": 1}})
    assert ss.validate_manifest(good) == []
    bad = json.loads(json.dumps(good))
    bad["files"]["../escape"] = {"sha256": "short", "bytes": -1}
    errors = "\n".join(ss.validate_manifest(bad))
    assert "unsafe logical path" in errors
    assert "bad sha256" in errors
    assert "bad bytes" in errors


def test_register_is_content_addressed_atomic_and_keeps_history(tmp_path: Path):
    store = _store(tmp_path, "primary", "lambda10")
    src = _write(tmp_path / "src/a.bin", b"hello")
    report = _register(store, "data/a.bin", src)
    assert report["added"] == ["data/a.bin"]
    sha = ss.sha256_file(src)
    assert (store.root / ss.OBJECTS_DIR / sha).read_bytes() == b"hello"
    assert _manifest_files(store)["data/a.bin"]["sha256"] == sha
    history = list((store.root / ss.HISTORY_DIR).glob("*.json"))
    assert len(history) == 1

    # An update publishes a new immutable object and keeps the old one.
    src2 = _write(tmp_path / "src/a2.bin", b"hello v2")
    report2 = _register(store, "data/a.bin", src2)
    assert report2["updated"] == ["data/a.bin"]
    assert (store.root / ss.OBJECTS_DIR / sha).read_bytes() == b"hello"
    assert _manifest_files(store)["data/a.bin"]["sha256"] == ss.sha256_file(src2)
    assert len(list((store.root / ss.HISTORY_DIR).glob("*.json"))) == 2
    assert not list((store.root / ss.STAGING_DIR).glob("*"))

    # A mismatched expected hash is refused before publication.
    bad = _write(tmp_path / "src/bad.bin", b"other")
    with pytest.raises(ss.StorageError, match="source sha256"):
        _register(store, "data/bad.bin", bad, sha256="0" * 64)
    assert "data/bad.bin" not in _manifest_files(store)


def test_register_dry_run_changes_nothing(tmp_path: Path):
    store = _store(tmp_path, "primary", "lambda10")
    src = _write(tmp_path / "src/a.bin", b"hello")
    report = ss.register_files(
        store, {"data/a.bin": {"source": str(src)}}, dry_run=True
    )
    assert report["added"] == ["data/a.bin"]
    assert not (store.root / "objects").exists()
    assert not (store.root / store.manifest_rel()).exists()


def test_immutable_object_is_never_overwritten(tmp_path: Path):
    store = _store(tmp_path, "primary", "lambda10")
    sha = "a" * 64
    obj = store.root / ss.OBJECTS_DIR / sha
    obj.parent.mkdir(parents=True, exist_ok=True)
    obj.write_bytes(b"corrupt")
    src = _write(tmp_path / "src/a.bin", b"new content")
    with pytest.raises(ss.StorageError, match="already exists"):
        store.push_object(src, sha)


def test_two_way_sync_copies_new_artifacts_both_directions(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    a = _write(tmp_path / "src/a.bin", b"from primary")
    b = _write(tmp_path / "src/b.bin", b"from mirror")
    _register(primary, "data/a.bin", a)
    _register(mirror, "incoming/b.bin", b)

    report = ss.sync_stores(primary, mirror)
    assert report["pushed"] == ["data/a.bin"]
    assert report["pulled"] == ["incoming/b.bin"]
    assert _manifest_files(primary) == _manifest_files(mirror)
    assert (mirror.root / ss.OBJECTS_DIR / ss.sha256_file(a)).read_bytes() == b"from primary"
    assert (primary.root / ss.OBJECTS_DIR / ss.sha256_file(b)).read_bytes() == b"from mirror"
    assert (primary.root / ss.STATE_BASE).read_text() == (mirror.root / ss.STATE_BASE).read_text()

    # Idempotent second pass.
    report2 = ss.sync_stores(primary, mirror)
    assert report2["pushed"] == [] and report2["pulled"] == []
    assert report2["unchanged"] == 2


def test_update_from_primary_and_allowed_update_from_mirror(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    _register(primary, "canonical/v1.jsonl", _write(tmp_path / "s/v1", b"v1a"))
    _register(mirror, "incoming/run.jsonl", _write(tmp_path / "s/run1", b"run1"))
    ss.sync_stores(primary, mirror)

    _register(primary, "canonical/v1.jsonl", _write(tmp_path / "s/v1b", b"v1b"))
    _register(mirror, "incoming/run.jsonl", _write(tmp_path / "s/run2", b"run2"))
    report = ss.sync_stores(primary, mirror)
    assert report["pushed"] == ["canonical/v1.jsonl"]
    assert report["pulled"] == ["incoming/run.jsonl"]
    assert report["quarantined"] == []
    assert _manifest_files(primary) == _manifest_files(mirror)


def test_divergent_update_is_quarantined_and_primary_wins(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    _register(primary, "canonical/v1.jsonl", _write(tmp_path / "s/v1", b"base"))
    ss.sync_stores(primary, mirror)

    a = _write(tmp_path / "s/a", b"primary-change")
    b = _write(tmp_path / "s/b", b"mirror-change")
    _register(primary, "canonical/v1.jsonl", a)
    _register(mirror, "canonical/v1.jsonl", b)
    report = ss.sync_stores(primary, mirror)
    assert len(report["quarantined"]) == 1
    record = report["quarantined"][0]
    assert record["reason"] == "divergent_update"
    assert record["kept"]["sha256"] == ss.sha256_file(a)
    assert record["quarantined"]["sha256"] == ss.sha256_file(b)
    assert _manifest_files(primary)["canonical/v1.jsonl"]["sha256"] == ss.sha256_file(a)
    assert _manifest_files(mirror)["canonical/v1.jsonl"]["sha256"] == ss.sha256_file(a)
    # Both versions' bytes remain on the authoritative store; nothing deleted.
    assert (primary.root / ss.OBJECTS_DIR / ss.sha256_file(a)).read_bytes() == b"primary-change"
    assert (primary.root / ss.OBJECTS_DIR / ss.sha256_file(b)).read_bytes() == b"mirror-change"
    quarantined = list((primary.root / ss.QUARANTINE_DIR).glob("*.json"))
    assert len(quarantined) == 1
    assert list((mirror.root / ss.QUARANTINE_DIR).glob("*.json"))[0].name == quarantined[0].name


def test_mirror_cannot_update_existing_authoritative_path(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    _register(primary, "data/benchmarks/x.jsonl", _write(tmp_path / "s/x", b"locked"))
    ss.sync_stores(primary, mirror)

    _register(mirror, "data/benchmarks/x.jsonl", _write(tmp_path / "s/x2", b"tampered"))
    report = ss.sync_stores(primary, mirror)
    assert report["quarantined"][0]["reason"] == (
        "mirror_update_to_authoritative_path"
    )
    assert _manifest_files(primary)["data/benchmarks/x.jsonl"]["sha256"] == (
        ss.sha256_file(_write(tmp_path / "s/x", b"locked"))
    )
    assert report["pushed"] == ["data/benchmarks/x.jsonl"]


def test_sync_dry_run_reports_plan_without_writing(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    _register(primary, "canonical/v1.jsonl", _write(tmp_path / "s/v1", b"base"))
    ss.sync_stores(primary, mirror)
    before = (primary.root / primary.manifest_rel()).read_text()
    _register(primary, "canonical/v1.jsonl", _write(tmp_path / "s/v2", b"next"))
    after_register = (primary.root / primary.manifest_rel()).read_text()

    report = ss.sync_stores(primary, mirror, dry_run=True)
    assert report["pushed"] == ["canonical/v1.jsonl"]
    assert report["pushed_objects"] == []
    assert (mirror.root / mirror.manifest_rel()).read_text() != after_register
    assert (primary.root / primary.manifest_rel()).read_text() == after_register
    assert after_register != before


def test_verify_store_detects_missing_and_corrupt_objects(tmp_path: Path):
    store = _store(tmp_path, "primary", "lambda10")
    src = _write(tmp_path / "s/a", b"payload")
    _register(store, "canonical/a.jsonl", src)
    report = ss.verify_store(store)
    assert report["errors"] == [] and report["files"] == 1

    sha = ss.sha256_file(src)
    (store.root / ss.OBJECTS_DIR / sha).write_bytes(b"corrupt!")
    report = ss.verify_store(store)
    assert any("sha256 mismatch" in e for e in report["errors"])
    (store.root / ss.OBJECTS_DIR / sha).unlink()
    report = ss.verify_store(store)
    assert any("missing" in e for e in report["errors"])


def test_sync_requires_matching_base_state_when_both_exist(tmp_path: Path):
    primary = _store(tmp_path, "primary", "lambda10")
    mirror = _store(tmp_path, "mirror", "rbh101")
    _register(primary, "data/a", _write(tmp_path / "s/a", b"a"))
    ss.sync_stores(primary, mirror)
    base = json.loads((mirror.root / ss.STATE_BASE).read_text())
    base["files"]["data/a"]["sha256"] = "f" * 64
    (mirror.root / ss.STATE_BASE).write_text(json.dumps(base))
    with pytest.raises(ss.StorageError, match="base state differs"):
        ss.sync_stores(primary, mirror)
