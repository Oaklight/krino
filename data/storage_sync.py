"""Manifest-driven, two-way, content-addressed storage synchronization.

The authoritative Krino data store lives on the CPU host's shared ``ml_lab``
volume.  The GPU host keeps a verified mirror reached over SSH/rsync when the
shared volume is not mounted there.

Layout of one site root::

    objects/sha256/<sha256>             immutable content-addressed objects
    manifests/current-<site>.json       active logical -> object mapping
    manifests/history/<stamp>-<site>.json  every manifest version ever written
    state/base.json                     last synchronized mapping (both sites)
    quarantine/<stamp>-<key>.json       conflict records (objects are kept)
    staging/                            temporary files for atomic publish

Rules:

* Objects are immutable and addressed by their sha256.  A publish writes to a
  staging file, verifies the hash, fsyncs, then renames into place.  An
  existing object with different bytes is never overwritten.
* Manifests are versioned JSON documents.  The active manifest is replaced by
  an atomic rename; the previous version remains in ``manifests/history``.
* Integration is three-way (primary, mirror, last common base):
  - a new logical path on either side is copied to the other side;
  - an update on one side relative to the base is copied to the other side,
    except that the mirror may only update paths in ``MIRROR_UPDATE_PREFIXES``;
  - a divergent update, or a mirror update to an authoritative path, is a
    conflict: the authoritative (primary) version is kept, the rejected
    version's object is preserved in the authoritative object store and a
    quarantine record is written on both sides;
  - deletions are never propagated and objects are never deleted.
* ``dry_run`` computes and returns the plan without writing anything.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "krino-storage-manifest/v1"
BASE_SCHEMA = "krino-storage-base/v1"
CONFLICT_SCHEMA = "krino-storage-conflict/v1"
OBJECTS_DIR = Path("objects/sha256")
MANIFEST_DIR = Path("manifests")
HISTORY_DIR = MANIFEST_DIR / "history"
STATE_BASE = Path("state/base.json")
QUARANTINE_DIR = Path("quarantine")
STAGING_DIR = Path("staging")

# A mirror may update an existing logical path only under these prefixes.
# New logical paths from the mirror are accepted anywhere because they cannot
# overwrite canonical content.  All other updates belong to the primary.
MIRROR_UPDATE_PREFIXES = (
    "incoming/",
    "artifacts/",
    "runs/",
    "results/",
)


class StorageError(RuntimeError):
    """Raised when a storage invariant would be violated."""


def utc_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to a sibling temp file, fsync and atomically rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def is_safe_logical(path: Any) -> bool:
    if not isinstance(path, str) or not path or path.startswith("/"):
        return False
    return ".." not in Path(path).parts and "\\" not in path


def validate_manifest(manifest: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    if manifest.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    site = manifest.get("site")
    if not isinstance(site, str) or not site:
        errors.append("site must be a non-empty string")
    files = manifest.get("files")
    if not isinstance(files, dict):
        errors.append("files must be an object")
        return errors
    for logical, spec in files.items():
        if not is_safe_logical(logical):
            errors.append(f"unsafe logical path: {logical!r}")
        if not isinstance(spec, dict):
            errors.append(f"{logical}: entry must be an object")
            continue
        sha = spec.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64 or any(
            c not in "0123456789abcdef" for c in sha
        ):
            errors.append(f"{logical}: bad sha256 {sha!r}")
        size = spec.get("bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            errors.append(f"{logical}: bad bytes {size!r}")
    return errors


def make_manifest(site: str, files: Mapping[str, Mapping[str, Any]]) -> dict:
    manifest = {
        "schema": SCHEMA,
        "site": site,
        "generated_at": utc_stamp(),
        "files": {
            logical: {"sha256": spec["sha256"], "bytes": int(spec["bytes"])}
            for logical, spec in sorted(files.items())
        },
    }
    errors = validate_manifest(manifest)
    if errors:
        raise StorageError("invalid manifest: " + "; ".join(errors))
    return manifest


def _normalise_files(files: Mapping[str, Mapping[str, Any]] | None) -> dict:
    if not files:
        return {}
    out = {}
    for logical, spec in files.items():
        out[logical] = {"sha256": spec["sha256"], "bytes": int(spec["bytes"])}
    return out


class LocalStore:
    """A storage site root on the local filesystem."""

    def __init__(self, root: Path | str, site: str):
        self.root = Path(root)
        self.site = site

    def manifest_rel(self) -> str:
        return str(MANIFEST_DIR / f"current-{self.site}.json")

    def read_json(self, rel: str) -> Any | None:
        path = self.root / rel
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def write_json(self, rel: str, payload: Any) -> None:
        atomic_write_json(self.root / rel, payload)

    def object_path(self, sha: str) -> Path:
        return self.root / OBJECTS_DIR / sha

    def local_object_path(self, sha: str) -> Path | None:
        path = self.object_path(sha)
        return path if path.is_file() else None

    def object_exists(self, sha: str) -> bool:
        return self.object_path(sha).is_file()

    def pull_object(self, sha: str, dest: Path) -> None:
        source = self.object_path(sha)
        if not source.is_file():
            raise StorageError(f"object {sha} missing on {self.site}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        got = sha256_file(dest)
        if got != sha:
            raise StorageError(
                f"object {sha} on {self.site} has hash {got} (corrupt source)"
            )

    def push_object(self, source: Path, sha: str, size: int | None = None) -> str:
        dest = self.object_path(sha)
        if dest.is_file():
            got = sha256_file(dest)
            if got != sha:
                raise StorageError(
                    f"immutable object {sha} already exists with hash {got} on {self.site}"
                )
            return "exists"
        temp_dir = self.root / STAGING_DIR
        temp_dir.mkdir(parents=True, exist_ok=True)
        tmp = temp_dir / f"{sha}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            digest = hashlib.sha256()
            total = 0
            with Path(source).open("rb") as src, tmp.open("wb") as out:
                for block in iter(lambda: src.read(1 << 20), b""):
                    digest.update(block)
                    total += len(block)
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            if digest.hexdigest() != sha:
                raise StorageError(
                    f"source for {sha} hashes to {digest.hexdigest()}"
                )
            if size is not None and total != size:
                raise StorageError(f"source for {sha} has size {total}, expected {size}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dest)
            _fsync_dir(dest.parent)
        finally:
            if tmp.exists():
                tmp.unlink()
        return "published"


class SshStore:
    """A storage site root on a remote host reached by SSH and rsync."""

    def __init__(self, host: str, root: str, site: str, ssh: str = "ssh", rsync: str = "rsync"):
        self.host = host
        self.root = root.rstrip("/")
        self.site = site
        self.ssh_bin = ssh
        self.rsync_bin = rsync
        self.control_path = "/tmp/krino-ssh-%C"
        self._ssh_opts = [
            "-o", "BatchMode=yes",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={self.control_path}",
            "-o", "ControlPersist=120",
        ]

    def _remote(self, rel: str) -> str:
        return f"{self.root}/{rel.lstrip('/')}"

    def _ssh(self, command: str, input_bytes: bytes | None = None, check: bool = True):
        proc = subprocess.run(
            [self.ssh_bin, *self._ssh_opts, self.host, command],
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if check and proc.returncode != 0:
            raise StorageError(
                f"ssh {self.host} failed ({proc.returncode}): "
                f"{proc.stderr.decode('utf-8', 'replace').strip()}"
            )
        return proc

    def _rsync(self, args: list[str]):
        proc = subprocess.run(
            [self.rsync_bin, "-a", "--partial", "-e",
             " ".join([self.ssh_bin, *self._ssh_opts]), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            raise StorageError(
                f"rsync with {self.host} failed: "
                f"{proc.stderr.decode('utf-8', 'replace').strip()}"
            )

    def manifest_rel(self) -> str:
        return str(MANIFEST_DIR / f"current-{self.site}.json")

    def read_json(self, rel: str) -> Any | None:
        remote = self._remote(rel)
        proc = self._ssh(f"cat {shlex.quote(remote)}", check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout.decode("utf-8"))

    def write_json(self, rel: str, payload: Any) -> None:
        data = (json.dumps(payload, indent=1, sort_keys=True) + "\n").encode("utf-8")
        remote = self._remote(rel)
        parent = str(Path(remote).parent)
        tmp = f"{remote}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self._ssh(
            f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(tmp)}",
            input_bytes=data,
        )
        # Verify the bytes actually landed before the atomic rename.
        digest = _sha256_bytes(data)
        got = self._ssh(f"sha256sum {shlex.quote(tmp)}").stdout.decode().split()[0]
        if got != digest:
            self._ssh(f"rm -f {shlex.quote(tmp)}", check=False)
            raise StorageError(f"remote write checksum mismatch for {rel}")
        self._ssh(f"mv -f {shlex.quote(tmp)} {shlex.quote(remote)}")

    def local_object_path(self, sha: str) -> Path | None:
        return None

    def object_exists(self, sha: str) -> bool:
        remote = self._remote(str(OBJECTS_DIR / sha))
        proc = self._ssh(f"test -f {shlex.quote(remote)}", check=False)
        return proc.returncode == 0

    def pull_object(self, sha: str, dest: Path) -> None:
        remote = f"{self.host}:{self._remote(str(OBJECTS_DIR / sha))}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._rsync([remote, str(dest)])
        got = sha256_file(dest)
        if got != sha:
            raise StorageError(f"pulled object {sha} hashes to {got}")

    def push_object(self, source: Path, sha: str, size: int | None = None) -> str:
        remote = self._remote(str(OBJECTS_DIR / sha))
        probe = self._ssh(
            "if [ -f " + shlex.quote(remote) + " ]; then "
            "printf 'EXISTS '; sha256sum " + shlex.quote(remote) + "; "
            "else printf 'MISSING'; fi"
        ).stdout.decode()
        if probe.startswith("EXISTS "):
            got = probe.split()[1]
            if got != sha:
                raise StorageError(
                    f"immutable object {sha} exists with hash {got} on {self.host}"
                )
            return "exists"
        staging_dir = self._remote(str(STAGING_DIR))
        tmp = f"{staging_dir}/{sha}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self._ssh(f"mkdir -p {shlex.quote(staging_dir)}")
        self._rsync([str(source), f"{self.host}:{tmp}"])
        q_tmp = shlex.quote(tmp)
        q_remote = shlex.quote(remote)
        q_parent = shlex.quote(str(Path(remote).parent))
        expected_size = str(size) if size is not None else ""
        verify = (
            f"got=$(sha256sum {q_tmp} | cut -d' ' -f1); "
            f"if [ \"$got\" != {shlex.quote(sha)} ]; then rm -f {q_tmp}; "
            f"echo BADHASH:$got; exit 3; fi; "
            f"sz=$(stat -c %s {q_tmp}); "
            + (
                f"if [ \"$sz\" != {shlex.quote(expected_size)} ]; then rm -f {q_tmp}; "
                f"echo BADSIZE:$sz; exit 4; fi; "
                if size is not None else ""
            )
            + f"if [ -e {q_remote} ]; then rm -f {q_tmp}; echo CONCURRENT; exit 5; fi; "
            f"mkdir -p {q_parent} && mv {q_tmp} {q_remote} && echo OK"
        )
        proc = self._ssh(verify, check=False)
        out = proc.stdout.decode().strip()
        if proc.returncode != 0 or out != "OK":
            raise StorageError(
                f"remote publish of {sha} on {self.host} failed: "
                f"{out or proc.stderr.decode('utf-8', 'replace').strip()}"
            )
        return "published"


def _read_manifest(store) -> dict:
    raw = store.read_json(store.manifest_rel())
    if raw is None:
        return make_manifest(store.site, {})
    errors = validate_manifest(raw)
    if errors:
        raise StorageError(
            f"invalid manifest on {store.site}: " + "; ".join(errors)
        )
    if raw.get("site") != store.site:
        raise StorageError(
            f"manifest site {raw.get('site')!r} does not match store site {store.site!r}"
        )
    return raw


def _read_base(primary, mirror) -> dict:
    primary_base = primary.read_json(str(STATE_BASE))
    mirror_base = mirror.read_json(str(STATE_BASE))
    if primary_base and mirror_base and primary_base.get("files") != mirror_base.get("files"):
        raise StorageError(
            "base state differs between primary and mirror; refusing an unsafe sync"
        )
    raw = primary_base or mirror_base
    if raw is None:
        return {"schema": BASE_SCHEMA, "updated_at": None, "files": {}}
    if raw.get("schema") != BASE_SCHEMA or not isinstance(raw.get("files"), dict):
        raise StorageError("invalid base state")
    return raw


def _write_manifest(store, manifest: dict, dry_run: bool) -> str:
    errors = validate_manifest(manifest)
    if errors:
        raise StorageError("invalid manifest: " + "; ".join(errors))
    stamp = utc_stamp().replace("-", "").replace(":", "")
    history_rel = str(HISTORY_DIR / f"{stamp}-{store.site}.json")
    if not dry_run:
        store.write_json(history_rel, manifest)
        store.write_json(store.manifest_rel(), manifest)
    return history_rel


def _mirror_may_update(logical: str) -> bool:
    return logical.startswith(MIRROR_UPDATE_PREFIXES)


def _obtain_object(store, sha: str, size: int, workdir: Path) -> Path:
    local = store.local_object_path(sha)
    if local is not None:
        got = sha256_file(local)
        if got != sha:
            raise StorageError(f"local object {sha} on {store.site} hashes to {got}")
        return local
    temp = workdir / f"{sha}.pull"
    store.pull_object(sha, temp)
    if temp.stat().st_size != size:
        raise StorageError(f"pulled object {sha} has wrong size")
    return temp


def _quarantine(
    primary,
    mirror,
    logical: str,
    kept_spec: Mapping[str, Any],
    kept_site: str,
    rejected_spec: Mapping[str, Any],
    rejected_source,
    reason: str,
    dry_run: bool,
    workdir: Path,
) -> dict:
    """Preserve a rejected version and record the conflict on both sites."""
    rejected_sha = rejected_spec["sha256"]
    if not dry_run and not primary.object_exists(rejected_sha):
        source = _obtain_object(
            rejected_source, rejected_sha, int(rejected_spec["bytes"]), workdir
        )
        primary.push_object(source, rejected_sha, int(rejected_spec["bytes"]))
    key = hashlib.sha256(
        f"{logical}\0{kept_spec['sha256']}\0{rejected_sha}".encode("utf-8")
    ).hexdigest()[:12]
    record = {
        "schema": CONFLICT_SCHEMA,
        "detected_at": utc_stamp(),
        "logical": logical,
        "reason": reason,
        "kept": {"sha256": kept_spec["sha256"], "bytes": int(kept_spec["bytes"]), "site": kept_site},
        "quarantined": {
            "sha256": rejected_sha,
            "bytes": int(rejected_spec["bytes"]),
            "site": rejected_source.site,
        },
    }
    rel = str(QUARANTINE_DIR / f"{utc_stamp()}-{key}.json")
    if not dry_run:
        primary.write_json(rel, record)
        if mirror is not primary:
            mirror.write_json(rel, record)
    return record


def sync_stores(
    primary,
    mirror,
    *,
    authority: str = "primary",
    dry_run: bool = False,
    now: str | None = None,
) -> dict:
    """Run one three-way two-way synchronization between two site stores."""
    if authority != "primary":
        raise StorageError(f"unsupported authority {authority!r}")
    manifest_a = _read_manifest(primary)
    manifest_b = _read_manifest(mirror)
    base = _read_base(primary, mirror)
    files_a = _normalise_files(manifest_a.get("files"))
    files_b = _normalise_files(manifest_b.get("files"))
    files_base = _normalise_files(base.get("files"))
    merged: dict[str, dict] = {}
    push: list[str] = []
    pull: list[str] = []
    conflicts: list[dict] = []
    warnings: list[str] = []

    workdir = Path(tempfile.mkdtemp(prefix="krino-sync-"))
    try:
        for logical in sorted(set(files_a) | set(files_b) | set(files_base)):
            a = files_a.get(logical)
            b = files_b.get(logical)
            prior = files_base.get(logical)

            if a and b:
                if a["sha256"] == b["sha256"]:
                    if a["bytes"] != b["bytes"]:
                        raise StorageError(f"{logical}: size mismatch for equal hashes")
                    merged[logical] = a
                    continue
                if prior is not None and a["sha256"] == prior["sha256"]:
                    # Only the mirror changed.
                    if _mirror_may_update(logical):
                        pull.append(logical)
                        merged[logical] = b
                    else:
                        record = _quarantine(
                            primary, mirror, logical, a, primary.site, b, mirror,
                            "mirror_update_to_authoritative_path",
                            dry_run, workdir,
                        )
                        conflicts.append(record)
                        push.append(logical)
                        merged[logical] = a
                    continue
                if prior is not None and b["sha256"] == prior["sha256"]:
                    # Only the primary changed.
                    push.append(logical)
                    merged[logical] = a
                    continue
                # Both changed, or both created different content: primary wins.
                record = _quarantine(
                    primary, mirror, logical, a, primary.site, b, mirror,
                    "divergent_update", dry_run, workdir,
                )
                conflicts.append(record)
                push.append(logical)
                merged[logical] = a
                continue

            if a and not b:
                push.append(logical)
                merged[logical] = a
                if prior is not None and prior["sha256"] != a["sha256"]:
                    warnings.append(
                        f"{logical}: mirror has no copy; primary version restored"
                    )
                continue

            if b and not a:
                if prior is None:
                    # A brand-new artifact created on the mirror: accept it.
                    pull.append(logical)
                    merged[logical] = b
                elif _mirror_may_update(logical) or b["sha256"] == prior["sha256"]:
                    # Either an allowed mirror update, or the primary is merely
                    # missing its own copy of the last-synced object.
                    pull.append(logical)
                    merged[logical] = b
                else:
                    # The mirror changed an authoritative path that the primary
                    # no longer lists.  Keep the authoritative base version and
                    # quarantine the mirror version; never accept the change.
                    record = _quarantine(
                        primary, mirror, logical, prior, primary.site, b, mirror,
                        "mirror_update_to_authoritative_path",
                        dry_run, workdir,
                    )
                    conflicts.append(record)
                    push.append(logical)
                    merged[logical] = prior
                continue

            # Present only in the base: a deletion happened on both sides.
            # Deletions are never propagated; keep the mapping so the next
            # site can rehydrate, and never delete objects.
            warnings.append(
                f"{logical}: absent from both live manifests; mapping retained from base"
            )
            merged[logical] = prior  # type: ignore[assignment]

        pushed_objects: list[str] = []
        pulled_objects: list[str] = []
        if not dry_run:
            for logical in push:
                spec = merged[logical]
                if not mirror.object_exists(spec["sha256"]):
                    source = _obtain_object(
                        primary, spec["sha256"], spec["bytes"], workdir
                    )
                    mirror.push_object(source, spec["sha256"], spec["bytes"])
                    pushed_objects.append(spec["sha256"])
            for logical in pull:
                spec = merged[logical]
                if not primary.object_exists(spec["sha256"]):
                    source = _obtain_object(
                        mirror, spec["sha256"], spec["bytes"], workdir
                    )
                    primary.push_object(source, spec["sha256"], spec["bytes"])
                    pulled_objects.append(spec["sha256"])

            # Reject any bytes that changed underneath us before publishing.
            for logical in push:
                spec = merged[logical]
                if not mirror.object_exists(spec["sha256"]):
                    raise StorageError(f"{logical}: mirror object missing after push")
            for logical in pull:
                spec = merged[logical]
                if not primary.object_exists(spec["sha256"]):
                    raise StorageError(f"{logical}: primary object missing after pull")

            stamp = now or utc_stamp()
            new_a = make_manifest(primary.site, merged)
            new_b = make_manifest(mirror.site, merged)
            new_a["generated_at"] = stamp
            new_b["generated_at"] = stamp
            hist_a = _write_manifest(primary, new_a, dry_run)
            hist_b = _write_manifest(mirror, new_b, dry_run)
            base_doc = {
                "schema": BASE_SCHEMA,
                "updated_at": stamp,
                "files": merged,
            }
            primary.write_json(str(STATE_BASE), base_doc)
            mirror.write_json(str(STATE_BASE), base_doc)
        else:
            hist_a = hist_b = None

        return {
            "dry_run": dry_run,
            "authority": authority,
            "primary": primary.site,
            "mirror": mirror.site,
            "pushed": push,
            "pulled": pull,
            "pushed_objects": pushed_objects,
            "pulled_objects": pulled_objects,
            "quarantined": conflicts,
            "warnings": warnings,
            "unchanged": len(merged) - len(set(push) | set(pull)),
            "total_files": len(merged),
            "history": {"primary": hist_a, "mirror": hist_b},
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def register_files(
    store,
    entries: Mapping[str, Mapping[str, Any]],
    *,
    dry_run: bool = False,
    allow_update: bool = True,
) -> dict:
    """Publish local files into a site's object store and active manifest.

    ``entries`` maps logical paths to ``{"source": local path, "sha256":
    optional expected hash, "bytes": optional expected size}``.
    """
    manifest = _read_manifest(store)
    files = _normalise_files(manifest.get("files"))
    added: list[str] = []
    updated: list[str] = []
    unchanged: list[str] = []
    workdir = Path(tempfile.mkdtemp(prefix="krino-register-"))
    try:
        for logical, spec in sorted(entries.items()):
            if not is_safe_logical(logical):
                raise StorageError(f"unsafe logical path: {logical!r}")
            source = Path(spec["source"])
            if not source.is_file():
                raise StorageError(f"{logical}: source file not found: {source}")
            expected = spec.get("sha256")
            expected_bytes = spec.get("bytes")
            got = sha256_file(source)
            size = source.stat().st_size
            if expected is not None and got != expected:
                raise StorageError(
                    f"{logical}: source sha256 {got} != expected {expected}"
                )
            if expected_bytes is not None and size != int(expected_bytes):
                raise StorageError(
                    f"{logical}: source size {size} != expected {expected_bytes}"
                )
            new_spec = {"sha256": got, "bytes": size}
            old = files.get(logical)
            if old == new_spec:
                unchanged.append(logical)
                continue
            if old is not None and not allow_update:
                raise StorageError(
                    f"{logical}: already present with sha256 {old['sha256']}"
                )
            if not dry_run:
                if not store.object_exists(got):
                    store.push_object(source, got, size)
                elif store.local_object_path(got) is not None:
                    if sha256_file(store.local_object_path(got)) != got:
                        raise StorageError(f"immutable object {got} is corrupt")
            files[logical] = new_spec
            if old is None:
                added.append(logical)
            else:
                updated.append(logical)
        history = None
        if not dry_run:
            new_manifest = make_manifest(store.site, files)
            history = _write_manifest(store, new_manifest, False)
        return {
            "dry_run": dry_run,
            "site": store.site,
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "total_files": len(files),
            "history": history,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def verify_store(store, *, deep: bool = True) -> dict:
    """Verify the active manifest and every object it references."""
    manifest = _read_manifest(store)
    errors: list[str] = []
    checked = 0
    for logical, spec in manifest["files"].items():
        sha = spec["sha256"]
        if not store.object_exists(sha):
            errors.append(f"{logical}: object {sha} missing")
            continue
        if deep:
            if store.local_object_path(sha) is not None:
                path = store.local_object_path(sha)
                if sha256_file(path) != sha:
                    errors.append(f"{logical}: object {sha} sha256 mismatch")
                if path.stat().st_size != spec["bytes"]:
                    errors.append(f"{logical}: object {sha} size mismatch")
            else:
                temp = Path(tempfile.mkdtemp(prefix="krino-verify-")) / sha
                try:
                    store.pull_object(sha, temp)
                    if temp.stat().st_size != spec["bytes"]:
                        errors.append(f"{logical}: object {sha} size mismatch")
                finally:
                    shutil.rmtree(temp.parent, ignore_errors=True)
        checked += 1
    return {
        "site": store.site,
        "files": len(manifest["files"]),
        "checked": checked,
        "errors": errors,
        "manifest_sha256": _sha256_bytes(
            (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
        ),
    }


def _load_spec(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, dict):
        raise StorageError("spec must be a JSON object with a 'files' object")
    base_dir = Path(path).resolve().parent
    out = {}
    for logical, spec in files.items():
        if not isinstance(spec, dict) or "source" not in spec:
            raise StorageError(f"spec entry {logical}: missing source")
        source = Path(spec["source"])
        if not source.is_absolute():
            source = base_dir / source
        out[logical] = {
            "source": str(source),
            "sha256": spec.get("sha256"),
            "bytes": spec.get("bytes"),
        }
    return out


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=1, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_reg = sub.add_parser("register", help="publish local files into a site store")
    p_reg.add_argument("--root", required=True)
    p_reg.add_argument("--site", required=True)
    p_reg.add_argument("--spec", required=True, type=Path)
    p_reg.add_argument("--dry-run", action="store_true")
    p_reg.add_argument("--no-update", action="store_true")

    p_local = sub.add_parser("sync-local", help="sync two local roots")
    p_local.add_argument("--primary-root", required=True)
    p_local.add_argument("--mirror-root", required=True)
    p_local.add_argument("--primary-site", default="primary")
    p_local.add_argument("--mirror-site", default="mirror")
    p_local.add_argument("--dry-run", action="store_true")

    p_sync = sub.add_parser("sync", help="sync a local primary with an SSH mirror")
    p_sync.add_argument("--primary-root", required=True)
    p_sync.add_argument("--primary-site", default="lambda10")
    p_sync.add_argument("--mirror-host", required=True)
    p_sync.add_argument("--mirror-root", required=True)
    p_sync.add_argument("--mirror-site", default="rbh101")
    p_sync.add_argument("--dry-run", action="store_true")

    p_ver = sub.add_parser("verify", help="verify a local site store")
    p_ver.add_argument("--root", required=True)
    p_ver.add_argument("--site", required=True)
    p_ver.add_argument("--shallow", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "register":
            store = LocalStore(args.root, args.site)
            report = register_files(
                store,
                _load_spec(args.spec),
                dry_run=args.dry_run,
                allow_update=not args.no_update,
            )
            _print_json(report)
            return 0
        if args.command == "sync-local":
            primary = LocalStore(args.primary_root, args.primary_site)
            mirror = LocalStore(args.mirror_root, args.mirror_site)
            _print_json(sync_stores(primary, mirror, dry_run=args.dry_run))
            return 0
        if args.command == "sync":
            primary = LocalStore(args.primary_root, args.primary_site)
            mirror = SshStore(args.mirror_host, args.mirror_root, args.mirror_site)
            _print_json(sync_stores(primary, mirror, dry_run=args.dry_run))
            return 0
        if args.command == "verify":
            store = LocalStore(args.root, args.site)
            report = verify_store(store, deep=not args.shallow)
            _print_json(report)
            return 1 if report["errors"] else 0
    except StorageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
