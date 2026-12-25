"""Candidate-local, ragged token sequences in read-only memory-mapped files.

A cache is bound to the tokenizer serialization and revision, prompt template
revision, and caller-supplied candidate scope.  Opening one hashes the small
index but not the token corpus; every item read verifies its record and each
sequence hash.  ``verify_cache`` additionally checks every file and sequence.
"""

from __future__ import annotations

import array
import hashlib
import json
import mmap
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model.evaluation.candidate_encoding import (
    TEMPLATE_ID,
    TEMPLATE_REVISION,
    encode_candidate_texts,
)

SCHEMA = "krino.candidate_token_cache/v1"
INDEX_NAME = "index.jsonl"
ITEMS_NAME = "items.jsonl"
TOKENS_NAME = "tokens.u32le"
OFFSETS_NAME = "offsets.u64le"
HEX64 = frozenset("0123456789abcdef")


class CacheError(ValueError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash64(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in HEX64 for c in value):
        raise CacheError(f"{field} must be a full lowercase SHA-256")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise CacheError(f"{field} must be a non-empty string")
    return value


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise CacheError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise CacheError(f"non-finite JSON number {value!r}")


def parse_json(data: str | bytes) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CacheError(f"invalid cache JSON: {exc}") from exc


def tokenizer_fingerprint(tokenizer: Any, tokenizer_id: str, revision: str) -> str:
    """Hash executable tokenizer state, including BPE merges and normalizers."""
    _text(tokenizer_id, "tokenizer_id")
    _text(revision, "tokenizer_revision")
    payload = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "tokenizer_id": tokenizer_id,
        "revision": revision,
    }
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        payload["serialization"] = "backend_tokenizer/v1"
        payload["backend"] = backend.to_str()
    elif callable(getattr(tokenizer, "save_pretrained", None)):
        payload["serialization"] = "save_pretrained/v1"
        with tempfile.TemporaryDirectory(prefix="krino-tokenizer-fingerprint-") as temporary:
            root = Path(temporary)
            tokenizer.save_pretrained(root)
            files = []
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    files.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "bytes": path.stat().st_size,
                            "sha256": sha256_file(path),
                        }
                    )
            if not files:
                raise CacheError("tokenizer save_pretrained produced no files")
            payload["files"] = files
    else:
        raise CacheError(
            "tokenizer must expose backend_tokenizer.to_str() or save_pretrained(); "
            "a model name or vocab-only fingerprint is not sufficient"
        )
    return sha256_json(payload)


@dataclass(frozen=True)
class CacheBinding:
    tokenizer_id: str
    tokenizer_revision: str
    tokenizer_fingerprint_sha256: str
    scope_sha256: str
    template_id: str = TEMPLATE_ID
    template_revision: str = TEMPLATE_REVISION

    def __post_init__(self) -> None:
        _text(self.tokenizer_id, "tokenizer_id")
        _text(self.tokenizer_revision, "tokenizer_revision")
        _text(self.template_id, "template_id")
        _text(self.template_revision, "template_revision")
        if self.template_id != TEMPLATE_ID or self.template_revision != TEMPLATE_REVISION:
            raise CacheError("template identity must match the candidate encoder")
        _hash64(self.tokenizer_fingerprint_sha256, "tokenizer_fingerprint_sha256")
        _hash64(self.scope_sha256, "scope_sha256")

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        tokenizer_id: str,
        tokenizer_revision: str,
        scope_sha256: str,
        template_id: str = TEMPLATE_ID,
        template_revision: str = TEMPLATE_REVISION,
    ) -> CacheBinding:
        return cls(
            tokenizer_id=tokenizer_id,
            tokenizer_revision=tokenizer_revision,
            tokenizer_fingerprint_sha256=tokenizer_fingerprint(
                tokenizer, tokenizer_id, tokenizer_revision
            ),
            scope_sha256=scope_sha256,
            template_id=template_id,
            template_revision=template_revision,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_fingerprint_sha256": self.tokenizer_fingerprint_sha256,
            "scope_sha256": self.scope_sha256,
            "template_id": self.template_id,
            "template_revision": self.template_revision,
        }


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    if not slug:
        slug = "unnamed"
    if len(slug) > 80:
        slug = slug[:71] + "-" + hashlib.sha256(value.encode()).hexdigest()[:8]
    return slug


def cache_directory(root: str | Path, binding: CacheBinding) -> Path:
    """Return a path bound to every tokenizer, template, and scope field."""
    return (
        Path(root)
        / "candidate-local"
        / _slug(binding.tokenizer_id)
        / _slug(binding.tokenizer_revision)
        / _slug(binding.template_id)
        / _slug(binding.template_revision)
        / binding.tokenizer_fingerprint_sha256
        / binding.scope_sha256
    )


def candidate_item_identity(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return exactly the item fields consumed by the candidate encoder."""
    try:
        identity = {field: item[field] for field in ("id", "state", "instr", "texts")}
    except KeyError as exc:
        raise CacheError(f"candidate item missing field {exc.args[0]!r}") from exc
    for field in ("id", "state", "instr"):
        if not isinstance(identity[field], str):
            raise CacheError(f"candidate item {field} must be a string")
    texts = identity["texts"]
    if (
        isinstance(texts, (str, bytes))
        or not isinstance(texts, Sequence)
        or not texts
        or any(not isinstance(text, str) for text in texts)
    ):
        raise CacheError("item texts must be a non-empty sequence of strings")
    return identity


def candidate_item_sha256(item: Mapping[str, Any]) -> str:
    return sha256_json(candidate_item_identity(item))


def _scope_hash(entries: Sequence[Mapping[str, Any]]) -> str:
    return sha256_json({
        "schema": "krino.candidate_scope/v1",
        "items": list(entries),
    })


def candidate_scope_sha256(items: Iterable[Mapping[str, Any]]) -> str:
    """Bind cache identity to exact item content and source order."""
    entries = []
    ids = set()
    for row_index, item in enumerate(items):
        identity = candidate_item_identity(item)
        if identity["id"] in ids:
            raise CacheError(f"duplicate candidate item id {identity['id']!r}")
        ids.add(identity["id"])
        entries.append({
            "row_index": row_index,
            "item_id": identity["id"],
            "item_sha256": sha256_json(identity),
        })
    if not entries:
        raise CacheError("candidate scope must not be empty")
    return _scope_hash(entries)


def _token_bytes(tokens: Sequence[int], context: str) -> bytes:
    if not tokens:
        raise CacheError(f"{context}: empty token sequence")
    values = array.array("I")
    for token in tokens:
        if type(token) is not int or not 0 <= token <= 0xFFFFFFFF:
            raise CacheError(f"{context}: token IDs must be uint32 integers")
        values.append(token)
    if values.itemsize != 4:
        raise CacheError("this platform does not provide 32-bit unsigned ints")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _uint64_bytes(value: int) -> bytes:
    values = array.array("Q", [value])
    if values.itemsize != 8:
        raise CacheError("this platform does not provide 64-bit unsigned ints")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _file_spec(path: Path, name: str, rows: int | None = None) -> dict[str, Any]:
    spec = {"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if rows is not None:
        spec["rows"] = rows
    return spec


def _seal_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


def build_cache(
    root: str | Path,
    binding: CacheBinding,
    items: Iterable[Mapping[str, Any]],
    tokenizer: Any,
) -> dict[str, Any]:
    """Build and fully verify one new cache; existing caches are never overwritten."""
    if binding.template_id != TEMPLATE_ID or binding.template_revision != TEMPLATE_REVISION:
        raise CacheError("template identity must match the candidate encoder")
    live_fingerprint = tokenizer_fingerprint(
        tokenizer, binding.tokenizer_id, binding.tokenizer_revision
    )
    if live_fingerprint != binding.tokenizer_fingerprint_sha256:
        raise CacheError("live tokenizer fingerprint differs from cache binding")
    directory = cache_directory(root, binding)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        tokens_path = directory / TOKENS_NAME
        offsets_path = directory / OFFSETS_NAME
        items_path = directory / ITEMS_NAME
        index_path = directory / INDEX_NAME
        item_count = 0
        sequence_count = 0
        token_count = 0
        ids = set()
        scope_entries = []
        with tokens_path.open("xb") as tokens_file, offsets_path.open("xb") as offsets_file, items_path.open("xb") as items_file, index_path.open("xb") as index_file:
            offsets_file.write(_uint64_bytes(0))
            for item in items:
                identity = candidate_item_identity(item)
                item_id = identity["id"]
                if not item_id:
                    raise CacheError("candidate item id must not be empty")
                if item_id in ids:
                    raise CacheError(f"duplicate candidate item id {item_id!r}")
                ids.add(item_id)
                item_hash = sha256_json(identity)
                head, suffixes = encode_candidate_texts(tokenizer, identity)
                first_offset_index = sequence_count
                sequences = []
                for kind, candidate_index, tokens in [
                    ("head", None, head),
                    *(("candidate", index, tokens) for index, tokens in enumerate(suffixes)),
                ]:
                    raw_tokens = _token_bytes(tokens, f"{item_id}:{kind}:{candidate_index}")
                    tokens_file.write(raw_tokens)
                    token_count += len(tokens)
                    sequence_count += 1
                    offsets_file.write(_uint64_bytes(token_count))
                    sequences.append(
                        {
                            "kind": kind,
                            "candidate_index": candidate_index,
                            "offset_index": sequence_count - 1,
                            "length": len(tokens),
                            "sha256": hashlib.sha256(raw_tokens).hexdigest(),
                        }
                    )
                record = {
                    "row_index": item_count,
                    "item_id": item_id,
                    "item_sha256": item_hash,
                    "identity": identity,
                    "sequences": sequences,
                }
                raw_record = (canonical_json(record) + "\n").encode("utf-8")
                item_offset = items_file.tell()
                items_file.write(raw_record)
                index_record = {
                    "row_index": item_count,
                    "item_id": item_id,
                    "item_sha256": item_hash,
                    "item_offset": item_offset,
                    "item_bytes": len(raw_record),
                    "record_sha256": hashlib.sha256(raw_record).hexdigest(),
                    "first_offset_index": first_offset_index,
                    "sequences": len(sequences),
                }
                index_file.write((canonical_json(index_record) + "\n").encode("utf-8"))
                scope_entries.append({
                    "row_index": item_count,
                    "item_id": item_id,
                    "item_sha256": item_hash,
                })
                item_count += 1
            for handle in (tokens_file, offsets_file, items_file, index_file):
                handle.flush()
                os.fsync(handle.fileno())
        if item_count == 0:
            raise CacheError("refusing to build an empty candidate token cache")
        if _scope_hash(scope_entries) != binding.scope_sha256:
            raise CacheError("candidate items do not match the bound scope_sha256")
        manifest = _seal_manifest(
            {
                "schema": SCHEMA,
                "binding": binding.to_dict(),
                "token_format": "uint32-le",
                "offset_format": "uint64-le token offsets; one initial zero",
                "sequence_hash": "sha256(raw uint32-le token bytes)",
                "items": item_count,
                "sequences": sequence_count,
                "tokens": token_count,
                "files": {
                    "tokens": _file_spec(tokens_path, TOKENS_NAME),
                    "offsets": _file_spec(offsets_path, OFFSETS_NAME),
                    "items": _file_spec(items_path, ITEMS_NAME, item_count),
                    "index": _file_spec(index_path, INDEX_NAME, item_count),
                },
                "open_verification": "index hash and file sizes; per-item and per-sequence hashes on read",
                "order_semantics": "candidates stored in natural index order; orders are applied on read",
            }
        )
        with (directory / "manifest.json").open("x", encoding="utf-8") as handle:
            handle.write(canonical_json(manifest) + "\n")
        report = verify_cache(root, binding, full=True)
        return {**manifest, "verification": report}
    except Exception:
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
        directory.rmdir()
        raise


def _load_manifest(directory: Path, binding: CacheBinding) -> dict[str, Any]:
    manifest = parse_json((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise CacheError("unsupported candidate token cache schema")
    recorded = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if recorded != sha256_json(body):
        raise CacheError("cache manifest_sha256 mismatch")
    if canonical_json(manifest.get("binding")) != canonical_json(binding.to_dict()):
        raise CacheError("cache tokenizer/revision/template/scope binding mismatch")
    for field in ("items", "sequences", "tokens"):
        if type(manifest.get(field)) is not int or manifest[field] < 1:
            raise CacheError(f"cache {field} must be a positive integer")
    if manifest.get("token_format") != "uint32-le" or manifest.get("offset_format") != "uint64-le token offsets; one initial zero":
        raise CacheError("unsupported cache binary format")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != {"tokens", "offsets", "items", "index"}:
        raise CacheError("cache manifest must name tokens, offsets, items, and index files")
    for name, spec in files.items():
        if not isinstance(spec, dict):
            raise CacheError(f"invalid cache file spec for {name}")
        expected_fields = {"path", "bytes", "sha256"}
        if name in ("items", "index"):
            expected_fields.add("rows")
        if set(spec) != expected_fields or spec.get("path") != {
            "tokens": TOKENS_NAME,
            "offsets": OFFSETS_NAME,
            "items": ITEMS_NAME,
            "index": INDEX_NAME,
        }[name]:
            raise CacheError(f"invalid cache file spec for {name}")
        _hash64(spec.get("sha256"), f"files.{name}.sha256")
        if type(spec.get("bytes")) is not int or spec["bytes"] < 1:
            raise CacheError(f"files.{name}.bytes must be a positive integer")
        if name in ("items", "index") and (
            type(spec.get("rows")) is not int or spec["rows"] != manifest["items"]
        ):
            raise CacheError(f"files.{name}.rows must equal cache items")
    return manifest


def _check_size(spec: Mapping[str, Any], path: Path) -> None:
    if not path.is_file():
        raise CacheError(f"cache file missing: {path.name}")
    if path.stat().st_size != spec["bytes"]:
        raise CacheError(f"cache file size mismatch: {path.name}")


def _check_hash(spec: Mapping[str, Any], path: Path) -> None:
    _check_size(spec, path)
    actual = sha256_file(path)
    if actual != spec["sha256"]:
        raise CacheError(f"cache file SHA-256 mismatch: {path.name}")


class _MappedFile:
    def __init__(self, path: Path, code: str) -> None:
        self.handle = path.open("rb")
        self.map = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.code = code
        self.view = memoryview(self.map).cast(code) if sys.byteorder == "little" else None

    def values(self, start: int, length: int) -> list[int]:
        if start < 0 or length < 0 or start + length > len(self):
            raise CacheError("mmap slice is outside the file")
        if self.view is not None:
            return self.view[start : start + length].tolist()
        import struct

        fmt = "<I" if self.code == "I" else "<Q"
        size = struct.calcsize(fmt)
        return [
            struct.unpack_from(fmt, self.map, (start + index) * size)[0]
            for index in range(length)
        ]

    def __len__(self) -> int:
        size = 4 if self.code == "I" else 8
        return len(self.map) // size

    def close(self) -> None:
        if self.view is not None:
            self.view.release()
            self.view = None
        self.map.close()
        self.handle.close()


@dataclass(frozen=True)
class CachedItem:
    item_id: str
    item_sha256: str
    head: tuple[int, ...]
    candidates: tuple[tuple[int, ...], ...]

    def encoded(
        self, order: Sequence[int] | None = None
    ) -> tuple[list[int], list[list[int]]]:
        if order is None:
            order = range(len(self.candidates))
        if any(type(index) is not int for index in order) or sorted(order) != list(range(len(self.candidates))):
            raise CacheError("order is not a permutation of natural candidate indices")
        return list(self.head), [list(self.candidates[int(index)]) for index in order]


class MMapTokenCache:
    """Open a bound cache without reading its token or item payload files."""

    def __init__(self, root: str | Path, binding: CacheBinding) -> None:
        self.root = Path(root)
        self.binding = binding
        self.directory = cache_directory(root, binding)
        self.manifest = _load_manifest(self.directory, binding)
        files = self.manifest["files"]
        for name in ("tokens", "offsets", "items"):
            _check_size(files[name], self.directory / files[name]["path"])
        _check_hash(files["index"], self.directory / INDEX_NAME)
        expected_sizes = {
            "tokens": self.manifest["tokens"] * 4,
            "offsets": (self.manifest["sequences"] + 1) * 8,
        }
        for name, size in expected_sizes.items():
            if files[name]["bytes"] != size:
                raise CacheError(f"cache {name} byte size does not match manifest counts")
        self._index: dict[str, dict[str, Any]] = {}
        self._ordered_index: list[dict[str, Any]] = []
        expected_item_offset = 0
        expected_sequence_offset = 0
        with (self.directory / INDEX_NAME).open("rb") as handle:
            for row_index, raw_line in enumerate(handle):
                record = parse_json(raw_line)
                self._validate_index_record(record, row_index)
                if record["item_offset"] != expected_item_offset:
                    raise CacheError("cache item records are not contiguous in the items file")
                if record["first_offset_index"] != expected_sequence_offset:
                    raise CacheError("cache item sequences are not contiguous across items")
                expected_item_offset += record["item_bytes"]
                expected_sequence_offset += record["sequences"]
                if record["item_id"] in self._index:
                    raise CacheError(f"duplicate cache index id {record['item_id']!r}")
                self._index[record["item_id"]] = record
                self._ordered_index.append(record)
        if len(self._index) != self.manifest["items"]:
            raise CacheError("cache index row count differs from manifest")
        if expected_item_offset != files["items"]["bytes"]:
            raise CacheError("cache index does not cover the exact items file")
        if expected_sequence_offset != self.manifest["sequences"]:
            raise CacheError("cache index sequence count differs from manifest")
        self._tokens = _MappedFile(self.directory / TOKENS_NAME, "I")
        try:
            self._offsets = _MappedFile(self.directory / OFFSETS_NAME, "Q")
        except Exception:
            self._tokens.close()
            raise
        self._items_handle = (self.directory / ITEMS_NAME).open("rb")
        self._closed = False

    @classmethod
    def open(cls, root: str | Path, binding: CacheBinding) -> MMapTokenCache:
        return cls(root, binding)

    def _validate_index_record(self, record: Any, row_index: int) -> None:
        if (
            not isinstance(record, dict)
            or type(record.get("row_index")) is not int
            or record["row_index"] != row_index
        ):
            raise CacheError("cache index row_index is not contiguous")
        _text(record.get("item_id"), "index.item_id")
        _hash64(record.get("item_sha256"), "index.item_sha256")
        _hash64(record.get("record_sha256"), "index.record_sha256")
        if type(record.get("item_offset")) is not int or record["item_offset"] < 0:
            raise CacheError("index.item_offset must be a non-negative integer")
        for field in ("item_bytes", "sequences"):
            if type(record.get(field)) is not int or record[field] < 1:
                raise CacheError(f"index.{field} must be a positive integer")
        if type(record.get("first_offset_index")) is not int or record["first_offset_index"] < 0:
            raise CacheError("index.first_offset_index must be a non-negative integer")

    def __len__(self) -> int:
        return len(self._index)

    def __enter__(self) -> "MMapTokenCache":  # noqa: PYI034, UP037 - Python 3.10 compatibility
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._items_handle.close()
        self._offsets.close()
        self._tokens.close()
        self._closed = True

    def _read_record(self, index: Mapping[str, Any]) -> dict[str, Any]:
        raw = os.pread(
            self._items_handle.fileno(), index["item_bytes"], index["item_offset"]
        )
        if len(raw) != index["item_bytes"]:
            raise CacheError("short read from cache items file")
        if hashlib.sha256(raw).hexdigest() != index["record_sha256"]:
            raise CacheError(f"cache item record hash mismatch for {index['item_id']}")
        record = parse_json(raw)
        if not isinstance(record, dict) or raw != (canonical_json(record) + "\n").encode("utf-8"):
            raise CacheError("cache item record is not canonical JSONL")
        if (
            type(record.get("row_index")) is not int
            or record["row_index"] != index["row_index"]
        ):
            raise CacheError("cache item row_index differs from its index")
        for field in ("item_id", "item_sha256"):
            if record.get(field) != index[field]:
                raise CacheError(f"cache item {field} differs from its index")
        identity = record.get("identity")
        if not isinstance(identity, dict) or sha256_json(identity) != record["item_sha256"]:
            raise CacheError(f"cache item identity hash mismatch for {index['item_id']}")
        if identity != candidate_item_identity(identity):
            raise CacheError(f"cache item identity is not normalized for {index['item_id']}")
        return record

    def _read_sequence(self, sequence: Any, expected_index: int) -> tuple[int, ...]:
        if (
            not isinstance(sequence, dict)
            or type(sequence.get("offset_index")) is not int
            or sequence["offset_index"] != expected_index
        ):
            raise CacheError("cache sequence offset_index is not contiguous")
        if type(sequence.get("length")) is not int or sequence["length"] < 1:
            raise CacheError("cache sequence length must be positive")
        _hash64(sequence.get("sha256"), "sequence.sha256")
        offset_index = sequence["offset_index"]
        if offset_index + 1 >= len(self._offsets):
            raise CacheError("cache sequence offset is outside the offsets mmap")
        start = self._offsets.values(offset_index, 1)[0]
        end = self._offsets.values(offset_index + 1, 1)[0]
        if end <= start or end - start != sequence["length"]:
            raise CacheError("cache sequence length differs from ragged offsets")
        if end > len(self._tokens):
            raise CacheError("cache sequence extends beyond the tokens mmap")
        tokens = self._tokens.values(start, sequence["length"])
        raw = _token_bytes(tokens, "mmap read")
        if hashlib.sha256(raw).hexdigest() != sequence["sha256"]:
            raise CacheError(f"cache token sequence hash mismatch at index {offset_index}")
        return tuple(tokens)

    def read_item(self, item_id: str, *, expected_item_sha256: str | None = None) -> CachedItem:
        if self._closed:
            raise CacheError("cache is closed")
        index = self._index.get(item_id)
        if index is None:
            raise KeyError(item_id)
        if expected_item_sha256 is not None and expected_item_sha256 != index["item_sha256"]:
            raise CacheError(f"candidate item content hash mismatch for {item_id}")
        return self._read_item(index)[1]

    def _read_item(self, index: Mapping[str, Any]) -> tuple[dict[str, Any], CachedItem]:
        record = self._read_record(index)
        sequences = record.get("sequences")
        if not isinstance(sequences, list) or len(sequences) != len(record["identity"]["texts"]) + 1:
            raise CacheError(f"cache item sequence count mismatch for {index['item_id']}")
        if not sequences or not isinstance(sequences[0], dict):
            raise CacheError(f"cache item {index['item_id']} has no head sequence")
        first_offset = sequences[0].get("offset_index")
        if (
            type(first_offset) is not int
            or first_offset != index["first_offset_index"]
            or len(sequences) != index["sequences"]
        ):
            raise CacheError(f"cache item sequence layout differs from its index for {index['item_id']}")
        head_sequence, candidate_sequences = sequences[0], sequences[1:]
        if head_sequence.get("kind") != "head" or head_sequence.get("candidate_index") is not None:
            raise CacheError(f"cache item {index['item_id']} has no leading head sequence")
        for natural, sequence in enumerate(candidate_sequences):
            if (
                not isinstance(sequence, dict)
                or sequence.get("kind") != "candidate"
                or type(sequence.get("candidate_index")) is not int
                or sequence["candidate_index"] != natural
            ):
                raise CacheError(f"cache item {index['item_id']} candidate natural order mismatch")
        if first_offset + len(sequences) > self.manifest["sequences"]:
            raise CacheError(f"cache item {index['item_id']} sequences exceed manifest count")
        decoded = [
            self._read_sequence(sequence, first_offset + position)
            for position, sequence in enumerate(sequences)
        ]
        return record, CachedItem(
            item_id=record["item_id"],
            item_sha256=record["item_sha256"],
            head=decoded[0],
            candidates=tuple(decoded[1:]),
        )

    def get_encoded(
        self, item: Mapping[str, Any], order: Sequence[int] | None = None
    ) -> tuple[list[int], list[list[int]]]:
        identity = candidate_item_identity(item)
        cached = self.read_item(identity["id"], expected_item_sha256=sha256_json(identity))
        return cached.encoded(order)

    def iter_items(self) -> Iterator[CachedItem]:
        for record in self._ordered_index:
            yield self._read_item(record)[1]


def verify_cache(root: str | Path, binding: CacheBinding, *, full: bool = True) -> dict[str, Any]:
    """Verify a cache; full mode also hashes every payload file."""
    cache = MMapTokenCache.open(root, binding)
    try:
        if not full:
            return {
                "status": "verified",
                "full": False,
                "items": len(cache),
                "sequences": cache.manifest["sequences"],
                "tokens": cache.manifest["tokens"],
                "binding_sha256": sha256_json(binding.to_dict()),
                "file_hashes_checked": False,
                "index_sha256_checked": True,
                "sequence_hashes_checked": False,
            }
        for spec in cache.manifest["files"].values():
            _check_hash(spec, cache.directory / spec["path"])
        sequences = 0
        tokens = 0
        previous_end = 0
        for index in cache._ordered_index:
            record, _ = cache._read_item(index)
            for sequence in record["sequences"]:
                offset_index = sequence["offset_index"]
                start = cache._offsets.values(offset_index, 1)[0]
                if start != previous_end:
                    raise CacheError("ragged offsets are not contiguous across the cache")
                previous_end = start + sequence["length"]
                sequences += 1
                tokens += sequence["length"]
        if sequences != cache.manifest["sequences"] or tokens != cache.manifest["tokens"]:
            raise CacheError("cache sequence or token total differs from manifest")
        if previous_end != cache.manifest["tokens"]:
            raise CacheError("ragged offsets do not cover the exact token file")
        return {
            "status": "verified",
            "full": True,
            "items": len(cache),
            "sequences": sequences,
            "tokens": tokens,
            "binding_sha256": sha256_json(binding.to_dict()),
            "file_hashes_checked": True,
            "index_sha256_checked": True,
            "sequence_hashes_checked": True,
        }
    finally:
        cache.close()
