"""Reusable, deterministic exact near-duplicate index.

The index preserves the leakage gate's char-n-gram Jaccard semantics. Tokens are
mapped to exact integer IDs, never approximated hashes, so intersections retain
the original string-set meaning. Prefix filtering only reduces candidates;
every candidate is verified with the true Jaccard coefficient.

The binary cache is stdlib-only, checksummed, atomic, and never uses pickle.
It is valid only for the source row identities and parameters pinned in its
header. Corrupt caches fail closed; a different source rebuilds atomically.
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
import struct
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path
from typing import Any, Sequence

FORMAT_VERSION = 2
_MAGIC = b"KRINO_NEAR_IDX\0\0"  # exactly 16 bytes
_HEADER = struct.Struct(">16sHdIII32s")
_U32 = struct.Struct(">I")
_DIGEST_SIZE = 32
_MAX_STRING_BYTES = 16 * 1024 * 1024


class NearIndexError(ValueError):
    """Raised when a near-index cache is malformed or fails validation."""


class _SourceMismatch(ValueError):
    pass


@dataclass(frozen=True)
class _IndexedRow:
    pool: str
    row_id: str
    norm_hash: str
    tokens: frozenset[int]
    ordered: tuple[int, ...]


def _shingles(text: str, n_chars: int) -> frozenset[str]:
    # Imported lazily so leakage_gate can expose this module without a cycle.
    from model.evaluation.v3_batch.leakage_gate import char_shingles

    return char_shingles(text, n_chars)


def _token_order(token: str) -> tuple[int, str]:
    """Stable total order across processes; the token breaks CRC ties exactly."""
    return zlib.crc32(token.encode("utf-8")), token


def _row_shingles(row: Any, n_chars: int) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        getattr(row, "pool", ""),
        row.row_id,
        row.norm_hash,
        tuple(sorted(_shingles(row.norm, n_chars))),
    )


def _algorithm_digest() -> bytes:
    """Pin the shingle implementation so a code change invalidates a cache."""
    import inspect

    from model.evaluation.v3_batch import leakage_gate

    source = inspect.getsource(leakage_gate.char_shingles).encode("utf-8")
    return hashlib.sha256(b"char_shingles\0" + source).digest()


def _source_fingerprint(rows: Sequence[Any], threshold: float, n_chars: int) -> str:
    digest = hashlib.sha256()
    digest.update(b"krino-near-index-source\0")
    digest.update(struct.pack(">HdI", FORMAT_VERSION, threshold, n_chars))
    digest.update(_algorithm_digest())
    identities = sorted(
        ((getattr(row, "pool", ""), row.row_id, row.norm_hash) for row in rows)
    )
    if len({(pool, row_id) for pool, row_id, _ in identities}) != len(identities):
        raise NearIndexError("duplicate (pool, row_id) in near-index source")
    for pool, row_id, norm_hash in identities:
        if len(norm_hash) != 64 or any(c not in "0123456789abcdef" for c in norm_hash):
            raise NearIndexError(f"invalid norm_hash for {row_id!r}")
        for value in (pool, row_id):
            encoded = value.encode("utf-8")
            digest.update(_U32.pack(len(encoded)))
            digest.update(encoded)
        digest.update(bytes.fromhex(norm_hash))
    return digest.hexdigest()


def _pack_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return _U32.pack(len(encoded)) + encoded


def _pack_ids(values: Sequence[int]) -> bytes:
    import array
    import sys

    data = array.array("I", values)
    if sys.byteorder != "big":
        data.byteswap()
    return data.tobytes()


def _unpack_ids(data: bytes) -> tuple[int, ...]:
    import array
    import sys

    if len(data) % 4:
        raise NearIndexError("truncated token-ID array")
    values = array.array("I")
    values.frombytes(data)
    if sys.byteorder != "big":
        values.byteswap()
    return tuple(values)


class _PayloadReader:
    """Bounded reader that validates the payload digest while streaming."""

    def __init__(self, handle: Any, payload_end: int) -> None:
        self.handle = handle
        self.remaining = payload_end
        self.payload_digest = hashlib.sha256()
        self.full_digest = hashlib.sha256()

    def read(self, size: int) -> bytes:
        if size < 0 or size > self.remaining:
            raise NearIndexError("truncated or oversized near-index field")
        data = self.handle.read(size)
        if len(data) != size:
            raise NearIndexError("truncated near-index cache")
        self.remaining -= size
        self.payload_digest.update(data)
        self.full_digest.update(data)
        return data

    def string(self) -> str:
        size = _U32.unpack(self.read(_U32.size))[0]
        if size > _MAX_STRING_BYTES:
            raise NearIndexError("near-index string exceeds safety limit")
        return self.read(size).decode("utf-8", errors="strict")

    def finish(self) -> str:
        if self.remaining:
            raise NearIndexError("unparsed near-index payload")
        expected = self.handle.read(_DIGEST_SIZE)
        if len(expected) != _DIGEST_SIZE:
            raise NearIndexError("missing near-index checksum")
        self.full_digest.update(expected)
        if self.handle.read(1):
            raise NearIndexError("trailing data after near-index checksum")
        if self.payload_digest.digest() != expected:
            raise NearIndexError("near-index checksum mismatch")
        return self.full_digest.hexdigest()


class ReusableNearPairIndex:
    """Exact reusable index for char-n-gram Jaccard candidate generation."""

    def __init__(
        self,
        rows: Sequence[_IndexedRow],
        vocabulary: Sequence[str],
        threshold: float,
        n_chars: int,
        source_sha256: str,
        *,
        cache_sha256: str = "",
        reused: bool = False,
        workers: int = 1,
    ) -> None:
        if not 0 < threshold <= 1:
            raise NearIndexError("threshold must be in (0, 1]")
        if n_chars <= 0:
            raise NearIndexError("n_chars must be positive")
        self.rows = list(rows)
        self.vocabulary = list(vocabulary)
        self.threshold = float(threshold)
        self.n_chars = int(n_chars)
        self.source_sha256 = source_sha256
        self.cache_sha256 = cache_sha256
        self.reused = reused
        self.workers = workers
        self._token_ids = {token: i for i, token in enumerate(self.vocabulary)}
        self._postings: dict[int, list[int]] = {}
        for i, row in enumerate(self.rows):
            for token in self._prefix(row.ordered, len(row.ordered)):
                self._postings.setdefault(token, []).append(i)

    @staticmethod
    def _keep(size: int, threshold: float) -> int:
        return size - math.ceil(threshold * size - 1e-12) + 1

    def _prefix(self, ordered: Sequence[int], full_size: int) -> tuple[int, ...]:
        return tuple(ordered[: self._keep(full_size, self.threshold)])

    @classmethod
    def build(
        cls,
        rows: Sequence[Any],
        threshold: float,
        n_chars: int,
        *,
        workers: int = 1,
        source_sha256: str | None = None,
    ) -> "ReusableNearPairIndex":
        if workers < 1:
            raise NearIndexError("workers must be positive")
        ordered_rows = sorted(
            rows,
            key=lambda row: (
                getattr(row, "pool", ""),
                row.row_id,
                row.norm_hash,
            ),
        )
        source = source_sha256 or _source_fingerprint(ordered_rows, threshold, n_chars)
        if workers == 1:
            computed = [_row_shingles(row, n_chars) for row in ordered_rows]
        else:
            methods = multiprocessing.get_all_start_methods()
            context = multiprocessing.get_context(
                "fork" if "fork" in methods else "spawn"
            )
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=context
            ) as executor:
                computed = list(
                    executor.map(
                        _row_shingles, ordered_rows, repeat(n_chars), chunksize=64
                    )
                )
        vocabulary = sorted(
            {token for _, _, _, tokens in computed for token in tokens},
            key=_token_order,
        )
        token_ids = {token: i for i, token in enumerate(vocabulary)}
        indexed = []
        for row, (pool, row_id, norm_hash, tokens) in zip(ordered_rows, computed):
            ids = tuple(sorted(token_ids[token] for token in set(tokens)))
            indexed.append(_IndexedRow(pool, row_id, norm_hash, frozenset(ids), ids))
        return cls(
            indexed,
            vocabulary,
            threshold,
            n_chars,
            source,
            workers=workers,
        )

    def query(self, right: Sequence[Any]) -> list[tuple[str, str, float]]:
        """Return ``(indexed_row_id, right_row_id, rounded_jaccard)`` pairs."""
        out: list[tuple[str, str, float]] = []
        for row in right:
            tokens = _shingles(row.norm, self.n_chars)
            if not tokens:
                continue
            known = {
                self._token_ids[token] for token in tokens if token in self._token_ids
            }
            ordered = sorted(known)
            candidates: set[int] = set()
            # Unknown right-only tokens cannot match the index. Removing them
            # can only enlarge the prefix candidate set, never lose a true hit.
            for token in self._prefix(ordered, len(tokens)):
                candidates.update(self._postings.get(token, ()))
            for i in sorted(candidates):
                left = self.rows[i]
                if left.norm_hash == row.norm_hash:
                    continue
                small, big = sorted((len(left.tokens), len(tokens)))
                if small < self.threshold * big - 1e-12:
                    continue
                intersection = len(left.tokens & known)
                union = len(left.tokens) + len(tokens) - intersection
                if union and intersection / union >= self.threshold:
                    out.append(
                        (left.row_id, row.row_id, round(intersection / union, 4))
                    )
        return sorted(out)

    def metadata(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "source_sha256": self.source_sha256,
            "cache_sha256": self.cache_sha256,
            "reused": self.reused,
            "workers": self.workers,
            "row_count": len(self.rows),
            "token_count": len(self.vocabulary),
            "threshold": self.threshold,
            "shingle_chars": self.n_chars,
        }

    def _serialize(self) -> bytes:
        header = _HEADER.pack(
            _MAGIC,
            FORMAT_VERSION,
            self.threshold,
            self.n_chars,
            len(self.vocabulary),
            len(self.rows),
            bytes.fromhex(self.source_sha256),
        )
        parts = [header]
        for token in self.vocabulary:
            parts.append(_pack_string(token))
        for row in self.rows:
            parts.append(_pack_string(row.pool))
            parts.append(_pack_string(row.row_id))
            parts.append(bytes.fromhex(row.norm_hash))
            parts.append(_U32.pack(len(row.ordered)))
            parts.append(_pack_ids(row.ordered))
        payload = b"".join(parts)
        return payload + hashlib.sha256(payload).digest()

    def save(self, path: str | Path) -> str:
        """Atomically write the cache and return its full-file SHA-256."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = self._serialize()
        digest = hashlib.sha256(data).hexdigest()
        temporary_name = ""
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=destination.parent,
                prefix=destination.name + ".",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_name = handle.name
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, destination)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)
        self.cache_sha256 = digest
        return digest

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_source: str,
        threshold: float,
        n_chars: int,
    ) -> "ReusableNearPairIndex":
        source = Path(path)
        file_size = source.stat().st_size
        if file_size < _HEADER.size + _DIGEST_SIZE:
            raise NearIndexError("near-index cache is too short")
        with source.open("rb") as handle:
            reader = _PayloadReader(handle, file_size - _DIGEST_SIZE)
            (
                magic,
                version,
                cached_threshold,
                cached_n,
                token_count,
                row_count,
                source_raw,
            ) = _HEADER.unpack(reader.read(_HEADER.size))
            if magic != _MAGIC:
                raise NearIndexError("unsupported near-index format")
            if version != FORMAT_VERSION:
                raise _SourceMismatch("near-index format version changed")
            if (
                cached_threshold != threshold
                or cached_n != n_chars
                or source_raw.hex() != expected_source
            ):
                raise _SourceMismatch("near-index source or parameters differ")
            payload_remaining = file_size - _DIGEST_SIZE - _HEADER.size
            if token_count > payload_remaining // _U32.size:
                raise NearIndexError("implausible near-index token count")
            if row_count > payload_remaining // 40:
                raise NearIndexError("implausible near-index row count")
            vocabulary = [reader.string() for _ in range(token_count)]
            if len(set(vocabulary)) != len(vocabulary):
                raise NearIndexError("duplicate token in near-index vocabulary")
            vocabulary_is_canonical = vocabulary == sorted(vocabulary, key=_token_order)
            rows = []
            for _ in range(row_count):
                pool = reader.string()
                row_id = reader.string()
                norm_hash = reader.read(_DIGEST_SIZE).hex()
                count = _U32.unpack(reader.read(_U32.size))[0]
                if count > reader.remaining // 4:
                    raise NearIndexError("implausible row token count")
                ordered = _unpack_ids(reader.read(count * 4))
                if any(token >= token_count for token in ordered):
                    raise NearIndexError("row token ID outside vocabulary")
                if tuple(sorted(set(ordered))) != ordered:
                    raise NearIndexError("row token IDs are not sorted and unique")
                rows.append(
                    _IndexedRow(pool, row_id, norm_hash, frozenset(ordered), ordered)
                )
            cache_digest = reader.finish()
        if not vocabulary_is_canonical:
            # A valid file with a different token order is stale, not corrupt.
            raise _SourceMismatch("near-index token order changed")
        if _source_fingerprint(rows, threshold, n_chars) != expected_source:
            raise NearIndexError("near-index source fingerprint mismatch")
        return cls(
            rows,
            vocabulary,
            threshold,
            n_chars,
            expected_source,
            cache_sha256=cache_digest,
            reused=True,
        )

    @classmethod
    def load_or_build(
        cls,
        path: str | Path,
        rows: Sequence[Any],
        threshold: float,
        n_chars: int,
        *,
        workers: int = 1,
    ) -> "ReusableNearPairIndex":
        destination = Path(path)
        ordered_rows = sorted(
            rows,
            key=lambda row: (
                getattr(row, "pool", ""),
                row.row_id,
                row.norm_hash,
            ),
        )
        source = _source_fingerprint(ordered_rows, threshold, n_chars)
        if destination.exists():
            try:
                return cls.load(
                    destination,
                    expected_source=source,
                    threshold=threshold,
                    n_chars=n_chars,
                )
            except _SourceMismatch:
                pass  # A different valid source is rebuilt, never trusted.
        index = cls.build(
            ordered_rows,
            threshold,
            n_chars,
            workers=workers,
            source_sha256=source,
        )
        index.save(destination)
        return index
