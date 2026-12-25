"""Verified Parquet/Zstd snapshots for immutable TypedQuestion JSONL.

The original JSONL bytes remain authoritative.  Each Parquet row stores its
exact source line plus canonical-row identity, so materialization is byte-exact
and diffs can compare parsed JSON without confusing formatting with data changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

SCHEMA = "krino.typed_question_snapshot/v1"
PARQUET_SCHEMA = "krino.typed_question_parquet/v1"
MANIFEST_NAME = "manifest.json"
PARQUET_NAME = "rows.parquet"
REQUIRED_FIELDS = ("id", "state", "question", "label", "source", "split")
QUESTION_TYPES = frozenset({"noul", "choice", "score"})
HEX64 = frozenset("0123456789abcdef")


class SnapshotError(ValueError):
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


def _pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SnapshotError("Parquet snapshots require pyarrow; install krino[data]") from exc
    return pa, pq


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise SnapshotError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise SnapshotError(f"non-finite JSON number {value!r}")


def parse_json(data: str | bytes) -> Any:
    try:
        return json.loads(
            data,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"invalid JSON: {exc}") from exc


def _validate_row(row: Any, context: str) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise SnapshotError(f"{context}: row must be a JSON object")
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise SnapshotError(f"{context}: missing TypedQuestion fields {missing}")
    for field in ("id", "source", "split"):
        if not isinstance(row[field], str) or not row[field]:
            raise SnapshotError(f"{context}: {field} must be a non-empty string")
    if not isinstance(row["state"], str):
        raise SnapshotError(f"{context}: state must be a string")
    question = row["question"]
    if not isinstance(question, dict) or question.get("type") not in QUESTION_TYPES:
        raise SnapshotError(f"{context}: question.type must be noul, choice, or score")
    label = row["label"]
    question_type = question["type"]
    if question_type == "noul" and type(label) is not bool:
        raise SnapshotError(f"{context}: noul label must be a JSON boolean")
    if question_type == "choice" and not isinstance(label, str):
        raise SnapshotError(f"{context}: choice label must be a JSON string")
    if question_type == "score" and (
        type(label) not in (int, float)
        or (type(label) is float and not math.isfinite(label))
    ):
        raise SnapshotError(f"{context}: score label must be a finite JSON number")
    try:
        canonical_json(row)
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{context}: row is not canonicalizable JSON: {exc}") from exc
    return row


def _read_source_line(raw_line: bytes, context: str) -> tuple[dict[str, Any], str]:
    if not raw_line.endswith(b"\n"):
        raise SnapshotError(f"{context}: every JSONL row must end with a newline")
    if not raw_line.strip():
        raise SnapshotError(f"{context}: blank JSONL lines are not allowed")
    row = _validate_row(parse_json(raw_line), context)
    return row, canonical_json(row)


def _parquet_schema(pa: Any, dataset_version: str, source_sha256: str) -> Any:
    fields = [
        pa.field("row_index", pa.int64(), nullable=False),
        pa.field("id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("question_type", pa.string(), nullable=False),
        pa.field("row_sha256", pa.string(), nullable=False),
        pa.field("source_line", pa.binary(), nullable=False),
    ]
    return pa.schema(fields).with_metadata(
        {
            b"krino_schema": PARQUET_SCHEMA.encode(),
            b"dataset_version": dataset_version.encode(),
            b"source_sha256": source_sha256.encode(),
        }
    )


def _file_spec(path: Path, name: str) -> dict[str, Any]:
    return {"path": name, "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _seal_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


def export_snapshot(
    source_jsonl: str | Path,
    out_dir: str | Path,
    *,
    dataset_version: str,
    expected_source_sha256: str | None = None,
    batch_rows: int = 1024,
) -> dict[str, Any]:
    """Create a new verified snapshot; never overwrite an existing directory."""
    if not dataset_version or not isinstance(dataset_version, str):
        raise SnapshotError("dataset_version must be a non-empty string")
    if type(batch_rows) is not int or batch_rows < 1:
        raise SnapshotError("batch_rows must be a positive integer")
    source = Path(source_jsonl)
    out = Path(out_dir)
    source_hash = sha256_file(source)
    if expected_source_sha256 is not None and expected_source_sha256 != source_hash:
        raise SnapshotError(
            f"source SHA-256 mismatch: expected {expected_source_sha256}, got {source_hash}"
        )
    pa, pq = _pyarrow()
    schema = _parquet_schema(pa, dataset_version, source_hash)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    try:
        content_hash = hashlib.sha256()
        rows = 0
        ids = set()
        batch = []
        parquet_path = out / PARQUET_NAME
        with source.open("rb") as handle, pq.ParquetWriter(
            parquet_path, schema, compression="zstd", compression_level=3
        ) as writer:
            for line_number, raw_line in enumerate(handle, start=1):
                row, canonical = _read_source_line(raw_line, f"{source.name}:{line_number}")
                row_id = row["id"]
                if row_id in ids:
                    raise SnapshotError(f"{source.name}:{line_number}: duplicate id {row_id!r}")
                ids.add(row_id)
                canonical_bytes = canonical.encode("utf-8")
                content_hash.update(canonical_bytes + b"\n")
                batch.append(
                    {
                        "row_index": rows,
                        "id": row_id,
                        "source": row["source"],
                        "split": row["split"],
                        "question_type": row["question"]["type"],
                        "row_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
                        "source_line": raw_line,
                    }
                )
                rows += 1
                if len(batch) >= batch_rows:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch.clear()
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        if rows == 0:
            raise SnapshotError("refusing to export an empty TypedQuestion JSONL")
        manifest = _seal_manifest(
            {
                "schema": SCHEMA,
                "dataset_version": dataset_version,
                "source_jsonl": _file_spec(source, source.name),
                "parquet": {
                    **_file_spec(parquet_path, PARQUET_NAME),
                    "compression": "ZSTD",
                },
                "rows": rows,
                "content_sha256": content_hash.hexdigest(),
                "canonical_row_hash": "sha256(sorted-key compact UTF-8 JSON)",
                "content_hash_scope": "canonical JSON row plus newline, in source order",
                "materialization": "exact original JSONL bytes from source_line",
            }
        )
        manifest_path = out / MANIFEST_NAME
        with manifest_path.open("x", encoding="utf-8") as handle:
            handle.write(canonical_json(manifest) + "\n")
        _, report = _verify_snapshot(out, source)
        return {**manifest, "verification": report}
    except Exception:
        # This directory was created by this call and had no pre-existing content.
        for path in sorted(out.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        out.rmdir()
        raise


def _load_manifest(snapshot_dir: Path) -> dict[str, Any]:
    manifest = parse_json((snapshot_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise SnapshotError(f"unsupported snapshot schema in {snapshot_dir}")
    recorded = manifest.get("manifest_sha256")
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if not isinstance(recorded, str) or recorded != sha256_json(body):
        raise SnapshotError("snapshot manifest_sha256 mismatch")
    if not isinstance(manifest.get("dataset_version"), str) or not manifest["dataset_version"]:
        raise SnapshotError("snapshot dataset_version must be a non-empty string")
    if type(manifest.get("rows")) is not int or manifest["rows"] < 1:
        raise SnapshotError("snapshot rows must be a positive integer")
    for field in ("content_sha256",):
        value = manifest.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in HEX64 for c in value):
            raise SnapshotError(f"snapshot {field} must be lowercase SHA-256")
    for field, name in (("source_jsonl", None), ("parquet", PARQUET_NAME)):
        spec = manifest.get(field)
        if not isinstance(spec, dict):
            raise SnapshotError(f"snapshot missing {field}")
        digest = spec.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in HEX64 for c in digest):
            raise SnapshotError(f"snapshot {field}.sha256 must be lowercase SHA-256")
        if type(spec.get("bytes")) is not int or spec["bytes"] < 0:
            raise SnapshotError(f"snapshot {field}.bytes must be a non-negative integer")
        if name is not None and spec.get("path") != name:
            raise SnapshotError(f"snapshot parquet path must be {name}")
    if manifest["parquet"].get("compression") != "ZSTD":
        raise SnapshotError("snapshot parquet compression must be ZSTD")
    return manifest


def _check_file(spec: Mapping[str, Any], path: Path) -> None:
    if not path.is_file():
        raise SnapshotError(f"snapshot file missing: {path.name}")
    if path.stat().st_size != spec["bytes"]:
        raise SnapshotError(f"snapshot file size mismatch: {path.name}")
    actual = sha256_file(path)
    if actual != spec["sha256"]:
        raise SnapshotError(
            f"snapshot file SHA-256 mismatch for {path.name}: expected {spec['sha256']}, got {actual}"
        )


def _verify_source(source: Path, manifest: Mapping[str, Any]) -> None:
    spec = manifest["source_jsonl"]
    _check_file(spec, source)
    content_hash = hashlib.sha256()
    rows = 0
    ids = set()
    with source.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            row, canonical = _read_source_line(raw_line, f"{source.name}:{line_number}")
            if row["id"] in ids:
                raise SnapshotError(f"{source.name}:{line_number}: duplicate id {row['id']!r}")
            ids.add(row["id"])
            content_hash.update(canonical.encode("utf-8") + b"\n")
            rows += 1
    if rows != manifest["rows"] or content_hash.hexdigest() != manifest["content_sha256"]:
        raise SnapshotError("source JSONL canonical row content differs from snapshot manifest")


def _verify_snapshot(
    snapshot_dir: str | Path, source_jsonl: str | Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(snapshot_dir)
    manifest = _load_manifest(root)
    pa, pq = _pyarrow()
    parquet_path = root / PARQUET_NAME
    _check_file(manifest["parquet"], parquet_path)
    parquet = pq.ParquetFile(parquet_path)
    metadata = parquet.metadata
    if metadata.num_rows != manifest["rows"]:
        raise SnapshotError("Parquet row count differs from snapshot manifest")
    file_metadata = parquet.schema_arrow.metadata or {}
    expected_metadata = {
        b"krino_schema": PARQUET_SCHEMA.encode(),
        b"dataset_version": manifest["dataset_version"].encode(),
        b"source_sha256": manifest["source_jsonl"]["sha256"].encode(),
    }
    for key, value in expected_metadata.items():
        if file_metadata.get(key) != value:
            raise SnapshotError(f"Parquet metadata mismatch for {key.decode()}")
    expected_schema = _parquet_schema(
        pa, manifest["dataset_version"], manifest["source_jsonl"]["sha256"]
    )
    if not parquet.schema_arrow.equals(expected_schema, check_metadata=False):
        raise SnapshotError("Parquet schema types or nullability differ from the required schema")
    for group_index in range(metadata.num_row_groups):
        group = metadata.row_group(group_index)
        for column_index in range(group.num_columns):
            if group.column(column_index).compression != "ZSTD":
                raise SnapshotError("every Parquet column must use Zstd compression")
    content_hash = hashlib.sha256()
    source_hash = hashlib.sha256()
    rows = 0
    ids = set()
    for batch in parquet.iter_batches(batch_size=1024):
        for record in batch.to_pylist():
            context = f"{PARQUET_NAME}:row {rows}"
            if type(record["row_index"]) is not int or record["row_index"] != rows:
                raise SnapshotError(f"{context}: non-contiguous row_index")
            raw_line = bytes(record["source_line"])
            row, canonical = _read_source_line(raw_line, context)
            canonical_bytes = canonical.encode("utf-8")
            row_hash = hashlib.sha256(canonical_bytes).hexdigest()
            expected = {
                "id": row["id"],
                "source": row["source"],
                "split": row["split"],
                "question_type": row["question"]["type"],
                "row_sha256": row_hash,
            }
            for field, value in expected.items():
                if record[field] != value:
                    raise SnapshotError(f"{context}: Parquet {field} differs from source_line")
            if row["id"] in ids:
                raise SnapshotError(f"{context}: duplicate id {row['id']!r}")
            ids.add(row["id"])
            content_hash.update(canonical_bytes + b"\n")
            source_hash.update(raw_line)
            rows += 1
    if rows != manifest["rows"]:
        raise SnapshotError("decoded Parquet row count differs from snapshot manifest")
    if content_hash.hexdigest() != manifest["content_sha256"]:
        raise SnapshotError("decoded Parquet canonical content hash mismatch")
    if source_hash.hexdigest() != manifest["source_jsonl"]["sha256"]:
        raise SnapshotError("decoded Parquet original JSONL hash mismatch")
    if source_jsonl is not None:
        _verify_source(Path(source_jsonl), manifest)
    report = {
        "status": "verified",
        "schema": SCHEMA,
        "dataset_version": manifest["dataset_version"],
        "rows": rows,
        "parquet_sha256": manifest["parquet"]["sha256"],
        "source_sha256": manifest["source_jsonl"]["sha256"],
        "content_sha256": manifest["content_sha256"],
        "compression": "ZSTD",
        "source_jsonl_checked": source_jsonl is not None,
        "byte_exact_materialization_verified": True,
    }
    return manifest, report


def verify_snapshot(
    snapshot_dir: str | Path, source_jsonl: str | Path | None = None
) -> dict[str, Any]:
    return _verify_snapshot(snapshot_dir, source_jsonl)[1]


def iter_snapshot_rows(snapshot_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Verify the complete snapshot, then yield rows in immutable source order."""
    root = Path(snapshot_dir)
    _verify_snapshot(root)
    _, pq = _pyarrow()
    parquet = pq.ParquetFile(root / PARQUET_NAME)
    for batch in parquet.iter_batches(columns=["source_line"], batch_size=1024):
        for record in batch.to_pylist():
            row, _ = _read_source_line(bytes(record["source_line"]), PARQUET_NAME)
            yield row


def materialize_snapshot(
    snapshot_dir: str | Path,
    out_jsonl: str | Path,
    *,
    source_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Verify first, then atomically materialize the exact original JSONL bytes."""
    root = Path(snapshot_dir)
    manifest, verification = _verify_snapshot(root, source_jsonl)
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    if temporary.exists():
        raise FileExistsError(temporary)
    _, pq = _pyarrow()
    digest = hashlib.sha256()
    rows = 0
    try:
        with temporary.open("xb") as handle:
            parquet = pq.ParquetFile(root / PARQUET_NAME)
            for batch in parquet.iter_batches(columns=["source_line"], batch_size=1024):
                for record in batch.to_pylist():
                    raw_line = bytes(record["source_line"])
                    handle.write(raw_line)
                    digest.update(raw_line)
                    rows += 1
            handle.flush()
            os.fsync(handle.fileno())
        if rows != manifest["rows"] or digest.hexdigest() != manifest["source_jsonl"]["sha256"]:
            raise SnapshotError("materialized JSONL failed source byte verification")
        os.link(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        **verification,
        "materialized": True,
        "output_sha256": digest.hexdigest(),
        "output_bytes": out.stat().st_size,
        "rows": rows,
    }


def _snapshot_rows(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest, _ = _verify_snapshot(root)
    _, pq = _pyarrow()
    rows = []
    parquet = pq.ParquetFile(root / PARQUET_NAME)
    for batch in parquet.iter_batches(columns=["source_line"], batch_size=1024):
        for record in batch.to_pylist():
            row, _ = _read_source_line(bytes(record["source_line"]), PARQUET_NAME)
            rows.append(row)
    return manifest, rows


def _json_equal(left: Any, right: Any) -> bool:
    return canonical_json(left) == canonical_json(right)


def diff_snapshots(left_dir: str | Path, right_dir: str | Path) -> dict[str, Any]:
    """Return an exact ID-, order-, field-, and split-aware snapshot diff."""
    left_manifest, left_rows = _snapshot_rows(Path(left_dir))
    right_manifest, right_rows = _snapshot_rows(Path(right_dir))
    left_by_id = {row["id"]: row for row in left_rows}
    right_by_id = {row["id"]: row for row in right_rows}
    left_ids = [row["id"] for row in left_rows]
    right_ids = [row["id"] for row in right_rows]
    added = sorted(set(right_by_id) - set(left_by_id))
    removed = sorted(set(left_by_id) - set(right_by_id))
    changed = []
    split_changes = []
    unchanged = 0
    for row_id in sorted(set(left_by_id) & set(right_by_id)):
        left = left_by_id[row_id]
        right = right_by_id[row_id]
        if _json_equal(left, right):
            unchanged += 1
            continue
        fields = []
        for field in sorted(set(left) | set(right)):
            if field in left and field in right and _json_equal(left[field], right[field]):
                continue
            fields.append(
                {
                    "field": field,
                    "left_present": field in left,
                    "right_present": field in right,
                    "left": left.get(field),
                    "right": right.get(field),
                }
            )
        changed.append({"id": row_id, "fields": fields})
        if left["split"] != right["split"]:
            split_changes.append({"id": row_id, "left": left["split"], "right": right["split"]})
    common = set(left_by_id) & set(right_by_id)
    left_common = [row_id for row_id in left_ids if row_id in common]
    right_common = [row_id for row_id in right_ids if row_id in common]
    left_positions = {row_id: index for index, row_id in enumerate(left_common)}
    right_positions = {row_id: index for index, row_id in enumerate(right_common)}
    reordered = sorted(
        row_id for row_id in common if left_positions[row_id] != right_positions[row_id]
    )
    return {
        "schema": "krino.typed_question_snapshot_diff/v1",
        "left": {
            "dataset_version": left_manifest["dataset_version"],
            "rows": len(left_rows),
            "source_sha256": left_manifest["source_jsonl"]["sha256"],
            "content_sha256": left_manifest["content_sha256"],
        },
        "right": {
            "dataset_version": right_manifest["dataset_version"],
            "rows": len(right_rows),
            "source_sha256": right_manifest["source_jsonl"]["sha256"],
            "content_sha256": right_manifest["content_sha256"],
        },
        "added_ids": added,
        "removed_ids": removed,
        "changed": changed,
        "split_changes": split_changes,
        "reordered_ids": reordered,
        "unchanged_rows": unchanged,
        "content_identical": (
            left_manifest["content_sha256"] == right_manifest["content_sha256"]
        ),
        "source_bytes_identical": (
            left_manifest["source_jsonl"]["sha256"] == right_manifest["source_jsonl"]["sha256"]
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--input", required=True, type=Path)
    export.add_argument("--out", required=True, type=Path)
    export.add_argument("--dataset-version", required=True)
    export.add_argument("--source-sha256")
    verify = sub.add_parser("verify")
    verify.add_argument("--snapshot", required=True, type=Path)
    verify.add_argument("--source-jsonl", type=Path)
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--snapshot", required=True, type=Path)
    materialize.add_argument("--out", required=True, type=Path)
    materialize.add_argument("--source-jsonl", type=Path)
    diff = sub.add_parser("diff")
    diff.add_argument("--left", required=True, type=Path)
    diff.add_argument("--right", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            result = export_snapshot(
                args.input,
                args.out,
                dataset_version=args.dataset_version,
                expected_source_sha256=args.source_sha256,
            )
        elif args.command == "verify":
            result = verify_snapshot(args.snapshot, args.source_jsonl)
        elif args.command == "materialize":
            result = materialize_snapshot(args.snapshot, args.out, source_jsonl=args.source_jsonl)
        else:
            result = diff_snapshots(args.left, args.right)
    except (SnapshotError, FileExistsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
