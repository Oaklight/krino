from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from data import snapshots


def _rows() -> list[dict]:
    return [
        {
            "id": "choice-1",
            "state": "Unicode state: café 雪",
            "question": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "Alpha", "b": "Beta"},
            },
            "label": "a",
            "source": "fixture",
            "split": "train",
            "group": "group-1",
            "teacher_probs": {"jev": {"a": 0.75, "b": 0.25}},
        },
        {
            "id": "noul-1",
            "state": "A second state",
            "question": {"type": "noul", "instructions": "True or false?"},
            "label": True,
            "source": "fixture",
            "split": "eval",
            "answerable": False,
            "reason": "out_of_scope",
        },
        {
            "id": "score-1",
            "state": "A third state",
            "question": {
                "type": "score",
                "instructions": "Score it",
                "criteria": ["low", "high"],
            },
            "label": 1.0,
            "source": "fixture",
            "split": "train",
        },
    ]


def _write_rows(path: Path, rows: list[dict], *, newline: bytes = b"\n") -> bytes:
    payload = b"".join(
        json.dumps(row, ensure_ascii=False).encode("utf-8") + newline for row in rows
    )
    path.write_bytes(payload)
    return payload


def _export(source: Path, out: Path, rows: list[dict] | None = None) -> dict:
    if rows is not None:
        _write_rows(source, rows)
    return snapshots.export_snapshot(source, out, dataset_version="V3.0.0-test", batch_rows=2)


def _check_parquet_schema_mutations_rejected(tmp_path: Path):
    tmp_path.mkdir(parents=True)
    source = tmp_path / "schema-source.jsonl"
    out = tmp_path / "schema-snapshot"
    _export(source, out, _rows())
    parquet_path = out / "rows.parquet"
    manifest_path = out / "manifest.json"
    original_parquet = parquet_path.read_bytes()
    original_manifest = manifest_path.read_bytes()
    table = pq.read_table(parquet_path)
    manifest = json.loads(original_manifest)
    expected = snapshots._parquet_schema(
        pa, manifest["dataset_version"], manifest["source_jsonl"]["sha256"]
    )

    mutations = [(field.name, pa.float64(), field.nullable) for field in expected]
    mutations.append(("row_index", pa.bool_(), False))
    mutations.extend((field.name, field.type, True) for field in expected)
    for field_name, wrong_type, nullable in mutations:
        records = table.to_pylist()
        for row_index, record in enumerate(records):
            if wrong_type == pa.float64():
                record[field_name] = float(row_index)
            elif wrong_type == pa.bool_():
                record[field_name] = bool(row_index % 2)
        fields = [
            pa.field(field.name, wrong_type if field.name == field_name else field.type, nullable)
            if field.name == field_name
            else field
            for field in expected
        ]
        wrong_schema = pa.schema(fields, metadata=table.schema.metadata)
        pq.write_table(
            pa.Table.from_pylist(records, schema=wrong_schema),
            parquet_path,
            compression="zstd",
        )
        changed_manifest = json.loads(original_manifest)
        changed_manifest["parquet"].update(
            snapshots._file_spec(parquet_path, snapshots.PARQUET_NAME)
        )
        snapshots._seal_manifest(changed_manifest)
        manifest_path.write_text(snapshots.canonical_json(changed_manifest) + "\n")
        try:
            snapshots.verify_snapshot(out)
        except snapshots.SnapshotError as exc:
            assert "schema types or nullability" in str(exc)
        else:
            pytest.fail(f"accepted Parquet {field_name} type={wrong_type} nullable={nullable}")
        parquet_path.write_bytes(original_parquet)
        manifest_path.write_bytes(original_manifest)


def test_export_verify_and_byte_exact_materialize(tmp_path: Path):
    source = tmp_path / "rows.jsonl"
    rows = _rows()
    original = _write_rows(source, rows[:1])
    with source.open("ab") as handle:
        handle.write(json.dumps(rows[1], ensure_ascii=False).encode() + b"\r\n")
        handle.write(json.dumps(rows[2], ensure_ascii=False).encode() + b"\n")
    original = source.read_bytes()
    out = tmp_path / "snapshot"

    manifest = _export(source, out)
    assert manifest["rows"] == 3
    assert manifest["source_jsonl"]["sha256"] == hashlib.sha256(original).hexdigest()
    assert manifest["content_sha256"] != manifest["source_jsonl"]["sha256"]
    assert manifest["verification"]["status"] == "verified"
    assert str(tmp_path) not in json.dumps(manifest)
    parquet = pq.ParquetFile(out / "rows.parquet")
    assert parquet.metadata.num_rows == 3
    assert parquet.schema_arrow.metadata[b"krino_schema"] == snapshots.PARQUET_SCHEMA.encode()
    for group_index in range(parquet.metadata.num_row_groups):
        group = parquet.metadata.row_group(group_index)
        assert all(
            group.column(column).compression == "ZSTD"
            for column in range(group.num_columns)
        )

    report = snapshots.verify_snapshot(out, source)
    assert report["source_jsonl_checked"] is True
    assert list(snapshots.iter_snapshot_rows(out)) == rows
    materialized = tmp_path / "materialized.jsonl"
    result = snapshots.materialize_snapshot(out, materialized, source_jsonl=source)
    assert materialized.read_bytes() == original
    assert result["output_sha256"] == hashlib.sha256(original).hexdigest()
    with pytest.raises(FileExistsError):
        snapshots.materialize_snapshot(out, materialized)
    with pytest.raises(FileExistsError):
        _export(source, out)


def test_expected_source_hash_is_enforced_before_export(tmp_path: Path):
    source = tmp_path / "rows.jsonl"
    _write_rows(source, _rows())
    out = tmp_path / "snapshot"
    with pytest.raises(snapshots.SnapshotError, match="source SHA-256 mismatch"):
        snapshots.export_snapshot(
            source, out, dataset_version="V3.0.0-test", expected_source_sha256="0" * 64
        )
    assert not out.exists()
    for invalid_batch_rows in (True, 1.0, "2"):
        with pytest.raises(snapshots.SnapshotError, match="positive integer"):
            snapshots.export_snapshot(
                source, out, dataset_version="V3.0.0-test", batch_rows=invalid_batch_rows
            )
        assert not out.exists()


def test_verify_rejects_parquet_and_source_tampering(tmp_path: Path):
    source = tmp_path / "rows.jsonl"
    _write_rows(source, _rows())
    out = tmp_path / "snapshot"
    _export(source, out)
    parquet_path = out / "rows.parquet"
    original = parquet_path.read_bytes()
    parquet_path.write_bytes(original + b"tamper")
    with pytest.raises(snapshots.SnapshotError, match="size mismatch"):
        snapshots.verify_snapshot(out)
    parquet_path.write_bytes(original)

    changed = _rows()
    changed[0]["label"] = "b"
    _write_rows(source, changed)
    with pytest.raises(snapshots.SnapshotError, match="source_jsonl.sha256|file SHA-256 mismatch"):
        snapshots.verify_snapshot(out, source)


def test_verify_rechecks_rows_even_if_file_hash_is_updated(tmp_path: Path):
    source = tmp_path / "rows.jsonl"
    _write_rows(source, _rows())
    out = tmp_path / "snapshot"
    _export(source, out)
    parquet_path = out / "rows.parquet"
    parquet = pq.ParquetFile(parquet_path)
    table = parquet.read()
    records = table.to_pylist()
    changed = json.loads(records[0]["source_line"])
    changed["split"] = "eval"
    records[0]["source_line"] = json.dumps(changed).encode() + b"\n"
    tampered = pa.Table.from_pylist(records, schema=table.schema)
    pq.write_table(tampered, parquet_path, compression="zstd")
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["parquet"].update(snapshots._file_spec(parquet_path, "rows.parquet"))
    snapshots._seal_manifest(manifest)
    manifest_path.write_text(snapshots.canonical_json(manifest) + "\n")
    with pytest.raises(snapshots.SnapshotError, match="Parquet split differs"):
        snapshots.verify_snapshot(out)

    _check_parquet_schema_mutations_rejected(tmp_path / "schema-mutations")


def test_diff_distinguishes_content_format_order_and_split_changes(tmp_path: Path):
    left_rows = _rows()
    left_source = tmp_path / "left.jsonl"
    _write_rows(left_source, left_rows)
    left = tmp_path / "left"
    _export(left_source, left)

    right_rows = [dict(left_rows[1]), dict(left_rows[0]), dict(left_rows[2])]
    right_rows[0].pop("reason")
    right_rows[1]["split"] = "eval"
    right_rows[1]["label"] = "b"
    right_rows[2]["id"] = "score-2"
    right_source = tmp_path / "right.jsonl"
    _write_rows(right_source, right_rows)
    right = tmp_path / "right"
    snapshots.export_snapshot(right_source, right, dataset_version="V3.0.1-test")

    diff = snapshots.diff_snapshots(left, right)
    assert diff["added_ids"] == ["score-2"]
    assert diff["removed_ids"] == ["score-1"]
    assert diff["split_changes"] == [{"id": "choice-1", "left": "train", "right": "eval"}]
    assert set(diff["reordered_ids"]) == {"choice-1", "noul-1"}
    changed = {entry["id"]: entry["fields"] for entry in diff["changed"]}
    assert {field["field"] for field in changed["choice-1"]} == {"label", "split"}
    reason = next(field for field in changed["noul-1"] if field["field"] == "reason")
    assert reason["left_present"] is True
    assert reason["right_present"] is False
    assert reason["right"] is None
    assert diff["content_identical"] is False

    formatted_source = tmp_path / "formatted.jsonl"
    formatted_source.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
            for row in left_rows
        )
    )
    formatted = tmp_path / "formatted"
    snapshots.export_snapshot(formatted_source, formatted, dataset_version="V3.0.0-test")
    formatting_diff = snapshots.diff_snapshots(left, formatted)
    assert formatting_diff["content_identical"] is True
    assert formatting_diff["source_bytes_identical"] is False
    assert formatting_diff["changed"] == []
    assert formatting_diff["reordered_ids"] == []


def test_diff_preserves_exact_json_types_and_null_versus_absent(tmp_path: Path):
    left_rows = _rows()
    left_rows[0]["optional"] = None
    left_rows[2]["label"] = 1.0
    left_source = tmp_path / "left.jsonl"
    _write_rows(left_source, left_rows)
    left = tmp_path / "left"
    _export(left_source, left)

    right_rows = [dict(row) for row in left_rows]
    right_rows[0].pop("optional")
    right_rows[2]["label"] = 1
    right_source = tmp_path / "right.jsonl"
    _write_rows(right_source, right_rows)
    right = tmp_path / "right"
    _export(right_source, right)

    diff = snapshots.diff_snapshots(left, right)
    changed = {entry["id"]: entry["fields"] for entry in diff["changed"]}
    optional = changed["choice-1"][0]
    assert optional["field"] == "optional"
    assert optional["left_present"] is True
    assert optional["right_present"] is False
    assert optional["left"] is None and optional["right"] is None
    score = changed["score-1"][0]
    assert score["field"] == "label"
    assert type(score["left"]) is float
    assert type(score["right"]) is int
    assert diff["content_identical"] is False


def test_diff_reports_added_and_removed_ids(tmp_path: Path):
    rows = _rows()
    left_source = tmp_path / "left.jsonl"
    right_source = tmp_path / "right.jsonl"
    _write_rows(left_source, rows)
    _write_rows(right_source, rows[1:])
    left = tmp_path / "left"
    right = tmp_path / "right"
    _export(left_source, left)
    _export(right_source, right)
    diff = snapshots.diff_snapshots(left, right)
    assert diff["added_ids"] == []
    assert diff["removed_ids"] == ["choice-1"]


@pytest.mark.parametrize(
    "payload, message",
    [
        (b"\n", "blank JSONL"),
        (b'{"id": "x"}', "newline"),
        (b'{"id": "x", "id": "y"}\n', "duplicate JSON key"),
        (b'{"id": "x", "label": NaN}\n', "missing TypedQuestion|non-finite"),
    ],
)
def test_malformed_jsonl_is_rejected_without_leaving_snapshot(
    tmp_path: Path, payload: bytes, message: str
):
    source = tmp_path / "bad.jsonl"
    source.write_bytes(payload)
    out = tmp_path / "snapshot"
    with pytest.raises(snapshots.SnapshotError, match=message):
        snapshots.export_snapshot(source, out, dataset_version="V3.0.0-test")
    assert not out.exists()


def test_invalid_typed_labels_and_duplicate_ids_are_rejected(tmp_path: Path):
    rows = _rows()
    rows[0]["label"] = 1
    source = tmp_path / "bad.jsonl"
    _write_rows(source, rows)
    with pytest.raises(snapshots.SnapshotError, match="choice label"):
        _export(source, tmp_path / "bad-label")
    rows = _rows()
    rows[1]["id"] = rows[0]["id"]
    _write_rows(source, rows)
    with pytest.raises(snapshots.SnapshotError, match="duplicate id"):
        _export(source, tmp_path / "duplicate")


def test_cli_export_verify_materialize_and_diff(tmp_path: Path, capsys):
    source = tmp_path / "rows.jsonl"
    _write_rows(source, _rows())
    left = tmp_path / "left"
    right = tmp_path / "right"
    assert snapshots.main([
        "export", "--input", str(source), "--out", str(left), "--dataset-version", "V3.0.0-test"
    ]) == 0
    assert snapshots.main([
        "export", "--input", str(source), "--out", str(right), "--dataset-version", "V3.0.0-test"
    ]) == 0
    assert snapshots.main(["verify", "--snapshot", str(left), "--source-jsonl", str(source)]) == 0
    output = tmp_path / "out.jsonl"
    assert snapshots.main(["materialize", "--snapshot", str(left), "--out", str(output)]) == 0
    assert output.read_bytes() == source.read_bytes()
    assert snapshots.main(["diff", "--left", str(left), "--right", str(right)]) == 0
    assert '"content_identical": true' in capsys.readouterr().out
    assert snapshots.main(["verify", "--snapshot", str(tmp_path / "missing")]) == 2
