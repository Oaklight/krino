"""Fail-closed benchmark overlap gate: exact, LSH near-dup and cluster tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from data import benchmark_gate as gate
from data.benchmark_gate import (
    GATE_SCHEMA,
    MANIFEST_SCHEMA,
    GateError,
    canonical_json,
    confirm_candidate_pairs,
    exact_jaccard,
    exclude_benchmark_items,
    load_benchmark_index,
    load_verified_manifest,
    minhash_signature,
    near_dup_scan,
    normalise_state,
    run_overlap_gate,
    state_key,
    write_atomic,
    write_sha256_sidecar,
)
from data.benchmark_gate import build_corpus_index_from_path

ROOT = Path(__file__).resolve().parents[1]


def _row(
    item_id: str,
    state: str,
    *,
    label: object = True,
    question: dict | None = None,
    source: str = "fixture",
    group: str | None = "g0",
    split: str = "test",
) -> dict:
    return {
        "id": item_id,
        "state": state,
        "question": question
        or {
            "type": "noul",
            "instructions": "Is this true?",
            "criteria": {"true": "yes", "false": "no"},
        },
        "label": label,
        "source": source,
        "group": group,
        "split": split,
    }


def _write_benchmark(
    tmp_path: Path,
    rows: list[dict],
    *,
    name: str = "fixture_bench",
    extra_gate: dict | None = None,
) -> Path:
    artifact = tmp_path / "artifact.jsonl"
    artifact.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    artifact_sha = gate.sha256_file(artifact)
    ids = sorted(str(row["id"]) for row in rows)
    state_keys = sorted({state_key(row["state"]) for row in rows})
    groups = sorted(
        {f"{row.get('source', '')}\x00{row.get('group') or ''}" for row in rows if row.get("group")}
    )
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "name": name,
        "immutable": True,
        "artifact": {
            "path": artifact.name,
            "sha256": artifact_sha,
            "bytes": artifact.stat().st_size,
            "records": len(rows),
        },
        "gate": {
            "schema": GATE_SCHEMA,
            "policy": "hard-zero-cluster-exclusion",
            "fail_closed": True,
            "ids": ids,
            "state_keys": state_keys,
            "source_groups": groups,
            **(extra_gate or {}),
        },
    }
    manifest_path = tmp_path / "manifest.json"
    write_atomic(manifest_path, canonical_json(manifest).encode("utf-8"))
    write_sha256_sidecar(manifest_path)
    return manifest_path


def _gate(manifest: Path, corpus_rows: list[dict], tmp_path: Path, **kwargs):
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        "".join(json.dumps(row) + "\n" for row in corpus_rows), encoding="utf-8"
    )
    index, _, _ = build_corpus_index_from_path(corpus_path, workers=1)
    bench = load_benchmark_index(manifest)
    return run_overlap_gate(bench, index, **kwargs)


def test_normalisation_matches_235_rule() -> None:
    assert normalise_state("  A_B,\nC! ") == "a b c"
    assert state_key("A_B C") == state_key("a b c")


def test_exact_normalized_overlap_is_hard_zero_and_classified(tmp_path: Path) -> None:
    bench_rows = [
        _row("b-1", "A  plane is taking off", label=True),
        _row("b-2", "Same state", label=True),
        _row("b-3", "Question differs", label=False),
    ]
    manifest = _write_benchmark(tmp_path, bench_rows)
    corpus_rows = [
        _row("c-1", "a plane is taking off\n", label=True, split="train"),
        _row("c-2", "Same state", label=False, split="train"),
        _row(
            "c-3",
            "Question differs",
            label=True,
            question={"type": "choice", "instructions": "Pick", "criteria": ["a", "b"]},
            split="train",
        ),
    ]
    report = _gate(manifest, corpus_rows, tmp_path, near_dup=False)
    assert report["gate"]["passed"] is False
    assert report["gate"]["exact_zero"] is False
    assert report["counts"]["exact_state_matches"] == 3
    assert report["counts"]["exact_identical"] == 1
    assert report["counts"]["exact_label_conflicts"] == 1
    assert report["counts"]["exact_state_repeats"] == 1


def test_clean_population_passes_exact_gate(tmp_path: Path) -> None:
    manifest = _write_benchmark(tmp_path, [_row("b-1", "benchmark state")])
    report = _gate(
        manifest,
        [_row("c-1", "training state", source="other", group="g-other", split="train")],
        tmp_path,
        near_dup=False,
    )
    assert report["gate"]["passed"] is True
    assert report["counts"]["exact_state_matches"] == 0


def test_injected_near_duplicate_fails_gate_via_lsh_and_exact_confirmation(tmp_path: Path) -> None:
    base = "the quick brown fox jumps over the lazy dog and runs away quickly"
    variant = "the quick brown fox jumps over the lazy dog and walks away quickly"
    assert exact_jaccard(normalise_state(base), normalise_state(variant)) >= 0.7
    manifest = _write_benchmark(tmp_path, [_row("b-1", base)])
    report = _gate(
        manifest,
        [_row("c-1", variant, split="train")],
        tmp_path,
        near_dup=True,
        workers=1,
    )
    assert report["gate"]["passed"] is False
    assert report["gate"]["near_dup_zero"] is False
    assert report["near_duplicates"]["confirmed_pairs"] == 1
    assert report["near_duplicates"]["candidate_pairs"] >= 1
    assert report["near_duplicate_matches"][0]["exact_jaccard"] >= 0.7


def test_exact_confirmation_records_false_positive_candidates() -> None:
    left = "completely unrelated alpha beta gamma delta epsilon zeta"
    right = "another entirely different sentence with no shared long ngrams"
    sig_left = minhash_signature(left)
    sig_right = minhash_signature(right)
    # Simulate an LSH bucket collision that exact confirmation must reject.
    confirmed, false_positives, max_est = confirm_candidate_pairs(
        [("b", left, sig_left, "c", right, sig_right)],
        threshold=0.7,
    )
    assert confirmed == []
    assert len(false_positives) == 1
    assert false_positives[0]["exact_jaccard"] < 0.7


def test_near_dup_scan_is_deterministic_across_workers() -> None:
    b = {"b1": "the quick brown fox jumps over the lazy dog and runs away"}
    c = {
        "c1": "the quick brown fox jumps over the lazy dog and walks away",
        "c2": "unrelated training sentence about databases and indexes",
    }
    one = near_dup_scan(b, c, workers=1)
    two = near_dup_scan(b, c, workers=2)
    assert one.confirmed_pairs == two.confirmed_pairs == 1
    assert one.candidate_pairs == two.candidate_pairs


def test_cluster_sibling_and_id_overlap_fail(tmp_path: Path) -> None:
    manifest = _write_benchmark(
        tmp_path,
        [_row("b-1", "benchmark state", source="src", group="group-1")],
    )
    report = _gate(
        manifest,
        [_row("c-9", "different state", source="src", group="group-1", split="train")],
        tmp_path,
        near_dup=False,
    )
    assert report["gate"]["passed"] is False
    assert report["counts"]["cluster_source_group_hits"] == 1

    report_id = _gate(
        manifest,
        [_row("b-1", "different state", source="src", group="group-2", split="train")],
        tmp_path,
        near_dup=False,
    )
    assert report_id["gate"]["passed"] is False
    assert report_id["counts"]["id_matches"] == 1


def test_manifest_checksum_and_fail_closed_errors(tmp_path: Path) -> None:
    manifest = _write_benchmark(tmp_path, [_row("b-1", "benchmark state")])
    assert load_verified_manifest(manifest)["immutable"] is True

    # Missing sidecar must fail closed.
    sidecar = gate.sha256_sidecar_path(manifest)
    saved = sidecar.read_text()
    sidecar.unlink()
    with pytest.raises(GateError, match="sidecar"):
        load_verified_manifest(manifest)
    sidecar.write_text(saved)

    # Tampered manifest must fail checksum.
    text = manifest.read_text()
    manifest.write_text(text.replace('"immutable": true', '"immutable": false'))
    with pytest.raises(GateError, match="sha256 mismatch"):
        load_verified_manifest(manifest)
    manifest.write_text(text)

    # Missing artifact fails when required.
    (tmp_path / "artifact.jsonl").unlink()
    with pytest.raises(GateError, match="artifact"):
        load_benchmark_index(manifest)


def test_missing_manifest_fails_closed_and_exclude_hook_drops_clusters(tmp_path: Path) -> None:
    class Item:
        def __init__(self, i, state, source="src", group="g1"):
            self.id, self.state, self.source, self.group = i, state, source, group

    items = [
        Item("keep", "unrelated"),
        Item("b-1", "other text"),
        Item("by-state", "benchmark state"),
        Item("by-group", "other state", source="src", group="group-1"),
    ]
    manifest = _write_benchmark(
        tmp_path,
        [_row("b-1", "benchmark state", source="src", group="group-1")],
    )
    kept, report = exclude_benchmark_items(items, manifest_paths=[manifest])
    assert [item.id for item in kept] == ["keep"]
    assert report["dropped_by_id"] == 1
    assert report["dropped_by_state"] == 1
    assert report["dropped_by_source_group"] == 1

    with pytest.raises(GateError, match="no benchmark manifests"):
        exclude_benchmark_items(items, manifest_paths=[])
    with pytest.raises(GateError):
        exclude_benchmark_items(items, manifest_paths=[tmp_path / "missing.json"])


def test_cli_exit_codes_and_subtract_manifest_ids(tmp_path: Path) -> None:
    rows = [_row("b-1", "benchmark state", source="src", group="g1")]
    manifest = _write_benchmark(tmp_path, rows)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps(_row("c-1", "benchmark state", source="src", group="g1")) + "\n",
        encoding="utf-8",
    )
    base = [
        sys.executable,
        str(ROOT / "scripts" / "check_benchmark_gate.py"),
        "--manifest",
        str(manifest),
        "--corpus",
        str(corpus),
        "--skip-near-dup",
    ]
    assert subprocess.run(base, capture_output=True).returncode == 1
    clean = tmp_path / "clean.jsonl"
    clean.write_text(
        json.dumps(_row("c-2", "training only", source="src2", group="g2")) + "\n",
        encoding="utf-8",
    )
    base_clean = [
        sys.executable,
        str(ROOT / "scripts" / "check_benchmark_gate.py"),
        "--manifest",
        str(manifest),
        "--corpus",
        str(clean),
        "--skip-near-dup",
    ]
    assert subprocess.run(base_clean, capture_output=True).returncode == 0
