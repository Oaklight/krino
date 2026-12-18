"""Immutable manifests and whole-cluster selection for the two benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data import benchmark_artifacts as artifacts
from data.benchmark_gate import (
    MANIFEST_SCHEMA,
    GateError,
    load_verified_manifest,
    normalise_state,
    sha256_file,
    state_key,
    verify_sha256_sidecar,
)

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_MANIFEST = ROOT / "data/benchmarks/public_bench_1/manifest.json"
KRINO_MANIFEST = ROOT / "data/benchmarks/krino_bench_1/manifest.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _list_sha(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def test_committed_manifests_are_verified_immutable_and_schema_complete() -> None:
    for path, name in ((PUBLIC_MANIFEST, "public_bench_1"), (KRINO_MANIFEST, "krino_bench_1")):
        assert verify_sha256_sidecar(path) == sha256_file(path)
        manifest = load_verified_manifest(path)
        assert manifest["schema"] == MANIFEST_SCHEMA
        assert manifest["name"] == name
        assert manifest["immutable"] is True
        assert manifest["roles"]["train"] == 0
        assert manifest["roles"]["validation"] == 0
        assert manifest["roles"]["train_eligible"] is False
        assert manifest["roles"]["eval_only"] == manifest["roles"]["test"]
        assert manifest["roles"]["test"] == manifest["artifact"]["records"]
        assert manifest["counts"]["total"] == manifest["artifact"]["records"]
        assert len(manifest["artifact"]["sha256"]) == 64
        assert manifest["artifact"]["bytes"] > 0
        assert manifest["artifact"]["storage_key"].startswith("benchmarks/")
        gate = manifest["gate"]
        assert gate["policy"] == "hard-zero-cluster-exclusion"
        assert gate["fail_closed"] is True
        assert len(gate["excluded_ids"]) == manifest["artifact"]["records"]
        assert gate["excluded_ids_sha256"] == _list_sha(gate["excluded_ids"])
        assert gate["state_keys_sha256"] == _list_sha(gate["state_keys"])
        assert gate["source_groups_sha256"] == _list_sha(gate["source_groups"])


def test_public_bench_1_provenance_and_permissive_licences() -> None:
    manifest = _load(PUBLIC_MANIFEST)
    assert manifest["public_benchmark"] is True
    assert manifest["internal_research_use_only"] is False
    assert "Benchmark Heaven" in manifest["important_distinction"]
    assert "231" in manifest["important_distinction"]
    assert manifest["counts"]["total"] == 3250
    assert manifest["counts"]["by_source"] == {
        source: 250 for source in artifacts.PUBLIC_BENCH_SOURCES
    }
    assert manifest["counts"]["by_type"] == {"choice": 2000, "noul": 1063, "score": 187}
    assert manifest["gate"]["source_groups"] == []
    provenance = manifest["provenance"]
    assert provenance["kind"] == "public_leaderboard_benchmark_datasets"
    assert provenance["licensing"]["policy"].startswith("permissive")
    for source, note in provenance["licensing"]["per_source"].items():
        assert note["verdict"] == "permissive", source
        assert note["evidence"].startswith("https://"), source
    assert len(provenance["source_datasets"]) == 13
    assert len(provenance["raw_parquet_files"]) >= 18
    assert all(
        entry["matches_cache_manifest"] is not False
        for entry in provenance["raw_parquet_files"]
    )
    for source in provenance["source_datasets"]:
        stats = source["stats"]
        assert stats["selected"] == 250
        assert stats["eval_rows"] >= stats["selected"]
    # Near-duplicate state exclusions are recorded, not hidden.
    exclusions = provenance["selection"]["near_dup_exclusions"]
    assert exclusions["count"] == len(exclusions["state_keys"]) == 111
    assert exclusions["note"].endswith("frozen canonical data was not modified")


def test_krino_bench_1_provenance_and_whole_cluster_gate() -> None:
    manifest = _load(KRINO_MANIFEST)
    assert manifest["public_benchmark"] is False
    assert manifest["internal_research_use_only"] is True
    assert manifest["counts"]["total"] == 6000
    assert manifest["counts"]["by_provenance"] == {"gold": 6000}
    assert manifest["counts"]["clusters"] > 0
    provenance = manifest["provenance"]
    assert provenance["canonical_v2_sha256"] == (
        "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
    )
    assert provenance["canonical_v1_sha256"] == (
        "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6"
    )
    selection = provenance["selection"]
    assert selection["whole_cluster_selection"] is True
    assert selection["eligibility"]["max_cluster_size"] == 250
    assert selection["eligibility"]["all_members_valid_gold"] is True
    assert selection["selection_summary"]["selected_rows"] == 6000
    assert selection["selection_summary"]["selected_synthetic_rows"] == 2499
    assert selection["selection_summary"]["synthetic_cap"] == 2500
    assert selection["cluster_summary"]["total_rows"] == 234285
    # The effective gate defense: every selected source/group and state is listed.
    assert len(manifest["gate"]["excluded_ids"]) == 6000
    assert len(manifest["gate"]["state_keys"]) > 0
    assert len(manifest["gate"]["source_groups"]) > 0
    assert all("\x00" in key for key in manifest["gate"]["source_groups"])
    assert len(manifest["gate"]["near_dup_clusters"]) > 0


def test_artifacts_are_distinct_and_disjoint_by_id_and_state() -> None:
    public = _load(PUBLIC_MANIFEST)["gate"]
    krino = _load(KRINO_MANIFEST)["gate"]
    assert set(public["excluded_ids"]).isdisjoint(krino["excluded_ids"])
    assert set(public["state_keys"]).isdisjoint(krino["state_keys"])
    assert all("synthetic" not in key for key in public["source_groups"])


def test_manifests_do_not_contain_absolute_operator_paths() -> None:
    forbidden = ("/home/", "/homes/", "/nfs/", "/scratch/")
    for path in (PUBLIC_MANIFEST, KRINO_MANIFEST, PUBLIC_MANIFEST.with_name("manifest.sha256"), KRINO_MANIFEST.with_name("manifest.sha256")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path} contains {token!r}"


def _meta(
    item_id: str,
    state: str,
    *,
    source: str = "src",
    group: str = "g0",
    q_type: str = "noul",
    near: str | None = None,
    provenance: str = "gold",
    label_kind: str | None = None,
    answerable: bool | None = None,
) -> dict:
    return {
        "id": item_id,
        "source": source,
        "group": group,
        "q_type": q_type,
        "state_key": state_key(state),
        "provenance": provenance,
        "label_kind": label_kind,
        "answerable": answerable,
        "has_label": True,
        "near_dup_cluster": near,
        "question_digest": "q",
    }


def test_cluster_builder_is_transitive_and_whole() -> None:
    meta = [
        _meta("a1", "same state", group="g1"),
        _meta("a2", "same   STATE", group="g2"),
        _meta("b1", "other", group="g1"),
        _meta("c1", "far one", group="g3", near="nd-1"),
        _meta("c2", "far two", group="g4", near="nd-1"),
        _meta("d1", "x", group="g5", provenance="execution"),
        _meta("e1", "y", group="g6", answerable=False),
        _meta("f1", "z", group="g7", label_kind="withheld_gold"),
    ]
    eligible, summary = artifacts._build_krino_clusters(meta, set(), max_cluster_size=250)
    by_ids = {tuple(c["member_ids"]): c for c in eligible}
    # Exact normalized state and shared group merge transitively into one cluster.
    assert ("a1", "a2", "b1") in by_ids
    # Near-duplicate cluster id merges unrelated states too.
    assert ("c1", "c2") in by_ids
    # Invalid gold clusters are excluded whole, not split.
    assert all("d1" not in ids and "e1" not in ids and "f1" not in ids for ids in by_ids)
    assert all(len(ids) in {3, 2} for ids in by_ids)
    assert summary["eligible_clusters"] == 2


def test_cluster_size_and_existing_eval_exclude_whole_cluster() -> None:
    meta = [
        _meta("a1", "s1", group="g"),
        _meta("a2", "s2", group="g"),
        _meta("big1", "big1", group="bg"),
        _meta("big2", "big2", group="bg"),
        _meta("big3", "big3", group="bg"),
        _meta("eval1", "es1", group="eg"),
        _meta("eval2", "es2", group="eg"),
    ]
    eligible, summary = artifacts._build_krino_clusters(
        meta, {"eval1"}, max_cluster_size=2
    )
    ids = {tuple(c["member_ids"]) for c in eligible}
    assert ("a1", "a2") in ids
    assert all("big1" not in x and "big2" not in x and "big3" not in x for x in ids)
    assert all("eval1" not in x and "eval2" not in x for x in ids)
    assert summary["rejected"]["cluster_over_max_size"] == 1
    assert summary["rejected"]["cluster_touches_existing_eval"] == 1


def test_selection_never_splits_a_cluster_and_respects_synthetic_cap() -> None:
    eligible = [
        {
            "cluster_key": f"{i:064x}",
            "member_ids": [f"r{i}-{j}" for j in range(3)],
            "rows": [],
            "size": 3,
            "types": {"noul": 2, "choice": 1},
            "sources": {"synthetic"} if i < 8 else {"other"},
        }
        for i in range(12)
    ]
    chosen, summary = artifacts.select_krino_clusters(
        eligible, total_target=18, max_total=24, synthetic_cap=12
    )
    assert summary["selected_synthetic_rows"] <= 12
    assert summary["selected_rows"] == sum(c["size"] for c in chosen)
    assert all(c["size"] == len(c["member_ids"]) == 3 for c in chosen)
    # Deterministic regardless of input ordering.
    chosen2, summary2 = artifacts.select_krino_clusters(
        list(reversed(eligible)), total_target=18, max_total=24, synthetic_cap=12
    )
    assert [c["cluster_key"] for c in chosen] == [c["cluster_key"] for c in chosen2]
    assert summary == summary2


def test_krino_builder_on_fixture_writes_immutable_artifact_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        {
            "id": f"fix-{i}",
            "state": f"fixture state {i} " + ("alpha beta gamma " * (i + 1)),
            "question": {
                "type": "noul",
                "instructions": "Is this true?",
                "criteria": {"true": "yes", "false": "no"},
            },
            "label": bool(i % 2),
            "source": "fixture",
            "group": f"g{i % 3}",
            "split": "train",
            "provenance": "gold",
            "label_kind": "none",
            "answerable": True,
        }
        for i in range(9)
    ]
    canonical = tmp_path / "canonical.jsonl"
    canonical.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    monkeypatch.setattr(artifacts, "AUTHORITATIVE_CANONICAL_V2_SHA", sha256_file(canonical))
    out = tmp_path / "out"
    bundle = artifacts.build_krino_bench(
        canonical=canonical, out_dir=out / "krino_bench_1", workers=1
    )
    manifest_path = Path(bundle["manifest"]["path"])
    artifact_path = Path(bundle["artifact"]["path"])
    assert verify_sha256_sidecar(manifest_path) == bundle["manifest"]["sha256"]
    manifest = load_verified_manifest(manifest_path)
    assert manifest["roles"]["eval_only"] == manifest["artifact"]["records"]
    assert sha256_file(artifact_path) == manifest["artifact"]["sha256"]
    artifact_rows = [json.loads(line) for line in artifact_path.read_text().splitlines()]
    assert all(row["split"] == "test" for row in artifact_rows)
    # Whole clusters: every source/group's rows are all in or all out.
    selected_groups = {r["group"] for r in artifact_rows}
    for group in selected_groups:
        assert [r for r in rows if r["group"] == group] and all(
            f"fix-{i}" in set(manifest["gate"]["excluded_ids"])
            for i, r in enumerate(rows)
            if r["group"] == group
        )
    # A second build is byte-identical.
    out2 = tmp_path / "out2"
    bundle2 = artifacts.build_krino_bench(
        canonical=canonical, out_dir=out2 / "krino_bench_1", workers=1
    )
    assert bundle2["artifact"]["sha256"] == bundle["artifact"]["sha256"]
    manifest2 = load_verified_manifest(Path(bundle2["manifest"]["path"]))
    assert manifest2["gate"] == manifest["gate"]
    assert manifest2["counts"] == manifest["counts"]
    assert manifest2["provenance"]["selection"] == manifest["provenance"]["selection"]


def test_missing_committed_manifest_sidecar_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(GateError, match="sidecar"):
        load_verified_manifest(path)


def test_plan_builder_filter_excludes_benchmark_ids_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from model.scripts import build_judgement_plan as builder

    public = _load(PUBLIC_MANIFEST)
    bench_id = public["gate"]["excluded_ids"][0]
    items = [
        SimpleNamespace(
            id=bench_id,
            state="any state",
            source="fixture",
            group=None,
        ),
        SimpleNamespace(
            id="not-a-benchmark-row",
            state="ordinary training state that is not in any benchmark",
            source="fixture",
            group=None,
        ),
    ]
    filtered = builder.filter_benchmark_entries([("fixture", items)])
    kept_ids = [item.id for item in filtered[0][1]]
    assert kept_ids == ["not-a-benchmark-row"]

    monkeypatch.setattr(
        builder,
        "DEFAULT_BENCHMARK_MANIFESTS",
        (Path("/nonexistent/missing-benchmark-manifest.json"),),
    )
    with pytest.raises(SystemExit, match="FAIL CLOSED benchmark gate"):
        builder.filter_benchmark_entries([("fixture", items)])
