"""Contract tests for immutable legacy-V2 quarantine candidates."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from data.v3 import registry_quarantine as quarantine
from data.v3 import registry_reconciliation as rec


def _fixtures():
    path = Path(__file__).with_name("test_v3_registry_reconciliation.py")
    spec = importlib.util.spec_from_file_location("reconciliation_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(tmp_path: Path, snapshot: Path, root: Path, totals: Path, output: Path, work: Path):
    return quarantine.build_quarantine_candidate(
        snapshot, root, totals, recipe_dir=snapshot.parent / "recipes", output=output,
        protected_manifest=root / "protected_hashes.json", protected_dir=root / "protected_refs",
        created_at="2026-12-26T00:00:00Z", temporary_parent=work,
    )


def _capture_original(snapshot: Path, root: Path, totals: Path):
    original = quarantine._read_original(snapshot, root, totals)
    recipe_paths = list((snapshot.parent / "recipes").glob("*.json"))
    recipe_paths.extend(root.glob("*-admitted/recipe.json"))
    recipe_paths.extend(root.glob("*-registry-admitted/recipe.json"))
    quarantine.capture_external_evidence(
        original,
        recipe_paths=recipe_paths,
        protected_manifest=root / "protected_hashes.json",
        protected_dir=root / "protected_refs",
    )
    return original


def _make_input(tmp_path: Path, *, shared_cross_lane: bool = False):
    fixtures = _fixtures()
    public = fixtures.simple_specs(6)
    salvage = fixtures.simple_specs(3)
    salvage[0].update(batch="V2", lane="v2_salvage")
    for item in salvage[0]["rows"]:
        item["row"]["id"] = "v2-" + item["row"]["id"]
        item["row"]["state"] = "v2-" + item["row"]["state"]
        item["row"]["source"] = "v2-" + item["row"]["source"]
        item["row"]["group"] = "v2-" + str(item["row"].get("group"))
        item["cluster"] = "v2-" + item.get("cluster", "old-" + item["row"]["id"])
    if shared_cross_lane:
        salvage[0]["rows"][0]["row"]["state"] = public[0]["rows"][0]["row"]["state"]
        salvage[0]["rows"][0]["row"]["group"] = public[0]["rows"][0]["row"].get("group")
        salvage[0]["rows"][0]["cluster"] = public[0]["rows"][0].get("cluster", "old-" + public[0]["rows"][0]["row"]["id"])
    return fixtures.make_input(tmp_path, public + salvage)


def test_quarantine_candidate_excludes_v2_and_preserves_original(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    original_files = {path: path.read_bytes() for path in (tmp_path / "input").rglob("*") if path.is_file()}
    output = tmp_path / "candidate-root"
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["status"] == "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING"
    assert result["verification"]["native_launch_allowed"] is False
    assert result["verification"]["quarantined_rows"] == 3
    assert result["verification"]["retained_rows"] == 6
    assert result["verification"]["quarantined_components"] == 3
    report = rec.read_json(output / "quarantine.json")
    assert report["cross_lane_component_count"] == 0
    assert {row["id"] for row in report["rows"]} == {"v2-r0", "v2-r1", "v2-r2"}
    assert all(row["reason"] == quarantine.REASON for row in report["rows"])
    for role in rec.ROLES:
        for row in rec.read_jsonl(output / f"candidate/{role}.jsonl"):
            assert not row["id"].startswith("v2-")
    for path in (output / "candidate/registries").rglob("m3-split.json"):
        registry = rec.read_json(path)
        assert all(not row["row_id"].startswith("v2-") for row in registry["rows"] if row["state"] == "accepted")
    assert {path: path.read_bytes() for path in original_files} == original_files
    with pytest.raises(rec.ReconciliationError, match="refusing to overwrite"):
        _build(tmp_path, snapshot, root, totals, output, tmp_path / "work-2")


def test_cross_lane_component_aborts_before_output(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input", shared_cross_lane=True)
    output = tmp_path / "must-not-exist"
    with pytest.raises(rec.ReconciliationError, match="cross-lane whole component"):
        _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert not output.exists()


def test_root_tampering_and_source_changes_are_detected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    report_path = output / "quarantine.json"
    report = rec.read_json(report_path)
    report["native_launch_allowed"] = True
    report_path.write_text(json.dumps(report))
    with pytest.raises(rec.ReconciliationError, match="file hashes mismatch|safety mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)



def test_retained_raw_lines_and_live_derivative_verification(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "nested/output/candidate"
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["status"] == "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING"
    manifest = rec.read_json(output / "manifest.json")
    derivative = output / manifest["derivative_root"]
    assert derivative.is_dir(), "derivative must remain available for path-bound semantic verification"
    original = _capture_original(snapshot, root, totals)
    _report, quarantined = quarantine._component_quarantine(original)
    for role in rec.ROLES:
        expected = b"".join(
            line for row, line in zip(original["roles"][role], original["raw_lines"][role])
            if row["id"] not in quarantined
        )
        assert (derivative / "snapshot" / f"{role}.jsonl").read_bytes() == expected



def test_output_inside_original_roots_is_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    for output in (snapshot / "nested-output", root / "B0-admitted/output"):
        with pytest.raises(rec.ReconciliationError, match="overlaps original"):
            _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
        assert not output.exists()


def test_duplicate_and_changed_v2_source_rows_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    source = root / "V2-admitted/rows.jsonl"
    lines = source.read_bytes().splitlines(keepends=True)
    source.write_bytes(lines[0] + lines[0] + b"".join(lines[1:]))
    with pytest.raises(rec.ReconciliationError, match="source hash binding mismatch|duplicate original source row ID"):
        quarantine._read_original(snapshot, root, totals)

    snapshot, root, totals, _ = _make_input(tmp_path / "changed")
    source = root / "V2-admitted/rows.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    rows[0]["state"] = "changed-without-updating-frozen-row"
    source.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
    with pytest.raises(rec.ReconciliationError, match="source hash binding mismatch|source/frozen|source norm"):
        quarantine._read_original(snapshot, root, totals)


def test_fail_admission_report_and_nonaccepted_v2_ids_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "report")
    report_path = root / "V2-admitted/admission-verification.json"
    report = rec.read_json(report_path)
    report["verification"] = "FAIL"
    report_path.write_text(json.dumps(report))
    with pytest.raises(rec.ReconciliationError, match="report hash binding|not PASS"):
        quarantine._read_original(snapshot, root, totals)

    snapshot, root, totals, _ = _make_input(tmp_path / "nonaccepted")
    path = root / "B0-admitted/m3-split.json"
    registry = rec.read_json(path)
    registry["rows"].append({
        "row_id": "v2-r0", "source_id": "source-r0", "task_type": "choice",
        "content_sha256": "0" * 64, "tags": [], "state": "rejected", "reason": "test",
        "cluster_id": "old-r0", "public_release": "not_cleared",
        "migration": {"v2_id": "v2-r0"},
    })
    registry = rec.registry_api.seal(registry) if hasattr(rec, "registry_api") else registry
    path.write_text(json.dumps(registry))
    with pytest.raises(rec.ReconciliationError, match="registry file binding mismatch|quarantined IDs in retained registry chain"):
        original = _capture_original(snapshot, root, totals)
        _report, ids = quarantine._component_quarantine(original)
        quarantine._filtered_view(original, ids, tmp_path / "filtered")


def test_checksum_valid_semantic_tampering_is_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    role_path = output / "candidate/train.jsonl"
    rows = rec.read_jsonl(role_path)
    rows[0]["state"] = "tampered-state"
    role_path.write_bytes(rec.jsonl_bytes(rows))
    candidate_manifest_path = output / "candidate/manifest.json"
    candidate_manifest = rec.read_json(candidate_manifest_path)
    candidate_manifest["role_files"]["train"]["sha256"] = rec.sha256_file(role_path)
    rec._write_json(candidate_manifest_path, candidate_manifest) if hasattr(rec, "_write_json") else candidate_manifest_path.write_text(rec.json_bytes(candidate_manifest).decode())
    root_manifest_path = output / "manifest.json"
    root_manifest = rec.read_json(root_manifest_path)
    root_manifest["candidate"]["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    root_manifest_path.write_text(rec.json_bytes(root_manifest).decode())
    sums_path = output / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(root_manifest_path)
    sums["files"] = {
        str(path.relative_to(output)): rec.sha256_file(path)
        for path in output.rglob("*") if path.is_file() and str(path.relative_to(output)) != "SHA256SUMS.json"
    }
    sums_path.write_text(rec.json_bytes(sums).decode())
    with pytest.raises(rec.ReconciliationError, match="TypedQuestion bytes changed|semantic exported TypedQuestion bytes differ|file hashes mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)


def test_copy_created_failure_is_tracked_for_rollback(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    output = tmp_path / "output"
    staging.mkdir()
    (staging / "payload.json").write_text("payload")
    quarantine._write_json(staging / "manifest.json", {"schema": quarantine.SCHEMA})
    real_copy = rec._copy_new_file
    def fail_after_create(source, destination):
        real_copy(source, destination)
        error = OSError("injected post-copy failure")
        error._krino_copy_created = True
        raise error
    monkeypatch.setattr(rec, "_copy_new_file", fail_after_create)
    with pytest.raises(OSError, match="injected post-copy failure"):
        quarantine._publish_root(staging, output)
    assert not (output / "payload.json").exists()



def test_path_rebinding_never_rewrites_row_payload_strings(tmp_path):
    staging = tmp_path / "staging"
    output = tmp_path / "output"
    candidate = staging / "candidate"
    derivative = staging / ".derivative/snapshot"
    candidate.mkdir(parents=True)
    derivative.mkdir(parents=True)
    state = f"{staging}/user-controlled-state"
    (candidate / "reconciliation.json").write_text(rec.json_bytes({
        "source_snapshot": {"path": str(staging / ".derivative/snapshot/manifest.json")},
        "canonical_totals_path": str(staging / ".derivative/totals.json"),
        "reference_evidence": {
            "manifest_path": str(staging / ".derivative/protected/protected_hashes.json"),
            "reference_dir": str(staging / ".derivative/protected/ref"),
        },
        "registries": [],
    }).decode())
    (candidate / "manifest.json").write_text(rec.json_bytes({"supersedes": {"manifest_path": str(staging / ".derivative/snapshot/manifest.json")}}).decode())
    (candidate / "provenance.jsonl").write_text(rec.jsonl_bytes([{
        "source_rows_path": str(staging / ".derivative/registry/B0/rows.jsonl"),
        "registry_manifest_path": "registries/00-child/m3-split.json",
        "state": state,
    }]).decode())
    (derivative / "manifest.json").write_text(rec.json_bytes({"provenance_file": {"sha256": "old"}}).decode())
    (derivative / "provenance.jsonl").write_text(rec.jsonl_bytes([{"state": state}]).decode())
    (derivative / "SHA256SUMS.json").write_text(rec.json_bytes({"manifest_sha256": "old", "files": {}}).decode())
    quarantine._rebind_published_paths(staging, output)
    row = rec.read_jsonl(candidate / "provenance.jsonl")[0]
    assert row["state"] == state
    assert rec.read_jsonl(derivative / "provenance.jsonl")[0]["state"] == state
    assert row["source_rows_path"].startswith(str(output))



def test_default_cli_invocation_returns_final_published_metadata(tmp_path, capsys):
    snapshot, root, totals, _ = _make_input(tmp_path / "originals/input")
    output = tmp_path / "published/candidate"
    status = quarantine.main([
        "--snapshot", str(snapshot),
        "--registry-root", str(root),
        "--totals", str(totals),
        "--recipe-dir", str(snapshot.parent / "recipes"),
        "--protected-manifest", str(root / "protected_hashes.json"),
        "--protected-dir", str(root / "protected_refs"),
        "--output", str(output),
        "--created-at", "2026-12-26T00:00:00Z",
    ])
    assert status == 0, capsys.readouterr().out
    result = json.loads(capsys.readouterr().out)
    candidate = result["candidate"]
    reconciliation = rec.read_json(output / "candidate/reconciliation.json")
    manifest = rec.read_json(output / "candidate/manifest.json")
    assert result["output"] == str(output)
    assert result["manifest_sha256"] == rec.sha256_file(output / "manifest.json")
    assert result["quarantine_sha256"] == rec.sha256_file(output / "quarantine.json")
    assert candidate["output"] == str(output / "candidate")
    assert candidate["reconciliation_id"] == reconciliation["reconciliation_id"]
    assert candidate["manifest_sha256"] == rec.sha256_file(output / "candidate/manifest.json")
    assert candidate["reconciliation_sha256"] == rec.sha256_file(output / "candidate/reconciliation.json")
    assert candidate["role_files"] == manifest["role_files"]
    assert candidate["actual_counts"] == reconciliation["actual_counts"]
    assert sum(candidate["actual_counts"].values()) == result["verification"]["retained_rows"] == 6
    assert candidate["native_launch_allowed"] is False


def test_relocated_candidate_is_rejected_without_using_original_paths(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "published/original"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    relocated = tmp_path / "relocated/candidate"
    relocated.parent.mkdir()
    output.rename(relocated)
    with pytest.raises(rec.ReconciliationError, match="relocated quarantine candidates are not supported"):
        quarantine.verify_quarantine_candidate(relocated)


def test_post_verification_return_hash_failure_is_committed_error(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    real_verify = quarantine.verify_quarantine_candidate
    real_sha256 = rec.sha256_file
    armed = False

    def verify_and_arm(*args, **kwargs):
        nonlocal armed
        verified = real_verify(*args, **kwargs)
        armed = True
        return verified

    def fail_final_reconciliation_hash(path):
        if armed and Path(path) == output / "candidate/reconciliation.json":
            raise OSError("injected final metadata hash failure")
        return real_sha256(path)

    monkeypatch.setattr(quarantine, "verify_quarantine_candidate", verify_and_arm)
    monkeypatch.setattr(rec, "sha256_file", fail_final_reconciliation_hash)
    with pytest.raises(rec.PublicationCommitError, match="COMMITTED_VERIFICATION_FAILED_DO_NOT_USE"):
        _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert (output / "SHA256SUMS.json").is_file()



def test_post_verification_error_preserves_underlying_cause(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    cause = OSError("injected post-verification failure")

    def fail_verification(*args, **kwargs):
        raise cause

    monkeypatch.setattr(quarantine, "verify_quarantine_candidate", fail_verification)
    with pytest.raises(rec.PublicationCommitError) as caught:
        _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert caught.value.__cause__ is cause
    assert caught.value.commit_status == "COMMITTED_VERIFICATION_FAILED_DO_NOT_USE"
    assert (output / "SHA256SUMS.json").is_file()



def _refresh_root_sums(output: Path) -> None:
    manifest_path = output / "manifest.json"
    sums_path = output / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"] = {
        str(path.relative_to(output)): rec.sha256_file(path)
        for path in output.rglob("*")
        if path.is_file() and path != sums_path
    }
    sums_path.write_bytes(rec.json_bytes(sums))


def test_relocation_rejection_precedes_original_artifact_access(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "published/original"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    relocated = tmp_path / "relocated/candidate"
    relocated.parent.mkdir()
    output.rename(relocated)
    real_sha256 = rec.sha256_file

    def reject_original_access(path):
        if Path(path) in original["original_hashes"]:
            raise AssertionError("original artifact accessed before relocation rejection")
        return real_sha256(path)

    monkeypatch.setattr(rec, "sha256_file", reject_original_access)
    with pytest.raises(rec.ReconciliationError, match="relocated quarantine candidates are not supported"):
        quarantine.verify_quarantine_candidate(relocated, original=original)


def test_checksum_valid_nested_marker_tampering_is_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    marker_path = output / "candidate/SHA256SUMS.json"
    marker = rec.read_json(marker_path)
    marker["manifest_sha256"] = "0" * 64
    marker_path.write_bytes(rec.json_bytes(marker))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="nested candidate sums manifest mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)


def test_original_registry_batch_identity_must_match_totals_key(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    path = root / "B0-admitted/m3-split.json"
    registry = rec.read_json(path)
    registry["batch_id"] = "B1"
    path.write_bytes(rec.json_bytes(rec.registry_api.seal(registry)))
    with pytest.raises(rec.ReconciliationError, match="registry file binding mismatch|original registry identity mismatch"):
        quarantine._read_original(snapshot, root, totals)


def test_root_quarantine_row_metadata_is_cross_checked(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    manifest_path = output / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["quarantine_file"]["rows"] += 1
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="quarantine row count mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)



def test_symlinked_derivative_input_is_rejected_before_external_read(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    target = output / ".derivative/registry/B0-admitted/m3-split.json"
    external = tmp_path / "external/m3-split.json"
    external.parent.mkdir()
    target.rename(external)
    target.symlink_to(external)
    real_sha256 = rec.sha256_file

    def reject_external_access(path):
        if Path(path) == external:
            raise AssertionError("external symlink target was read")
        return real_sha256(path)

    monkeypatch.setattr(rec, "sha256_file", reject_external_access)
    with pytest.raises(rec.ReconciliationError, match="symlink forbidden"):
        quarantine.verify_quarantine_candidate(output, original=original)


def test_verification_inputs_are_self_contained_and_originals_can_be_absent(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    recipes = snapshot.parent / "recipes"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    manifest = rec.read_json(output / "manifest.json")
    reconciliation = rec.read_json(output / "candidate/reconciliation.json")
    assert manifest["path_map"] == quarantine._path_map()
    assert reconciliation["reference_evidence"]["manifest_path"] == str(output / ".derivative/protected/protected_hashes.json")
    assert all(entry["recipe_path"].startswith(str(output / ".derivative/recipes/")) for entry in reconciliation["registries"])
    snapshot.rename(tmp_path / "original-snapshot-away")
    root.rename(tmp_path / "original-registry-away")
    recipes.rename(tmp_path / "original-recipes-away")
    verified = quarantine.verify_quarantine_candidate(output)
    assert verified["status"] == "LIMITED_STATIC_PASS_ORIGINAL_RECOMPUTATION_REQUIRED"


def test_generic_merged_source_rows_are_copied_into_derivative(tmp_path):
    fixtures = _fixtures()
    public = fixtures.simple_specs(6)
    public[0]["batch"] = "wave3-hs1-retry1"
    public[0]["recipe_version"] = "v3.3-registry-reconciliation-generic-fixture"
    salvage = fixtures.simple_specs(3)
    salvage[0].update(batch="V2", lane="v2_salvage")
    for item in salvage[0]["rows"]:
        item["row"]["id"] = "v2-" + item["row"]["id"]
        item["row"]["state"] = "v2-" + item["row"]["state"]
        item["row"]["source"] = "v2-" + item["row"]["source"]
        item["row"]["group"] = "v2-" + str(item["row"].get("group"))
        item["cluster"] = "v2-" + item.get("cluster", "old-" + item["row"]["id"])
    snapshot, root, totals, details = fixtures.make_input(tmp_path / "input", public + salvage)
    batch = "wave3-hs1-retry1"
    registry_dir = Path(details["parents"][batch]["registry_manifest"]).parent
    generic_source = root / f"{batch}-merged/rows.jsonl"
    generic_source.parent.mkdir()
    generic_source.write_bytes((registry_dir / "rows.jsonl").read_bytes())
    (registry_dir / "rows.jsonl").unlink()
    registry_dir.rename(root / f"{batch}-registry-admitted")
    registry_dir = root / f"{batch}-registry-admitted"
    # Rebind every original hash/path binding after modeling the generic layout.
    registry_path = registry_dir / "m3-split.json"
    report_path = registry_dir / "admission-verification.json"
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    batch_manifest = next(item for item in manifest["batches"] if item["batch"] == batch)
    batch_manifest["registry_manifest"] = str(registry_path)
    batch_manifest["registry_manifest_sha256"] = rec.sha256_file(registry_path)
    batch_manifest["source_rows"] = str(generic_source)
    batch_manifest["source_rows_sha256"] = rec.sha256_file(generic_source)
    batch_manifest["admission_report"] = str(report_path)
    batch_manifest["admission_report_sha256"] = rec.sha256_file(report_path)
    totals_path = Path(totals)
    totals = rec.read_json(totals_path)
    entry = next(item for item in totals["public_batches"] if item["batch"] == batch)
    totals["public_batches"].remove(entry)
    totals["generic_batches"].append(entry)
    entry["directory"] = registry_dir.name
    totals_path.write_bytes(rec.json_bytes(totals))
    manifest["canonical_totals_sha256"] = rec.sha256_file(totals_path)
    provenance_path = snapshot / "provenance.jsonl"
    provenance = rec.read_jsonl(provenance_path)
    for row in provenance:
        if row["batch"] == batch:
            row["registry_manifest_path"] = str(registry_path)
            row["registry_manifest_sha256"] = rec.sha256_file(registry_path)
            row["source_rows_path"] = str(generic_source)
            row["source_rows_sha256"] = rec.sha256_file(generic_source)
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))
    manifest["provenance_file"]["sha256"] = rec.sha256_file(provenance_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums["files"]["provenance.jsonl"] = rec.sha256_file(provenance_path)
    sums_path.write_bytes(rec.json_bytes(sums))
    output = tmp_path / "candidate-root"
    result = _build(tmp_path, snapshot, root, totals_path, output, tmp_path / "work")
    assert result["verification"]["retained_rows"] == 6
    copied = output / ".derivative/registry" / f"{batch}-merged/rows.jsonl"
    assert copied.read_bytes() == generic_source.read_bytes()
    local_recipe = output / ".derivative/registry" / f"{batch}-registry-admitted/recipe.json"
    assert local_recipe.is_file()
    reconciliation = rec.read_json(output / "candidate/reconciliation.json")
    entry = next(item for item in reconciliation["registries"] if item["batch"] == batch)
    assert entry["recipe_path"] == str(local_recipe)
    snapshot.rename(tmp_path / "generic-original-snapshot-away")
    root.rename(tmp_path / "generic-original-registry-away")
    (tmp_path / "input/recipes").rename(tmp_path / "generic-original-recipes-away")
    assert quarantine.verify_quarantine_candidate(output)["retained_rows"] == 6



def test_shared_pinned_recipe_is_deduplicated_for_multiple_batches(tmp_path):
    fixtures = _fixtures()
    public = fixtures.simple_specs(3) + fixtures.simple_specs(3)
    public[0]["batch"] = "B0"
    public[1]["batch"] = "B1"
    for spec in public:
        for item in spec["rows"]:
            prefix = spec["batch"]
            item["row"]["id"] = prefix + "-" + item["row"]["id"]
            item["row"]["state"] = prefix + "-" + item["row"]["state"]
            item["row"]["source"] = prefix + "-" + item["row"]["source"]
            item["row"]["group"] = prefix + "-" + str(item["row"].get("group"))
            item["cluster"] = prefix + "-" + item.get("cluster", "old-" + item["row"]["id"])
    salvage = fixtures.simple_specs(3)
    salvage[0].update(batch="V2", lane="v2_salvage")
    for item in salvage[0]["rows"]:
        item["row"]["id"] = "v2-" + item["row"]["id"]
        item["row"]["state"] = "v2-" + item["row"]["state"]
        item["row"]["source"] = "v2-" + item["row"]["source"]
        item["row"]["group"] = "v2-" + str(item["row"].get("group"))
        item["cluster"] = "v2-" + item.get("cluster", "old-" + item["row"]["id"])
    snapshot, root, totals, _ = fixtures.make_input(tmp_path / "input", public + salvage)
    output = tmp_path / "candidate-root"
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["retained_rows"] == 6
    reconciliation = rec.read_json(output / "candidate/reconciliation.json")
    public_entries = [entry for entry in reconciliation["registries"] if entry["batch"] in ("B0", "B1")]
    assert len(public_entries) == 2
    assert public_entries[0]["recipe_path"] == public_entries[1]["recipe_path"]
    recipe_path = Path(public_entries[0]["recipe_path"])
    assert recipe_path.parent == output / ".derivative/recipes"
    assert len(list(recipe_path.parent.glob("*.json"))) == 1



def test_default_protected_paths_use_original_registry(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    result = quarantine.build_quarantine_candidate(
        snapshot, root, totals,
        recipe_dir=snapshot.parent / "recipes", output=output,
        created_at="2026-12-26T00:00:00Z", temporary_parent=tmp_path / "work",
    )
    assert result["verification"]["retained_rows"] == 6
    snapshot.rename(tmp_path / "default-original-snapshot-away")
    root.rename(tmp_path / "default-original-registry-away")
    (tmp_path / "input/recipes").rename(tmp_path / "default-original-recipes-away")
    assert quarantine.verify_quarantine_candidate(output)["retained_rows"] == 6


def test_ancestor_symlink_is_rejected_before_original_reads(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "real/input")
    alias_parent = tmp_path / "alias"
    alias_parent.symlink_to(tmp_path / "real", target_is_directory=True)
    def fail_any_read(path):
        raise AssertionError(f"original read occurred before ancestor rejection: {path}")

    monkeypatch.setattr(rec, "sha256_file", fail_any_read)
    with pytest.raises(rec.ReconciliationError, match="symlink forbidden in path components"):
        quarantine._read_original(alias_parent / "input/snapshot", alias_parent / "input/registry", totals)


def test_unsafe_batch_and_source_paths_reject_before_reads_or_writes(tmp_path, monkeypatch):
    for entry in (
        {"batch": "../../../../outside", "directory": "B0-admitted"},
        {"batch": "B0", "directory": "../../../../outside"},
    ):
        with pytest.raises(rec.ReconciliationError, match="unsafe batch path component|unsafe directory path component"):
            quarantine._validate_batch_entry(entry)
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    original = _capture_original(snapshot, root, totals)
    _report, ids = quarantine._component_quarantine(original)
    entry = dict(original["entries"]["B0"])
    entry["batch"] = "../../../../outside"
    original["entries"]["B0"] = entry
    def fail_copy(*args, **kwargs):
        raise AssertionError("copy occurred before unsafe source rejection")

    monkeypatch.setattr(rec, "_copy_new_file", fail_copy)
    with pytest.raises(rec.ReconciliationError, match="unsafe batch path component"):
        quarantine._filtered_view(original, ids, tmp_path / "work/filtered")
    assert not (tmp_path / "outside-merged").exists()



def test_unapproved_raw_source_payload_is_rejected_before_derivative_copy(tmp_path):
    snapshot, root, totals, details = _make_input(tmp_path / "input")
    original = _capture_original(snapshot, root, totals)
    _report, quarantined = quarantine._component_quarantine(original)
    leaked = rec._json_loads(original["source_lines"][("V2", "v2-r0")])
    leaked["id"] = "v2-renamed-copy"
    public_source = root / "B0-admitted/rows.jsonl"
    public_source.write_bytes(public_source.read_bytes() + rec.jsonl_bytes([leaked]))
    with pytest.raises(rec.ReconciliationError, match="original source/accepted ID sets differ"):
        quarantine._filtered_view(original, quarantined, tmp_path / "work/filtered")
    assert not (tmp_path / "work/filtered/filtered-input/registry/B0-admitted/rows.jsonl").exists()


def test_auxiliary_registry_payload_is_recorded_but_not_copied(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    auxiliary = root / "B0-admitted/auxiliary.jsonl"
    original = _capture_original(snapshot, root, totals)
    auxiliary.write_bytes(original["source_lines"][("V2", "v2-r0")])
    original = _capture_original(snapshot, root, totals)
    _report, quarantined = quarantine._component_quarantine(original)
    filtered = quarantine._filtered_view(original, quarantined, tmp_path / "work/filtered")
    assert auxiliary in original["auxiliary_files"]
    assert auxiliary not in original["required_paths"]
    assert not (filtered["registry_root"] / "B0-admitted/auxiliary.jsonl").exists()
    manifest = quarantine._auxiliary_manifest(original)
    assert manifest["status"] == quarantine.AUXILIARY_STATUS
    assert any(item["path"] == str(auxiliary) for item in manifest["files"])


def test_nested_original_registry_payload_is_recorded_but_not_copied(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    original = _capture_original(snapshot, root, totals)
    nested = root / "B0-admitted/nested/payload.jsonl"
    nested.parent.mkdir()
    nested.write_bytes(original["source_lines"][("V2", "v2-r0")])
    original = _capture_original(snapshot, root, totals)
    _report, quarantined = quarantine._component_quarantine(original)
    filtered = quarantine._filtered_view(original, quarantined, tmp_path / "work/filtered")
    assert nested in original["auxiliary_files"]
    assert nested.parent in original["auxiliary_directories"]
    assert not (filtered["registry_root"] / "B0-admitted/nested").exists()

def test_filtered_source_hashes_and_exact_lines_are_rebound(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    source = root / "B0-admitted/rows.jsonl"
    lines = source.read_bytes().splitlines(keepends=True)
    source.write_bytes(lines[0].rstrip(b"\n") + b"\n\n" + b"".join(lines[1:]))
    # Rebind original hashes after introducing valid blank-line/no-final-newline variants.
    digest = rec.sha256_file(source)
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    batch = next(item for item in manifest["batches"] if item["batch"] == "B0")
    batch["source_rows_sha256"] = digest
    provenance_path = snapshot / "provenance.jsonl"
    provenance = rec.read_jsonl(provenance_path)
    for row in provenance:
        if row["batch"] == "B0":
            row["source_rows_sha256"] = digest
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))
    manifest["provenance_file"]["sha256"] = rec.sha256_file(provenance_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums["files"]["provenance.jsonl"] = rec.sha256_file(provenance_path)
    sums_path.write_bytes(rec.json_bytes(sums))
    original = _capture_original(snapshot, root, totals)
    _report, quarantined = quarantine._component_quarantine(original)
    filtered = quarantine._filtered_view(original, quarantined, tmp_path / "work/filtered")
    derivative = filtered["registry_root"] / "B0-admitted/rows.jsonl"
    assert derivative.read_bytes() == b"".join(lines)
    assert rec.sha256_file(derivative) == filtered["source_hashes"]["B0"]
    derivative_manifest = rec.read_json(filtered["snapshot"] / "manifest.json")
    batch = next(item for item in derivative_manifest["batches"] if item["batch"] == "B0")
    assert batch["source_rows_sha256"] == filtered["source_hashes"]["B0"]
    for row in rec.read_jsonl(filtered["snapshot"] / "provenance.jsonl"):
        if row["batch"] == "B0":
            assert row["source_rows_sha256"] == filtered["source_hashes"]["B0"]

def test_cross_batch_source_id_collision_is_rejected(tmp_path):
    fixtures = _fixtures()
    public = fixtures.simple_specs(3)
    salvage_a = fixtures.simple_specs(2)
    salvage_b = fixtures.simple_specs(2)
    for spec, prefix in ((salvage_a[0], "v2a"), (salvage_b[0], "v2b")):
        spec.update(batch=prefix.upper(), lane="v2_salvage")
        for item in spec["rows"]:
            item["row"]["id"] = prefix + "-" + item["row"]["id"]
            item["row"]["state"] = prefix + "-" + item["row"]["state"]
            item["row"]["source"] = prefix + "-" + item["row"]["source"]
            item["row"]["group"] = prefix + "-" + str(item["row"].get("group"))
            item["cluster"] = prefix + "-" + item.get("cluster", "old-" + item["row"]["id"])
    snapshot, root, totals, _ = fixtures.make_input(tmp_path / "input", public + salvage_a + salvage_b)
    source_a = root / "V2A-admitted/rows.jsonl"
    source_b = root / "V2B-admitted/rows.jsonl"
    collision = rec._json_loads(source_a.read_bytes().splitlines()[0])
    source_b.write_bytes(source_b.read_bytes() + rec.jsonl_bytes([collision]))
    digest = rec.sha256_file(source_b)
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    batch = next(item for item in manifest["batches"] if item["batch"] == "V2B")
    batch["source_rows_sha256"] = digest
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums_path.write_bytes(rec.json_bytes(sums))
    with pytest.raises(rec.ReconciliationError, match="source hash binding mismatch|cross-batch original source row ID collision"):
        quarantine._read_original(snapshot, root, totals)

def test_duplicate_original_json_keys_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    role_path = snapshot / "train.jsonl"
    lines = role_path.read_bytes().splitlines(keepends=True)
    row = rec._json_loads(lines[0])
    duplicate = (json.dumps(row, separators=(",", ":"))[:-1] + ',"state":"duplicate"}\n').encode()
    role_path.write_bytes(duplicate + b"".join(lines[1:]))
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["role_files"]["train"]["sha256"] = rec.sha256_file(role_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums["files"]["train.jsonl"] = rec.sha256_file(role_path)
    sums_path.write_bytes(rec.json_bytes(sums))
    with pytest.raises(rec.ReconciliationError, match="duplicate JSON key"):
        quarantine._read_original(snapshot, root, totals)


def test_standalone_root_fixed_bindings_are_enforced(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    mutations = (
        (None, "reason", "QUARANTINE_VAIVED"),
        ("quarantine_file", "file", "other.json"),
        ("candidate", "directory", "other"),
    )
    for section, key, value in mutations:
        manifest_path = output / "manifest.json"
        original_bytes = manifest_path.read_bytes()
        sums_bytes = (output / "SHA256SUMS.json").read_bytes()
        manifest = rec.read_json(manifest_path)
        if section is None:
            manifest[key] = value
        else:
            manifest[section][key] = value
        manifest_path.write_bytes(rec.json_bytes(manifest))
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="reason mismatch|filename mismatch|directory mismatch"):
            quarantine.verify_quarantine_candidate(output)
        manifest_path.write_bytes(original_bytes)
        (output / "SHA256SUMS.json").write_bytes(sums_bytes)
    verified = quarantine.verify_quarantine_candidate(output)
    assert verified["original_evidence_status"] == "NOT_RECOMPUTED_STANDALONE_VERIFICATION"



def test_published_auxiliary_and_nested_payloads_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    registry = output / ".derivative/registry/B0-admitted"
    payload = original["source_lines"][("V2", "v2-r0")]
    for relative in (Path("auxiliary.jsonl"), Path("nested/payload.jsonl")):
        target = registry / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="unexpected original registry payload files|unexpected nested registry payload|unexpected registry directory entry|derivative file inventory mismatch|derivative directory payload"):
            quarantine.verify_quarantine_candidate(output, original=original)
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
        if relative.parent != Path("."):
            target.parent.rmdir()
        _refresh_root_sums(output)


def test_v2_source_accepted_invariant_is_enforced_before_quarantine(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    registry_path = root / "V2-admitted/m3-split.json"
    registry = rec.read_json(registry_path)
    extra = dict(registry["rows"][0])
    extra["row_id"] = "v2-unregistered-extra"
    extra["state"] = "rejected"
    registry["rows"].append(extra)
    registry_path.write_bytes(rec.json_bytes(rec.registry_api.seal(registry)))
    with pytest.raises(rec.ReconciliationError, match="registry file binding mismatch|nonaccepted registry rows require separate quarantine review|original source/accepted ID sets differ"):
        quarantine._read_original(snapshot, root, totals)



def test_duplicate_snapshot_batch_is_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["batches"].insert(0, dict(manifest["batches"][0]))
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums_path.write_bytes(rec.json_bytes(sums))
    with pytest.raises(rec.ReconciliationError, match="duplicate original snapshot batch entry"):
        quarantine._read_original(snapshot, root, totals)


def test_blank_frozen_role_line_is_rejected_before_derivative(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    role_path = snapshot / "train.jsonl"
    lines = role_path.read_bytes().splitlines(keepends=True)
    role_path.write_bytes(lines[0] + b"\n" + b"".join(lines[1:]))
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["role_files"]["train"]["sha256"] = rec.sha256_file(role_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums["files"]["train.jsonl"] = rec.sha256_file(role_path)
    sums_path.write_bytes(rec.json_bytes(sums))
    with pytest.raises(rec.ReconciliationError, match="blank line in original frozen role file"):
        quarantine._read_original(snapshot, root, totals)


def test_raw_line_evidence_preserves_missing_final_newline(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    source = root / "V2-admitted/rows.jsonl"
    payload = source.read_bytes()
    assert payload.endswith(b"\n")
    source.write_bytes(payload[:-1])
    digest = rec.sha256_file(source)
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    batch = next(item for item in manifest["batches"] if item["batch"] == "V2")
    batch["source_rows_sha256"] = digest
    provenance_path = snapshot / "provenance.jsonl"
    provenance = rec.read_jsonl(provenance_path)
    for row in provenance:
        if row["batch"] == "V2":
            row["source_rows_sha256"] = digest
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))
    manifest["provenance_file"]["sha256"] = rec.sha256_file(provenance_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"]["manifest.json"] = sums["manifest_sha256"]
    sums["files"]["provenance.jsonl"] = rec.sha256_file(provenance_path)
    sums_path.write_bytes(rec.json_bytes(sums))
    original = _capture_original(snapshot, root, totals)
    report, _ids = quarantine._component_quarantine(original)
    last_id = rec._json_loads(payload.splitlines()[-1])["id"]
    evidence = next(row for row in report["rows"] if row["id"] == last_id)
    import hashlib
    assert evidence["source_jsonl_line_sha256"] == hashlib.sha256(payload.splitlines()[-1]).hexdigest()
    assert original["source_lines"][("V2", last_id)] == payload.splitlines()[-1]


def test_generic_merged_auxiliary_is_recorded_but_not_copied(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    merged = root / "B0-merged"
    merged.mkdir()
    (merged / "rows.jsonl").write_bytes((root / "B0-admitted/rows.jsonl").read_bytes())
    auxiliary = merged / "auxiliary.jsonl"
    auxiliary.write_bytes(b"{}\n")
    declared, required, directories, auxiliary_directories = set(), set(), set(), set()
    quarantine._inventory_original_directory(
        merged, "B0", mandatory={"rows.jsonl"}, optional=set(),
        declared_paths=declared, required_paths=required,
        original_directories=directories, auxiliary_directories=auxiliary_directories,
    )
    assert auxiliary in declared - required
    quarantine._validate_derivative_directory(merged, "B0", {"rows.jsonl", "auxiliary.jsonl"})
    with pytest.raises(rec.ReconciliationError, match="derivative file inventory mismatch"):
        quarantine._validate_derivative_directory(merged, "B0", {"rows.jsonl"})

def test_standalone_verification_rejects_erased_or_weakened_evidence(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    report_path = output / "quarantine.json"
    manifest_path = output / "manifest.json"
    original_report = report_path.read_bytes()
    original_manifest = manifest_path.read_bytes()
    original_sums = (output / "SHA256SUMS.json").read_bytes()

    report = rec.read_json(report_path)
    report["rows"] = []
    report["components"] = []
    report["quarantined_row_count"] = 0
    report["quarantined_component_count"] = 0
    report_path.write_bytes(rec.json_bytes(report))
    manifest = rec.read_json(manifest_path)
    manifest["quarantined_row_count"] = 0
    manifest["quarantine_file"]["rows"] = 0
    manifest["quarantine_file"]["components"] = 0
    manifest["quarantine_file"]["sha256"] = rec.sha256_file(report_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="quarantine evidence must be nonempty|quarantine row count mismatch"):
        quarantine.verify_quarantine_candidate(output)

    report_path.write_bytes(original_report)
    manifest_path.write_bytes(original_manifest)
    (output / "SHA256SUMS.json").write_bytes(original_sums)
    report = rec.read_json(report_path)
    report["rows"][0]["reason"] = "GATE_WAIVED"
    report["rows"][0]["content_sha256"] = "0" * 64
    report["components"][0]["rule"] = "unreviewed"
    report["components"][0]["disposition"] = "INCLUDED"
    report["components"][0]["rows"] = 999
    report_path.write_bytes(rec.json_bytes(report))
    manifest = rec.read_json(manifest_path)
    manifest["quarantine_file"]["sha256"] = rec.sha256_file(report_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="reason/lane mismatch|component rule mismatch|disposition mismatch|component row count mismatch|component identity mismatch"):
        quarantine.verify_quarantine_candidate(output)


def test_standalone_success_has_limited_status(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    result = quarantine.verify_quarantine_candidate(output)
    assert result["status"] == "LIMITED_STATIC_PASS_ORIGINAL_RECOMPUTATION_REQUIRED"
    assert result["original_evidence_status"] == "NOT_RECOMPUTED_STANDALONE_VERIFICATION"
    original = _capture_original(snapshot, root, totals)
    full = quarantine.verify_quarantine_candidate(output, original=original)
    assert full["status"] == "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING"
    assert full["original_evidence_status"] == "RECOMPUTED_AND_UNCHANGED"



def test_unlisted_derivative_payloads_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    derivative_registry = output / ".derivative/registry"
    for relative in (Path("V2-admitted"), Path("auxiliary.jsonl")):
        target = derivative_registry / relative
        if relative.is_dir():
            shutil.copytree(root / relative, target)
        else:
            target.write_bytes(original["source_lines"][("V2", "v2-r0")])
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="derivative registry inventory mismatch|unexpected derivative registry root payload"):
            quarantine.verify_quarantine_candidate(output, original=original)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        _refresh_root_sums(output)


def test_standalone_rejects_evidence_substitution_and_extra_fields(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    report_path = output / "quarantine.json"
    manifest_path = output / "manifest.json"
    original_report = report_path.read_bytes()
    original_manifest = manifest_path.read_bytes()
    original_sums = (output / "SHA256SUMS.json").read_bytes()
    report = rec.read_json(report_path)
    for row in report["rows"]:
        row["batch"] = "PUBLIC_BATCH"
        row["registry_cluster_id"] = "public-cluster"
        row["registry_file_sha256"] = "0" * 64
        row["registry_manifest_sha256"] = "0" * 64
    report["registry_evidence"] = {}
    report_path.write_bytes(rec.json_bytes(report))
    manifest = rec.read_json(manifest_path)
    manifest["quarantine_file"]["sha256"] = rec.sha256_file(report_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="registry evidence missing|registry file binding mismatch|registry content binding mismatch"):
        quarantine.verify_quarantine_candidate(output)

    report_path.write_bytes(original_report)
    manifest_path.write_bytes(original_manifest)
    (output / "SHA256SUMS.json").write_bytes(original_sums)
    report = rec.read_json(report_path)
    report["rows"][0]["native_launch_allowed"] = True
    report_path.write_bytes(rec.json_bytes(report))
    manifest = rec.read_json(manifest_path)
    manifest["quarantine_file"]["sha256"] = rec.sha256_file(report_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="row schema fields mismatch"):
        quarantine.verify_quarantine_candidate(output)



def test_root_safety_metadata_cannot_be_weakened_or_contradicted(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    manifest_path = output / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    original_sums = (output / "SHA256SUMS.json").read_bytes()
    mutations = (
        ("blockers", ["reviewed"], "mandatory blockers mismatch"),
        ("candidate", {"directory": "candidate", "manifest_sha256": "0" * 64, "reconciliation_id": "0" * 64, "native_launch_allowed": True}, "candidate schema mismatch"),
        ("quarantine_file", {"file": "quarantine.json", "sha256": "0" * 64, "rows": 3, "components": 3, "wave3_certified": True}, "metadata schema mismatch"),
    )
    for key, value, error in mutations:
        manifest = rec.read_json(manifest_path)
        manifest[key] = value
        manifest_path.write_bytes(rec.json_bytes(manifest))
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match=error):
            quarantine.verify_quarantine_candidate(output, original=original)
        manifest_path.write_bytes(original_manifest)
        (output / "SHA256SUMS.json").write_bytes(original_sums)



def test_reconciliation_safety_fields_and_timestamps_are_bound(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    reconciliation_path = output / "candidate/reconciliation.json"
    original_reconciliation = reconciliation_path.read_bytes()
    reconciliation = rec.read_json(reconciliation_path)
    reconciliation["wave3_certified"] = True
    reconciliation["external_gates"] = "CERTIFIED"
    reconciliation["native_launch_clearance"] = "GRANTED"
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))
    candidate_manifest_path = output / "candidate/manifest.json"
    candidate_manifest = rec.read_json(candidate_manifest_path)
    candidate_manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    candidate_manifest_path.write_bytes(rec.json_bytes(candidate_manifest))
    candidate_sums_path = output / "candidate/SHA256SUMS.json"
    candidate_sums = rec.read_json(candidate_sums_path)
    candidate_sums["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    candidate_sums["files"] = {
        str(path.relative_to(output / "candidate")): rec.sha256_file(path)
        for path in (output / "candidate").rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    candidate_sums_path.write_bytes(rec.json_bytes(candidate_sums))
    root_manifest_path = output / "manifest.json"
    root_manifest = rec.read_json(root_manifest_path)
    root_manifest["candidate"]["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    root_manifest_path.write_bytes(rec.json_bytes(root_manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="reconciliation schema fields mismatch|unsupported reconciliation safety metadata"):
        quarantine.verify_quarantine_candidate(output, original=original)
    reconciliation_path.write_bytes(original_reconciliation)
    # Rebuild a fresh valid candidate for the independent timestamp mutation.
    shutil.rmtree(output)
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work-2")
    original = _capture_original(snapshot, root, totals)
    manifest_path = output / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["created_at"] = "1970-01-01T00:00:00Z"
    manifest_path.write_bytes(rec.json_bytes(manifest))
    _refresh_root_sums(output)
    with pytest.raises(rec.ReconciliationError, match="created_at mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)


def test_recipe_and_protected_reference_inventories_reject_auxiliary_payloads(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    existing_recipe = next((output / ".derivative/recipes").glob("*.json"))
    existing_reference = next((output / ".derivative/protected/ref").glob("*.jsonl"))
    mutations = (
        (output / ".derivative/protected/ref/auxiliary.jsonl", existing_reference),
        (output / ".derivative/protected/ref/nested/payload.jsonl", existing_reference),
        (output / ".derivative/recipes/nested/auxiliary.json", existing_recipe),
    )
    for target, source in mutations:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="protected-reference inventory mismatch|protected-reference directory entry|nested recipe directory payload|recipe inventory mismatch|recursive file inventory mismatch|recursive directory inventory mismatch"):
            quarantine.verify_quarantine_candidate(output, original=original)
        target.unlink()
        if target.parent.name == "nested":
            target.parent.rmdir()
        _refresh_root_sums(output)



def test_unlisted_root_derivative_and_snapshot_payloads_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    payload = original["source_lines"][("V2", "v2-r0")]
    for relative in (
        Path("v2.jsonl"), Path("nested/v2.jsonl"),
        Path(".derivative/v2.jsonl"), Path(".derivative/snapshot/v2.jsonl"),
        Path(".derivative/snapshot/nested/v2.jsonl"),
    ):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="recursive file inventory mismatch|recursive directory inventory mismatch"):
            quarantine.verify_quarantine_candidate(output, original=original)
        target.unlink()
        if target.parent != output and target.parent.name == "nested":
            target.parent.rmdir()
        _refresh_root_sums(output)


def test_preexisting_candidate_lock_is_not_absorbed_into_artifact(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "published/candidate"
    output.parent.mkdir()
    lock = output.parent / ".candidate.lock"
    lock.write_bytes(b"operator-owned-lock")
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["retained_rows"] == 6
    assert lock.read_bytes() == b"operator-owned-lock"
    assert not (output / ".candidate.lock").exists()
    assert ".candidate.lock" not in rec.read_json(output / "SHA256SUMS.json")["files"]
    quarantine.verify_quarantine_candidate(output, original=_capture_original(snapshot, root, totals))



def test_unrelated_operator_root_symlink_is_outside_declared_artifact_scope(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    unrelated = tmp_path / "unrelated-target"
    unrelated.write_text("operator documentation")
    (root / "UNRELATED.md").symlink_to(unrelated)
    original = _capture_original(snapshot, root, totals)
    assert (root / "UNRELATED.md").is_symlink()
    assert root / "UNRELATED.md" not in original["original_hashes"]
    output = tmp_path / "candidate-root"
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["retained_rows"] == 6


def test_declared_batch_symlink_is_still_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    target = tmp_path / "outside-registry.json"
    target.write_bytes((root / "B0-admitted/m3-split.json").read_bytes())
    registry = root / "B0-admitted/m3-split.json"
    registry.unlink()
    registry.symlink_to(target)
    with pytest.raises(rec.ReconciliationError, match="symlink forbidden"):
        quarantine._read_original(snapshot, root, totals)



def test_post_build_declared_file_symlink_swap_is_rejected_before_hashing(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    # Capture external evidence as the builder does for this standalone preservation test.
    declared = root / "B0-admitted/m3-split.json"
    external = tmp_path / "external-registry.json"
    declared.rename(external)
    declared.symlink_to(external)
    real_sha256 = rec.sha256_file

    def reject_symlink_target(path):
        if Path(path) == external:
            raise AssertionError("symlink target hashed before rejection")
        return real_sha256(path)

    monkeypatch.setattr(rec, "sha256_file", reject_symlink_target)
    with pytest.raises(rec.ReconciliationError, match="symlink forbidden|declared original file missing or symlinked"):
        quarantine.verify_quarantine_candidate(output, original=original)


def test_external_protected_and_shared_recipe_mutations_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    result = _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    assert result["verification"]["status"] == "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING"
    # Rebuild original mapping with the same external evidence capture contract.
    bundle_original = _capture_original(snapshot, root, totals)
    for path in sorted(bundle_original["external_evidence_paths"]):
        original_bytes = path.read_bytes()
        path.write_bytes(original_bytes + b" ")
        with pytest.raises(rec.ReconciliationError, match="original artifact bytes changed|declared original file inventory changed|required original file classification changed|original recipe file hash mismatch|original recipe canonical hash mismatch|original protected manifest identity mismatch"):
            quarantine.verify_quarantine_candidate(output, original=bundle_original)
        path.write_bytes(original_bytes)



def test_auxiliary_original_evidence_manifest_cannot_be_erased_or_aliased(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    auxiliary = root / "B0-admitted/auxiliary.jsonl"
    original = _capture_original(snapshot, root, totals)
    auxiliary.write_bytes(original["source_lines"][("V2", "v2-r0")])
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    # Add builder-captured external evidence to the fresh mapping.
    manifest_path = output / "manifest.json"
    original_manifest = manifest_path.read_bytes()
    original_sums = (output / "SHA256SUMS.json").read_bytes()
    for mutation in ("erase", "alias", "extra"):
        manifest = rec.read_json(manifest_path)
        if mutation == "erase":
            manifest["auxiliary_original_evidence"]["files"] = []
        elif mutation == "alias":
            manifest["auxiliary_original_evidence"]["files"][0]["path"] += "/../auxiliary.jsonl"
        else:
            manifest["auxiliary_original_evidence"]["native_launch_allowed"] = True
        manifest_path.write_bytes(rec.json_bytes(manifest))
        _refresh_root_sums(output)
        with pytest.raises(rec.ReconciliationError, match="auxiliary original evidence manifest mismatch"):
            quarantine.verify_quarantine_candidate(output, original=original)
        manifest_path.write_bytes(original_manifest)
        (output / "SHA256SUMS.json").write_bytes(original_sums)



def test_empty_auxiliary_directory_addition_and_removal_are_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    empty = root / "B0-admitted/empty/nested"
    empty.mkdir(parents=True)
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    original = _capture_original(snapshot, root, totals)
    empty.rmdir()
    empty.parent.rmdir()
    with pytest.raises(rec.ReconciliationError, match="original directory inventory changed|auxiliary original directory inventory changed|auxiliary original evidence manifest mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)
    empty.mkdir(parents=True)
    assert quarantine.verify_quarantine_candidate(output, original=original)["status"] == "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING"
    new_empty = root / "B0-admitted/new-empty/nested"
    new_empty.mkdir(parents=True)
    with pytest.raises(rec.ReconciliationError, match="original directory inventory changed|auxiliary original directory inventory changed|auxiliary original evidence manifest mismatch"):
        quarantine.verify_quarantine_candidate(output, original=original)



def test_fresh_original_mapping_cannot_claim_full_external_preservation(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    fresh = quarantine._read_original(snapshot, root, totals)
    assert "external_evidence_paths" not in fresh
    with pytest.raises(rec.ReconciliationError, match="lacks captured external evidence"):
        quarantine.verify_quarantine_candidate(output, original=fresh)
    captured = _capture_original(snapshot, root, totals)
    assert quarantine.verify_quarantine_candidate(output, original=captured)["original_evidence_status"] == "RECOMPUTED_AND_UNCHANGED"
    protected = root / "protected_hashes.json"
    protected.unlink()
    with pytest.raises(rec.ReconciliationError, match="external evidence file missing|expected external evidence file missing|declared original file inventory changed|original artifact bytes changed|protected manifest identity mismatch"):
        quarantine.verify_quarantine_candidate(output, original=captured)



def test_incomplete_external_evidence_capture_is_rejected(tmp_path):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    recipe = snapshot.parent / "recipes/recipe.fixture.json"
    original_bytes = recipe.read_bytes()
    captured = quarantine._read_original(snapshot, root, totals)
    quarantine.capture_external_evidence(
        captured, recipe_paths=[], protected_manifest=root / "protected_hashes.json", protected_dir=root / "protected_refs",
    )
    recipe.write_bytes(original_bytes + b" ")
    with pytest.raises(rec.ReconciliationError, match="external evidence set is incomplete|recipe evidence set mismatch|recipe file hash mismatch|recipe canonical hash mismatch"):
        quarantine.verify_quarantine_candidate(output, original=captured)
    recipe.write_bytes(original_bytes)

    reduced_manifest = root / "protected_hashes.json"
    manifest_bytes = reduced_manifest.read_bytes()
    reduced = rec.read_json(reduced_manifest)
    omitted_name = next(iter(reduced))
    omitted_path = root / "protected_refs" / omitted_name
    omitted_bytes = omitted_path.read_bytes()
    reduced.pop(omitted_name)
    reduced_manifest.write_bytes(rec.json_bytes(reduced))
    captured = quarantine._read_original(snapshot, root, totals)
    quarantine.capture_external_evidence(
        captured, recipe_paths=[recipe], protected_manifest=reduced_manifest, protected_dir=root / "protected_refs",
    )
    omitted_path.write_bytes(omitted_bytes + b" ")
    with pytest.raises(rec.ReconciliationError, match="protected manifest identity mismatch|protected reference set mismatch|external evidence set is incomplete|original artifact bytes changed"):
        quarantine.verify_quarantine_candidate(output, original=captured)
    omitted_path.write_bytes(omitted_bytes)
    reduced_manifest.write_bytes(manifest_bytes)


def _install_near_union_metadata(root, monkeypatch, tmp_path):
    """Install near-union artifacts using the fixture's own assignment digest."""
    candidate = root / "candidate"
    manifest_path = candidate / "manifest.json"
    reconciliation_path = candidate / "reconciliation.json"
    manifest = rec.read_json(manifest_path)
    reconciliation = rec.read_json(reconciliation_path)
    component_count = len(rec.read_jsonl(candidate / "components.jsonl"))
    assignment = rec.read_json(candidate / "assignment.json")
    assignment_digest = rec.sha256_bytes(rec._assignment_canonical(assignment))
    root_sha = rec.sha256_file(root / "manifest.json")
    candidate_sha = rec.sha256_file(manifest_path)
    counts = {role: manifest["counts"][role] for role in quarantine.ROLES}
    verification = {
        "schema": quarantine.NEAR_UNION_VERIFICATION_SCHEMA,
        "status": "PASS",
        "structural_acceptance": {"status": "PASS"},
        "exact_role_counts": counts,
        "moved_against_before_role": 0,
        "moved_against_prior_role": 0,
        "production_moved_rows_formula_prior_role": 0,
        "assignment_digest": assignment_digest,
        "cross_role_near_pair_count": 0,
        "cross_role_near_pairs": [],
        "recomputed_pair_counts_before_assignment": {"train|model_selection": 0, "train|eval": 0, "model_selection|eval": 0},
        "near_edge_count_verified": 9510,
        "baseline_note": "fixture",
        "native_launch_allowed": False,
    }
    evidence = {
        "schema": quarantine.NEAR_UNION_EVIDENCE_SCHEMA,
        "component_rule": rec.COMPONENT_RULE_VERSION,
        "near_union_rule": "krino.v3.whole_component/v1+near_union_evidence/v1",
        "source_component_count": component_count,
        "near_union_component_count": component_count,
        "near_edge_count": 9510,
        "near_edges_internal": True,
        "pair_sha256": quarantine.NEAR_UNION_PAIRS_SHA256,
        "threshold": 0.7,
        "shingle_chars": 5,
        "directions": "both directions per operational role pair, normalized undirected endpoints",
        "member_order": "lexicographic row ID",
        "component_id_contract": "rc1:+SHA256(canonical_bytes({rule: krino.v3.whole_component/v1, member_ids: sorted_member_ids}))",
        "selected_mapping_path": str(tmp_path / "selected-v3-mapping.json"),
        "selected_mapping_sha256": quarantine.NEAR_UNION_MAPPING_SHA256,
        "selected_pairs_path": str(tmp_path / "selected-v3-pairs.json"),
        "selected_pairs_sha256": quarantine.NEAR_UNION_PAIRS_SHA256,
        "source_candidate_fingerprints": {
            "manifest.json": root_sha,
            "candidate/manifest.json": candidate_sha,
        },
        "source_byte_bindings": {},
        "assignment_verification": verification,
        "external_gates": "PENDING_NOT_CERTIFIED",
        "independent_heldout_exported": False,
        "native_launch_allowed": False,
        "native_launch_clearance": "NOT_GRANTED",
    }
    evidence_path = candidate / "near-union-evidence.json"
    verification_path = candidate / "near-union-assignment-verification.json"
    evidence_path.write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")
    verification_path.write_text(json.dumps(verification, indent=1, sort_keys=True) + "\n")
    manifest["near_union_evidence"] = {"file": evidence_path.name, "schema": quarantine.NEAR_UNION_EVIDENCE_SCHEMA, "sha256": rec.sha256_file(evidence_path)}
    manifest["near_union_assignment_verification"] = {"file": verification_path.name, "sha256": rec.sha256_file(verification_path), "status": "PASS", "cross_role_near_pair_count": 0, "moved_against_before_role": 0, "moved_against_prior_role": 0}
    reconciliation["near_union_evidence"] = manifest["near_union_evidence"]
    reconciliation["near_union_assignment_verification"] = manifest["near_union_assignment_verification"]
    root_manifest = rec.read_json(root / "manifest.json")
    root_manifest["near_union_evidence"] = manifest["near_union_evidence"]
    root_manifest["near_union_assignment_verification"] = manifest["near_union_assignment_verification"]
    reconciliation_path.write_text(json.dumps(reconciliation, indent=1, sort_keys=True) + "\n")
    if "reconciliation_file" in manifest:
        manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (root / "manifest.json").write_text(json.dumps(root_manifest, indent=1, sort_keys=True) + "\n")
    monkeypatch.setattr(quarantine, "NEAR_UNION_COMPONENTS", component_count)
    monkeypatch.setattr(quarantine, "NEAR_UNION_MOVED_BEFORE", 0)
    monkeypatch.setattr(quarantine, "NEAR_UNION_MOVED_PRIOR", 0)
    monkeypatch.setattr(quarantine, "NEAR_UNION_COUNTS", counts)
    monkeypatch.setattr(quarantine, "NEAR_UNION_ASSIGNMENT_SHA256", assignment_digest)
    monkeypatch.setattr(quarantine, "NEAR_UNION_SOURCE_ROOT_SHA256", root_sha)
    monkeypatch.setattr(quarantine, "NEAR_UNION_SOURCE_CANDIDATE_SHA256", candidate_sha)
    return evidence, verification


def _refresh_sums(root):
    candidate = root / "candidate"
    sums = rec.read_json(candidate / "SHA256SUMS.json")
    sums["manifest_sha256"] = rec.sha256_file(candidate / "manifest.json")
    sums["files"] = {
        str(path.relative_to(candidate)): rec.sha256_file(path)
        for path in sorted(candidate.rglob("*")) if path.is_file() and path.name != "SHA256SUMS.json"
    }
    (candidate / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1, sort_keys=True) + "\n")
    root_manifest_path = root / "manifest.json"
    root_manifest = rec.read_json(root_manifest_path)
    root_manifest["candidate"]["manifest_sha256"] = rec.sha256_file(candidate / "manifest.json")
    root_manifest_path.write_text(json.dumps(root_manifest, indent=1, sort_keys=True) + "\n")
    (root / "SHA256SUMS.json").write_text(json.dumps(quarantine._root_sums(root), indent=1, sort_keys=True) + "\n")


def test_near_union_metadata_is_strict_and_hash_bound(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    _evidence, _verification = _install_near_union_metadata(output, monkeypatch, tmp_path)
    _refresh_sums(output)
    result = quarantine.verify_quarantine_candidate(output)
    assert result["status"] == "LIMITED_STATIC_PASS_ORIGINAL_RECOMPUTATION_REQUIRED"
    assert result["native_launch_allowed"] is False

    # Any extra root field beyond the pinned pair is rejected.
    manifest_path = output / "manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["unexpected"] = True
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    _refresh_sums(output)
    with pytest.raises(Exception, match="root schema fields"):
        quarantine.verify_quarantine_candidate(output)


def test_legacy_candidate_still_rejects_unexpected_near_union_files(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    candidate = output / "candidate"
    (candidate / "near-union-evidence.json").write_text("{}\n")
    _refresh_sums(output)
    with pytest.raises(Exception, match="near-union|inventory"):
        quarantine.verify_quarantine_candidate(output)


def test_near_union_rejects_mutated_evidence_and_assignment(tmp_path, monkeypatch):
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    evidence, _verification = _install_near_union_metadata(output, monkeypatch, tmp_path)
    _refresh_sums(output)
    assert quarantine.verify_quarantine_candidate(output)["native_launch_allowed"] is False

    evidence_path = output / "candidate" / "near-union-evidence.json"
    evidence = rec.read_json(evidence_path)
    evidence["near_edge_count"] = 9511
    evidence_path.write_text(json.dumps(evidence, indent=1, sort_keys=True) + "\n")
    _refresh_sums(output)
    with pytest.raises(Exception, match="near-union|edge"):
        quarantine.verify_quarantine_candidate(output)


def test_near_union_builder_must_rebind_reconciliation_file_after_evidence_rewrite(tmp_path, monkeypatch):
    """Builder rebind order leaves a stale reconciliation_file SHA-256.

    The near-union writer updates manifest.reconciliation_file.sha256 and then
    rewrites reconciliation.json while rebinding near-union evidence paths,
    without refreshing that hash again. Independent verification must reject
    the stale binding.
    """
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    _install_near_union_metadata(output, monkeypatch, tmp_path)
    _refresh_sums(output)
    assert quarantine.verify_quarantine_candidate(output)["native_launch_allowed"] is False

    candidate = output / "candidate"
    reconciliation_path = candidate / "reconciliation.json"
    manifest_path = candidate / "manifest.json"
    # Simulate rebind_near_union_evidence: rewrite reconciliation after the
    # manifest hash was bound, changing its bytes.
    reconciliation = rec.read_json(reconciliation_path)
    reconciliation["near_union_evidence"] = {
        **reconciliation["near_union_evidence"],
        "sha256": "1" * 64,
    }
    reconciliation_path.write_text(json.dumps(reconciliation, indent=1, sort_keys=True) + "\n")
    _refresh_sums(output)
    with pytest.raises(Exception, match="reconciliation hash|near-union reconciliation evidence"):
        quarantine.verify_quarantine_candidate(output)


def test_near_union_builder_must_preserve_root_implementation_hash(tmp_path, monkeypatch):
    """Builder refresh_outer_root_metadata drops registry_quarantine.py binding."""
    snapshot, root, totals, _ = _make_input(tmp_path / "input")
    output = tmp_path / "candidate-root"
    _build(tmp_path, snapshot, root, totals, output, tmp_path / "work")
    _install_near_union_metadata(output, monkeypatch, tmp_path)
    _refresh_sums(output)
    assert quarantine.verify_quarantine_candidate(output)["native_launch_allowed"] is False

    root_manifest_path = output / "manifest.json"
    root_manifest = rec.read_json(root_manifest_path)
    reconciliation = rec.read_json(output / "candidate" / "reconciliation.json")
    root_manifest["implementation_sha256"] = dict(reconciliation["implementation_sha256"])
    root_manifest_path.write_text(json.dumps(root_manifest, indent=1, sort_keys=True) + "\n")
    _refresh_sums(output)
    with pytest.raises(Exception, match="implementation hash"):
        quarantine.verify_quarantine_candidate(output)
