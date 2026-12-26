import hashlib
import json
from data.v3.legacy_reconciliation import (
    canonical_sha256,
    pretty_sha256,
    reconcile_legacy_report,
    sha256_file,
)
from data.v3 import registry as REG


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _prompt(prompt_id="p1"):
    return {
        "prompt_id": prompt_id,
        "task": "noul",
        "state": "Table:\nlabel | x\na | 1\nIntent: pick the statement.\nStatement: a has x = 1.",
        "records": [{"label": "a", "attrs": {"x": "1"}}],
        "gold": {"kind": "program_gold", "check": "exact_bool_match", "value": True},
        "constraint_attrs": ["x"],
    }


def _generation(prompt, answer=True):
    return {
        "prompt_id": prompt["prompt_id"],
        "attempt": 1,
        "status": "ok",
        "answer": answer,
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }


def _manifest(batch_id, accepted=1):
    rows = []
    for index in range(accepted):
        row_id = f"{batch_id}:{index}"
        rows.append({
            "row_id": row_id,
            "source_id": "seed:fixture",
            "task_type": "noul",
            "content_sha256": hashlib.sha256(row_id.encode()).hexdigest(),
            "cluster_id": f"c:{index}",
            "state": "accepted",
            "split": "train",
            "tags": [],
        })
    return REG.seal({
        "schema_version": 1,
        "kind": "v3_batch_manifest",
        "batch_id": batch_id,
        "recipe_sha256": "0" * 64,
        "catalog_sha256": "0" * 64,
        "parent_sha256": None,
        "changes": [],
        "screening": {"exact_dedup": True, "protected_hash_count": 1, "unprotected": False},
        "rows": rows,
    })


def _fixture(tmp_path, batch_id="C014", exact=1, accepted=1, include_counts=True):
    batch = tmp_path / "wave3_alcf" / "public_seeds" / "continuous" / batch_id
    admitted = tmp_path / "wave3_alcf" / f"{batch_id}-admitted"
    prompt = _prompt()
    _write_jsonl(batch / "prompts.jsonl", [prompt])
    _write_jsonl(batch / "generations.jsonl", [_generation(prompt)])
    complete = {
        "complete": True,
        "exact_gold": exact,
        "failed_prompts": 1 - exact,
        "failed_prompt_ids": [] if exact else [prompt["prompt_id"]],
    }
    _write_json(batch / "COMPLETE.json", complete)
    manifest = _manifest(batch_id, accepted)
    _write_json(admitted / "m3-split.json", manifest)
    artifacts = {
        name: sha256_file(batch / name)
        for name in ("prompts.jsonl", "generations.jsonl", "COMPLETE.json")
    }
    report = {
        "schema": "krino.v3.seed_scenario_admission/v1",
        "verification": "PASS",
        "batch_id": batch_id,
        "artifact_sha256": artifacts,
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": sha256_file(admitted / "m3-split.json"),
        "accepted_by_type": {"noul": accepted} if accepted else {},
        "accepted_by_split": {"train": accepted} if accepted else {},
    }
    if include_counts:
        report.update(independent_exact_gold=exact, registry_accepted=accepted)
    report_path = admitted / "admission-verification.json"
    _write_json(report_path, report)
    checkpoint = tmp_path / "wave3_alcf" / "shared" / "checkpoint.json"
    entry = {
        "batch": batch_id,
        "accepted": accepted,
        "by_task": {"noul": accepted} if accepted else {},
        "by_split": {"train": accepted} if accepted else {},
        "manifest_file_sha256": sha256_file(admitted / "m3-split.json"),
        "manifest_sha256": manifest["manifest_sha256"],
        "report_file_sha256": sha256_file(report_path),
        "report_self_hash": "not_present",
        "directory": f"{batch_id}-admitted",
    }
    _write_json(checkpoint, {"public_batches": [entry]})
    return report_path, batch, admitted, checkpoint, report


def test_healthy_legacy_report_verifies_with_checkpoint(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "verified"
    assert result["schema"] == "krino.v3.legacy_reconciliation/v1"
    assert result["restoration_authorized"] is False
    assert result["evidence"]["reconstructed_fields"]["independent_exact_gold"] == 1
    assert result["evidence"]["reconstructed_fields"]["registry_accepted"] == 1
    assert result["evidence"]["manifest"]["file_sha256"] != result["evidence"]["manifest"]["canonical_content_sha256"]


def test_explicit_zero_rejected_before_missing_fields_or_sidecar(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path, batch_id="C015", exact=0, accepted=0)
    report.pop("independent_exact_gold")
    report.pop("registry_accepted")
    report_path.write_text(json.dumps(report))
    result = reconcile_legacy_report(
        report_path, batch, admitted, checkpoint_path=checkpoint, expected_sha256=sha256_file(report_path)
    )
    assert result["status"] == "rejected"
    assert any("C015 PASS/0" in reason for reason in result["reasons"])
    assert any("expected sidecar SHA256" not in reason for reason in result["reasons"])


def test_missing_counts_reconstructed_from_verified_evidence(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path, include_counts=False)
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "verified", result["reasons"]
    assert result["evidence"]["reconstructed_fields"]["independent_exact_gold"] == 1
    assert result["evidence"]["reconstructed_fields"]["registry_accepted"] == 1


def test_bool_counts_are_not_positive_ints(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path)
    report["independent_exact_gold"] = True
    report["registry_accepted"] = False
    report_path.write_text(json.dumps(report))
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("bool is forbidden" in reason for reason in result["reasons"])


def test_expected_sha_mismatch_rejected(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    result = reconcile_legacy_report(
        report_path, batch, admitted, checkpoint_path=checkpoint, expected_sha256="0" * 64
    )
    assert result["status"] == "rejected"
    assert result["reasons"] == ["expected sidecar SHA256 does not match original report bytes"]


def test_valid_expected_sha_binds_original_report_bytes(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    result = reconcile_legacy_report(
        report_path, batch, admitted, checkpoint_path=checkpoint, expected_sha256=sha256_file(report_path)
    )
    assert result["status"] == "verified"
    assert result["evidence"]["original_report_file_sha256"] == sha256_file(report_path)


def test_present_conflicting_counts_cannot_be_overridden(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path)
    report["independent_exact_gold"] = 99
    report_path.write_text(json.dumps(report))
    checkpoint_data = json.loads(checkpoint.read_text())
    checkpoint_data["public_batches"][0]["report_file_sha256"] = sha256_file(report_path)
    checkpoint.write_text(json.dumps(checkpoint_data))
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("differs from independent recomputation" in reason for reason in result["reasons"])


def test_present_conflicting_registry_count_cannot_be_overridden(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path)
    report["registry_accepted"] = 99
    report_path.write_text(json.dumps(report))
    checkpoint_data = json.loads(checkpoint.read_text())
    checkpoint_data["public_batches"][0]["report_file_sha256"] = sha256_file(report_path)
    checkpoint.write_text(json.dumps(checkpoint_data))
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("registry_accepted" in reason for reason in result["reasons"])


def test_decision_counts_rejects_reused_report_hash_across_batches(tmp_path):
    from data.v3.seed_scenario_admission import _decision_counts

    first_path, first_batch, first_admitted, checkpoint, _ = _fixture(tmp_path, batch_id="C013")
    first_checkpoint = json.loads(checkpoint.read_text())
    second_path, second_batch, second_admitted, _, _ = _fixture(tmp_path, batch_id="C014")
    second_checkpoint = json.loads(checkpoint.read_text())
    first_checkpoint["public_batches"].append(second_checkpoint["public_batches"][0])
    _write_json(checkpoint, first_checkpoint)
    source_root = tmp_path / "public_seeds" / "continuous"
    for batch_id, source in (("C013", first_batch), ("C014", second_batch)):
        destination = source_root / batch_id
        destination.mkdir(parents=True)
        for name in ("prompts.jsonl", "generations.jsonl", "COMPLETE.json"):
            (destination / name).write_bytes((source / name).read_bytes())
    first_source = source_root / "C013"
    second_source = source_root / "C014"
    first_report = json.loads(first_path.read_text())
    second_report = json.loads(second_path.read_text())
    reused_hash = sha256_file(first_path)
    assert reused_hash != sha256_file(second_path)
    assert _decision_counts(
        first_report, first_path, first_source, first_admitted,
        checkpoint, reused_hash, checkpoint,
    )[:2] == (1, 1)
    try:
        _decision_counts(
            second_report, second_path, second_source, second_admitted,
            checkpoint, reused_hash, checkpoint,
        )
    except ValueError as exc:
        assert "expected sidecar SHA256" in str(exc)
    else:
        raise AssertionError("one report hash was accepted for a distinct report")


def test_absent_counts_do_not_reconstruct_actual_zero_as_verified(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(
        tmp_path, exact=0, accepted=0, include_counts=False,
    )
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("reconstructed" in reason for reason in result["reasons"])


def test_unknown_cross_batch_evidence_quarantined(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    other = tmp_path / "other.json"
    other.write_text("{}")
    result = reconcile_legacy_report(
        report_path, batch, admitted, checkpoint_path=checkpoint, known_manifest_paths=[other]
    )
    assert result["status"] == "quarantined"
    assert result["evidence"]["cross_batch_review_required"] is True


def test_missing_checkpoint_quarantined_not_verified(tmp_path):
    report_path, batch, admitted, _, _ = _fixture(tmp_path)
    result = reconcile_legacy_report(report_path, batch, admitted)
    assert result["status"] == "quarantined"
    assert result["restoration_authorized"] is False


def test_hash_mismatched_manifest_rejected(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    manifest_path = admitted / "m3-split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["row_count"] = 99
    manifest_path.write_text(json.dumps(manifest))
    result = reconcile_legacy_report(report_path, batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("canonical content hash mismatch" in reason for reason in result["reasons"])


def test_file_and_canonical_hash_contracts_are_distinct():
    value = {"b": 1, "a": 2}
    assert canonical_sha256(value) != pretty_sha256(value)
    assert canonical_sha256(value) == canonical_sha256({"a": 2, "b": 1})



def test_copied_report_path_substitution_rejected(tmp_path):
    report_path, batch, admitted, checkpoint, report = _fixture(tmp_path, include_counts=False)
    copied_dir = tmp_path / "copied" / "C014-admitted"
    copied_dir.mkdir(parents=True)
    copied_report = copied_dir / "admission-verification.json"
    copied_report.write_bytes(report_path.read_bytes())
    result = reconcile_legacy_report(
        copied_report,
        batch,
        copied_dir,
        checkpoint_path=checkpoint,
        expected_sha256=sha256_file(copied_report),
    )
    assert result["status"] == "rejected"
    assert any("admitted_dir" in reason or "report_path" in reason for reason in result["reasons"])
    assert result["restoration_authorized"] is False


def test_copied_source_batch_dir_substitution_rejected(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    copied_batch = tmp_path / "copied-source" / "C014"
    copied_batch.mkdir(parents=True)
    for name in ("prompts.jsonl", "generations.jsonl", "COMPLETE.json"):
        (copied_batch / name).write_bytes((batch / name).read_bytes())
    result = reconcile_legacy_report(report_path, copied_batch, admitted, checkpoint_path=checkpoint)
    assert result["status"] == "rejected"
    assert any("batch_dir" in reason for reason in result["reasons"])



def test_actual_v3_public_seeds_sibling_layout_accepted(tmp_path):
    report_path, batch, admitted, checkpoint, _ = _fixture(tmp_path)
    production_root = tmp_path / "v3"
    production_batch = production_root / "public_seeds" / "continuous" / "C014"
    production_batch.mkdir(parents=True)
    for name in ("prompts.jsonl", "generations.jsonl", "COMPLETE.json"):
        (production_batch / name).write_bytes((batch / name).read_bytes())
    production_checkpoint = production_root / "wave3_alcf" / "shared" / "checkpoint.json"
    production_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    production_checkpoint.write_bytes(checkpoint.read_bytes())
    production_admitted = production_root / "wave3_alcf" / "C014-admitted"
    production_admitted.mkdir(parents=True)
    for name in ("admission-verification.json", "m3-split.json"):
        (production_admitted / name).write_bytes((admitted / name).read_bytes())
    production_report = production_admitted / "admission-verification.json"
    result = reconcile_legacy_report(
        production_report,
        production_batch,
        production_admitted,
        checkpoint_path=production_checkpoint,
    )
    assert result["status"] == "verified", result["reasons"]
    assert result["restoration_authorized"] is False
