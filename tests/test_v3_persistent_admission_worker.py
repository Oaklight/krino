import json
import pytest

from data.v3.persistent_admission_worker import (
    corpus_dir_name,
    ensure_dedup_chain,
    merge_verification,
    sha256_file,
    strict_complete,
    validate_admission_report,
)


def test_dedup_chain_is_idempotent_and_verifies_hashes(tmp_path):
    root = tmp_path
    previous = "scale-r6"
    batch = "scale-r7"
    previous_corpus = root / corpus_dir_name(previous)
    previous_corpus.mkdir()
    (previous_corpus / "corpus-a.jsonl").write_text("a\n")
    digest = sha256_file(previous_corpus / "corpus-a.jsonl")
    (root / f"wave3-{previous}-dedup-hashes.json").write_text(json.dumps({"corpus-a.jsonl": digest}))
    previous_rows = root / f"wave3-{previous}-merged" / "rows.jsonl"
    previous_rows.parent.mkdir()
    previous_rows.write_text("row\n")
    rows_hash = sha256_file(previous_rows)
    dedup_path, corpus_dir, dedup = ensure_dedup_chain(root, batch, previous, previous_rows, rows_hash)
    assert dedup["corpus-a.jsonl"] == digest
    assert dedup[f"wave3-{previous}-rows.jsonl"] == sha256_file(previous_rows)
    assert (corpus_dir / "corpus-a.jsonl").is_symlink()
    first = dedup_path.read_bytes()
    again_path, again_dir, again = ensure_dedup_chain(root, batch, previous, previous_rows, rows_hash)
    assert again_path == dedup_path
    assert again_dir == corpus_dir
    assert again == dedup
    assert dedup_path.read_bytes() == first


def test_merge_verification_reuses_matching_existing_report(tmp_path):
    root = tmp_path
    merged = root / "merged"
    merged.mkdir()
    (merged / "prompts.jsonl").write_text("p\n")
    (merged / "calls.jsonl").write_text("c\n")
    evidence = {
        "prompts_sha256": sha256_file(merged / "prompts.jsonl"),
        "ledger_sha256": sha256_file(merged / "calls.jsonl"),
    }
    (merged / "generation_admission_evidence.json").write_text(json.dumps(evidence))
    path = merge_verification(root, "hs1", merged)
    first = path.read_bytes()
    assert merge_verification(root, "hs1", merged) == path
    assert path.read_bytes() == first


def test_strict_completion_rejects_truthy_and_missing_markers():
    assert strict_complete({"complete": True}) is True
    assert strict_complete({"complete": "true"}) is False
    assert strict_complete({"complete": 1}) is False
    assert strict_complete({}) is False


def test_admission_report_requires_current_hash_bindings(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    for name in ("rows.jsonl", "manifest.json", "prompts.jsonl", "calls.jsonl"):
        (merged / name).write_text(name)
    final = tmp_path / "final.json"
    artifacts = {
        "prompts.jsonl": sha256_file(merged / "prompts.jsonl"),
        "calls.jsonl": sha256_file(merged / "calls.jsonl"),
        "generation_admission_evidence.json": "missing",
        "rows.jsonl": sha256_file(merged / "rows.jsonl"),
        "rejected.jsonl": "missing",
        "manifest.json": sha256_file(merged / "manifest.json"),
    }
    (merged / "generation_admission_evidence.json").write_text("evidence")
    (merged / "rejected.jsonl").write_text("rejected")
    artifacts["generation_admission_evidence.json"] = sha256_file(merged / "generation_admission_evidence.json")
    artifacts["rejected.jsonl"] = sha256_file(merged / "rejected.jsonl")
    final.write_text(json.dumps({"verification": "PASS", "artifact_sha256": artifacts}))
    report = tmp_path / "admission.json"
    report.write_text(json.dumps({
        "verification": "PASS",
        "batch_id": "wave3-hs1",
        "inputs": {
            "source_rows_sha256": sha256_file(merged / "rows.jsonl"),
            "source_manifest_sha256": sha256_file(merged / "manifest.json"),
            "source_prompts_sha256": sha256_file(merged / "prompts.jsonl"),
            "source_ledger_sha256": sha256_file(merged / "calls.jsonl"),
            "final_verification_sha256": sha256_file(final),
        },
    }))
    validate_admission_report(report, "hs1", merged, final)
    (merged / "rows.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="binding mismatch|artifact mismatch"):
        validate_admission_report(report, "hs1", merged, final)
