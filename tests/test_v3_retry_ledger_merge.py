import json
import pytest

from data.v3.retry_ledger_merge import merge_batch, sha256_file


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _evidence(prompts, calls):
    return {
        "prompts_sha256": sha256_file(prompts),
        "ledger_sha256": sha256_file(calls),
        "owner_decision_canonical_sha256": "owner",
        "owner_decision_file_sha256": "file",
    }


def _fixture(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    prompts = [
        {"prompt_id": "p1", "task": "noul", "state": "state", "generator": "old", "solver": "s1"},
        {"prompt_id": "p2", "task": "noul", "state": "state2", "generator": "old", "solver": "s1"},
    ]
    calls = [
        {"key": "p1|gen", "ok": False, "status": "http_502"},
        {"key": "p2|gen", "ok": True, "value": 1},
    ]
    _write_jsonl(original / "prompts.jsonl", prompts)
    _write_jsonl(original / "calls.jsonl", calls)
    (original / "generation_admission_evidence.json").write_text(json.dumps(_evidence(original / "prompts.jsonl", original / "calls.jsonl")))

    retry = tmp_path / "retry"
    shard = retry / "shard-000-of-001"
    retry_prompts = [{"prompt_id": "p1", "task": "noul", "state": "changed retry state", "generator": "new", "solver": "s2", "recovery": {"reason": "502"}}]
    retry_calls = [{"key": "p1|gen", "ok": True, "value": 2}]
    _write_jsonl(shard / "prompts.jsonl", retry_prompts)
    _write_jsonl(shard / "calls.jsonl", retry_calls)
    (shard / "generation_admission_evidence.json").write_text(json.dumps({"prompts_sha256": sha256_file(shard / "prompts.jsonl"), "ledger_sha256": sha256_file(shard / "calls.jsonl")}))
    manifest = {"failed_prompt_ids": ["p1"], "shards": [shard.name]}
    (retry / "recovery_manifest.json").write_text(json.dumps(manifest))
    complete = {
        "complete": True,
        "recovery_manifest_sha256": sha256_file(retry / "recovery_manifest.json"),
        "files": {shard.name: {name: sha256_file(shard / name) for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json")}},
    }
    (retry / "COMPLETE.json").write_text(json.dumps(complete))
    return original, retry


def test_retry_merge_deduplicates_and_preserves_original(tmp_path):
    original, retry = _fixture(tmp_path)
    out = tmp_path / "out"
    result = merge_batch(original, retry, out)
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
    assert len(prompts) == 2
    p1 = next(row for row in prompts if row["prompt_id"] == "p1")
    assert p1["generator"] == "new"
    assert p1["solver"] == "s2"
    assert p1["state"] == "changed retry state"
    assert p1["recovery"]["original_generator"] == "old"
    assert p1["recovery"]["original_solver"] == "s1"
    assert p1["recovery"]["retry_generator"] == "new"
    assert p1["recovery"]["retry_solver"] == "s2"
    assert p1["recovery"]["retry_prompt_sha256"]
    assert len(calls) == 2
    assert next(row for row in calls if row["key"] == "p1|gen")["ok"] is True
    assert result["replaced_failed_records"] == 1
    # Untouched prompt serialization must remain byte-identical so request
    # fingerprints do not change.
    original_lines = (original / "prompts.jsonl").read_text().splitlines()
    merged_lines = (out / "prompts.jsonl").read_text().splitlines()
    assert merged_lines[1] == original_lines[1]
    evidence = json.loads((out / "generation_admission_evidence.json").read_text())
    assert evidence["retry_merge"]["recovery_manifest_sha256"] == sha256_file(retry / "recovery_manifest.json")
    assert evidence["retry_merge"]["complete_sha256"] == sha256_file(retry / "COMPLETE.json")
    # Original files are untouched.
    assert json.loads((original / "prompts.jsonl").read_text().splitlines()[0])["generator"] == "old"
    with pytest.raises(ValueError, match="refuses overwrite"):
        merge_batch(original, retry, out)


def test_retry_merge_rejects_undeclared_prompt(tmp_path):
    original, retry = _fixture(tmp_path)
    manifest_path = retry / "recovery_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["failed_prompt_ids"] = ["p2"]
    manifest_path.write_text(json.dumps(manifest))
    complete_path = retry / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["recovery_manifest_sha256"] = sha256_file(manifest_path)
    complete_path.write_text(json.dumps(complete))
    with pytest.raises(ValueError, match="not declared failed|do not equal"):
        merge_batch(original, retry, tmp_path / "out")
