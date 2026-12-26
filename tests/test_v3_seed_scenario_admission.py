import hashlib
import json

import pytest

from data.v3.seed_scenario_admission import (
    latest_generations,
    recompute_gold,
    to_typed_question,
    verify_artifacts,
    verify_existing_admission,
    write_verification_report,
)


def _prompt(task="choice"):
    if task == "choice":
        state = """Source: fixture (MIT).
Table:
label | method | path_segment
GET /a | GET | a
POST /b | POST | b
Intent: pick the single item that satisfies every constraint: method = GET and path_segment = a.
Candidates: GET /a; POST /b.
Return exactly one JSON object {"answer": "<candidate label>"} and nothing else."""
        return {
            "prompt_id": "S:choice:00000",
            "task": task,
            "state": state,
            "records": [
                {"label": "GET /a", "attrs": {"method": "GET", "path_segment": "a"}},
                {"label": "POST /b", "attrs": {"method": "POST", "path_segment": "b"}},
            ],
            "constraint_attrs": ["method", "path_segment"],
            "gold": {"kind": "program_gold", "value": "GET /a", "check": "exact_label_match"},
            "source_name": "fixture",
            "source_kind": "api_tool_spec",
            "license_id": "MIT",
            "license_verdict": "permissive",
            "domain": "api_schema",
            "operation": "schema_validate",
            "semantic_complexity": "low",
            "family": "fixture",
            "template_id": "fixture/choice/v1",
            "provenance": {"seed_id": "s1", "record_sha256": "0" * 64},
        }
    if task == "noul":
        state = """Source: fixture (MIT).
Table:
label | method | path_segment
GET /a | GET | a
POST /b | POST | b
Intent: decide whether the statement is true for the named item.
Statement: GET /a has method = POST and path_segment = a.
Return exactly one JSON object {"answer": true|false} and nothing else."""
        return {
            "prompt_id": "S:noul:00000",
            "task": task,
            "state": state,
            "records": [
                {"label": "GET /a", "attrs": {"method": "GET", "path_segment": "a"}},
                {"label": "POST /b", "attrs": {"method": "POST", "path_segment": "b"}},
            ],
            "constraint_attrs": ["method", "path_segment"],
            "gold": {"kind": "program_gold", "value": False, "check": "exact_bool_match"},
            "source_name": "fixture",
            "source_kind": "api_tool_spec",
            "license_id": "MIT",
            "license_verdict": "permissive",
            "domain": "api_schema",
            "operation": "schema_validate",
            "semantic_complexity": "low",
            "family": "fixture",
            "template_id": "fixture/noul/v1",
            "provenance": {"seed_id": "s1", "record_sha256": "0" * 64},
        }
    state = """Source: fixture (MIT).
Table:
label | method | path_segment
GET /a | GET | a
POST /b | POST | b
Intent: count how many listed conditions are satisfied for GET /a.
Conditions: method = GET; path_segment = b.
Return exactly one JSON object {"answer": <integer>} and nothing else."""
    return {
        "prompt_id": "S:score:00000",
        "task": task,
        "state": state,
        "records": [
            {"label": "GET /a", "attrs": {"method": "GET", "path_segment": "a"}},
            {"label": "POST /b", "attrs": {"method": "POST", "path_segment": "b"}},
        ],
        "constraint_attrs": ["method", "path_segment"],
        "gold": {"kind": "program_gold", "value": 1, "check": "exact_count_match"},
        "source_name": "fixture",
        "source_kind": "api_tool_spec",
        "license_id": "MIT",
        "license_verdict": "permissive",
        "domain": "api_schema",
        "operation": "schema_validate",
        "semantic_complexity": "low",
        "family": "fixture",
        "template_id": "fixture/score/v1",
        "provenance": {"seed_id": "s1", "record_sha256": "0" * 64},
    }


def test_recompute_gold_matches_program_claims():
    assert recompute_gold(_prompt("choice")) == "GET /a"
    assert recompute_gold(_prompt("noul")) is False
    assert recompute_gold(_prompt("score")) == 1


def test_recompute_gold_rejects_tampered_claim():
    prompt = _prompt("choice")
    prompt["gold"]["value"] = "POST /b"
    with pytest.raises(ValueError, match="gold value mismatch"):
        recompute_gold(prompt)


def test_typed_question_score_uses_ordinal_label():
    row = to_typed_question(_prompt("score"), 1).to_dict()
    assert row["question"]["type"] == "score"
    assert row["label"] == 1.0
    assert row["question"]["criteria"] == ["0.0", "1.0", "2.0"]


def test_latest_generations_uses_highest_attempt():
    rows = [
        {"prompt_id": "p", "attempt": 1, "status": "parse_error"},
        {"prompt_id": "p", "attempt": 2, "status": "ok"},
    ]
    assert latest_generations(rows)["p"]["attempt"] == 2


def test_verify_artifacts_binds_complete_hashes(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir()
    names = (
        "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
        "screen_report.json", "generation_report.json", "rejections.jsonl",
    )
    files = {}
    for name in names:
        path = batch / name
        path.write_text("{}\n" if name.endswith("jsonl") else "{}\n")
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (batch / "prompts.jsonl").write_text(json.dumps({"prompt_id": "p"}) + "\n")
    files["prompts.jsonl"] = hashlib.sha256((batch / "prompts.jsonl").read_bytes()).hexdigest()
    complete = {"complete": True, "prompt_total": 1, "failed_prompt_ids": [], "files": files}
    (batch / "COMPLETE.json").write_text(json.dumps(complete))
    hashes = verify_artifacts(batch)
    assert hashes["prompts.jsonl"] == files["prompts.jsonl"]
    (batch / "prompts.jsonl").write_text(json.dumps({"prompt_id": "changed"}) + "\n")
    with pytest.raises(ValueError, match="hash mismatch|prompt count"):
        verify_artifacts(batch)


def _artifact_batch(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir(parents=True)
    for name in (
        "seeds.jsonl", "build_report.json", "screen_report.json",
        "generation_report.json", "rejections.jsonl",
    ):
        (batch / name).write_text("{}\n")
    prompt = _prompt()
    generation = {
        "prompt_id": prompt["prompt_id"], "attempt": 1, "status": "ok",
        "answer": "GET /a", "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }
    (batch / "prompts.jsonl").write_text(json.dumps(prompt) + "\n")
    (batch / "generations.jsonl").write_text(json.dumps(generation) + "\n")
    files = {
        name: hashlib.sha256((batch / name).read_bytes()).hexdigest()
        for name in (
            "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
            "screen_report.json", "generation_report.json", "rejections.jsonl",
        )
    }
    complete = {
        "complete": True, "prompt_total": 1, "exact_gold": 1,
        "failed_prompts": 0, "failed_prompt_ids": [], "files": files,
    }
    (batch / "COMPLETE.json").write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n")
    return batch


def _compact(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _pretty(value):
    data = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    return hashlib.sha256(data).hexdigest()


def _write_nested_manifest(batch, legacy):
    complete_hash = hashlib.sha256((batch / "COMPLETE.json").read_bytes()).hexdigest()
    manifest = {
        "batch_id": "C001",
        "artifacts_sha256": {
            "prompts.jsonl": hashlib.sha256((batch / "prompts.jsonl").read_bytes()).hexdigest(),
            "COMPLETE.json": complete_hash,
        },
        "complete_sha256": complete_hash,
    }
    if legacy:
        content_body = {k: v for k, v in manifest.items() if k not in {"manifest_sha256", "content_sha256", "file_sha256"}}
        manifest["content_sha256"] = _compact(content_body)
        manifest["manifest_sha256"] = _pretty({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    else:
        body = {k: v for k, v in manifest.items() if k not in {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}}
        digest = _compact(body)
        manifest.pop("complete_sha256")
        manifest["content_sha256"] = digest
        manifest["manifest_sha256"] = digest
    path = batch / "admission" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def test_verify_artifacts_accepts_current_and_legacy_manifest_contracts(tmp_path):
    for legacy in (False, True):
        batch = _artifact_batch(tmp_path / str(legacy))
        _write_nested_manifest(batch, legacy)
        hashes = verify_artifacts(batch)
        assert hashes["admission/manifest.json"] == hashlib.sha256((batch / "admission/manifest.json").read_bytes()).hexdigest()


def test_verify_artifacts_accepts_legacy_root_manifest(tmp_path):
    batch = _artifact_batch(tmp_path)
    manifest = {
        "batch_id": "C001",
        "artifacts_sha256": {
            "prompts.jsonl": hashlib.sha256((batch / "prompts.jsonl").read_bytes()).hexdigest(),
        },
    }
    manifest["manifest_sha256"] = _compact(manifest)
    (batch / "admission_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    assert verify_artifacts(batch)["admission_manifest.json"]


def test_verify_artifacts_rejects_stale_complete_binding(tmp_path):
    batch = _artifact_batch(tmp_path)
    _write_nested_manifest(batch, legacy=True)
    complete_path = batch / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["artifact_contract_updated"] = "later"
    complete_path.write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="COMPLETE hash mismatch|artifact mismatch"):
        verify_artifacts(batch)


def _existing_admission(tmp_path, monkeypatch):
    batch = _artifact_batch(tmp_path)
    admitted = tmp_path / "C001-admitted"
    admitted.mkdir()
    manifest_path = admitted / "m3-split.json"
    manifest = {
        "manifest_sha256": "registry-manifest",
        "rows": [{"row_id": "S:choice:00000", "state": "accepted", "task_type": "choice", "split": "train"}],
    }
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr("data.v3.seed_scenario_admission.REG.verify_manifest", lambda value: [])
    report = {
        "verification": "PASS",
        "batch_id": "C001",
        "artifact_sha256": verify_artifacts(batch),
        "screen_report_sha256": hashlib.sha256((batch / "screen_report.json").read_bytes()).hexdigest(),
        "final_manifest_sha256": "registry-manifest",
        "final_manifest_file_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "registry_accepted": 1,
        "independent_exact_gold": 1,
        "accepted_by_type": {"choice": 1},
        "accepted_by_split": {"train": 1},
    }
    report_path = admitted / "admission-verification.json"
    report = write_verification_report(report_path, report)
    return report_path, batch, admitted, report


def _reseal_source_and_report(batch, report_path, report, changed_artifact):
    complete_path = batch / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["files"][changed_artifact] = hashlib.sha256((batch / changed_artifact).read_bytes()).hexdigest()
    complete_path.write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n")
    report["artifact_sha256"] = verify_artifacts(batch)
    return write_verification_report(report_path, report)


def test_existing_admission_rejects_stale_complete_report(tmp_path, monkeypatch):
    report_path, batch, admitted, report = _existing_admission(tmp_path, monkeypatch)
    assert verify_existing_admission(report_path, batch, admitted, "C001") == report
    complete_path = batch / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["artifact_contract_updated"] = "later"
    complete_path.write_text(json.dumps(complete, indent=1, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="artifact binding mismatch: .*COMPLETE.json"):
        verify_existing_admission(report_path, batch, admitted, "C001")


def test_existing_admission_recomputes_resealed_generation_and_gold(tmp_path, monkeypatch):
    report_path, batch, admitted, report = _existing_admission(tmp_path, monkeypatch)
    generation_path = batch / "generations.jsonl"
    generation = json.loads(generation_path.read_text())
    generation["answer"] = "POST /b"
    generation_path.write_text(json.dumps(generation) + "\n")

    # Reseal every hash binding, including COMPLETE and the report self-hash,
    # so only independent semantic recomputation can detect the mutation.
    _reseal_source_and_report(batch, report_path, report, "generations.jsonl")
    with pytest.raises(ValueError, match="independent exact gold|generation recomputation"):
        verify_existing_admission(report_path, batch, admitted, "C001")


def test_existing_admission_recomputes_resealed_prompt_gold(tmp_path, monkeypatch):
    report_path, batch, admitted, report = _existing_admission(tmp_path, monkeypatch)
    prompts_path = batch / "prompts.jsonl"
    prompt = json.loads(prompts_path.read_text())
    prompt["gold"]["value"] = "POST /b"
    prompts_path.write_text(json.dumps(prompt) + "\n")
    _reseal_source_and_report(batch, report_path, report, "prompts.jsonl")
    with pytest.raises(ValueError, match="gold value mismatch"):
        verify_existing_admission(report_path, batch, admitted, "C001")


def test_existing_admission_rejects_screen_and_recipe_mismatch(tmp_path):
    batch = _artifact_batch(tmp_path)
    report_path = tmp_path / "admission-verification.json"
    screen_hash = hashlib.sha256((batch / "screen_report.json").read_bytes()).hexdigest()
    report_path.write_text(json.dumps({
        "verification": "PASS",
        "batch_id": "C001",
        "registry_accepted": 1,
        "independent_exact_gold": 1,
        "screen_report_sha256": "0" * 64,
    }))
    with pytest.raises(ValueError, match="screen report hash mismatch"):
        verify_existing_admission(report_path, batch, tmp_path / "unused", "C001")
    report = json.loads(report_path.read_text())
    report["screen_report_sha256"] = screen_hash
    report_path.write_text(json.dumps(report))
    recipe = tmp_path / "recipe.json"
    recipe.write_text("{}")
    with pytest.raises(ValueError, match="recipe hash mismatch"):
        verify_existing_admission(report_path, batch, tmp_path / "unused", "C001", recipe)


def test_verification_report_embeds_body_self_hash(tmp_path):
    path = tmp_path / "admission-verification.json"
    result = write_verification_report(path, {"verification": "PASS", "registry_accepted": 120})
    stored = json.loads(path.read_text())
    assert stored == result
    body = {key: value for key, value in stored.items() if key != "verification_sha256"}
    body_bytes = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    assert stored["verification_sha256"] == hashlib.sha256(body_bytes).hexdigest()
    assert stored["verification_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
