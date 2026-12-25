import hashlib
import json

import pytest

from data.v3.seed_scenario_admission import (
    latest_generations,
    recompute_gold,
    to_typed_question,
    verify_artifacts,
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


def test_verification_report_embeds_body_self_hash(tmp_path):
    path = tmp_path / "admission-verification.json"
    result = write_verification_report(path, {"verification": "PASS", "registry_accepted": 120})
    stored = json.loads(path.read_text())
    assert stored == result
    body = {key: value for key, value in stored.items() if key != "verification_sha256"}
    body_bytes = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    assert stored["verification_sha256"] == hashlib.sha256(body_bytes).hexdigest()
    assert stored["verification_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
