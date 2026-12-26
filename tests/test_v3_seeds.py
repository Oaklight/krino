"""Offline regression tests for public-seed adapters, derivation, and gates."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from data.v3.seeds import adapters as A
from data.v3.seeds.derive import derive, summarize
from data.v3.seeds.run import check_gold
from data.v3.seeds.schema import validate_question, validate_seed

URL = "https://query.wikidata.org/sparql?q=fixture"
TIME = "2026-12-24T00:00:00Z"
ROWS = [
    {"label": "France", "capital": "Paris", "continent": "Europe", "currency": "Euro"},
    {"label": "Germany", "capital": "Berlin", "continent": "Europe", "currency": "Euro"},
    {"label": "Italy", "capital": "Rome", "continent": "Europe", "currency": "Euro"},
    {"label": "Spain", "capital": "Madrid", "continent": "Europe", "currency": "Euro"},
    {"label": "Japan", "capital": "Tokyo", "continent": "Asia", "currency": "Yen"},
    {"label": "China", "capital": "Beijing", "continent": "Asia", "currency": "Yuan"},
    {"label": "India", "capital": "New Delhi", "continent": "Asia", "currency": "Rupee"},
    {"label": "Brazil", "capital": "Brasilia", "continent": "America", "currency": "Real"},
    {"label": "Mexico", "capital": "Mexico City", "continent": "America", "currency": "Peso"},
    {"label": "Canada", "capital": "Ottawa", "continent": "America", "currency": "Dollar"},
    {"label": "Australia", "capital": "Canberra", "continent": "Oceania", "currency": "Dollar"},
    {"label": "Kenya", "capital": "Nairobi", "continent": "Africa", "currency": "Shilling"},
]


def _seeds(rows=ROWS):
    return A.wikidata_from_rows(rows, URL, "fixture-revision-v1", TIME)


def _pypi_seeds():
    return A.pypi_from_payloads([
        {"info": {"name": name, "version": "1.0", "license": "MIT", "requires_python": f">=3.{8 + i % 3}",
                  "requires_dist": [f"dep{i}>=1"]}}
        for i, name in enumerate(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"])
    ], TIME)


def test_seed_validation_and_licence_gate():
    seeds = _seeds()
    assert seeds and all(validate_seed(seed) == [] for seed in seeds)
    with pytest.raises(ValueError):
        A._seed(source_name="x", source_kind="documentation", source_url="https://example.com/x",
                source_revision="r", retrieved_at=TIME, license_id="Proprietary",
                license_evidence_url="https://example.com/licence", domain="d", operation="o",
                label="l", attrs={"a": "1"})
    forged = dict(seeds[0], license_id="Proprietary", license_verdict="permissive")
    forged["record_sha256"] = A.sha256_json({k: v for k, v in forged.items() if k != "record_sha256"})
    assert any("allowlisted" in error for error in validate_seed(forged))
    missing = dict(seeds[0], license_evidence_url="")
    assert any("evidence" in error for error in validate_seed(missing))


def test_pypi_licence_is_exact_not_substring():
    assert A.pypi_license_id({"license": "MIT", "classifiers": []}) == "MIT"
    assert A.pypi_license_id({"license": "", "classifiers": ["License :: OSI Approved :: Apache Software License"]}) == "Apache-2.0"
    assert A.pypi_license_id({"license": "Proprietary; limitations apply", "classifiers": []}) is None
    assert A.pypi_license_id({"license": "permitted use only", "classifiers": []}) is None
    assert A.pypi_license_id({"license": "", "classifiers": ["License :: OSI Approved :: BSD License"]}) is None


def test_requirement_name_and_extra_marker():
    assert A.requirement_name("requests>=2") == "requests"
    assert A.requirement_name("typing_extensions[foo]>=4; python_version>'3.8'") == "typing-extensions"
    assert A.requirement_name("pytest; extra == 'test'") is None


def test_wikidata_conflicting_bindings_are_not_last_write_wins():
    base = {"item": {"value": "Q1"}, "itemLabel": {"value": "X"},
            "capitalLabel": {"value": "A"}, "continentLabel": {"value": "Europe"},
            "currencyLabel": {"value": "Euro"}}
    conflicting = {"item": {"value": "Q1"}, "itemLabel": {"value": "X"},
                   "capitalLabel": {"value": "B"}, "continentLabel": {"value": "Europe"},
                   "currencyLabel": {"value": "Euro"}}
    payload = {"results": {"bindings": [base, conflicting]}}
    assert A.wikidata_from_payload(payload, URL, TIME) == []


def test_openapi_operations_include_path_level_and_ref_parameters():
    spec = {
        "components": {"parameters": {"Id": {"name": "id", "in": "path", "required": True}}},
        "paths": {"/pets/{id}": {
            "parameters": [{"$ref": "#/components/parameters/Id"}],
            "get": {"parameters": [{"name": "limit", "in": "query", "required": False}]},
            "delete": {"parameters": []},
        }},
    }
    seeds = A.openapi_operation_seeds(spec, source_name="fixture_api", source_url="https://example.com/spec",
                                      source_revision="r", license_id="MIT",
                                      license_evidence_url="https://example.com/LICENSE", retrieved_at=TIME)
    by_label = {seed["label"]: seed for seed in seeds}
    assert by_label["GET /pets/{id}"]["attrs"]["required_param"] == "id"
    assert by_label["DELETE /pets/{id}"]["attrs"]["required_param"] == "id"
    assert all(validate_seed(seed) == [] for seed in seeds)


def test_derived_questions_pass_schema_and_meet_requested_totals():
    questions = derive(_seeds(), {"choice": 6, "noul": 6, "score": 6}, seed=7, max_template_share=1.0)
    assert summarize(questions)["by_task"] == {"choice": 6, "noul": 6, "score": 6}
    assert all(validate_question(question) == [] for question in questions)
    for question in questions:
        contributors = {c["label"] if "label" in c else c["seed_id"] for c in question["provenance"]["contributors"]}
        assert len(question["provenance"]["contributors"]) == len(question["records"])


def test_choice_hard_negatives_are_valid_and_gold_unique():
    questions = derive(_seeds(), {"choice": 12, "noul": 0, "score": 0}, seed=3, max_template_share=1.0)
    assert len(questions) == 12
    for question in questions:
        match = re.search(r"constraints (\w+) = (.+?) and (\w+) = (.+?)\.", question["state"])
        assert match
        a1, v1, a2, v2 = match.groups()
        matches = [row["label"] for row in question["records"]
                   if row["attrs"][a1] == v1 and row["attrs"][a2] == v2]
        assert matches == [question["gold"]["value"]]
        assert len(question["records"]) == 4
        for row in question["records"]:
            if row["label"] != question["gold"]["value"]:
                assert int(row["attrs"][a1] == v1) + int(row["attrs"][a2] == v2) == 1


def test_noul_truth_matches_records_and_is_balanced():
    questions = derive(_seeds(), {"choice": 0, "noul": 12, "score": 0}, seed=5, max_template_share=1.0)
    assert len(questions) == 12
    assert sum(question["gold"]["value"] for question in questions) == 6
    for question in questions:
        match = re.search(r"Statement: (.+?) has (\w+) = (.+?) and (\w+) = (.+?)\.", question["state"])
        label, a1, v1, a2, v2 = match.groups()
        row = next(row for row in question["records"] if row["label"] == label)
        truth = row["attrs"][a1] == v1 and row["attrs"][a2] == v2
        assert truth is question["gold"]["value"]


def test_score_gold_recomputes_from_rendered_conditions():
    questions = derive(_seeds(), {"choice": 0, "noul": 0, "score": 12}, seed=9, max_template_share=1.0)
    assert len(questions) == 12
    assert {question["gold"]["value"] for question in questions} >= {0.0, 0.3333, 0.6667, 1.0}
    for question in questions:
        target = re.search(r"satisfied for (.+?)\.\nConditions:", question["state"]).group(1)
        condition_text = re.search(r"Conditions: (.+?)\.\nReturn", question["state"]).group(1)
        conditions = [part.strip().split(" = ", 1) for part in condition_text.split("; ")]
        row = next(row for row in question["records"] if row["label"] == target)
        satisfied = sum(row["attrs"][attr] == value for attr, value in conditions)
        assert question["gold"]["value"] == round(satisfied / len(conditions), 4)
        assert question["option_count"] == len(conditions) + 1
        assert question["levels"] == [round(i / len(conditions), 4) for i in range(len(conditions) + 1)]
        for attr, _ in conditions:
            assert re.search(rf"^label \| .*\b{re.escape(attr)}\b", question["state"], re.M)


def test_global_template_cap_and_multisource_interleave():
    questions = derive(_seeds() + _pypi_seeds(), {"choice": 20, "noul": 0, "score": 0}, seed=1)
    # Two viable templates cannot fill 20 rows at a 30% cap; the shortfall is explicit, never filled.
    assert len(questions) == 12
    assert {question["source_name"] for question in questions} == {"wikidata", "pypi"}
    assert all(count <= 6 for count in summarize(questions)["by_template"].values())


def test_parse_answer_is_strict_json_only():
    from data.v3.seeds.run import _parse_answer
    assert _parse_answer('```json\n{"answer": "France"}\n```') == "France"
    assert _parse_answer('{"answer": 0.6667}') == 0.6667
    assert _parse_answer('{"answer": true}') is True
    for text in ('The result is {"answer": 0.6667} done', '0.5', 'false is not the answer',
                 '{"answer": 1, "other": 0}', '1 condition failed; final answer is 0.0'):
        with pytest.raises((ValueError, json.JSONDecodeError)):
            _parse_answer(text)


def test_check_gold_rejects_type_confusion_and_adjacent_values():
    base = {"gold": {"kind": "program_gold", "value": False, "check": "exact_bool_match"}}
    assert check_gold(base, False) is True
    assert check_gold(base, "false") is False
    assert check_gold(base, 0) is False
    score = {"gold": {"kind": "program_gold", "value": 0.0, "check": "exact_float_match"}}
    assert check_gold(score, 0.0) is True
    assert check_gold(score, 0.0001) is False
    assert check_gold(score, False) is False
    label = {"gold": {"kind": "program_gold", "value": "France", "check": "exact_label_match"}}
    assert check_gold(label, "France") is True
    assert check_gold(label, "france") is False


def test_namespace_and_cross_batch_exclusions(tmp_path):
    from data.v3.seeds.run import load_exclusions, prompt_digest
    first = derive(_seeds(), {"choice": 4, "noul": 0, "score": 0}, seed=11, namespace="PS001", max_template_share=1.0)
    second = derive(_seeds(), {"choice": 4, "noul": 0, "score": 0}, seed=11, namespace="PS002", max_template_share=1.0)
    assert not ({q["prompt_id"] for q in first} & {q["prompt_id"] for q in second})
    seed_file, prompt_file = tmp_path / "seeds.jsonl", tmp_path / "prompts.jsonl"
    seed_file.write_text("".join(json.dumps(seed) + "\n" for seed in _seeds()))
    prompt_file.write_text("".join(json.dumps(question) + "\n" for question in first))
    seed_ids, prompt_hashes, digest = load_exclusions([str(seed_file)], [str(prompt_file)])
    assert {seed["seed_id"] for seed in _seeds()} <= seed_ids
    assert {prompt_digest(question) for question in first} <= prompt_hashes
    assert load_exclusions([str(seed_file)], [str(prompt_file)])[2] == digest


def test_latest_attempts_recomputes_exact_then_latest():
    from data.v3.seeds.run import _latest_attempts, prompt_digest

    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="PS001")[0]

    def row(attempt, answer, status="ok", exact_gold=False):
        return {"prompt_id": prompt["prompt_id"], "attempt": attempt, "status": status,
                "answer": answer, "exact_gold": exact_gold, "prompt_sha256": prompt_digest(prompt)}

    rows = [row(1, "wrong"), row(2, prompt["gold"]["value"]),
            row(3, None, status="network", exact_gold=True)]
    latest = _latest_attempts(rows, [prompt])
    assert latest[prompt["prompt_id"]]["attempt"] == 2
    fallback = _latest_attempts([row(1, "wrong"), row(2, "still wrong", exact_gold=True)], [prompt])
    assert fallback[prompt["prompt_id"]]["attempt"] == 2


def test_prompt_hash_depends_on_namespace():
    from data.v3.seeds.run import prompts_sha256
    first = derive(_seeds(), {"choice": 2, "noul": 0, "score": 0}, namespace="A", max_template_share=1.0)
    second = derive(_seeds(), {"choice": 2, "noul": 0, "score": 0}, namespace="B", max_template_share=1.0)
    assert first and second
    assert prompts_sha256(first) != prompts_sha256(second)


def _screen_inputs(tmp_path: Path, questions):
    from data.v3.seeds.screen import intake_record
    recipe = Path("data/v3/recipe.v3.3.json").resolve()
    protected_dir = tmp_path / "protected"
    protected_dir.mkdir()
    protected = protected_dir / "protected.jsonl"
    record = intake_record(questions[0])
    protected.write_text(json.dumps(record) + "\n")
    digest = hashlib.sha256(protected.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"protected.jsonl": digest}))
    from data.intake.normalize import norm_sha256
    hashes = tmp_path / "hashes.txt"
    hashes.write_text(norm_sha256(record) + "\n")
    return recipe, protected_dir, manifest, hashes


def test_screen_rejects_protected_overlap_and_hash_mismatch(tmp_path):
    from data.v3.seeds.screen import screen_questions
    questions = derive(_seeds(), {"choice": 2, "noul": 0, "score": 0}, max_template_share=1.0)
    recipe, protected_dir, manifest, hashes = _screen_inputs(tmp_path, questions)
    kept, rejected, report = screen_questions(
        questions, _seeds(), recipe_path=recipe, protected_dir=protected_dir,
        protected_manifest=manifest, protected_row_hashes=hashes, protected_files=["protected.jsonl"])
    assert not kept and len(rejected) == len(questions)
    assert report["rejection_reasons"]
    manifest.write_text(json.dumps({"protected.jsonl": "0" * 64}))
    with pytest.raises(ValueError, match="hash mismatch"):
        screen_questions(questions, _seeds(), recipe_path=recipe, protected_dir=protected_dir,
                         protected_manifest=manifest, protected_row_hashes=hashes,
                         protected_files=["protected.jsonl"])


def _resourced_seeds(source_name, family, revision):
    seeds = []
    for original in _seeds():
        seed = dict(original, source_name=source_name, family=family, source_revision=revision)
        seed["seed_id"] = A.sha256_json({k: seed[k] for k in ("source_name", "source_url", "source_revision", "label", "attrs")})[:24]
        seed["record_sha256"] = A.sha256_json({k: v for k, v in seed.items() if k != "record_sha256"})
        seeds.append(seed)
    return seeds


def test_screen_rejects_benchmark_and_v2_lineage(tmp_path):
    from data.v3.seeds.screen import screen_questions
    questions = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0}, max_template_share=1.0)
    recipe, protected_dir, manifest, hashes = _screen_inputs(tmp_path, questions)
    # Use a different protected row so only the source gates are under test.
    protected = protected_dir / "protected.jsonl"
    protected.write_text(json.dumps({"id": "other", "state": "unrelated protected evaluation text",
                                     "question": {"type": "noul", "instructions": "decide", "criteria": {}},
                                     "label": True}) + "\n")
    manifest.write_text(json.dumps({"protected.jsonl": hashlib.sha256(protected.read_bytes()).hexdigest()}))
    hashes.write_text("f" * 64 + "\n")
    benchmark_seeds = _resourced_seeds("MMLU", "MMLU", "fixture-revision-v1")
    benchmark_questions = derive(benchmark_seeds, {"choice": 1, "noul": 0, "score": 0}, max_template_share=1.0)
    kept, rejected, _ = screen_questions(benchmark_questions, benchmark_seeds, recipe_path=recipe,
                                         protected_dir=protected_dir, protected_manifest=manifest,
                                         protected_row_hashes=hashes, protected_files=["protected.jsonl"])
    assert not kept and rejected[0]["reason"] == "source_gate"
    v2_seeds = _resourced_seeds("wikidata", "wikidata_country_facts", "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5")
    v2_questions = derive(v2_seeds, {"choice": 1, "noul": 0, "score": 0}, max_template_share=1.0)
    kept, rejected, _ = screen_questions(v2_questions, v2_seeds, recipe_path=recipe,
                                         protected_dir=protected_dir, protected_manifest=manifest,
                                         protected_row_hashes=hashes, protected_files=["protected.jsonl"])
    assert not kept and rejected[0]["reason"] == "source_gate"


def test_build_requires_protected_screen_inputs(tmp_path):
    from data.v3.seeds.run import main
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("".join(json.dumps(seed) + "\n" for seed in _seeds()))
    with pytest.raises(SystemExit, match="required"):
        main(["build", "--out", str(tmp_path / "out"), "--namespace", "PS001", "--seeds", str(seeds),
              "--prompts", "2"])


def test_build_integrates_screening_and_used_seed_output(tmp_path):
    from data.v3.seeds.run import main
    from data.v3.seeds.screen import intake_record
    questions = derive(_seeds(), {"choice": 1, "noul": 1, "score": 0}, max_template_share=1.0)
    recipe, protected_dir, manifest, hashes = _screen_inputs(tmp_path, questions)
    protected = protected_dir / "protected.jsonl"
    protected.write_text(json.dumps({"id": "independent", "state": "completely unrelated evaluation material",
                                     "question": {"type": "noul", "instructions": "decide", "criteria": {}},
                                     "label": True}) + "\n")
    manifest.write_text(json.dumps({"protected.jsonl": hashlib.sha256(protected.read_bytes()).hexdigest()}))
    hashes.write_text("f" * 64 + "\n")
    seeds = tmp_path / "input-seeds.jsonl"
    seeds.write_text("".join(json.dumps(seed) + "\n" for seed in _seeds()))
    denylist = tmp_path / "denylist.json"
    denylist.write_text("[]")
    out = tmp_path / "batch"
    rc = main(["build", "--out", str(out), "--namespace", "PS001", "--seeds", str(seeds),
               "--prompts", "2", "--recipe", str(recipe), "--protected-dir", str(protected_dir),
               "--protected-manifest", str(manifest), "--protected-row-hashes", str(hashes),
               "--protected-file", "protected.jsonl", "--denylist", str(denylist)])
    assert rc == 0
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    used = [json.loads(line) for line in (out / "seeds.jsonl").read_text().splitlines()]
    report = json.loads((out / "build_report.json").read_text())
    assert len(prompts) == 2 and report["screen"]["kept"] == 2
    assert {seed["seed_id"] for seed in used} == {
        contributor["seed_id"] for question in prompts for contributor in question["provenance"]["contributors"]}
    assert all(question["split"] == "unassigned" for question in prompts)



def _refill_build_args(tmp_path: Path, seeds, protected_questions, out: Path,
                       task_counts="choice=4,noul=0,score=0"):
    recipe, protected_dir, manifest, hashes = _screen_inputs(tmp_path, protected_questions)
    # Keep only the first question's exact protected row hash. An empty
    # reference file avoids turning this into a broad near-duplicate fixture.
    protected = protected_dir / "protected.jsonl"
    protected.write_text("")
    manifest.write_text(json.dumps({"protected.jsonl": hashlib.sha256(protected.read_bytes()).hexdigest()}))
    seed_path = tmp_path / "refill-seeds.jsonl"
    seed_path.write_text("".join(json.dumps(seed) + "\n" for seed in seeds))
    denylist = tmp_path / "refill-denylist.json"
    denylist.write_text("[]")
    return ["build", "--out", str(out), "--namespace", "PS001", "--seeds", str(seed_path),
            "--task-counts", task_counts, "--seed", "23",
            "--max-template-share", "0.5", "--recipe", str(recipe),
            "--protected-dir", str(protected_dir), "--protected-manifest", str(manifest),
            "--protected-row-hashes", str(hashes), "--protected-file", "protected.jsonl",
            "--denylist", str(denylist)]


def test_build_refills_strict_screen_shortfall_within_template_cap(tmp_path):
    from data.v3.seeds.run import main

    seeds = _seeds() + _pypi_seeds()
    initial = derive(sorted(seeds, key=lambda seed: seed["seed_id"]),
                     {"choice": 4, "noul": 0, "score": 0}, seed=23,
                     max_template_share=0.5, namespace="PS001")
    assert len(initial) == 4
    out = tmp_path / "refill-batch"
    rc = main(_refill_build_args(tmp_path, seeds, initial, out))
    assert rc == 0
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    rejections = [json.loads(line) for line in (out / "rejections.jsonl").read_text().splitlines()]
    report = json.loads((out / "build_report.json").read_text())
    assert len(prompts) == 4
    assert {q["task"] for q in prompts} == {"choice"}
    assert len({q["prompt_id"] for q in prompts}) == 4
    assert not ({q["prompt_id"] for q in prompts} & {q["prompt_id"] for q in rejections})
    assert rejections and report["screen"]["refill"]["input"] > 0
    assert report["screen"]["selected"] == 4
    assert max(Counter(q["template_id"] for q in prompts).values()) <= 2
    used = [json.loads(line) for line in (out / "seeds.jsonl").read_text().splitlines()]
    assert {seed["seed_id"] for seed in used} == {
        contributor["seed_id"] for question in prompts
        for contributor in question["provenance"]["contributors"]}



def test_build_refills_noul_shortfall_and_preserves_mixed_task_quotas(tmp_path):
    from data.v3.seeds.run import main

    seeds = _seeds() + _pypi_seeds()
    counts = {"choice": 2, "noul": 2, "score": 1}
    initial = derive(sorted(seeds, key=lambda seed: seed["seed_id"]), counts, seed=23,
                     max_template_share=0.5, namespace="PS001")
    target = next(q for q in initial if q["task"] == "noul")
    out = tmp_path / "mixed-refill-batch"
    rc = main(_refill_build_args(tmp_path, seeds, [target] + initial, out,
                                 task_counts="choice=2,noul=2,score=1"))
    assert rc == 0
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    report = json.loads((out / "build_report.json").read_text())
    assert Counter(q["task"] for q in prompts) == Counter(counts)
    assert report["screen"]["selected"] == 5
    assert report["screen"]["refill"]["selected"] == 1
    assert max(Counter(q["template_id"] for q in prompts).values()) == 1
    assert len({q["prompt_id"] for q in prompts}) == 5


def test_build_refill_still_fails_closed_when_all_candidates_are_rejected(tmp_path, monkeypatch):
    from data.v3.seeds import screen
    from data.v3.seeds.run import main

    seeds = _seeds() + _pypi_seeds()
    initial = derive(sorted(seeds, key=lambda seed: seed["seed_id"]),
                     {"choice": 4, "noul": 0, "score": 0}, seed=23,
                     max_template_share=0.5, namespace="PS001")
    calls = []

    def reject_all(questions, seeds, **kwargs):
        calls.append(len(questions))
        rejected = [{"prompt_id": q["prompt_id"], "reason": "protected_row_hash"} for q in questions]
        report = {"input": len(questions), "kept": 0, "rejected": len(rejected),
                  "rejection_reasons": {"protected_row_hash": len(rejected)}}
        return [], rejected, report

    monkeypatch.setattr(screen, "screen_questions", reject_all)
    out = tmp_path / "rejected-batch"
    with pytest.raises(SystemExit, match="strict shortfall"):
        main(_refill_build_args(tmp_path, seeds, initial, out))
    assert len(calls) >= 2
    assert not out.exists()
    failure = json.loads(Path(str(out) + ".failed.json").read_text())
    assert failure["expected"] == 4 and failure["kept"] == 0


def test_build_without_shortfall_uses_legacy_derive_only_once(tmp_path, monkeypatch):
    from data.v3.seeds import run

    seeds = _seeds()
    initial = derive(seeds, {"choice": 1, "noul": 1, "score": 0}, max_template_share=1.0)
    recipe, protected_dir, manifest, hashes = _screen_inputs(tmp_path, initial)
    protected = protected_dir / "protected.jsonl"
    protected.write_text(json.dumps({"id": "independent", "state": "completely unrelated evaluation material",
                                     "question": {"type": "noul", "instructions": "decide", "criteria": {}},
                                     "label": True}) + "\n")
    manifest.write_text(json.dumps({"protected.jsonl": hashlib.sha256(protected.read_bytes()).hexdigest()}))
    hashes.write_text("f" * 64 + "\n")
    seed_path = tmp_path / "single-seeds.jsonl"
    seed_path.write_text("".join(json.dumps(seed) + "\n" for seed in seeds))
    denylist = tmp_path / "single-denylist.json"
    denylist.write_text("[]")
    real_derive = run.derive
    calls = []

    def counted_derive(*args, **kwargs):
        calls.append(1)
        return real_derive(*args, **kwargs)

    monkeypatch.setattr(run, "derive", counted_derive)
    out = tmp_path / "legacy-batch"
    rc = run.main(["build", "--out", str(out), "--namespace", "PS001", "--seeds", str(seed_path),
                   "--task-counts", "choice=1,noul=1,score=0", "--max-template-share", "1.0",
                   "--recipe", str(recipe), "--protected-dir", str(protected_dir),
                   "--protected-manifest", str(manifest), "--protected-row-hashes", str(hashes),
                   "--protected-file", "protected.jsonl", "--denylist", str(denylist)])
    assert rc == 0 and calls == [1]
    assert "refill" not in json.loads((out / "build_report.json").read_text())["screen"]
