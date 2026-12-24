"""Behavioral tests for deterministic programmatic-gold task families."""

from __future__ import annotations

import json
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from data.generator_bakeoff import families as F
from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import scale_cli as SC
from data.generator_bakeoff import verify as V
from data.v3 import gen_stage as G
from data.labels import FRACTIONAL, LEVEL, label_kind


ROOT = Path(__file__).resolve().parents[1]


def prompt(task="choice", family="shortest_name", records=None):
    if records is None:
        records = [
            {"codepoint": "U+0041", "char": "A", "name": "LATIN CAPITAL LETTER A", "category": "Lu", "numeric_value": None, "mirrored": False},
            {"codepoint": "U+0042", "char": "B", "name": "LATIN CAPITAL LETTER B WITH STROKE", "category": "Lu", "numeric_value": None, "mirrored": False},
            {"codepoint": "U+0033", "char": "3", "name": "DIGIT THREE", "category": "Nd", "numeric_value": 3.0, "mirrored": False},
        ]
    p = {
        "prompt_id": f"{task}:unicode-short-easy-TEST",
        "task": task,
        "domain": "unicode",
        "size": "short",
        "difficulty": "easy",
        "instr_len": "short",
        "state": "fixture state",
        "records": records,
        "fields": P._field_names("unicode"),
        "generator": "inkling-2-small",
        "solver": "ergo",
        "option_count": 4,
    }
    return F.attach(p, family)


def declaration(p, answer):
    spec = F.get_spec(p)
    obj = {"question": spec["question"], "check": spec["check"]}
    if p["task"] == "choice":
        obj.update(options=spec["options"], answer=answer)
    elif p["task"] == "noul":
        obj["label"] = answer
    else:
        obj["score"] = answer
    return obj


def test_every_family_has_valid_deterministic_gold_and_typed_declaration():
    for name, family in F.FAMILIES.items():
        p = prompt(family.task, name)
        spec = F.get_spec(p)
        value = __import__("data.generator_bakeoff.dsl", fromlist=["evaluate"]).evaluate(spec["check"], p["records"])
        if family.task == "choice":
            answer = next(key for key, text in spec["options"].items() if text == value)
        else:
            answer = value
        obj = declaration(p, answer)
        verdict = V.verify(p["task"], p, obj)
        assert verdict["schema_ok"], verdict
        assert verdict["check_ok"], verdict
        assert verdict["gold_verified"], verdict
        assert verdict["family"] == name
        text = P.build_generation_prompt(p)
        assert spec["question"] in text
        assert spec["check"] in text
        solve = P.build_solve_prompt(p["task"], p["state"], verdict)
        assert spec["question"] in solve


def test_fixed_question_check_and_options_cannot_be_changed():
    p = prompt()
    spec = F.get_spec(p)
    answer = next(key for key, text in spec["options"].items() if text == "DIGIT THREE")
    for field, value in (("question", " rewritten "), ("check", "len(records)"), ("options", {})):
        obj = declaration(p, answer)
        obj[field] = value
        verdict = V.verify(p["task"], p, obj)
        assert not verdict["schema_ok"]
        assert verdict["schema_error"] == f"family_{field}_mismatch"


def test_declared_answer_does_not_override_programmatic_gold():
    p = prompt()
    spec = F.get_spec(p)
    wrong = next(key for key in spec["options"] if spec["options"][key] != "DIGIT THREE")
    verdict = V.verify(p["task"], p, declaration(p, wrong))
    assert verdict["schema_ok"] and verdict["check_ok"]
    assert not verdict["gold_verified"]
    assert verdict["gold"] == next(key for key, text in spec["options"].items() if text == "DIGIT THREE")


def test_choice_distractors_are_deterministic_unique_and_include_exact_gold():
    first = prompt()
    second = prompt()
    assert F.get_spec(first) == F.get_spec(second)
    options = F.get_spec(first)["options"]
    assert len(options) == len(set(options.values())) == 4
    assert list(options.values()).count("DIGIT THREE") == 1
    assert json.dumps(F.get_spec(first), sort_keys=True) == json.dumps(F.get_spec(second), sort_keys=True)


def test_duplicate_source_instance_is_rejected_but_shared_template_is_not():
    p = prompt()
    spec = F.get_spec(p)
    answer = next(key for key, text in spec["options"].items() if text == "DIGIT THREE")
    obj = declaration(p, answer)
    generation = {"ok": True, "content": json.dumps(obj)}
    solver = {"ok": True, "content": json.dumps({"answer": answer})}
    records = {
        f"gen|{p['prompt_id']}|{p['generator']}": generation,
        f"solve|{p['prompt_id']}|{p['generator']}|{p['solver']}": solver,
    }
    other = prompt(records=[dict(record, codepoint="U+0044", char="D", name="LATIN CAPITAL LETTER D") if record["codepoint"] == "U+0042" else record for record in p["records"]])
    other["prompt_id"] = "choice:unicode-short-easy-OTHER"
    other_obj = declaration(other, answer)
    records[f"gen|{other['prompt_id']}|{other['generator']}"] = {"ok": True, "content": json.dumps(other_obj)}
    records[f"solve|{other['prompt_id']}|{other['generator']}|{other['solver']}"] = solver
    accepted, rejected = G.gate_items([p, other], records)
    assert len(accepted) == 2 and not rejected, (accepted, rejected)
    accepted, rejected = G.gate_items([p, p], records)
    assert len(accepted) == 1 and len(rejected) == 1, (accepted, rejected)
    assert rejected[0]["reason"] == "near_duplicate_question"


def test_family_dedup_binds_records_and_full_specification():
    first = prompt()
    second = prompt()
    second["prompt_id"] = "choice:unicode-short-easy-OTHER"
    spec = F.get_spec(first)
    answer = next(key for key, text in spec["options"].items() if text == "DIGIT THREE")
    records = {}
    for p in (first, second):
        obj = declaration(p, answer)
        records[f"gen|{p['prompt_id']}|{p['generator']}"] = {"ok": True, "content": json.dumps(obj)}
        records[f"solve|{p['prompt_id']}|{p['generator']}|{p['solver']}"] = {"ok": True, "content": json.dumps({"answer": answer})}
    accepted, rejected = G.gate_items([first, second], records)
    assert len(accepted) == 1 and len(rejected) == 1
    assert rejected[0]["reason"] == "near_duplicate_question"

    # A different family with the same records has a different fixed spec and
    # must not be collapsed into the first family's instance.
    original = F.FAMILIES["shortest_name"]
    alternate = type(original)(
        "shortest_name_alternate",
        original.task,
        "Which option has the shortest listed name?",
        original.check,
    )
    try:
        F.FAMILIES[alternate.name] = alternate
        changed = prompt(family=alternate.name)
        changed["prompt_id"] = "choice:unicode-short-easy-CHANGED"
        changed_obj = declaration(changed, answer)
        records[f"gen|{changed['prompt_id']}|{changed['generator']}"] = {"ok": True, "content": json.dumps(changed_obj)}
        records[f"solve|{changed['prompt_id']}|{changed['generator']}|{changed['solver']}"] = {"ok": True, "content": json.dumps({"answer": answer})}
        accepted, rejected = G.gate_items([first, changed], records)
        assert len(accepted) == 2 and not rejected, (accepted, rejected)
    finally:
        del F.FAMILIES[alternate.name]


def test_legacy_near_duplicate_gate_is_unchanged():
    base = prompt()
    del base["family"]
    base["task"] = "noul"
    base["want_label"] = True
    obj = {"question": "Is anything listed?", "label": True, "check": "len(records) > 0"}
    other = dict(base, prompt_id="noul:other", records=[dict(record) for record in base["records"]])
    records = {}
    for p in (base, other):
        records[f"gen|{p['prompt_id']}|{p['generator']}"] = {"ok": True, "content": json.dumps(obj)}
        records[f"solve|{p['prompt_id']}|{p['generator']}|{p['solver']}"] = {"ok": True, "content": '{"answer": true}'}
    accepted, rejected = G.gate_items([base, other], records)
    assert len(accepted) == 1 and len(rejected) == 1, (accepted, rejected)
    assert rejected[0]["reason"] == "near_duplicate_question"


def test_family_rows_keep_existing_types_and_label_kinds():
    for name, family in F.FAMILIES.items():
        p = prompt(family.task, name)
        spec = F.get_spec(p)
        value = __import__("data.generator_bakeoff.dsl", fromlist=["evaluate"]).evaluate(spec["check"], p["records"])
        answer = next((key for key, text in spec.get("options", {}).items() if text == value), value)
        obj = declaration(p, answer)
        verdict = V.verify(p["task"], p, obj)
        verdict["family"] = name
        row = G.to_rows([{"prompt": p, "verdict": verdict, "repaired": False}])[0]
        assert row["question"]["type"] == family.task
        assert row["family"] == name
        assert row["provenance"] == "program_gold"
        assert row["generator"] != row["solver"]
        if family.task == "score":
            assert row["label_kind"] in {LEVEL, FRACTIONAL}
            assert label_kind(row) == row["label_kind"]
        elif family.task == "choice":
            assert row["label"] in row["question"]["criteria"]
            assert row["option_count"] == len(row["question"]["criteria"])
            assert row["label_kind"] == "option"
            assert label_kind(row) == row["label_kind"]
        else:
            assert isinstance(row["label"], bool)


def test_planning_assigns_families_without_changing_legacy_bytes():
    kwargs = dict(seed=7, prefix="F", domains_to_use={"unicode": 1.0}, generators=("inkling-2-small",), solvers=("ergo",), pool_size=100)
    legacy = SC.build_scale_prompts({"choice": 3, "noul": 2, "score": 2}, G=G, **kwargs)
    legacy_again = SC.build_scale_prompts({"choice": 3, "noul": 2, "score": 2}, G=G, **kwargs)
    assert legacy == legacy_again
    assert all("family" not in p for p in legacy)
    configured = {"choice": ("shortest_name",), "noul": ("numeric_majority", "mirrored_majority"), "score": ("letter_fraction", "numeric_fraction")}
    planned = SC.build_scale_prompts({"choice": 3, "noul": 2, "score": 2}, G=G, families=configured, **kwargs)
    assert Counter(p["family"] for p in planned) == {"shortest_name": 3, "numeric_majority": 1, "mirrored_majority": 1, "letter_fraction": 1, "numeric_fraction": 1}
    for p in planned:
        F.get_spec(p)
        assert p["generator"] != p["solver"]


def test_incompatible_and_unknown_family_configuration_fails_closed():
    with pytest.raises(ValueError, match="incompatible"):
        F.for_task("score", ("shortest_name",))
    with pytest.raises(ValueError, match="unknown"):
        F.for_task("choice", ("missing",))
    with pytest.raises(ValueError, match="unsupported"):
        F.for_task("confounders")
    with pytest.raises(SystemExit, match="--family"):
        SC.main(["plan", "--out", "/unused", "--per-task", "choice=1", "--shards", "1", "--family", "bad"])




def test_family_runner_generation_repair_solve_and_resume(tmp_path):
    import asyncio

    from data.generator_bakeoff import scale as SC

    class Gateway:
        def __init__(self):
            self.calls = []

        def __call__(self, body):
            request = json.loads(body)
            text = request["messages"][0]["content"]
            self.calls.append(text)
            solve = "Answer with ONLY a JSON object" in text and "Source text:" in text and "Question:" in text and "Required check expression" not in text
            p = current[0]
            spec = F.get_spec(p)
            answer = next(key for key, value in spec["options"].items() if value == "DIGIT THREE")
            if solve:
                content = json.dumps({"answer": answer})
            else:
                obj = declaration(p, answer)
                if not any("Your previous reply was rejected" in call for call in self.calls):
                    obj["check"] = "len(records)"
                content = json.dumps(obj)
            return {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 2}},
            }

    p = prompt()
    current = [p]
    gateway = Gateway()

    async def nosleep(_):
        await asyncio.sleep(0)

    client = SC.ScaleClient(gateway, workers=1, sleep=nosleep)
    result = asyncio.run(SC.run_shard([p], tmp_path, client, SC.Spec(P.build_generation_prompt, 3000), status_every_s=0.01, log=lambda *_: None))
    assert result["prompts_done"] == 1 and result["prompts_failed"] == 0
    assert result["gold_verified_items"] == 1
    records = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in records] == ["gen", "repair", "solve"], records
    assert all(r["ok"] for r in records)
    assert all(r["request_sha256"] for r in records)
    assert json.loads(records[1]["content"])["check"] == F.get_spec(p)["check"]
    before = len(gateway.calls)
    client = SC.ScaleClient(gateway, workers=1, sleep=nosleep)
    result = asyncio.run(SC.run_shard([p], tmp_path, client, SC.Spec(P.build_generation_prompt, 3000), status_every_s=0.01, log=lambda *_: None))
    assert len(gateway.calls) == before
    assert result["prompts_done"] == 1


def test_wrong_declared_answer_is_not_repaired_into_acceptance(tmp_path):
    import asyncio

    from data.generator_bakeoff import scale as SC

    p = prompt()
    spec = F.get_spec(p)
    correct = next(key for key, value in spec["options"].items() if value == "DIGIT THREE")
    wrong = next(key for key in spec["options"] if key != correct)

    class Gateway:
        def __init__(self):
            self.calls = []

        def __call__(self, body):
            self.calls.append(body)
            return {
                "choices": [{"message": {"content": json.dumps(declaration(p, wrong))}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 2}},
            }

    async def nosleep(_):
        await asyncio.sleep(0)

    client = SC.ScaleClient(Gateway(), workers=1, sleep=nosleep)
    result = asyncio.run(SC.run_shard([p], tmp_path, client, SC.Spec(P.build_generation_prompt, 3000), status_every_s=0.01, log=lambda *_: None))
    assert result["prompts_done"] == 1 and result["gold_verified_items"] == 0
    records = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in records] == ["gen", "solve"]
    prompts = [p]
    store = {r["key"]: r for r in records}
    accepted, rejected = G.gate_items(prompts, store)
    assert not accepted
    assert [r["reason"] for r in rejected] == ["gold_not_verified"]


def test_fixed_input_and_dedup_tests_fail_under_mutation():
    source = Path(V.__file__).read_text()
    needle = "        family_error = families.validate_input(prompt, obj)"
    assert source.count(needle) == 1
    mutated = source.replace(needle, "        family_error = None")
    namespace = {"__name__": "data.generator_bakeoff.verify", "__package__": "data.generator_bakeoff", "__file__": str(Path(V.__file__))}
    exec(compile(mutated, "mutated_verify.py", "exec"), namespace)  # noqa: S102 - intentional mutation fixture
    p = prompt()
    spec = F.get_spec(p)
    answer = next(key for key, text in spec["options"].items() if text == "DIGIT THREE")
    obj = declaration(p, answer)
    obj["question"] = "rewritten"
    verdict = namespace["verify"](p["task"], p, obj)
    assert verdict["schema_ok"], "mutation must bypass the fixed-question check"
    assert V.verify(p["task"], p, obj)["schema_error"] == "family_question_mismatch"

    stage_source = Path(G.__file__).read_text()
    needle = "                if instance_key in seen_family_instances:"
    assert stage_source.count(needle) == 1
    mutated = stage_source.replace(needle, "                if False:")
    namespace = {"__name__": "data.v3.gen_stage", "__package__": "data.v3", "__file__": str(Path(G.__file__))}
    exec(compile(mutated, "mutated_gen_stage.py", "exec"), namespace)  # noqa: S102 - intentional mutation fixture
    records = {}
    for p in (prompt(), prompt()):
        obj = declaration(p, answer)
        records[f"gen|{p['prompt_id']}|{p['generator']}"] = {"ok": True, "content": json.dumps(obj)}
        records[f"solve|{p['prompt_id']}|{p['generator']}|{p['solver']}"] = {"ok": True, "content": json.dumps({"answer": answer})}
    accepted, rejected = namespace["gate_items"]([prompt(), prompt()], records)
    assert len(accepted) == 2 and not rejected, "mutation must disable duplicate rejection"
    accepted, rejected = G.gate_items([prompt(), prompt()], records)
    assert len(accepted) == 1 and len(rejected) == 1


def test_shortest_name_rejects_ties_and_is_order_independent():
    records = [
        {"codepoint": "U+0041", "char": "A", "name": "LATIN CAPITAL LETTER A", "category": "Lu", "numeric_value": None, "mirrored": False},
        {"codepoint": "U+0042", "char": "B", "name": "LATIN CAPITAL LETTER B", "category": "Lu", "numeric_value": None, "mirrored": False},
        {"codepoint": "U+0033", "char": "3", "name": "DIGIT THREE WITH A LONGER NAME", "category": "Nd", "numeric_value": 3.0, "mirrored": False},
    ]
    with pytest.raises(ValueError, match="ambiguous"):
        prompt(records=records)
    with pytest.raises(ValueError, match="ambiguous"):
        prompt(records=list(reversed(records)))


def test_legacy_dsl_behavior_matches_pinned_parent():
    from data.generator_bakeoff import dsl

    parent_path = ROOT / "data/generator_bakeoff/dsl.py"
    parent = parent_path.read_bytes()
    assert hashlib.sha256(parent).hexdigest() == "c7dfafbbaa8b7da306dcfa97851eeed2c053ebea47132fd0bcfcd24fbbc32aa2"
    namespace = {"__name__": "data.generator_bakeoff.dsl", "__package__": "data.generator_bakeoff", "__file__": str(parent_path)}
    exec(compile(parent, "parent_dsl.py", "exec"), namespace)  # noqa: S102 - pinned compatibility fixture
    records = [{"n": "a", "s": 3}, {"n": "b", "s": 5}]
    expressions = [
        'max(records, key=lambda r: r["s"])["n"]',
        'min(records, key=lambda r: abs(r["s"]))["n"]',
        'sorted(records, key=lambda r: len(r["n"]))[0]["n"]',
        'sum(1 for r in records if r["s"] > 2) / len(records)',
    ]
    for expression in expressions:
        outcomes = []
        for module in (namespace, dsl):
            try:
                outcomes.append(("ok", module["evaluate"](expression, records) if isinstance(module, dict) else module.evaluate(expression, records)))
            except Exception as exc:
                outcomes.append((type(exc).__name__, str(exc)))
        assert outcomes[0] == outcomes[1], (expression, outcomes)


def test_family_plan_requires_unicode_domain_and_preserves_unconfigured_tasks(tmp_path):
    base = ["plan", "--out", str(tmp_path / "plan"), "--per-task", "choice=2,noul=2", "--shards", "1", "--generator", "inkling-2-small", "--solver", "ergo", "--family", "choice=shortest_name"]
    with pytest.raises(SystemExit, match="unicode=1.0"):
        SC.main(base)
    assert not (tmp_path / "plan").exists()
    SC.main(base + ["--domains", "unicode=1.0"])
    prompts = [json.loads(line) for line in (tmp_path / "plan/shard-000-of-001/prompts.jsonl").read_text().splitlines()]
    assert {p["domain"] for p in prompts} == {"unicode"}
    assert {p["task"] for p in prompts if "family" in p} == {"choice"}
    assert all("family" not in p for p in prompts if p["task"] == "noul")
    manifest = json.loads((tmp_path / "plan/plan.json").read_text())
    assert manifest["domains_to_use"] == {"unicode": 1.0}


def test_family_plan_rejects_self_solver(tmp_path):
    with pytest.raises(ValueError, match="independent solver"):
        SC.build_scale_prompts(
            {"choice": 1}, 7, "S", G,
            domains_to_use={"unicode": 1.0},
            generators=("nemochonk-flash",), solvers=("nemochonk-flash",),
            families={"choice": ("shortest_name",)}, pool_size=100,
        )


def test_family_noul_production_prompt_has_no_contradictory_want_label():
    p = prompt("noul", "numeric_majority")
    p["want_label"] = not F.dsl.evaluate(F.get_spec(p)["check"], p["records"])
    text = G.gen_text(p)
    assert "The correct answer to your question must be" not in text
    assert F.get_spec(p)["question"] in text
    legacy = dict(p)
    del legacy["family"]
    legacy_text = G.gen_text(legacy)
    assert "The correct answer to your question must be" in legacy_text


def test_family_cli_plan_and_legacy_resume_fingerprint_compatibility(tmp_path):
    gateway = tmp_path / "gateway.json"
    gateway.write_text(json.dumps({"models": [{"id": model, "owned_by": "alcf-test"} for model in ("ergo", "inkling", "inkling-2-small", "muse-spark-open", "nemochonk-flash", "nemochonk-nano", "beam-1.0")]}))
    out = tmp_path / "family-plan"
    result = SC.main([
        "plan", "--out", str(out), "--per-task", "choice=2,noul=2,score=2", "--shards", "1",
        "--alcf-only", "--gateway-evidence", str(gateway),
        "--generator", "inkling-2-small", "--solver", "ergo", "--solver", "nemochonk-nano",
        "--domains", "unicode=1.0", "--pool-size", "100",
        "--family", "choice=shortest_name", "--family", "noul=numeric_majority", "--family", "score=letter_fraction",
    ])
    assert result == 0
    prompts = [json.loads(line) for line in (out / "shard-000-of-001/prompts.jsonl").read_text().splitlines()]
    assert len(prompts) == 6
    assert {p["domain"] for p in prompts} == {"unicode"}
    assert all(p["generator"] != p["solver"] for p in prompts)
    assert {p["family"] for p in prompts} == {"shortest_name", "numeric_majority", "letter_fraction"}

    # Legacy prompt generation and solve fingerprint reconstruction are unchanged.
    legacy = prompt()
    del legacy["family"]
    legacy["task"] = "noul"
    legacy["want_label"] = True
    obj = {"question": "Is anything listed?", "label": True, "check": "len(records) > 0"}
    gen = {"key": f"gen|{legacy['prompt_id']}|{legacy['generator']}", "ok": True, "content": json.dumps(obj), "phase": "gen", "prompt_id": legacy["prompt_id"], "model": legacy["generator"]}
    solve = {"key": f"solve|{legacy['prompt_id']}|{legacy['generator']}|{legacy['solver']}", "ok": True, "content": '{"answer": true}', "phase": "solve", "prompt_id": legacy["prompt_id"], "model": legacy["solver"]}
    from data.generator_bakeoff.run import request_fingerprint
    gen["request_sha256"] = request_fingerprint(G.gen_text(legacy), G.P_MAX, 0.7, None, model=legacy["generator"], phase="gen")
    verdict = V.verify(legacy["task"], legacy, obj)
    solve["request_sha256"] = request_fingerprint(P.build_solve_prompt(legacy["task"], legacy["state"], verdict), 1500, 0.0, {"generator": legacy["generator"]}, model=legacy["solver"], phase="solve")
    ledger = tmp_path / "calls.jsonl"
    ledger.write_text(json.dumps(gen) + "\n" + json.dumps(solve) + "\n")
    info = G.validate_request_fingerprints([legacy], G.load_calls([ledger])[0])
    assert info["checked"] is True
    assert info["records_verified_by_phase"] == {"gen": 1, "solve": 1}


def test_family_import_does_not_legitimize_legacy_custom_check():
    from data.generator_bakeoff import dsl

    p = prompt()
    spec = F.get_spec(p)
    answer = next(key for key, text in spec["options"].items() if text == "DIGIT THREE")
    obj = {"question": spec["question"], "options": spec["options"], "answer": answer, "check": "shortest_name(records)"}
    del p["family"]
    verdict = V.verify("choice", p, obj)
    assert verdict["check_ok"] is False
    assert "not whitelisted" in verdict["check_error"]
    with pytest.raises(dsl.DslError, match="not whitelisted"):
        dsl.evaluate("shortest_name(records)", p["records"])


def test_family_planning_rejects_non_unicode_before_loading_sources(monkeypatch):
    def unexpected_load(*args, **kwargs):
        raise AssertionError("source pool loaded before family domain validation")

    monkeypatch.setattr(SC.S, "load_pkg_pool", unexpected_load)
    monkeypatch.setattr(SC.S, "load_unicode_pool", unexpected_load)
    monkeypatch.setattr(SC.S, "load_zone_pool", unexpected_load)
    with pytest.raises(ValueError, match="unicode=1.0"):
        SC.build_scale_prompts(
            {"choice": 1}, 7, "D", G,
            domains_to_use={"unicode": 0.8, "zone": 0.2},
            generators=("inkling-2-small",), solvers=("ergo",),
            families={"choice": ("shortest_name",)}, pool_size=100,
        )


def test_alcf_only_rejects_explicit_unresolved_domain_before_planning(tmp_path, monkeypatch):
    gateway = tmp_path / "gateway.json"
    gateway.write_text(json.dumps({"models": [{"id": model, "owned_by": "alcf-test"} for model in ("ergo", "inkling", "inkling-2-small", "muse-spark-open", "nemochonk-flash", "nemochonk-nano", "beam-1.0")]}))

    def unexpected_load(*args, **kwargs):
        raise AssertionError("unresolved source pool loaded")

    monkeypatch.setattr(SC.S, "load_pkg_pool", unexpected_load)
    out = tmp_path / "pkg-plan"
    with pytest.raises(SystemExit, match="alcf-only"):
        SC.main([
            "plan", "--out", str(out), "--per-task", "choice=1", "--shards", "1",
            "--alcf-only", "--gateway-evidence", str(gateway),
            "--generator", "inkling-2-small", "--solver", "ergo",
            "--domains", "pkg=1.0", "--pool-size", "100",
        ])
    assert not out.exists()


def test_parent_prompt_builder_is_byte_identical_without_family():
    parent_path = ROOT / "data/generator_bakeoff/prompts.py"
    parent = parent_path.read_text()
    additions = (
        '    if "family" in p:\n        from . import families\n\n        return families.build_generation_prompt(p)\n',
        '    if item.get("family"):\n        head += "Answer the fixed question exactly; do not rewrite it.\\n"\n',
    )
    for addition in additions:
        assert parent.count(addition) == 1
        parent = parent.replace(addition, "", 1)
    assert hashlib.sha256(parent.encode()).hexdigest() == "9c6b7de13561dd42d9174967d2719da6b7b710bda3a7a1f9b820c0f3f449b685"
    namespace = {"__name__": "data.generator_bakeoff.prompts", "__package__": "data.generator_bakeoff", "__file__": str(parent_path)}
    exec(compile(parent, "parent_prompts.py", "exec"), namespace)  # noqa: S102 - pinned compatibility fixture
    p = prompt()
    del p["family"]
    assert P.build_generation_prompt(p) == namespace["build_generation_prompt"](p)
    item = {"question": "Q", "options": {"a": "A"}, "gold": "a"}
    assert P.build_solve_prompt("choice", "state", item) == namespace["build_solve_prompt"]("choice", "state", item)
