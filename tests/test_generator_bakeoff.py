"""Offline tests for the generator bake-off harness (no gateway, no network)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import urllib.error
from pathlib import Path

import pytest

from data.generator_allowlist import ALLOWED_GENERATORS, GeneratorNotAllowed
from data.generator_bakeoff import dsl, metrics, prompts as P, verify as V
from data.generator_bakeoff.client import CallResult, GatewayClient, load_gateway_env
from data.generator_bakeoff.run import CallStore, Budget, run_all, solver_for

RESULTS = Path(__file__).resolve().parents[1] / "results" / "generator_bakeoff"
RECORDS = [{"n": "a", "s": 3, "k": "x"}, {"n": "b", "s": 5, "k": "y"}, {"n": "c", "s": 9, "k": "x"}]


# ------------------------------------------------------------------------------ dsl


@pytest.mark.parametrize(
    "expr,expected",
    [
        ('max(records, key=lambda r: r["s"])["n"]', "c"),
        ('sum(1 for r in records if r["k"] == "x") / len(records)', 2 / 3),
        ('all(r["s"] > 2 for r in records)', True),
        ('records[-1]["s"] - records[0]["s"]', 6),
        ('lower("AbC")', "abc"),
    ],
)
def test_dsl_evaluates_the_documented_grammar(expr, expected):
    assert dsl.evaluate(expr, RECORDS) == expected


@pytest.mark.parametrize(
    "expr",
    [
        '__import__("os").system("true")',
        'records[0].keys()',
        'open("/etc/passwd")',
        'records[0]["s"] ** 99',
        '"a" * 10000000000',
        '[x for x in range(3)]',
        'records[len(records) - 1]',
        '(lambda: 1)()',
        'globals()',
        'eval("1")',
        "f'{records}'",
        "records[0]['s'] if 1 else __builtins__",
        "",
        "x" * 700,
    ],
)
def test_dsl_rejects_everything_outside_the_grammar(expr):
    with pytest.raises(dsl.DslError):
        dsl.evaluate(expr, RECORDS)


def test_dsl_runtime_errors_become_dsl_errors():
    with pytest.raises(dsl.DslError):
        dsl.evaluate('records[0]["missing"]', RECORDS)
    with pytest.raises(dsl.DslError):
        dsl.evaluate('1 / 0', RECORDS)


# -------------------------------------------------------------------------- verify


def _prompt(task="noul"):
    return {"task": task, "records": RECORDS, "state": "a has 3. b has 5. c has 9.", "seed_item": {"instructions": "Is s of c above 5?", "label": True, "cognitive_type": "lookup"}}


def test_parse_strict_vs_lenient():
    assert V.parse_json_object('{"a": 1}') == ({"a": 1}, True)
    assert V.parse_json_object('```json\n{"a": 1}\n```') == ({"a": 1}, False)
    assert V.parse_json_object('<think>x {</think> text {"a": {"b": 2}} tail') == ({"a": {"b": 2}}, False)
    assert V.parse_json_object("no json")[0] is None
    assert V.parse_json_object('{"a": ')[0] is None


def test_noul_gold_is_the_program_not_the_declared_label():
    good = {"question": "Is c above 5?", "label": True, "check": 'records[2]["s"] > 5'}
    lying = {**good, "label": False}
    assert V.verify("noul", _prompt(), good)["gold_verified"] is True
    v = V.verify("noul", _prompt(), lying)
    assert v["gold"] is True and v["gold_verified"] is False


def test_constant_check_is_never_verified():
    v = V.verify("noul", _prompt(), {"question": "Q?", "label": True, "check": "1 < 2"})
    assert v["constant_check"] is True and v["gold_verified"] is False


def test_unevaluable_check_is_not_verified():
    v = V.verify("noul", _prompt(), {"question": "Q?", "label": True, "check": 'records[0].x'})
    assert v["schema_ok"] and v["check_ok"] is False and v["gold_verified"] is False


def test_choice_requires_exactly_one_matching_option_and_the_declared_key():
    base = {"question": "Which name has the largest s?", "check": 'max(records, key=lambda r: r["s"])["n"]'}
    ok = {**base, "options": {"a": "a", "b": "b", "c": "c", "d": "z"}, "answer": "c"}
    assert V.verify("choice", _prompt("choice"), ok)["gold_verified"] is True
    wrong_key = {**ok, "answer": "a"}
    assert V.verify("choice", _prompt("choice"), wrong_key)["gold_verified"] is False
    two_match = {**base, "options": {"a": "c", "b": "C", "c": "x", "d": "z"}, "answer": "a"}
    v = V.verify("choice", _prompt("choice"), two_match)
    assert v["n_matching_options"] == 2 and v["gold_verified"] is False
    none_match = {**base, "options": {"a": "q", "b": "r", "c": "x", "d": "z"}, "answer": "a"}
    assert V.verify("choice", _prompt("choice"), none_match)["gold_verified"] is False


def test_choice_numeric_options_compare_by_value():
    obj = {"question": "How many records have k = x?", "check": 'sum(1 for r in records if r["k"] == "x")',
           "options": {"a": "1", "b": "2.0", "c": "3", "d": "4"}, "answer": "b"}
    assert V.verify("choice", _prompt("choice"), obj)["gold_verified"] is True


def test_choice_flags_gold_in_question_and_position_features():
    obj = {"question": "Is gamma the name with the largest s?", "check": 'lower("GAMMA") + ""',
           "options": {"a": "alpha", "b": "beta", "c": "gamma", "d": "delta"}, "answer": "c"}
    v = V.verify("choice", _prompt("choice"), obj)
    assert v["gold_in_question"] is True
    assert v["constant_check"] is True and v["gold_verified"] is False
    assert v["options_same_type"] is True


def test_score_tolerance_and_range():
    obj = {"question": "Fraction with k = x?", "check": 'sum(1 for r in records if r["k"] == "x") / len(records)', "score": 0.667}
    assert V.verify("score", _prompt("score"), obj)["gold_verified"] is True
    assert V.verify("score", _prompt("score"), {**obj, "score": 0.5})["gold_verified"] is False
    out_of_range = {**obj, "check": 'sum(r["s"] for r in records)', "score": 17}
    assert V.verify("score", _prompt("score"), out_of_range)["gold_verified"] is False
    assert V.verify("score", _prompt("score"), {**obj, "score": True})["schema_ok"] is False


def test_hedge_and_field_leak_flags():
    obj = {"question": "Roughly how many have installed_mib above 3?", "label": True, "check": 'records[0]["s"] > 1'}
    v = V.verify("noul", _prompt(), obj)
    assert v["hedged"] and v["field_leak"]


def test_confounder_verification_is_strict_about_three_valid_keys():
    p = _prompt("confounders")
    good = {"additional_options": {"partly_met": "Only part of the condition is met here", "needs_more_data": "More data is needed to decide this", "met_with_caveat": "Met but only under one stated caveat"}}
    v = V.verify("confounders", p, good)
    assert v["all_valid"] and v["exactly_three"] and v["legacy_accepts"] and v["length_ok"]
    four = {"additional_options": {**good["additional_options"], "extra_one": "A fourth option that was not asked for"}}
    v4 = V.verify("confounders", p, four)
    assert v4["exactly_three"] is False and v4["all_valid"] is False and v4["legacy_accepts"] is True
    bad_key = {"additional_options": {"Bad Key": "x y z a b c", "ok_one": "Fine description with five words", "ok_two": "Another fine description with five words"}}
    assert V.verify("confounders", p, bad_key)["all_valid"] is False
    restate = {"additional_options": {"yes": "Answer is yes in every way", "no_way": "Answer is no in every way", "other": "Some other possible reading here"}}
    assert V.verify("confounders", p, restate)["restates_binary"] is True


def test_solver_scoring():
    item = {"gold": True}
    assert V.score_solver_answer("noul", item, True) is True
    assert V.score_solver_answer("noul", item, "true") is None
    assert V.score_solver_answer("score", {"gold": 0.5}, 0.52) is True
    assert V.score_solver_answer("score", {"gold": 0.5}, 0.9) is False
    assert V.score_solver_answer("choice", {"gold": "c"}, "c") is True
    assert V.score_solver_answer("choice", {"gold": None}, "c") is None


# ----------------------------------------------------------------- prompt set / hash


def test_committed_prompt_set_matches_its_recorded_hash_and_shape():
    prompts = P.read_prompt_set(RESULTS / "prompts.jsonl")
    assert len(prompts) == 96
    assert {p["task"] for p in prompts} == set(P.TASKS)
    per_task = {t: [p for p in prompts if p["task"] == t] for t in P.TASKS}
    assert all(len(v) == 24 for v in per_task.values())
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    assert manifest["prompt_set_sha256"] == P.prompt_set_hash(prompts)
    # same sources across tasks, so every model sees the same material per task
    assert {p["source_id"] for p in per_task["noul"]} == {p["source_id"] for p in per_task["choice"]}
    cells = {(p["domain"], p["size"], p["difficulty"]) for p in per_task["noul"]}
    assert len(cells) == 12


def test_confounder_seed_labels_are_recomputable_from_the_records():
    for p in P.read_prompt_set(RESULTS / "prompts.jsonl"):
        if p["task"] != "confounders":
            continue
        q, recs, label = p["seed_item"]["instructions"], p["records"], p["seed_item"]["label"]
        if q.startswith("Does ") and "observe daylight" in q:
            zone = q[len("Does "):-len(" observe daylight saving time?")]
            assert next(r for r in recs if r["zone"] == zone)["observes_dst"] is label
        elif q.startswith("Is the installed size of "):
            name, rest = q[len("Is the installed size of "):].split(" larger than ")
            thr = float(rest.split()[0])
            assert (next(r for r in recs if r["name"] == name)["installed_mib"] > thr) is label
        elif q.startswith("Does U+"):
            cp, rest = q[len("Does "):].split(" belong to the general category ")
            assert (next(r for r in recs if r["codepoint"] == cp)["category"] == rest.rstrip("?")) is label
        elif "largest download size" in q:
            big = max(recs, key=lambda r: r["download_mib"])
            most = max(recs, key=lambda r: r["dependencies"])
            assert (big is most) is label
        elif "July offset of every" in q:
            thr = float(q.split("UTC+")[1].split(" ")[0].rstrip("?"))
            assert all(r["july_offset_h"] >= thr for r in recs) is label
        elif "general category starting with L" in q:
            assert (sum(r["category"].startswith("L") for r in recs) >= 2) is label
        else:
            pytest.fail(f"unrecognised seed question: {q}")


def test_rendered_state_contains_every_record_fact():
    for p in P.read_prompt_set(RESULTS / "prompts.jsonl"):
        if p["task"] != "noul":
            continue
        for r in p["records"]:
            key = r.get("name") or r.get("zone") or r.get("codepoint")
            assert key in p["state"]


def test_sources_never_touch_benchmark_modules():
    src = (Path(__file__).resolve().parents[1] / "data" / "generator_bakeoff" / "sources.py").read_text()
    for banned in ("benchmarks", "jevbench", "openjev", "pipeline", "synthetic"):
        assert banned not in src.lower().replace("not a benchmark", "")


# ------------------------------------------------------------------------- client


def test_client_refuses_a_forbidden_model_before_any_request():
    client = GatewayClient("http://gateway.invalid:1/v1/chat/completions", "sk-secret", no_shared_limiter=True)
    client._post = lambda body: pytest.fail("request was sent")  # type: ignore[method-assign]
    with pytest.raises(GeneratorNotAllowed):
        asyncio.run(client.chat("gpt-5.6-luna", "x", max_tokens=5, temperature=0))


def test_client_errors_never_carry_the_url_or_key():
    client = GatewayClient("http://secret-host.invalid:1/v1/chat/completions", "sk-secret", max_transport_attempts=2, no_shared_limiter=True)

    def boom(_body):
        raise urllib.error.URLError("http://secret-host.invalid:1 sk-secret")

    client._post = boom  # type: ignore[method-assign]

    async def go():
        import data.generator_bakeoff.client as mod
        real = mod.asyncio.sleep
        mod.asyncio.sleep = lambda _s: real(0)
        try:
            return await client.chat("ergo", "x", max_tokens=5, temperature=0)
        finally:
            mod.asyncio.sleep = real

    res = asyncio.run(go())
    blob = json.dumps(res.__dict__)
    assert not res.ok and res.error == "network" and res.attempts == 2
    assert "sk-secret" not in blob and "secret-host" not in blob


def test_circuit_breaker_blocks_a_failing_model():
    client = GatewayClient("http://x.invalid/v1/chat/completions", "k", max_transport_attempts=1, breaker_threshold=2, no_shared_limiter=True)
    client._post = lambda _b: (_ for _ in ()).throw(urllib.error.HTTPError("u", 429, "rate", {}, None))  # type: ignore[arg-type,method-assign]

    async def go():
        a = await client.chat("ergo", "x", max_tokens=5, temperature=0)
        b = await client.chat("ergo", "x", max_tokens=5, temperature=0)
        c = await client.chat("ergo", "x", max_tokens=5, temperature=0)
        return a, b, c

    a, b, c = asyncio.run(go())
    assert a.error == "http_429" and "ergo" in client.blocked and c.error == "circuit_open" and c.attempts == 0


def test_load_gateway_env_reads_file_without_leaking(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    f = tmp_path / "env"
    f.write_text("# c\nLLM_BASE_URL=http://h.invalid:9\nLLM_API_KEY='k'\nOTHER=ignored\n")
    url, key = load_gateway_env(str(f))
    assert url == "http://h.invalid:9/v1/chat/completions" and key == "k"
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        f.write_text("LLM_BASE_URL=http://h.invalid:9\n")
        load_gateway_env(str(f))


# ------------------------------------------------- end-to-end with a fake gateway


class FakeClient:
    """Answers generation prompts with a verified item and solver prompts correctly."""

    blocked: set[str] = set()

    def __init__(self, broken_first: bool = False):
        self.calls: list[tuple[str, str]] = []
        self.broken_first = broken_first
        self._seen: set[str] = set()

    async def chat(self, model, prompt, *, max_tokens, temperature):
        from data.generator_allowlist import require_allowed_generator

        require_allowed_generator(model)
        self.calls.append((model, prompt[:40]))
        if "Answer with ONLY a JSON object" in prompt or "Pick the single option" in prompt:
            return CallResult(ok=True, content='{"answer": true}', completion_tokens=5, latency_s=0.1)
        if "additional_options" in prompt and "Generate exactly 3" in prompt:
            body = {"additional_options": {"partly_met": "Only part of the condition is met here", "needs_data": "More data is needed to decide this", "caveat_met": "Met but only under one stated caveat"}}
        elif '"options"' in prompt:
            body = None
        elif "true/false" in prompt:
            if self.broken_first and (model, "noul") not in self._seen and "Your previous reply was rejected" not in prompt:
                self._seen.add((model, "noul"))  # type: ignore[arg-type]
                return CallResult(ok=True, content="not json at all", completion_tokens=7, latency_s=0.1)
            body = {"question": "Is the first record's first field present?", "label": True, "check": 'len(records) > 0 and records[0] != None'}
        else:
            body = {"question": "What fraction?", "score": 1.0, "check": 'len(records) / len(records)'}
        if body is None:
            body = {"question": "Which?", "options": {"a": "p", "b": "q", "c": "r", "d": "s"}, "answer": "a", "check": '"p" if len(records) > 0 else "q"'}
        return CallResult(ok=True, content=json.dumps(body), completion_tokens=50, reasoning_tokens=10, latency_s=0.2)


def _tiny_prompt_set(tmp_path):
    out = tmp_path / "bake"
    out.mkdir()
    shutil.copy(RESULTS / "prompts.jsonl", out / "prompts.jsonl")
    prompts = [p for p in P.read_prompt_set(out / "prompts.jsonl") if p["source_id"] == "zone-short-easy-0"]
    return out, prompts


def test_end_to_end_with_fake_gateway_and_resume(tmp_path):
    out, prompts = _tiny_prompt_set(tmp_path)
    models = list(ALLOWED_GENERATORS)
    store = CallStore(out / "calls.jsonl")
    client = FakeClient(broken_first=True)
    asyncio.run(run_all(prompts, models, store, client, Budget(10**9), log=lambda *_: None))
    n_first = len(client.calls)
    assert n_first > 0
    # resume replays from calls.jsonl and sends nothing
    client2 = FakeClient()
    asyncio.run(run_all(prompts, models, CallStore(out / "calls.jsonl"), client2, Budget(10**9), log=lambda *_: None))
    assert client2.calls == []
    # raw log has no credential-shaped fields
    raw = (out / "calls.jsonl").read_text()
    assert "Authorization" not in raw and "api_key" not in raw.lower()

    result = metrics.analyze(out, models)
    noul = result["tasks"]["noul"]
    assert set(noul) == set(models)
    for m in models:
        assert noul[m]["repair_attempt_rate"] == 1.0  # the first reply was broken for each model
        assert noul[m]["repair_success_rate"] == 1.0
        assert noul[m]["first_pass_gold_verified_rate"] == 0.0
        assert noul[m]["gold_verified_rate"] == 1.0
        assert noul[m]["solver_agreement"] == 1.0
    assert result["tasks"]["choice"]["ergo"]["gold_position_counts"] == [1, 0, 0, 0]
    # metrics are a pure function of the two input files
    again = metrics.analyze(out, models)
    assert json.dumps(again, sort_keys=True) == json.dumps(result, sort_keys=True)
    assert result["calls_sha256"] == hashlib.sha256((out / "calls.jsonl").read_bytes()).hexdigest()


def test_token_budget_stops_further_calls(tmp_path):
    out, prompts = _tiny_prompt_set(tmp_path)
    store = CallStore(out / "calls.jsonl")
    client = FakeClient()
    asyncio.run(run_all(prompts[:1], ["ergo", "inkling-2-small"], store, client, Budget(1), log=lambda *_: None))
    assert len(client.calls) <= 3


def test_solver_never_equals_generator_and_spreads_evenly():
    models = list(ALLOWED_GENERATORS)
    for g in models:
        used = [solver_for(models, g, i) for i in range(10)]
        assert g not in used and set(used) == set(models) - {g}


# ------------------------------------------------------------------- routing rule


def test_routing_gate_cap_and_redistribution():
    def row(ver, sol, yld):
        return {"gold_verified_rate": ver, "solver_agreement": sol, "confirmed_yield": yld}

    table = {"noul": {"a": row(0.95, 0.95, 0.9), "b": row(0.9, 0.9, 0.3), "c": row(0.7, 0.99, 0.69), "d": row(0.95, 0.5, 0.47), "e": row(None, None, None)}}
    out = metrics.routing_proposal(table)["noul"]
    assert set(out["weights"]) == {"a", "b"} or set(out["weights"]) <= {"a", "b"}
    assert set(out["ineligible"]) == {"c", "d", "e"}
    assert abs(sum(out["weights"].values()) - 1.0) < 0.02 or max(out["weights"].values()) <= metrics.WEIGHT_CAP + 1e-9


def test_routing_cap_binds_with_enough_models():
    def row(y):
        return {"gold_verified_rate": 0.95, "solver_agreement": 0.95, "confirmed_yield": y}

    table = {"choice": {m: row(y) for m, y in {"a": 0.9, "b": 0.3, "c": 0.3, "d": 0.3, "e": 0.3}.items()}}
    w = metrics.routing_proposal(table)["choice"]["weights"]
    assert w["a"] == pytest.approx(metrics.WEIGHT_CAP, abs=1e-3)
    assert sum(w.values()) == pytest.approx(1.0, abs=0.01)


def test_chi2_uniform_p():
    assert metrics.chi2_uniform_p([5, 5, 5, 5]) == pytest.approx(1.0)
    assert metrics.chi2_uniform_p([20, 0, 0, 0]) < 0.001
    assert metrics.chi2_uniform_p([0, 0, 0, 0]) is None


def test_stale_or_failed_solve_records_do_not_mask_a_good_one(tmp_path):
    out, prompts = _tiny_prompt_set(tmp_path)
    p = next(x for x in prompts if x["task"] == "noul")
    models = ["ergo", "inkling-2-small", "nemochonk-flash"]
    store = CallStore(out / "calls.jsonl")
    gen = {"question": "Q?", "label": True, "check": "len(records) > 0"}
    store.put({"key": f"gen|{p['prompt_id']}|ergo", "ok": True, "content": json.dumps(gen), "completion_tokens": 1, "latency_s": 1, "reasoning_tokens": 0, "attempts": 1})
    pid = p["prompt_id"]
    store.put({"key": f"solve|{pid}|ergo|inkling", "ok": False, "model": "inkling", "error": "http_521", "content": ""})
    store.put({"key": f"solve|{pid}|ergo|nemochonk-flash", "ok": False, "model": "nemochonk-flash", "error": "http_521", "content": ""})
    store.put({"key": f"solve|{pid}|ergo|inkling-2-small", "ok": True, "model": "inkling-2-small", "content": '{"answer": true}'})
    row = next(r for r in metrics.collect_items([p], store, models) if r["model"] == "ergo")
    assert row["solver"] == "inkling-2-small" and row["solved"] is True
