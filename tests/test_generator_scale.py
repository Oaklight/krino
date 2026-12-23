"""Offline tests for the sharded, high-concurrency generation runner (fake transport)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import urllib.error
from pathlib import Path

import pytest

from data.generator_allowlist import GeneratorNotAllowed
from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import scale as SC

RESULTS = Path(__file__).resolve().parents[1] / "results" / "generator_bakeoff"
MODELS = ["ergo", "inkling-2-small", "nemochonk-flash", "nemochonk-nano"]


def noul_prompts(n: int) -> list[dict]:
    base = [p for p in P.read_prompt_set(RESULTS / "prompts.jsonl") if p["task"] == "noul"]
    out = []
    for i in range(n):
        p = dict(base[i % len(base)])
        p["prompt_id"] = f"noul:t-{i:04d}"
        p["generator"] = MODELS[i % 4]
        p["solver"] = MODELS[(i + 1) % 4]
        out.append(p)
    return out


class FakeGateway:
    """Thread-safe fake for ``post(body) -> dict`` with scripted failures and latency."""

    def __init__(self, latency: float = 0.0, fail=None):
        self.latency, self.fail = latency, fail or (lambda n, model, solve: None)
        self.lock = threading.Lock()
        self.calls: list[tuple[str, bool]] = []
        self.inflight = 0
        self.peak = 0

    def __call__(self, body: bytes) -> dict:
        req = json.loads(body)
        prompt = req["messages"][0]["content"]
        solve = "Answer with ONLY a JSON object" in prompt
        with self.lock:
            self.calls.append((req["model"], solve))
            n = len(self.calls)
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        try:
            if self.latency:
                time.sleep(self.latency)
            err = self.fail(n, req["model"], solve)
            if err:
                raise err
            content = '{"answer": true}' if solve else json.dumps({"question": "Is anything listed?", "label": True, "check": "len(records) > 0"})
            return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 2}}}
        finally:
            with self.lock:
                self.inflight -= 1


def http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, None)  # type: ignore[arg-type]


def client_for(post, workers=8, **kw) -> SC.ScaleClient:
    async def nosleep(_s):
        await asyncio.sleep(0)

    return SC.ScaleClient(post, workers=workers, sleep=nosleep, **kw)


def spec() -> SC.Spec:
    return SC.Spec(P.build_generation_prompt, 3000)


# ----------------------------------------------------------------------------- shards


def test_shards_are_deterministic_disjoint_and_complete():
    ps = noul_prompts(500)
    a = SC.split_shards(ps, 8)
    b = SC.split_shards(list(reversed(ps)), 8)
    ids = [{p["prompt_id"] for p in s} for s in a]
    assert {frozenset(x) for x in ids} == {frozenset(p["prompt_id"] for p in s) for s in b}
    assert sum(len(x) for x in ids) == 500 and len(set().union(*ids)) == 500
    for i in range(8):
        for j in range(i + 1, 8):
            assert not (ids[i] & ids[j])
    assert min(len(x) for x in ids) > 30  # roughly even
    assert all(SC.shard_of(p["prompt_id"], 8) == i for i, s in enumerate(a) for p in s)


def test_shard_assignment_is_independent_of_the_number_of_prompts():
    assert SC.shard_of("noul:t-0001", 16) == SC.shard_of("noul:t-0001", 16)
    assert SC.shard_of("a", 1) == 0


# ----------------------------------------------------------------------------- ledger


def test_second_writer_is_refused_and_lock_releases(tmp_path):
    s1 = SC.SafeStore(tmp_path / "calls.jsonl")
    with pytest.raises(SC.LedgerLocked):
        SC.SafeStore(tmp_path / "calls.jsonl")
    s1.close()
    SC.SafeStore(tmp_path / "calls.jsonl").close()


def test_partial_last_line_is_cut_and_kept(tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text(json.dumps({"key": "a", "ok": True}) + "\n" + json.dumps({"key": "b", "ok": True}) + "\n" + '{"key": "c", "ok": tr')
    s = SC.SafeStore(path)
    assert s.repaired_bytes > 0 and set(s.records) == {"a", "b"}
    assert path.read_text().endswith("\n") and len(path.read_text().splitlines()) == 2
    assert list(tmp_path.glob("calls.jsonl.partial-*"))[0].read_text().startswith('{"key": "c"')
    s.put({"key": "c", "ok": True})
    s.close()
    assert [json.loads(l)["key"] for l in path.read_text().splitlines()] == ["a", "b", "c"]


def test_corrupt_line_in_the_middle_is_a_hard_error(tmp_path):
    path = tmp_path / "calls.jsonl"
    path.write_text('{"key": "a", "ok": true}\nNOT JSON\n{"key": "b", "ok": true}\n')
    with pytest.raises(json.JSONDecodeError):
        SC.SafeStore(path)


def test_records_are_written_as_whole_lines_from_many_threads(tmp_path):
    s = SC.SafeStore(tmp_path / "calls.jsonl")
    big = "x" * 9000

    def work(k):
        for i in range(60):
            s.put({"key": f"{k}-{i}", "ok": True, "content": big})

    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    s.close()
    lines = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert len(lines) == 480 and len({json.loads(l)["key"] for l in lines}) == 480


# ---------------------------------------------------------------------------- limiter


def test_limiter_additive_increase_multiplicative_decrease_and_one_cut_per_burst():
    t = [0.0]
    lim = SC.ModelLimiter(8, 2, 32, cooldown_s=10, trip_after=99, dead_after_trips=5, clock=lambda: t[0])

    async def go():
        for _ in range(40):
            await lim.acquire()
            await lim.release(ok=True, backpressure=False, latency_s=1.0)
        grown = lim.limit
        for _ in range(3):  # a burst of three 429s inside 5 s -> a single halving
            await lim.acquire()
            await lim.release(ok=False, backpressure=True, latency_s=1.0)
        return grown, lim.limit

    grown, after = asyncio.run(go())
    assert grown > 8 and after == pytest.approx(grown / 2) and lim.cuts == 1


def test_limiter_never_leaves_its_bounds():
    t = [0.0]
    lim = SC.ModelLimiter(4, 2, 6, cooldown_s=1, trip_after=999, dead_after_trips=5, clock=lambda: t[0])

    async def go():
        for _ in range(300):
            await lim.acquire()
            await lim.release(ok=True, backpressure=False, latency_s=1.0)
        hi = lim.limit
        for _ in range(10):
            t[0] += 10
            await lim.acquire()
            await lim.release(ok=False, backpressure=True, latency_s=1.0)
        return hi, lim.limit

    hi, lo = asyncio.run(go())
    assert hi == 6 and lo == 2


def test_limiter_does_not_grow_while_latency_is_inflated():
    lim = SC.ModelLimiter(8, 2, 64, cooldown_s=1, trip_after=99, dead_after_trips=5)

    async def feed(n, latency):
        for _ in range(n):
            await lim.acquire()
            await lim.release(ok=True, backpressure=False, latency_s=latency)

    async def go():
        await feed(20, 1.0)  # baseline 1 s
        await feed(30, 5.0)  # latency inflates 5x: growth must stop once the window reflects it
        mid = lim.limit
        await feed(60, 5.0)
        return mid, lim.limit

    mid, end = asyncio.run(go())
    assert end == mid, (mid, end)


def test_breaker_opens_for_a_cooldown_then_recloses_and_only_dies_after_repeated_trips():
    t = [0.0]
    lim = SC.ModelLimiter(4, 1, 8, cooldown_s=10, trip_after=2, dead_after_trips=3, clock=lambda: t[0])

    async def fail(k=2):
        for _ in range(k):
            await lim.acquire()
            t[0] += 6
            await lim.release(ok=False, backpressure=True, latency_s=1)

    asyncio.run(fail())
    assert lim.trips == 1 and lim.open_until > t[0] and not lim.dead
    t[0] = lim.open_until + 0.1  # the cool-down elapses; the breaker re-closes and admits a call
    asyncio.run(fail())
    assert lim.trips == 2 and not lim.dead
    t[0] = lim.open_until + 0.1
    asyncio.run(fail())
    assert lim.dead


# ------------------------------------------------------------------------------ client


def test_429_is_retried_then_succeeds_and_is_counted():
    gw = FakeGateway(fail=lambda n, m, s: http(429) if n <= 2 else None)
    c = client_for(gw)
    res = asyncio.run(c.chat("ergo", "x", max_tokens=5, temperature=0))
    assert res.ok and res.attempts == 3 and c.metrics.errors["ergo"]["429"] == 2 and c.metrics.retries["ergo"] == 2
    assert c.limiter("ergo").cuts == 1


def test_non_retryable_client_error_is_not_retried():
    gw = FakeGateway(fail=lambda n, m, s: http(400))
    res = asyncio.run(client_for(gw).chat("ergo", "x", max_tokens=5, temperature=0))
    assert not res.ok and res.error == "http_400" and len(gw.calls) == 1


def test_auth_failure_is_fatal_and_stops_later_calls():
    gw = FakeGateway(fail=lambda n, m, s: http(401))
    c = client_for(gw)

    async def go():
        a = await c.chat("ergo", "x", max_tokens=5, temperature=0)
        b = await c.chat("ergo", "x", max_tokens=5, temperature=0)
        return a, b

    a, b = asyncio.run(go())
    assert c.fatal == "http_401" and b.attempts == 0 and len(gw.calls) == 1


def test_timeout_and_network_errors_are_retried_and_classified():
    seq = iter([TimeoutError(), urllib.error.URLError("boom"), None])
    gw = FakeGateway(fail=lambda n, m, s: next(seq))
    c = client_for(gw)
    res = asyncio.run(c.chat("ergo", "x", max_tokens=5, temperature=0))
    assert res.ok and res.attempts == 3
    errs = c.metrics.errors["ergo"]  # a builtin TimeoutError is "timeout" on 3.11+ and "network" on 3.10
    assert errs["timeout"] + errs["network"] == 2 and errs["network"] >= 1


def test_a_model_that_keeps_failing_is_declared_unavailable_not_retried_forever():
    gw = FakeGateway(fail=lambda n, m, s: http(521) if m == "ergo" else None)
    c = client_for(gw, trip_after=2, dead_after_trips=2, cooldown_s=0.0, max_attempts=2)

    async def go():
        out = []
        for _ in range(6):
            out.append(await c.chat("ergo", "x", max_tokens=5, temperature=0))
        out.append(await c.chat("nemochonk-flash", "x", max_tokens=5, temperature=0))
        return out

    out = asyncio.run(go())
    assert out[-2].error == "unavailable" and "ergo" in c.blocked and out[-1].ok
    assert sum(1 for m, _ in gw.calls if m == "ergo") <= 6


def test_forbidden_models_never_reach_the_transport():
    gw = FakeGateway()
    for m in ("gpt-5.6-luna", "Qwen/Qwen3.8-27B", "inkling"):
        with pytest.raises(GeneratorNotAllowed):
            asyncio.run(client_for(gw).chat(m, "x", max_tokens=5, temperature=0))
    assert gw.calls == []


# ------------------------------------------------------------------------------ runner


def run(prompts, out, gw, workers=8, **kw):
    c = client_for(gw, workers=workers, **kw)
    res = asyncio.run(SC.run_shard(prompts, out, c, spec(), status_every_s=0.05, log=lambda *_: None))
    return c, res


def test_end_to_end_ledger_keys_status_and_resume_without_duplicate_calls(tmp_path):
    ps = noul_prompts(40)
    gw = FakeGateway()
    c, res = run(ps, tmp_path, gw)
    assert res["prompts_done"] == 40 and res["gold_verified_items"] == 40 and res["prompts_failed"] == 0
    recs = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    keys = [r["key"] for r in recs]
    assert len(keys) == len(set(keys)) == 80  # one gen + one solve per prompt, none twice
    assert {r["phase"] for r in recs} == {"gen", "solve"}
    p0 = ps[0]
    assert f"gen|{p0['prompt_id']}|{p0['generator']}" in keys and f"solve|{p0['prompt_id']}|{p0['generator']}|{p0['solver']}" in keys
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["finished"] and status["requests_total"] == 80 and status["gold_verified_items"] == 40
    assert set(status["models"]) <= set(MODELS) and status["requests_per_s_overall"] > 0
    assert all(v["latency_p50_s"] is not None for v in status["models"].values())
    assert (tmp_path / "samples.jsonl").exists()
    # resume: nothing is sent again
    gw2 = FakeGateway()
    run(ps, tmp_path, gw2)
    assert gw2.calls == []
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 80


def test_resume_after_a_crash_sends_only_the_missing_calls(tmp_path):
    ps = noul_prompts(30)
    run(ps[:12], tmp_path, FakeGateway())  # "first run" finished 12 prompts
    with open(tmp_path / "calls.jsonl", "a") as f:  # and was killed in the middle of a write
        f.write('{"key": "gen|noul:t-0020|ergo", "ok": tr')
    gw = FakeGateway()
    run(ps, tmp_path, gw)
    assert len(gw.calls) == 2 * 18
    keys = [json.loads(l)["key"] for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert len(keys) == len(set(keys)) == 60


def test_failed_calls_are_retried_on_resume_and_ok_ones_are_not(tmp_path):
    ps = noul_prompts(10)
    gw = FakeGateway(fail=lambda n, m, s: http(500))
    c, res = run(ps, tmp_path, gw, max_attempts=2, trip_after=999)
    assert res["prompts_done"] == 0 and res["prompts_failed"] == 10
    gw2 = FakeGateway()
    run(ps, tmp_path, gw2)
    assert len(gw2.calls) == 20
    store = SC.CallStore(tmp_path / "calls.jsonl")
    assert all(store.get(f"gen|{p['prompt_id']}|{p['generator']}") for p in ps)


def test_in_flight_requests_stay_within_the_worker_bound(tmp_path):
    gw = FakeGateway(latency=0.01)
    c, _ = run(noul_prompts(60), tmp_path, gw, workers=6)
    assert 1 <= gw.peak <= 6


def test_more_workers_means_real_speedup(tmp_path):
    ps = noul_prompts(48)
    t0 = time.monotonic()
    run(ps, tmp_path / "a", FakeGateway(latency=0.03), workers=1, initial_per_model=64)
    serial = time.monotonic() - t0
    t0 = time.monotonic()
    run(ps, tmp_path / "b", FakeGateway(latency=0.03), workers=16, initial_per_model=64)
    parallel = time.monotonic() - t0
    assert parallel < serial / 4, (serial, parallel)


def test_two_shard_runners_in_parallel_never_share_a_write(tmp_path):
    ps = noul_prompts(80)
    shards = SC.split_shards(ps, 4)
    for i, sh in enumerate(shards):
        run(sh, tmp_path / f"s{i}", FakeGateway())
    stats = SC.merge_ledgers([tmp_path / f"s{i}" for i in range(4)], tmp_path / "merged")
    assert stats == {"records": 160, "ok": 160}
    same_dir = SC.SafeStore(tmp_path / "s0" / "calls.jsonl")
    with pytest.raises(SC.LedgerLocked):
        run(shards[0], tmp_path / "s0", FakeGateway())
    same_dir.close()


def test_merge_prefers_ok_records_and_dedupes(tmp_path):
    for name, recs in (("a", [{"key": "k", "ok": False}, {"key": "j", "ok": True}]), ("b", [{"key": "k", "ok": True}])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    out = SC.merge_ledgers([tmp_path / "a", tmp_path / "b"], tmp_path / "m")
    assert out == {"records": 2, "ok": 2}


def test_a_prompt_exception_does_not_kill_the_shard(tmp_path):
    ps = noul_prompts(6)
    ps[2]["generator"] = "gpt-5.6-luna"  # forbidden: must raise inside the worker, not leak out
    gw = FakeGateway()
    c, res = run(ps, tmp_path, gw)
    assert res["prompts_failed"] == 1 and res["prompts_done"] == 5
    assert all(m != "gpt-5.6-luna" for m, _ in gw.calls)


def test_merge_emits_matching_prompt_ledger_and_evidence(tmp_path):
    import hashlib

    shards = []
    for i in range(2):
        d = tmp_path / f"s{i}"
        d.mkdir()
        prompt = {"prompt_id":f"noul:t-{i}", "task":"noul", "domain":"zone", "state":"s",
                  "generator":"nemochonk-flash", "solver":"ergo", "records":[], "fields":[],
                  "instr_len":"short", "difficulty":"easy"}
        (d/f"prompts.shard{i}.jsonl").write_text(json.dumps(prompt)+"\n")
        record = {"key":f"gen|noul:t-{i}|nemochonk-flash", "ok":True, "request_sha256":str(i)}
        (d/"calls.jsonl").write_text(json.dumps(record)+"\n")
        evidence = {"owner_decision_canonical_sha256":"same", "owner_decision_file_sha256":"file",
                    "gateway_evidence":{"sha256":"gateway"}, "prompts_sha256":str(i), "ledger_sha256":str(i)}
        (d/"generation_admission_evidence.json").write_text(json.dumps(evidence))
        shards.append(d)
    out = tmp_path/"merged"
    stats = SC.merge_ledgers(shards, out)
    assert stats["records"] == 2 and stats["prompts"] == 2 and stats["evidence"] == 2
    evidence = json.loads((out/"generation_admission_evidence.json").read_text())
    assert evidence["prompts_sha256"] == hashlib.sha256(b"".join(p.read_bytes() for p in sorted(out.glob("prompts*.jsonl")))).hexdigest()
    assert evidence["ledger_sha256"] == hashlib.sha256((out/"calls.jsonl").read_bytes()).hexdigest()
    assert evidence["merge"]["shard_evidence_sha256"]


def test_merge_refuses_conflicting_admission_evidence(tmp_path):
    import pytest
    shards = []
    for i in range(2):
        d = tmp_path / f"s{i}"; d.mkdir()
        (d/"calls.jsonl").write_text(json.dumps({"key":str(i), "ok":True})+"\n")
        (d/"generation_admission_evidence.json").write_text(json.dumps({"owner_decision_canonical_sha256":str(i), "gateway_evidence":{"sha256":"same"}}))
        shards.append(d)
    with pytest.raises(ValueError, match="admission evidence differs"):
        SC.merge_ledgers(shards, tmp_path/"merged")


def test_plan_run_merge_finalize_sharded_path(tmp_path, monkeypatch):
    import hashlib

    from data.generator_bakeoff import scale_cli as CLI
    from data.v3 import admission as A
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    from data.v3 import gen_stage as G
    monkeypatch.setattr(G, "TunnelGatewayClient", lambda key: FakeClient())
    class FakeClient:
        def __init__(self): self._timeout = 1
        def _post(self, body):
            request = json.loads(body)
            solve = "Answer with ONLY a JSON object" in request["messages"][0]["content"]
            content = '{"answer": true}' if solve else json.dumps({"question":"Is anything listed?", "label":True, "check":"len(records) > 0"})
            return {"choices":[{"message":{"content":content}, "finish_reason":"stop"}],
                    "usage":{"prompt_tokens":1, "completion_tokens":1, "completion_tokens_details":{"reasoning_tokens":0}}}
    policy = tmp_path/"policy.json"
    policy.write_text(json.dumps(A.decision_record()))
    gateway = tmp_path/"gateway.json"
    gateway.write_text(json.dumps({"models":[{"id":m,"owned_by":"alcf-minerva"} for m in sorted(A.ALCF_GENERATORS)]}))
    plan = tmp_path/"plan"
    CLI.main(["plan", "--out",str(plan), "--per-task","noul=2", "--shards","2", "--seed","7", "--prefix","s",
              "--alcf-only", "--generator","nemochonk-flash", "--solver","ergo",
              "--gateway-evidence",str(gateway)])
    shard_dirs = sorted(plan.glob("shard-*-of-*"))
    assert len(shard_dirs) == 2
    for shard_dir in shard_dirs:
        CLI.main(["run", "--prompts",str(shard_dir/"prompts.jsonl"), "--dir",str(shard_dir),
                  "--workers","1", "--initial-per-model","1", "--max-per-model","1",
                  "--admission-manifest",str(policy), "--gateway-evidence",str(gateway), "--require-alcf-plan"])
    merged = tmp_path/"merged"
    CLI.main(["merge", "--dirs",*(str(d) for d in shard_dirs), "--out",str(merged),
              "--admission-manifest",str(policy), "--gateway-evidence",str(gateway)])
    assert (merged/"prompts.jsonl").exists() and (merged/"generation_admission_evidence.json").exists()
    corpus = tmp_path/"corpus.jsonl"
    corpus.write_text('{"id":"old", "state":"unrelated", "question":{"type":"noul","instructions":"Other?"}, "label":false}\n')
    (tmp_path/"dedup.json").write_text(json.dumps({corpus.name:hashlib.sha256(corpus.read_bytes()).hexdigest()}))
    refs = tmp_path/"refs"; refs.mkdir()
    ref = refs/"ref.jsonl"
    ref.write_text('{"state":"unrelated protected reference text", "question":{"instructions":"Other?", "criteria":null}, "label":false}\n')
    (tmp_path/"references.json").write_text(json.dumps({ref.name:hashlib.sha256(ref.read_bytes()).hexdigest()}))
    # The small fixture has only train candidates, so finalize must fail closed at the gate,
    # after all merged evidence and fingerprint checks have passed.
    with pytest.raises(SystemExit, match="independent protected gate failed"):
        G.main(["finalize", "--dir",str(merged), "--dedup-corpus",str(corpus),
                "--dedup-manifest",str(tmp_path/"dedup.json"), "--reference-dir",str(refs),
                "--reference-manifest",str(tmp_path/"references.json"),
                "--admission-manifest",str(policy), "--gateway-evidence",str(gateway),
                "--generation-evidence",str(merged/"generation_admission_evidence.json"),
                "--require-distinct-solver", "--quotas","choice=9,noul=6,score=5"])
