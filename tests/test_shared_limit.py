"""Shared limiter tests cover fail-closed state, configuration, and gate ordering."""

from __future__ import annotations

import asyncio
import json

import pytest

from data.v3.shared_limit import SharedLimitError, SharedRateLimiter


class Clock:
    def __init__(self): self.now = 1000.0
    def __call__(self): return self.now
    def advance(self, seconds): self.now += seconds


def test_bucket_is_shared_between_instances(tmp_path):
    clock = Clock(); state = tmp_path / "rate.json"
    a = SharedRateLimiter(state, 10, 1, clock); b = SharedRateLimiter(state, 10, 1, clock)
    assert a.try_take() == 0.0
    assert b.try_take() == pytest.approx(0.1, rel=0.2)
    clock.advance(0.2)
    assert b.try_take() == 0.0


def test_refill_is_capped_at_burst(tmp_path):
    clock = Clock(); lim = SharedRateLimiter(tmp_path/"rate.json", 100, 2, clock)
    clock.advance(10)
    assert lim.try_take() == 0.0 and lim.try_take() == 0.0
    assert lim.try_take() > 0.0


def test_corrupt_state_fails_closed(tmp_path):
    state = tmp_path/"rate.json"; state.write_text("not json")
    with pytest.raises(SharedLimitError):
        SharedRateLimiter(state, 1, 1, Clock()).try_take()


def test_unreadable_values_fail_closed(tmp_path):
    state = tmp_path/"rate.json"; state.write_text('{"tokens": -1, "ts": 0}')
    with pytest.raises(SharedLimitError):
        SharedRateLimiter(state, 1, 1, Clock()).try_take()


def test_rate_and_burst_are_bound_to_state(tmp_path):
    state = tmp_path/"rate.json"; clock = Clock()
    SharedRateLimiter(state, 5, 2, clock).try_take()
    with pytest.raises(SharedLimitError, match="rate mismatch"):
        SharedRateLimiter(state, 6, 2, clock).try_take()
    with pytest.raises(SharedLimitError, match="burst mismatch"):
        SharedRateLimiter(state, 5, 3, clock).try_take()


def test_legacy_state_without_configuration_is_accepted_once(tmp_path):
    state = tmp_path/"rate.json"; state.write_text('{"tokens": 1, "ts": 1000}')
    lim = SharedRateLimiter(state, 5, 2, Clock())
    assert lim.try_take() == 0.0
    payload = json.loads(state.read_text())
    assert payload["rate"] == 5 and payload["burst"] == 2


def test_state_file_stays_valid_json(tmp_path):
    clock = Clock(); state = tmp_path/"rate.json"; lim = SharedRateLimiter(state, 5, 1, clock)
    lim.try_take(); lim.try_take()
    assert set(json.loads(state.read_text())) == {"tokens", "ts", "rate", "burst"}


def test_rejects_non_positive_rate_and_small_burst(tmp_path):
    with pytest.raises(SharedLimitError): SharedRateLimiter(tmp_path/"r.json", 0)
    with pytest.raises(SharedLimitError): SharedRateLimiter(tmp_path/"r.json", 1, 0.5)


def test_async_acquire_consumes_tokens(tmp_path):
    lim = SharedRateLimiter(tmp_path/"r.json", 1000, 2, Clock())
    async def run():
        await lim.acquire(); await lim.acquire()
    asyncio.run(run())
    assert lim.try_take() > 0.0


def test_scale_client_gate_is_after_slot_and_immediately_before_post():
    from data.generator_bakeoff import scale
    events = []
    class Limiter:
        def __init__(self): self.inflight = 0; self.trips = 0
        async def acquire(self):
            events.append("slot Acquire".replace(" ", "_")); self.inflight += 1; return True
        async def release(self, **kwargs): self.inflight -= 1; events.append("slot_release")
    async def gate(): events.append("shared_gate")
    def post(body):
        events.append("post")
        return {"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{}}
    client = scale.ScaleClient(post, workers=1, initial_per_model=1, max_per_model=1, gate=gate)
    limiter = Limiter(); client.limiters["ergo"] = limiter
    result = asyncio.run(client.chat("ergo", "hi", max_tokens=5, temperature=0.0))
    assert result.ok
    assert events == ["slot_Acquire", "shared_gate", "post", "slot_release"]


def test_real_gateway_client_requires_limiter_and_charges_once(tmp_path, monkeypatch):
    from data.generator_bakeoff.client import GatewayClient
    monkeypatch.delenv("KRINO_OFFLINE_FAKE_TRANSPORT", raising=False)
    monkeypatch.delenv("KRINO_SHARED_RATE_FILE", raising=False)
    with pytest.raises(RuntimeError, match="shared limiter is required"):
        GatewayClient("https://example.com", "key")
    state = tmp_path/"rate.json"
    client = GatewayClient("https://example.com", "key", shared_rate_file=str(state),
                           shared_rate_per_s=1000, shared_rate_burst=2)
    calls = []
    def post(body):
        calls.append(body)
        return {"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{}}
    client._post = post
    result = asyncio.run(client.chat("ergo", "hello", max_tokens=5, temperature=0.0))
    assert result.ok and len(calls) == 1
    payload = json.loads(state.read_text())
    assert payload["tokens"] == 1.0


def test_scale_cli_planner_reserves_prompt_namespace(tmp_path, monkeypatch):
    from data.generator_bakeoff import scale_cli as CLI
    from data.v3 import gen_stage as G
    from data.v3 import admission as A
    from tests.gateway_fixtures import write_gateway
    gateway = write_gateway(tmp_path/"gateway_models.json")
    ledger = tmp_path/"reservations.json"
    out = tmp_path/"plan"
    rc = CLI.main(["plan", "--out", str(out), "--per-task", "noul=2", "--shards", "1",
                   "--seed", "7", "--prefix", "unique-round", "--alcf-only",
                   "--generator", "ergo", "--solver", "nemo"+"chonk-nano",
                   "--gateway-evidence", str(gateway), "--reserve-ledger", str(ledger)])
    assert rc == 0
    plan = json.loads((out/"plan.json").read_text())
    reservation = plan["reservation"]
    assert reservation["round"] == "unique-round" and reservation["status"] == "active"
    entries = json.loads(ledger.read_text())["reservations"]
    assert len(entries) == 1 and entries[0]["prompt_ids_sha256"] == plan["prompt_ids_sha256"]
    with pytest.raises(Exception, match="already reserved"):
        CLI.main(["plan", "--out", str(tmp_path/"other"), "--per-task", "noul=2", "--shards", "1",
                  "--seed", "7", "--prefix", "unique-round", "--alcf-only", "--generator", "ergo",
                  "--solver", "nemo"+"chonk-nano", "--gateway-evidence", str(gateway),
                  "--reserve-ledger", str(ledger)])


def test_scale_client_refuses_unowned_real_transport(monkeypatch):
    from data.generator_bakeoff import scale
    monkeypatch.delenv("KRINO_OFFLINE_FAKE_TRANSPORT", raising=False)
    with pytest.raises(RuntimeError, match="requires a gate"):
        scale.ScaleClient(lambda body: {}, workers=1)
    client = scale.ScaleClient(lambda body: {}, workers=1, offline_transport=True)
    assert client.workers == 1
