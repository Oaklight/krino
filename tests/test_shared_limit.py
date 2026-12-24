"""The cross-process rate limiter must share one bucket and fail safe."""

from __future__ import annotations

import asyncio
import json

import pytest

from data.v3.shared_limit import SharedLimitError, SharedRateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_bucket_is_shared_between_instances(tmp_path):
    clock = Clock()
    state = tmp_path / "rate.json"
    a = SharedRateLimiter(state, rate_per_s=10, burst=1, clock=clock)
    b = SharedRateLimiter(state, rate_per_s=10, burst=1, clock=clock)
    assert a.try_take() == 0.0
    wait = b.try_take()
    assert wait > 0.0
    assert wait == pytest.approx(0.1, rel=0.2)
    clock.advance(0.2)
    assert b.try_take() == 0.0


def test_refill_is_capped_at_burst(tmp_path):
    clock = Clock()
    state = tmp_path / "rate.json"
    lim = SharedRateLimiter(state, rate_per_s=100, burst=2, clock=clock)
    clock.advance(10.0)
    assert lim.try_take() == 0.0
    assert lim.try_take() == 0.0
    assert lim.try_take() > 0.0


def test_corrupt_state_counts_as_full_bucket(tmp_path):
    state = tmp_path / "rate.json"
    state.write_text("not json")
    lim = SharedRateLimiter(state, rate_per_s=1, burst=1, clock=Clock())
    assert lim.try_take() == 0.0


def test_state_file_stays_valid_json(tmp_path):
    clock = Clock()
    state = tmp_path / "rate.json"
    lim = SharedRateLimiter(state, rate_per_s=5, burst=1, clock=clock)
    lim.try_take(); lim.try_take()
    payload = json.loads(state.read_text())
    assert set(payload) == {"tokens", "ts"}


def test_rejects_non_positive_rate(tmp_path):
    with pytest.raises(SharedLimitError):
        SharedRateLimiter(tmp_path / "r.json", rate_per_s=0)


def test_async_acquire_consumes_tokens(tmp_path):
    clock = Clock()
    lim = SharedRateLimiter(tmp_path / "r.json", rate_per_s=1000, burst=2, clock=clock)
    async def run():
        await lim.acquire()
        await lim.acquire()
    asyncio.run(run())
    assert lim.try_take() > 0.0


def test_scale_client_calls_gate_before_each_request():
    from data.generator_bakeoff import scale
    gate_calls = []
    posts = []

    async def gate() -> None:
        gate_calls.append(1)

    def post(body: bytes) -> dict:
        posts.append(body)
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}

    client = scale.ScaleClient(post, workers=1, initial_per_model=2, max_per_model=4, gate=gate)
    result = asyncio.run(client.chat("ergo", "hi", max_tokens=5, temperature=0.0))
    assert result.ok and result.error is None
    assert len(gate_calls) == 1 and len(posts) == 1
