"""Offline tests for the bounded Rosetta concurrency probe (fake transport)."""

from __future__ import annotations

import asyncio
import json
import urllib.error

import pytest

from data.generator_allowlist import GeneratorNotAllowed
from data.v3.evidence.forensics import concurrency_probe as CP

MODELS = ["ergo", "inkling-2-small", "nemochonk-flash", "nemochonk-nano"]


def http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, "x", {}, None)  # type: ignore[arg-type]


def fake_post(fail=None, latency=0.0):
    """post(body) -> dict, mirroring the gateway response shape."""
    calls = []

    def post(body: bytes) -> dict:
        req = json.loads(body)
        calls.append(req)
        err = fail(len(calls), req) if fail else None
        if err:
            raise err
        return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3,
                          "completion_tokens_details": {"reasoning_tokens": 2}}}

    post.calls = calls  # type: ignore[attr-defined]
    return post


def level(models=MODELS, workers=4, name="t", **kw) -> dict:
    out = {"name": name, "models": list(models), "workers": workers,
           "requests_per_worker": 2, "initial_per_model": 2, "max_per_model": workers,
           "executor_workers": workers, "max_tokens": 16, "timeout_s": 5.0,
           "max_attempts": 3, "level_seconds": 10.0}
    out.update(kw)
    return out


def test_summary_separates_logical_calls_and_http_attempts():
    # one 502 before a 200 -> one logical call, two attempts, one error
    post = fake_post(fail=lambda n, req: http(502) if n == 1 else None)
    summary, records = asyncio.run(CP.run_level(level(models=["ergo"], workers=1, requests_per_worker=1), post, offline_transport=True))
    assert summary["logical_calls"] == 1 and summary["logical_ok"] == 1
    assert summary["http_attempts"] == 2 and summary["http_errors"] == 1
    assert summary["http_error_statuses"] == {"http_502": 1}
    assert summary["http_error_rate"] == 0.5 and summary["logical_failure_rate"] == 0.0
    assert summary["retries"] == 1
    assert summary["per_model"]["ergo"]["retries"] == 1


def test_failed_logical_call_counts_all_attempts():
    post = fake_post(fail=lambda n, req: http(503))
    summary, _ = asyncio.run(CP.run_level(level(models=["ergo"], workers=1, requests_per_worker=1), post, offline_transport=True))
    assert summary["logical_calls"] == 1 and summary["logical_failed"] == 1
    assert summary["http_attempts"] == 3 and summary["http_errors"] == 3
    assert summary["logical_failure_rate"] == 1.0


def test_records_omit_prompt_and_completion_text():
    summary, records = asyncio.run(CP.run_level(level(workers=2), fake_post(), offline_transport=True))
    assert summary["logical_calls"] == len(MODELS) and not summary["deadline_hit"]
    for rec in records:
        assert "content" not in rec and "prompt" not in rec
        json.dumps(rec)  # serialisable evidence


def test_levels_reject_unapproved_models_before_any_call():
    class A:
        models = "gpt-5.6-luna"
        per_model_levels = [1]
        aggregate_levels = [1]
        requests_per_worker = max_tokens = 1
        level_seconds = timeout_s = 1.0
        max_attempts = 1
        default_executor_check = False
        skip_per_model = skip_aggregate = False
    with pytest.raises(GeneratorNotAllowed):
        CP.build_levels(A())


def test_levels_include_default_executor_check_only_at_max_workers():
    class A:
        models = ",".join(MODELS)
        per_model_levels = []
        aggregate_levels = [8, 64]
        requests_per_worker = 3
        max_tokens = 16
        level_seconds = timeout_s = 1.0
        max_attempts = 1
        default_executor_check = True
        skip_per_model = skip_aggregate = False
    names = [x["name"] for x in CP.build_levels(A())]
    assert names == ["aggregate_w8", "aggregate_w64", "aggregate_w64_default_executor"]
    assert CP.build_levels(A())[-1]["executor_workers"] is None
    assert CP.build_levels(A())[0]["executor_workers"] == 8


def test_deadline_bounds_the_level():
    import time

    def slow(body):
        time.sleep(0.2)
        return {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {}}
    summary, _ = asyncio.run(CP.run_level(level(workers=2, requests_per_worker=100, level_seconds=0.25), slow, offline_transport=True))
    assert summary["deadline_hit"] and summary["logical_calls"] < 200


def test_default_executor_workers_matches_cpython_rule():
    import os
    assert CP.default_executor_workers() == min(32, (os.cpu_count() or 1) + 4)
