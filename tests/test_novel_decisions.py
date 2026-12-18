"""Offline tests for novel decision generation, multi-teacher labeling and reconciliation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from data.novel_decisions import (
    ApiClient,
    ApiError,
    GeneratorConfig,
    HttpResponse,
    PipelineConfig,
    Pricing,
    RateLimiter,
    TeacherConfig,
    build_benchmark_index,
    build_generation_prompt,
    exclusion_check,
    extract_json_object,
    normalize_systemone_answer,
    reconcile_items,
    run_pipeline,
    sanitize_url,
    scan_files_for_secrets,
    validate_generated_item,
)


def _systemone_response(model: str, question: dict, answer: dict) -> dict:
    return {
        "model": model,
        "answers": {"q": answer},
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }


class FakeTransport:
    """Route JSON requests to canned responses by endpoint and model."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict] = []

    def send(self, method, url, headers, body, timeout):
        payload = json.loads(body.decode("utf-8"))
        self.calls.append(
            {"method": method, "url": url, "headers": dict(headers), "payload": payload}
        )
        status, data, extra_headers = self.responder(url, payload, len(self.calls))
        raw = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        headers_out = {"content-type": "application/json"}
        headers_out.update(extra_headers or {})
        return HttpResponse(status, headers_out, raw, 0.01)


def test_generation_prompt_forbids_benchmark_seeding():
    prompt = build_generation_prompt(12, 7)
    assert "Do NOT copy, paraphrase, adapt, or use as seeds" in prompt
    assert "existing benchmark" in prompt
    assert "exactly 12" in prompt
    assert "noul" in prompt and "choice" in prompt and "score" in prompt


def test_validate_generated_item_shapes():
    noul = validate_generated_item(
        {
            "topic": "dock",
            "state": "A dock sensor reports a 3 C rise while idle.",
            "question": {"type": "noul", "instructions": "Is the rise notable?"},
        }
    )
    assert noul is not None and noul["question"]["type"] == "noul"
    choice = validate_generated_item(
        {
            "state": "A dock sensor reports a rise.",
            "question": {
                "type": "choice",
                "instructions": "Which action?",
                "criteria": {"a": "Check", "b": "Ignore"},
            },
        }
    )
    assert choice is not None and set(choice["question"]["criteria"]) == {"a", "b"}
    score = validate_generated_item(
        {
            "state": "A dock sensor reports a rise.",
            "question": {
                "type": "score",
                "instructions": "Rate urgency.",
                "criteria": ["low", "high"],
            },
        }
    )
    assert score is not None and score["question"]["criteria"] == ["low", "high"]
    assert (
        validate_generated_item(
            {
                "state": "x",
                "question": {
                    "type": "choice",
                    "instructions": "y",
                    "criteria": {"a": "A"},
                },
            }
        )
        is None
    )
    assert (
        validate_generated_item(
            {"state": "", "question": {"type": "noul", "instructions": "y"}}
        )
        is None
    )


def test_extract_json_object_handles_fence():
    parsed = extract_json_object('```json\n{"items": [1]}\n```')
    assert parsed == {"items": [1]}


def test_exact_and_minhash_benchmark_exclusion(tmp_path: Path):
    bench = tmp_path / "bench.jsonl"
    state = "The city ferry leaves dock three at nine fifteen and carries forty passengers across the harbor each weekday morning."
    near = state.replace("forty", "fifty")
    rows = [
        {
            "id": "b1",
            "state": state,
            "question": {"type": "noul", "instructions": "Is the ferry full?"},
            "source": "synth_bench",
            "family": "transport",
        },
        {
            "id": "b2",
            "state": near,
            "question": {"type": "noul", "instructions": "Is the ferry full?"},
            "source": "synth_bench",
            "family": "transport",
        },
    ]
    bench.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    index = build_benchmark_index([bench])
    assert (
        index.rows == 2
        and index.sources == ["synth_bench"]
        and index.families == ["transport"]
    )

    exact = exclusion_check(
        {
            "id": "novel-x",
            "state": state,
            "question": {"type": "noul", "instructions": "Is the ferry full?"},
        },
        index,
    )
    assert not exact["accepted"] and "exact_state" in exact["reasons"]

    near_result = exclusion_check(
        {
            "id": "novel-y",
            "state": near + " This is an extra clause.",
            "question": {"type": "noul", "instructions": "Is the ferry full?"},
        },
        index,
    )
    assert not near_result["accepted"]
    assert "minhash_near_duplicate" in near_result["reasons"]

    novel = exclusion_check(
        {
            "id": "novel-z",
            "state": "A bakery cooler lost power for twelve minutes while the morning delivery van was parked outside.",
            "question": {
                "type": "noul",
                "instructions": "Should the pastry trays be discarded?",
            },
        },
        index,
    )
    assert novel["accepted"] and novel["reasons"] == []


def test_sanitize_url_removes_credentials_and_query():
    url = "https://user:secret@example.test:8443/v1/systemone?api_key=abc"
    assert sanitize_url(url) == "https://example.test:8443/v1/systemone"


def test_rate_limiter_and_retry_ledger_cost():
    clock = {"now": 0.0}
    sleeps: list[float] = []
    limiter = RateLimiter(
        2.0,
        clock=lambda: clock["now"],
        sleeper=lambda d: (
            sleeps.append(d),
            clock.__setitem__("now", clock["now"] + d),
        ),
    )
    assert limiter.wait() == 0.0
    assert limiter.wait() == pytest.approx(0.5)
    assert sleeps and sleeps[0] == pytest.approx(0.5)

    calls = {"n": 0}

    def responder(url, payload, idx):
        calls["n"] += 1
        if calls["n"] == 1:
            return 429, {"error": "slow down"}, {"retry-after": "0"}
        return (
            200,
            {
                "ok": True,
                "model": "m1",
                "usage": {"input_tokens": 100, "output_tokens": 50},
            },
            {},
        )

    fake_sleeps: list[float] = []
    client = ApiClient(
        transport=FakeTransport(responder),
        max_attempts=3,
        sleeper=lambda d: fake_sleeps.append(d),
        rate_limits={"svc": 0.0},
    )
    data, meta = client.post_json(
        "svc",
        "https://user:tok@example.test/v1/systemone?key=abc",
        {"model": "m1"},
        headers={"Authorization": "Bearer secret-token-123"},
        model_requested="m1",
        pricing=Pricing(1.0, 2.0, "unit-test-rate"),
    )
    assert data["ok"] and meta["attempts"] == 2
    assert meta["usage"] == {"input_tokens": 100, "output_tokens": 50}
    assert meta["cost_usd"] == pytest.approx(0.0002)
    assert fake_sleeps == [0.0]
    ledger = client.ledger.snapshot()
    assert len(ledger) == 2 and ledger[0]["status"] == 429 and ledger[1]["ok"]
    assert "secret-token-123" not in json.dumps(ledger)
    assert ledger[0]["endpoint"] == "https://example.test/v1/systemone"


def test_label_parse_and_api_error_retry_failure():
    noul = normalize_systemone_answer({"type": "noul"}, {"noul": 0.8})
    assert noul["valid"] and noul["probs"]["false"] == pytest.approx(0.2)
    choice = normalize_systemone_answer(
        {"type": "choice", "criteria": {"a": "A", "b": "B"}},
        {"choice": "a", "probabilities": {"a": 2.0, "b": 2.0}},
    )
    assert (
        choice["valid"]
        and choice["probs"] == {"a": 0.5, "b": 0.5}
        and choice["label"] == "a"
    )
    score = normalize_systemone_answer(
        {"type": "score", "criteria": ["low", "mid", "high"]},
        {"score": 1.2, "probabilities": {"0": 0.1, "1": 0.7, "2": 0.2}},
    )
    assert score["valid"] and score["label"] == "1" and score["score"] == 1.2

    transport = FakeTransport(lambda url, payload, idx: (500, {"error": "down"}, {}))
    client = ApiClient(
        transport=transport, max_attempts=2, backoff_base=0.0, sleeper=lambda d: None
    )
    with pytest.raises(ApiError) as exc:
        client.post_json("svc", "https://example.test/v1/systemone", {"x": 1})
    assert exc.value.status == 500 and exc.value.attempts == 2
    assert len(client.ledger.snapshot()) == 2


def _sample_items():
    return [
        {
            "id": "novel-run-0001-noul",
            "state": "A depot door sensor logged two late openings.",
            "topic": "depot",
            "question": {
                "type": "noul",
                "instructions": "Were there two late openings?",
            },
            "source": "novel_multiteacher",
        },
        {
            "id": "novel-run-0002-choice",
            "state": "A library returns bin is full and the courier arrives at noon.",
            "topic": "library",
            "question": {
                "type": "choice",
                "instructions": "Which action fits best?",
                "criteria": {
                    "empty_bin": "Empty now",
                    "wait_noon": "Wait for courier",
                    "ignore": "Ignore",
                },
            },
            "source": "novel_multiteacher",
        },
        {
            "id": "novel-run-0003-score",
            "state": "Two boxes arrived crushed but the contents were intact.",
            "topic": "receiving",
            "question": {
                "type": "score",
                "instructions": "Rate handling urgency.",
                "criteria": ["low", "medium", "high"],
            },
            "source": "novel_multiteacher",
        },
    ]


def _label(item_id, teacher, qtype, probs, label, score=None, status=200):
    normalized = {"type": qtype, "valid": True, "probs": probs, "label": label}
    if score is not None:
        normalized["score"] = score
    return {
        "item_id": item_id,
        "teacher": teacher,
        "teacher_family": teacher,
        "endpoint": "https://example.test/v1/systemone",
        "model_requested": "m",
        "question_type": qtype,
        "status": status,
        "model_returned": "m-1",
        "normalized": normalized,
        "latency_s": 0.1,
        "usage": {"input_tokens": 5, "output_tokens": 1},
        "cost_usd": 0.0,
        "pricing_basis": "unit",
        "attempts": 1,
        "request_id": "r",
        "error": None,
    }


def test_reconciliation_disagreement_and_reserved_gold():
    items = _sample_items()
    labels = [
        _label(
            items[0]["id"], "local_drex_v2", "noul", {"true": 0.8, "false": 0.2}, "true"
        ),
        _label(
            items[0]["id"],
            "commercial_drex_v2",
            "noul",
            {"true": 0.7, "false": 0.3},
            "true",
        ),
        _label(
            items[0]["id"], "jev_preview", "noul", {"true": 0.75, "false": 0.25}, "true"
        ),
        _label(
            items[1]["id"],
            "local_drex_v2",
            "choice",
            {"empty_bin": 0.6, "wait_noon": 0.3, "ignore": 0.1},
            "empty_bin",
        ),
        _label(
            items[1]["id"],
            "commercial_drex_v2",
            "choice",
            {"empty_bin": 0.2, "wait_noon": 0.7, "ignore": 0.1},
            "wait_noon",
        ),
        _label(
            items[1]["id"],
            "jev_preview",
            "choice",
            {"empty_bin": 0.5, "wait_noon": 0.4, "ignore": 0.1},
            "empty_bin",
        ),
        _label(
            items[2]["id"],
            "local_drex_v2",
            "score",
            {"0": 0.1, "1": 0.8, "2": 0.1},
            "1",
            1.0,
        ),
        _label(
            items[2]["id"],
            "commercial_drex_v2",
            "score",
            {"0": 0.1, "1": 0.7, "2": 0.2},
            "1",
            1.1,
        ),
        _label(
            items[2]["id"],
            "jev_preview",
            "score",
            {"0": 0.2, "1": 0.7, "2": 0.1},
            "1",
            0.9,
        ),
    ]
    rows, disagreements, queue, summary = reconcile_items(items, labels)
    assert (
        len(rows) == 3 and len(disagreements) == 1 and summary["n_disagreements"] == 1
    )
    assert disagreements[0]["id"] == items[1]["id"]
    assert "label_disagreement" in disagreements[0]["disagreement_reasons"]
    for row in rows:
        assert row["gold"] is None and row["gold_status"] == "reserved_unadjudicated"
        assert row["consensus"]["is_gold"] is False
    assert all(q["gold"] is None and q["adjudication_independent"] for q in queue)
    assert summary["pairwise_teacher_agreement"] and summary["gold_reserved"] is True


def test_pipeline_offline_persistence_hashing_and_secret_scan(
    tmp_path: Path, monkeypatch
):
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    (bench / "bench.jsonl").write_text(
        json.dumps(
            {
                "id": "bench-1",
                "state": "A distant benchmark state about an unrelated ferry timetable with many specific departure rows.",
                "question": {"type": "noul", "instructions": "Is the ferry late?"},
                "source": "bench_src",
                "family": "bench_family",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    generated_items = [
        {
            "topic": "depot",
            "state": "A depot door sensor logged two late openings on Tuesday.",
            "question": {
                "type": "noul",
                "instructions": "Were there two late openings?",
            },
        },
        {
            "topic": "library",
            "state": "A library returns bin is full and the courier arrives at noon.",
            "question": {
                "type": "choice",
                "instructions": "Which action fits best?",
                "criteria": {
                    "empty_bin": "Empty now",
                    "wait_noon": "Wait for courier",
                    "ignore": "Ignore",
                },
            },
        },
        {
            "topic": "receiving",
            "state": "Two boxes arrived crushed but the contents were intact.",
            "question": {
                "type": "score",
                "instructions": "Rate handling urgency.",
                "criteria": ["low", "medium", "high"],
            },
        },
    ]
    generation_content = json.dumps({"items": generated_items})

    def responder(url, payload, idx):
        if url.endswith("/v1/chat/completions"):
            return (
                200,
                {
                    "id": "chatcmpl-test-1",
                    "model": "mistral-large-4",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": generation_content,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 80},
                },
                {},
            )
        question = payload["questions"]["q"]
        qtype = question["type"]
        if url.startswith("http://local-drex.test"):
            returned = "drex-v2.0"
        elif url.startswith("https://rosetta.test"):
            returned = "drex-max-v1.2"
        else:
            returned = "jev-1.16.0"
        if qtype == "noul":
            answer = {"type": "noul", "noul": 0.7 if returned != "jev-1.16.0" else 0.2}
        elif qtype == "choice":
            keys = list(question["criteria"])
            answer = {
                "type": "choice",
                "choice": keys[0],
                "probabilities": {keys[0]: 0.6, keys[1]: 0.3, keys[2]: 0.1},
            }
        else:
            answer = {
                "type": "score",
                "score": 1.0,
                "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
            }
        return 200, _systemone_response(returned, question, answer), {}

    transport = FakeTransport(responder)
    output = tmp_path / "out"
    config = PipelineConfig(
        output_dir=str(output),
        run_id="run-test",
        count=3,
        seed=7,
        max_workers=3,
        timeout_s=10.0,
        benchmark_paths=[bench],
        generator=GeneratorConfig(
            endpoint="https://generator.test/v1/chat/completions",
            model="mistral-large-4",
            api_key="fake-generator-secret-123456",
            rate_limit_rps=0.0,
        ),
        teachers=[
            TeacherConfig(
                "local_drex_v2",
                "http://local-drex.test",
                "drex-v2.0",
                api_key="fake-local-secret-123456",
                rate_limit_rps=0.0,
            ),
            TeacherConfig(
                "commercial_drex_v2",
                "https://rosetta.test",
                "drex-v2.0",
                api_key="fake-comm-secret-123456",
                rate_limit_rps=0.0,
                pricing=Pricing(0.0, 0.0, "unpublished"),
            ),
            TeacherConfig(
                "jev_preview",
                "https://typesafe.test",
                "jev-preview",
                api_key="fake-jev-secret-123456",
                rate_limit_rps=0.0,
                pricing=Pricing(0.042, 0.0, "published estimate"),
            ),
        ],
    )
    secrets = [
        "fake-generator-secret-123456",
        "fake-local-secret-123456",
        "fake-comm-secret-123456",
        "fake-jev-secret-123456",
    ]
    result = run_pipeline(
        config,
        transport=transport,
        model_metadata={
            "generator": {
                "models": [{"id": "mistral-large-4", "owned_by": "alcf-tara"}]
            }
        },
        secret_values=secrets,
    )
    run_dir = Path(result["run_dir"])
    assert result["summary"]["counts"]["novel_items"] == 3
    assert result["summary"]["counts"]["teacher_label_records"] == 9
    assert result["summary"]["failed_teacher_labels"] == 0
    assert result["summary"]["exclusion"]["benchmark_rows"] == 1
    assert result["summary"]["exclusion"]["benchmark_families"] == ["bench_family"]
    assert result["manifest"]["secret_scan"]["passed"] is True
    assert result["manifest"]["gold_policy"]["teacher_consensus_is_gold"] is False
    assert result["manifest"]["rate_cost"]["generator"]["tokens_in"] == 100
    assert result["manifest"]["rate_cost"]["jev_preview"]["cost_usd"] > 0
    for name, digest in result["artifacts"].items():
        path = run_dir / name
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    sums = (run_dir / "SHA256SUMS").read_text(encoding="utf-8")
    for name, digest in result["artifacts"].items():
        assert f"{digest}  {name}" in sums
    # no temp files remain and no secret appears in any artifact
    assert not list(run_dir.glob(".*.tmp.*"))
    joined = "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in run_dir.iterdir()
        if p.is_file()
    )
    for secret in secrets:
        assert secret not in joined
    queue = [
        json.loads(line)
        for line in (run_dir / "gold_adjudication_queue.jsonl").read_text().splitlines()
    ]
    assert len(queue) == 3 and all(q["gold"] is None for q in queue)
    labels = [
        json.loads(line)
        for line in (run_dir / "teacher_labels.jsonl").read_text().splitlines()
    ]
    assert {row["model_returned"] for row in labels} == {
        "drex-v2.0",
        "drex-max-v1.2",
        "jev-1.16.0",
    }


def test_secret_scan_detects_known_secret_and_pattern(tmp_path: Path):
    clean = tmp_path / "clean.txt"
    clean.write_text("nothing sensitive here\n", encoding="utf-8")
    assert scan_files_for_secrets([clean], ["supersecretvalue"])["passed"] is True
    leak = tmp_path / "leak.txt"
    leak.write_text("Bearer abcdef123456789\n", encoding="utf-8")
    result = scan_files_for_secrets([leak], ["supersecretvalue"])
    assert result["passed"] is False and result["pattern_hits"] >= 1
    leak2 = tmp_path / "leak2.txt"
    leak2.write_text("value supersecretvalue here\n", encoding="utf-8")
    assert (
        scan_files_for_secrets([leak2], ["supersecretvalue"])["known_secret_hits"] == 1
    )


def test_generation_batches_and_records_failures(tmp_path: Path):
    from data.novel_decisions import (
        build_benchmark_index,
        generate_novel_items,
        GenerationError,
    )

    index = build_benchmark_index([])
    seen_prompts: list[str] = []

    def responder(url, payload, idx):
        seen_prompts.append(payload["messages"][0]["content"])
        # Return one valid item per call with a unique state; count=2, batch_size=1.
        state = f"A unique fictional warehouse door sensor logged event number {idx} on a rainy Tuesday."
        content = json.dumps(
            {
                "items": [
                    {
                        "topic": f"unique-{idx}",
                        "state": state,
                        "question": {
                            "type": "noul",
                            "instructions": f"Did event {idx} happen on Tuesday?",
                        },
                    }
                ]
            }
        )
        return (
            200,
            {
                "id": f"gen-{idx}",
                "model": "alcftest",
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10},
            },
            {},
        )

    client = ApiClient(
        transport=FakeTransport(responder),
        max_attempts=1,
        sleeper=lambda d: None,
        rate_limits={"generator": 0.0},
    )
    cfg = GeneratorConfig(
        endpoint="https://gen.test/v1/chat/completions",
        model="alcftest",
        rate_limit_rps=0.0,
        batch_size=1,
    )
    items, records, rejected = generate_novel_items(
        client, cfg, count=2, seed=1, run_id="batch", benchmark_index=index
    )
    assert len(items) == 2 and len(records) == 2 and rejected == []
    assert "exactly 1" in seen_prompts[0] and "exactly 1" in seen_prompts[1]
    assert items[0]["state"] != items[1]["state"]
    assert all(
        r["model_returned"] == "alcftest" and r["prompt_sha256"] for r in records
    )
    assert all(r["pricing_basis"] == cfg.pricing.basis for r in records)

    empty_transport = FakeTransport(
        lambda url, payload, idx: (
            200,
            {
                "id": "gen-empty",
                "model": "alcftest",
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
            {},
        )
    )
    empty_client = ApiClient(
        transport=empty_transport,
        max_attempts=1,
        sleeper=lambda d: None,
        rate_limits={"generator": 0.0},
    )
    with pytest.raises(GenerationError) as exc:
        generate_novel_items(
            empty_client,
            cfg,
            count=1,
            seed=1,
            run_id="empty",
            benchmark_index=index,
            max_rounds=1,
        )
    assert "empty content" in str(exc.value)


def test_cloudflare_5xx_statuses_are_retried():
    calls = {"n": 0}

    def responder(url, payload, idx):
        calls["n"] += 1
        if calls["n"] == 1:
            return 521, {"error": "origin down"}, {}
        return (
            200,
            {
                "ok": True,
                "model": "m",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            {},
        )

    sleeps: list[float] = []
    client = ApiClient(
        transport=FakeTransport(responder),
        max_attempts=3,
        sleeper=lambda d: sleeps.append(d),
        rate_limits={"svc": 0.0},
    )
    data, meta = client.post_json("svc", "https://example.test/v1/systemone", {"x": 1})
    assert data["ok"] and meta["attempts"] == 2 and len(sleeps) == 1


def test_plan_driver_resumes_existing_batches_once(tmp_path: Path):
    import subprocess
    import sys

    output_root = tmp_path / "teacher-smoke"
    plan_name = "plan-unit"
    plan_dir = output_root / plan_name
    for index in range(2):
        batch_dir = plan_dir / f"batch-{index:05d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "counts": {
                "novel_items": 60,
                "disagreements": 5,
                "generation_calls": 5,
                "reconciled": 60,
                "teacher_label_records": 180,
                "gold_adjudication_queue": 60,
            },
            "agreement": {
                "teacher_stats": {
                    "t1": {
                        "items": 60,
                        "valid": 60,
                        "failures": 0,
                        "tokens_in": 10,
                        "tokens_out": 5,
                        "cost_usd": 0.0,
                        "latency_sum": 6.0,
                        "latency_max_s": 0.2,
                    },
                }
            },
            "rate_cost": {
                "t1": {
                    "attempts_total": 60,
                    "responses_ok": 60,
                    "failures": 0,
                    "retries": 0,
                    "tokens_in": 10,
                    "tokens_out": 5,
                    "cost_usd": 0.0,
                    "latency_mean_s": 0.1,
                    "latency_max_s": 0.2,
                },
            },
            "exclusion": {
                "benchmark_rows": 10,
                "benchmark_sources": ["s"],
                "benchmark_families": ["f"],
                "accepted": 60,
                "rejected_total": 0,
                "exact_state_hits": 0,
                "minhash_hits": 0,
                "rejected_by_reason": {},
            },
            "secret_scan": {"passed": True},
        }
        (batch_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cmd = [
        sys.executable,
        str(
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "run_novel_multiteacher_batches.py"
        ),
        "--output-root",
        str(output_root),
        "--plan-name",
        plan_name,
        "--target-items",
        "120",
        "--batch-items",
        "60",
        "--local-drex-url",
        "http://local.test:8097",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, result.stderr + result.stdout
    plan = json.loads((plan_dir / "plan_manifest.json").read_text(encoding="utf-8"))
    assert plan["accepted_items"] == 120 and plan["completed_batches"] == 2
    assert [b["index"] for b in plan["batches"]] == [0, 1]
    assert plan["status"] == "completed"
