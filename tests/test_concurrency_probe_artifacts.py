"""Bind the committed concurrency-probe evidence to its raw per-call records."""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v3_production" / "concurrency"
SUMMARY = OUT / "summary.json"
LEVELS = OUT / "levels.jsonl"
REQUESTS = OUT / "requests.jsonl"


def records():
    return [json.loads(line) for line in REQUESTS.read_text().splitlines() if line.strip()]


def test_summary_levels_match_raw_attempts():
    summary = json.loads(SUMMARY.read_text())
    by_level = defaultdict(list)
    for rec in records():
        by_level[rec["level"]].append(rec)
    assert set(by_level) == {level["name"] for level in summary["levels"]}
    for level in summary["levels"]:
        recs = by_level[level["name"]]
        attempts = [a for r in recs for a in r["attempt_log"]]
        errors = [a for a in attempts if a["status"] != "200"]
        assert level["logical_calls"] == len(recs)
        assert level["http_attempts"] == len(attempts)
        assert level["http_errors"] == len(errors)
        assert level["logical_failed"] == sum(1 for r in recs if not r["ok"])
        assert level["http_error_rate"] == round(len(errors) / len(attempts), 4)
        assert level["completion_tokens"] == sum(r["completion_tokens"] for r in recs)


def test_no_prompt_completion_or_credential_is_stored():
    for rec in records():
        assert "prompt" not in rec and "content" not in rec
    for name in ("summary.json", "levels.jsonl", "requests.jsonl", "run.out"):
        text = (OUT / name).read_text()
        assert "Bearer " not in text and "LLM_API_KEY" not in text


def test_headline_contrasts_hold_in_raw_data():
    recs = records()
    assert len(recs) == 2232
    assert sum(len(r["attempt_log"]) for r in recs) == 2319
    by_level = defaultdict(list)
    for rec in recs:
        by_level[rec["level"]].append(rec)

    def error_rate(name):
        attempts = [a for r in by_level[name] for a in r["attempt_log"]]
        return sum(1 for a in attempts if a["status"] != "200") / len(attempts)

    # Per-model saturation at 64 in flight is much worse than the same models
    # spread across four models at aggregate 128.
    for model in ("inkling-2-small", "ergo", "nemochonk-flash", "nemochonk-nano"):
        assert error_rate(f"per_model_{model}_w64") > 0.05
    assert error_rate("aggregate_w128") == 0.0
    assert error_rate("aggregate_w128_default_executor") == 0.0
    summary = {level["name"]: level for level in json.loads(SUMMARY.read_text())["levels"]}
    assert summary["aggregate_w128"]["logical_calls_per_s"] > summary["aggregate_w128_default_executor"]["logical_calls_per_s"]
    assert all(level["logical_failed"] == 0 for level in summary.values())
    assert all(level["fatal"] is None for level in summary.values())


def test_error_status_mix_and_limiter_states_are_pinned():
    summary = {level["name"]: level for level in json.loads(SUMMARY.read_text())["levels"]}
    expected = {
        "per_model_inkling-2-small_w64": {"http_429": 19, "http_521": 3},
        "per_model_ergo_w64": {"http_503": 14, "http_521": 4},
        "per_model_nemochonk-flash_w64": {"http_429": 16, "http_521": 1},
        "per_model_nemochonk-nano_w64": {"http_429": 27, "http_503": 2},
        "aggregate_w64": {"http_521": 1},
    }
    for name, statuses in expected.items():
        assert summary[name]["http_error_statuses"] == statuses
    # per-model 64 started at 64, took one cut each, recovered to 37.
    for model in ("inkling-2-small", "ergo", "nemochonk-flash", "nemochonk-nano"):
        lim = summary[f"per_model_{model}_w64"]["per_model"][model]
        assert (lim["limit_cuts"], lim["peak_inflight"], lim["limit_now"]) == (1, 64, 37.0)
    # aggregate 64: inkling-2-small started at 16, one cut to 8, recovered to 12.
    lim = summary["aggregate_w64"]["per_model"]["inkling-2-small"]
    assert (lim["limit_cuts"], lim["peak_inflight"], lim["limit_now"]) == (1, 16, 12.0)
    # aggregate 128: initial 32 per model, no cuts; additive increase moved limit to 34.
    for model in ("inkling-2-small", "ergo", "nemochonk-flash", "nemochonk-nano"):
        lim = summary["aggregate_w128"]["per_model"][model]
        assert lim["limit_cuts"] == 0 and lim["limit_now"] == 34.0
        assert lim["peak_inflight"] in (32, 33)
