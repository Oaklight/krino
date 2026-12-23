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
