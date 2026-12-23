"""Bind the committed wave2 per-domain workload evidence to its summary."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v3_production" / "wave2"
WORKLOAD = OUT / "domain_workload.json"
SUMMARY = OUT / "generation_summary.json"
NOTE = ROOT / "research" / "85-v3-eligible-only-pilot-blockers-2026-12-22.md"


def test_workload_matches_committed_wave2_summary():
    d = json.loads(WORKLOAD.read_text())
    gen = json.loads(SUMMARY.read_text())
    assert d["overall"]["http_attempts"] == gen["requests_total"] == 5200
    assert d["overall"]["http_errors"] == gen["errors_total"] == 27
    assert d["overall"]["http_error_rate"] == gen["error_rate"] == 0.0052
    assert d["overall_requests_per_s"] == gen["overall_requests_per_s"] == 6.051
    assert d["source"]["elapsed_s_max"] == gen["elapsed_s_max"] == 859.3
    assert d["overall"]["logical_calls"] == 5173
    assert d["overall"]["logical_ok"] == 5173
    assert d["overall"]["logical_failed"] == 0
    assert d["source"]["prompts"] == gen["prompts"] == 2400
    assert sum(v["http_attempts"] for v in d["by_domain"].values()) == 5200
    assert sum(v["http_errors"] for v in d["by_domain"].values()) == 27
    assert sum(v["completion_tokens"] for v in d["by_domain"].values()) == d["overall"]["completion_tokens"]


def test_per_domain_and_phase_accounting_is_pinned():
    d = json.loads(WORKLOAD.read_text())
    expected = {
        "pkg": (1320, 2885, 2904, 19, {"http_429": 2, "http_502": 14, "http_503": 3}),
        "unicode": (960, 2036, 2044, 8, {"http_429": 2, "http_500": 4, "http_502": 1, "http_503": 1}),
        "zone": (120, 252, 252, 0, {}),
    }
    for domain, (prompts, calls, attempts, errors, statuses) in expected.items():
        b = d["by_domain"][domain]
        assert (b["prompts"], b["logical_calls"], b["http_attempts"], b["http_errors"]) == (prompts, calls, attempts, errors)
        assert b["http_error_statuses"] == statuses
    assert d["by_domain"]["pkg"]["by_phase"]["gen"]["http_error_statuses"] == {"http_502": 13, "http_503": 2}
    assert d["by_domain"]["unicode"]["by_phase"]["gen"]["http_error_statuses"] == {"http_429": 1, "http_500": 2, "http_502": 1}
    assert d["by_domain"]["zone"]["by_phase"]["gen"]["http_errors"] == 0
    assert d["by_domain"]["zone"]["by_phase"]["gen"]["http_error_wilson95_pct"] == [0.0, 3.1]
    assert {p: b["logical_calls"] for p, b in d["by_phase"].items()} == {"gen": 2400, "repair": 816, "solve": 1957}


def test_no_host_paths_or_prompt_text_and_note_hash_matches():
    source = (ROOT / "data" / "v3" / "evidence" / "forensics" / "wave2_workload.py").read_text()
    assert "/home/" not in source and "ml_lab" not in source
    for name in ("domain_workload.json", "run.out"):
        text = (OUT / name).read_text()
        assert "/home/" not in text and "/tmp/" not in text and "ml_lab" not in text
        assert '"prompt"' not in text and '"content"' not in text
    digest = hashlib.sha256(WORKLOAD.read_bytes()).hexdigest()
    assert digest in NOTE.read_text()
