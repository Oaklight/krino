"""Offline tests for wave2 per-domain workload accounting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.v3.evidence.forensics import wave2_workload as W


def write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def prompt(pid: str, domain: str) -> dict:
    task = pid.split(":", 1)[0]
    return {"prompt_id": pid, "domain": domain, "task": task}


def rec(key: str, phase: str, model: str, statuses, latency=1.0, **kw) -> dict:
    log = [{"attempt": i + 1, "status": s, "latency_s": latency} for i, s in enumerate(statuses)]
    ok = statuses[-1] == "200"
    return {"key": key, "phase": phase, "model": model, "ok": ok,
            "error": None if ok else statuses[-1], "attempts": len(log), "attempt_log": log,
            "latency_s": latency, "prompt_tokens": 10, "completion_tokens": 20,
            "reasoning_tokens": 5, **kw}


@pytest.fixture()
def wave2_dir(tmp_path):
    root = tmp_path / "wave2gen"
    shard = root / "shard-000-of-002"
    shard.mkdir(parents=True)
    write(shard / "prompts.jsonl", [
        prompt("choice:pkg-short-easy-t0", "pkg"),
        prompt("noul:unicode-long-hard-t1", "unicode"),
        prompt("score:zone-short-easy-t2", "zone"),
    ])
    write(shard / "calls.jsonl", [
        rec("gen|choice:pkg-short-easy-t0|ergo", "gen", "ergo", ["502", "200"]),
        rec("repair|choice:pkg-short-easy-t0|ergo", "repair", "ergo", ["200"]),
        rec("solve|choice:pkg-short-easy-t0|ergo|nemochonk-flash", "solve", "nemochonk-flash", ["200"]),
        rec("gen|noul:unicode-long-hard-t1|nemochonk-nano", "gen", "nemochonk-nano", ["429", "429", "503", "200"]),
        rec("gen|score:zone-short-easy-t2|inkling-2-small", "gen", "inkling-2-small", ["200"]),
    ])
    (shard / "status.json").write_text(json.dumps({"elapsed_s": 100.0, "prompts_done": 3}))
    shard2 = root / "shard-001-of-002"
    shard2.mkdir(parents=True)
    write(shard2 / "prompts.jsonl", [prompt("noul:pkg-short-hard-t3", "pkg")])
    write(shard2 / "calls.jsonl", [rec("gen|noul:pkg-short-hard-t3|ergo", "gen", "ergo", ["200"])])
    (shard2 / "status.json").write_text(json.dumps({"elapsed_s": 200.0, "prompts_done": 1}))
    return root


def test_prompt_id_parsing_and_attribution(wave2_dir):
    prompts, records, status = W.load(wave2_dir)
    assert prompts == {
        "choice:pkg-short-easy-t0": "pkg",
        "noul:unicode-long-hard-t1": "unicode",
        "score:zone-short-easy-t2": "zone",
        "noul:pkg-short-hard-t3": "pkg",
    }
    assert len(status) == 2
    for r in records:
        assert W.prompt_id_of(r["key"]) in prompts
        assert prompts[W.prompt_id_of(r["key"])] == r["key"].split("|")[1].split("-")[0].split(":")[1]


def test_bucket_counts_attempts_not_records():
    records = [
        rec("gen|choice:pkg-a|ergo", "gen", "ergo", ["502", "200"]),
        rec("gen|noul:pkg-b|ergo", "gen", "ergo", ["429", "429", "200"]),
        rec("gen|score:pkg-c|ergo", "gen", "ergo", ["200"]),
    ]
    b = W.bucket(records)
    assert b["logical_calls"] == 3
    assert b["http_attempts"] == 6
    assert b["http_errors"] == 3
    assert b["http_error_statuses"] == {"429": 2, "502": 1}
    assert b["http_error_rate"] == 0.5
    assert b["http_error_wilson95_pct"] == pytest.approx([18.76, 81.24], abs=0.02)
    assert b["retries"] == 3
    assert b["completion_tokens"] == 60


def test_main_writes_per_domain_shares(wave2_dir, tmp_path, capsys):
    out = tmp_path / "domain_workload.json"
    assert W.main(["--wave2-dir", str(wave2_dir), "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["source"]["prompts"] == 4
    assert d["source"]["prompt_domains"] == {"pkg": 2, "unicode": 1, "zone": 1}
    assert d["source"]["elapsed_s_max"] == 200.0
    assert d["overall"]["logical_calls"] == 6
    assert d["overall"]["http_attempts"] == 10
    assert d["overall"]["http_errors"] == 4
    assert d["overall_requests_per_s"] == 0.05
    assert set(d["by_domain"]) == {"pkg", "unicode", "zone"}
    assert d["by_domain"]["pkg"]["by_phase"]["gen"]["logical_calls"] == 2
    assert d["by_domain"]["unicode"]["by_phase"]["gen"]["http_error_statuses"] == {"429": 2, "503": 1}
    assert d["by_domain"]["zone"]["by_phase"]["gen"]["http_errors"] == 0
    assert d["by_domain"]["zone"]["by_phase"]["gen"]["http_error_wilson95_pct"][0] == 0.0
    assert d["by_domain"]["pkg"]["http_attempts_per_s_share"] == 0.025


def test_bad_prompt_and_key_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        W.prompt_id_of("unknown|choice:pkg-short-easy-t0|ergo")
    for i, bad in enumerate((
        {"prompt_id": "choice:pkg-short-easy-t0", "domain": "zone", "task": "choice"},
        {"prompt_id": "choice:pkg-short-easy-t0", "domain": "unknown", "task": "choice"},
        {"prompt_id": "choice:unknown-short-easy-t0", "domain": "unknown", "task": "choice"},
    )):
        root = tmp_path / f"wave2gen-{i}"
        shard = root / "shard-000-of-001"
        shard.mkdir(parents=True)
        write(shard / "prompts.jsonl", [bad])
        write(shard / "calls.jsonl", [])
        (shard / "status.json").write_text("{}")
        with pytest.raises(ValueError):
            W.load(root)


def test_no_text_fields_or_operator_paths_in_source_and_output(wave2_dir, tmp_path):
    out = tmp_path / "domain_workload.json"
    W.main(["--wave2-dir", str(wave2_dir), "--out", str(out)])
    text = out.read_text()
    assert "prompt_tokens" in text and '"prompt"' not in text and '"content"' not in text
    assert str(wave2_dir) not in text
    assert "/home/" not in text and "/tmp/" not in text
    source = Path(W.__file__).read_text()
    assert "/home/" not in source and "ml_lab" not in source
