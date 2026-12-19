"""Offline tests for the three-way Drex comparison (no network, no corpus)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probing" / "scripts"))

import drex_pairwise as pw  # noqa: E402
import drex_pilot as dp  # noqa: E402
from jev_client import RawResponse  # noqa: E402


def row(i: int, kind: str = "choice") -> dict:
    base = {"id": f"r{i}", "state": f"state {i}", "source": "s", "split": "train", "group": f"g{i}", "provenance": "gold"}
    if kind == "choice":
        return {**base, "label": "b", "question": {"type": "choice", "instructions": "q", "criteria": {"a": "A", "b": "B"}},
                "teacher_probs": {"jev": {"a": 0.3, "b": 0.7}}}
    if kind == "noul":
        return {**base, "label": True, "question": {"type": "noul", "instructions": "q"},
                "teacher_probs": {"jev": {"false": 0.4, "true": 0.6}}}
    return {**base, "label": 1, "question": {"type": "score", "instructions": "q", "criteria": ["lo", "hi"]},
            "teacher_probs": {"jev": {"0": 0.4, "1": 0.6}}}


def rec(rid: str, target: str, variant: str, probs: list[float], model: str | None = None, **extra) -> dict:
    return {"id": rid, "variant": variant, "target": target, "status": 200, "model": model or pw.TARGETS[target]["reports"],
            "client_ms": 100.0, "usage": {"input_tokens": 10, "output_tokens": 5}, "parsed": {"probs": probs}, **extra}


class FakeClient:
    def __init__(self, model: str, status: int = 200):
        self.model, self.status, self.calls = model, status, []

    def ask_raw(self, state, questions, model):
        self.calls.append((state, questions, model))
        body = {"model": self.model, "usage": {"input_tokens": 7, "output_tokens": 3},
                "answers": {"q": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}}}}
        return RawResponse(self.status, {}, json.dumps(body).encode(), 0.0, 0.0)


def test_targets_are_distinct_and_never_share_an_alias_or_reported_id():
    c, f = pw.TARGETS["commercial"], pw.TARGETS["free"]
    assert c["alias"] != f["alias"] and c["reports"] != f["reports"]
    assert c["paid"] and not f["paid"]


def test_request_uses_the_alias_of_its_own_target():
    client = FakeClient("drex-max-v2")
    record = pw.one_request(client, "commercial", row(1), "original")
    assert client.calls[0][2] == "drex-v2.0"
    assert record["target"] == "commercial" and record["parsed"]["probs"] == [0.6, 0.4]
    client = FakeClient("drex-v2.0")
    pw.one_request(client, "free", row(1), "original")
    assert client.calls[0][2] == "drex-v2.0-free"


def test_identity_guard_catches_a_swapped_model():
    pw.check_identity("free", "drex-v2.0")
    pw.check_identity("commercial", "drex-max-v2")
    with pytest.raises(SystemExit):
        pw.check_identity("free", "drex-max-v2")
    with pytest.raises(SystemExit):
        pw.check_identity("commercial", "drex-v2.0")  # the old pilot label is the FREE model


def test_identical_payload_for_both_targets_and_reversed_only_reorders():
    a, b = FakeClient("drex-max-v2"), FakeClient("drex-v2.0")
    pw.one_request(a, "commercial", row(1), "original")
    pw.one_request(b, "free", row(1), "original")
    assert a.calls[0][:2] == b.calls[0][:2]
    pw.one_request(a, "commercial", row(1), "reversed")
    assert list(a.calls[1][1]["q"]["criteria"]) == ["b", "a"]


def test_paid_guard_caps_commercial_but_not_free():
    pw.paid_guard("commercial", pw.SMOKE_ROWS, 0)
    pw.paid_guard("free", 240, 0)
    with pytest.raises(SystemExit):
        pw.paid_guard("commercial", pw.SMOKE_ROWS + 1, 0)
    with pytest.raises(SystemExit):
        pw.paid_guard("commercial", 240, 100)
    pw.paid_guard("commercial", 240, 240)


def test_plan_jobs_adds_reversed_for_choice_only_and_resumes():
    rows = [row(1), row(2, "noul"), row(3, "score")]
    assert [(r["id"], v) for r, v in pw.plan_jobs(rows, set(), False)] == [
        ("r1", "original"), ("r1", "reversed"), ("r2", "original"), ("r3", "original")]
    assert len(pw.plan_jobs(rows, {("r1", "original")}, False)) == 3
    assert len(pw.plan_jobs(rows, set(), True)) == 3


def test_dry_run_makes_no_request(tmp_path, monkeypatch):
    sample = tmp_path / "s.jsonl"
    dp.write_jsonl(sample, [row(1)])
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert pw.main(["query", "--target", "commercial", "--sample", str(sample), "--out", str(tmp_path / "o"), "--dry-run"]) == 0
    assert not (tmp_path / "o").exists()


def test_matched_rows_need_every_target_and_pair_metrics_use_the_pilot_function():
    rows = [row(1), row(2), row(3, "noul")]
    free = {("r1", "original"): rec("r1", "free", "original", [0.2, 0.8]),
            ("r1", "reversed"): rec("r1", "free", "reversed", [0.4, 0.6]),
            ("r2", "original"): rec("r2", "free", "original", [0.9, 0.1]),
            ("r3", "original"): rec("r3", "free", "original", [0.3, 0.7])}
    com = {("r1", "original"): rec("r1", "commercial", "original", [0.1, 0.9]),
           ("r3", "original"): rec("r3", "commercial", "original", [0.5, 0.5])}
    matched = pw.build_items(rows, {"free": free, "commercial": com}, require=("free", "commercial"))
    assert {k: len(v) for k, v in matched.items()} == {"choice": 1, "noul": 1}  # r2 has no commercial answer
    item = matched["choice"][0]
    summary = pw.pair_summary("choice", [item], "free", "commercial")
    expected = dp.summarise_type("choice", [{"jev": item["free"], "drex": item["commercial"], "gold": item["gold"]}])
    assert summary["paired_delta_commercial_minus_free"]["nll_gold"] == expected["paired_delta_drex_minus_jev"]["nll_gold"]
    assert set(summary) >= {"free", "commercial", "gold_agreement_quadrants"}
    assert pw.order_block(matched["choice"], "free")["argmax_flip_rate"] == 0.0
    assert pw.order_block(matched["choice"], "commercial") is None


def test_round2_matches_saved_jev_precision_and_normalises():
    out = pw.round2([0.994680856634427, 0.0053191433655730225])
    assert out == pytest.approx([0.99, 0.01])  # 2-decimal grid, sum already 1.00
    assert sum(pw.round2([0.333, 0.333, 0.334])) == pytest.approx(1.0)


def test_estimate_scales_smoke_means_to_the_full_request_count(tmp_path, capsys):
    rows = [row(1), row(2), row(3, "noul")]
    dp.write_jsonl(tmp_path / "s.jsonl", rows)
    dp.write_jsonl(tmp_path / "c.jsonl", [
        {**rec("r1", "commercial", "original", [0.5, 0.5]), "usage": {"input_tokens": 100, "output_tokens": 10}},
        {**rec("r3", "commercial", "original", [0.5, 0.5]), "usage": {"input_tokens": 50, "output_tokens": 4}}])
    assert pw.main(["estimate", "--sample", str(tmp_path / "s.jsonl"), "--responses", str(tmp_path / "c.jsonl"),
                    "--usd-per-mtok-in", "1", "--usd-per-mtok-out", "2"]) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["total_requests"] == 5  # 2 choice rows x 2 variants + 1 noul
    assert est["est_input_tokens"] == 100 * 4 + 50 and est["est_output_tokens"] == 10 * 4 + 4
    assert est["est_usd"] == round(450 / 1e6 + 2 * 44 / 1e6, 2)


def test_estimate_without_prices_reports_no_dollar_figure(tmp_path, capsys):
    dp.write_jsonl(tmp_path / "s.jsonl", [row(1)])
    dp.write_jsonl(tmp_path / "c.jsonl", [rec("r1", "commercial", "original", [0.5, 0.5])])
    pw.main(["estimate", "--sample", str(tmp_path / "s.jsonl"), "--responses", str(tmp_path / "c.jsonl")])
    assert json.loads(capsys.readouterr().out)["est_usd"] is None


def test_reproducibility_counts_flips_and_differences(tmp_path):
    new = {("r1", "original"): rec("r1", "free", "original", [0.2, 0.8]),
           ("r2", "original"): rec("r2", "free", "original", [0.6, 0.4])}
    old = {"r1": [0.2, 0.8], "r2": [0.4, 0.6]}
    path = tmp_path / "hist.jsonl"
    dp.write_jsonl(path, [{"id": k, "variant": "original", "status": 200, "parsed": {"probs": v}} for k, v in old.items()])
    out = pw.reproducibility(new, str(path))
    assert out["n_compared"] == 2 and out["identical_at_4dp"] == 1 and out["argmax_flips"] == 1
    assert out["max_abs_prob_diff"] == 0.2


def test_analyze_end_to_end_with_two_targets(tmp_path):
    rows = [row(i) for i in range(6)] + [row(10, "noul"), row(11, "score")]
    dp.write_jsonl(tmp_path / "s.jsonl", rows)
    def mk(target, shift):
        out = []
        for r in rows:
            n = len(dp.option_keys(r["question"]))
            p = [1 / n] * n
            p[-1] += shift
            s = sum(p)
            p = [x / s for x in p]
            out.append(rec(r["id"], target, "original", p))
            if r["question"]["type"] == "choice":
                out.append(rec(r["id"], target, "reversed", p[::-1]))
        return out
    dp.write_jsonl(tmp_path / "f.jsonl", mk("free", 0.2))
    dp.write_jsonl(tmp_path / "c.jsonl", mk("commercial", 0.4))
    assert pw.main(["analyze", "--sample", str(tmp_path / "s.jsonl"), "--free", str(tmp_path / "f.jsonl"),
                    "--commercial", str(tmp_path / "c.jsonl"), "--out", str(tmp_path / "o.json")]) == 0
    s = json.loads((tmp_path / "o.json").read_text())
    assert s["models_compared"] == ["jev", "free", "commercial"]
    assert set(s["per_type"]["choice"]["pairs"]) == {"free_vs_jev", "commercial_vs_jev", "commercial_vs_free"}
    assert s["matched_rows_by_type"] == {"choice": 6, "noul": 1, "score": 1}
    assert s["targets"]["commercial"]["models_reported"] == ["drex-max-v2"]
    assert s["order_reversal"]["free"]["n"] == 6


def test_a_commercial_file_does_not_leak_into_the_free_slot(tmp_path):
    dp.write_jsonl(tmp_path / "mixed.jsonl", [rec("r1", "commercial", "original", [0.5, 0.5])])
    assert pw.load_target(str(tmp_path / "mixed.jsonl"), "free") == {}
    assert len(pw.load_target(str(tmp_path / "mixed.jsonl"), "commercial")) == 1
