"""Offline tests for the Jev-vs-Drex teacher pilot (no network, no corpus)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "probing" / "scripts"))

import drex_pilot as dp  # noqa: E402
from jev_client import RawResponse  # noqa: E402


def choice_row(i: int, group: str, source: str = "s1", label: str = "b", state: str | None = None) -> dict:
    return {
        "id": f"{source}-{i}", "state": state or f"text {source} {i}", "source": source, "split": "train",
        "group": group, "provenance": "gold", "label": label,
        "question": {"type": "choice", "instructions": "q", "criteria": {"a": "A", "b": "B", "c": "C"}},
        "teacher_probs": {"jev": {"a": 0.1, "b": 0.8, "c": 0.1}},
    }


def test_api_question_reverses_choice_only_and_drops_extras():
    q = {"type": "choice", "instructions": "x", "criteria": {"a": "1", "b": "2"}, "augmented_options": {"z": "z"}}
    assert list(dp.api_question(q, reverse=True)["criteria"]) == ["b", "a"]
    assert "augmented_options" not in dp.api_question(q)
    try:
        dp.api_question({"type": "score", "criteria": ["lo", "hi"]}, reverse=True)
    except ValueError:
        pass
    else:
        raise AssertionError("score order must not be permuted")


def test_normalise_rejects_bad_vectors():
    assert dp.normalise({"a": 2, "b": 2}, ["a", "b"]) == [0.5, 0.5]
    assert dp.normalise({"a": 1}, ["a", "b"]) is None
    assert dp.normalise({"a": -1, "b": 2}, ["a", "b"]) is None
    assert dp.normalise({"a": float("nan"), "b": 1}, ["a", "b"]) is None


def test_row_validity_rules():
    assert dp.row_is_valid(choice_row(1, "g1"))
    bad = choice_row(2, "g2")
    bad["teacher_probs"] = {"jev": {"a": 0.5, "b": 0.1, "c": 0.1}}  # sums to 0.7
    assert not dp.row_is_valid(bad)
    wrong_label = choice_row(3, "g3", label="zzz")
    assert not dp.row_is_valid(wrong_label)
    teacher = choice_row(4, "g4")
    teacher["provenance"] = "teacher"
    assert not dp.row_is_valid(teacher)
    assert not dp.row_is_valid(choice_row(5, "g5", source="openjev_authored144"))


def test_sample_is_cluster_disjoint_heldout_free_and_deterministic():
    rows = [choice_row(i, f"g{i % 4}", source="s1") for i in range(20)]
    rows += [choice_row(i, f"h{i}", source="s2") for i in range(5)]
    held_ids = {"s2-0"}
    held_clusters = {("s2", "h1")}
    quotas = {"choice": 6, "noul": 0, "score": 0}
    first = dp.pick_sample(rows, held_ids, held_clusters, quotas)
    again = dp.pick_sample(list(reversed(rows)), held_ids, held_clusters, quotas)
    assert [r["id"] for r in first] == [r["id"] for r in again]
    clusters = [(r["source"], r["group"]) for r in first]
    assert len(clusters) == len(set(clusters))
    assert "s2-0" not in {r["id"] for r in first}
    assert ("s2", "h1") not in clusters
    assert len(first) == 6  # 4 s1 clusters + 3 usable s2 rows, capped by quota


def test_parse_answer_noul_choice_score():
    noul_q = {"type": "noul"}
    parsed = dp.parse_answer(noul_q, {"type": "noul", "noul": 0.9}, False)
    assert parsed["probs"] == [0.1 / 1.0, 0.9] or math.isclose(parsed["probs"][1], 0.9)
    score_q = {"type": "score", "criteria": ["a", "b", "c"]}
    ans = {"score": 1.0, "probabilities": {"0": 0.25, "1": 0.5, "2": 0.25}}
    assert math.isclose(dp.parse_answer(score_q, ans, False)["expected_score"], 1.0)


class FakeTransport:
    def __init__(self):
        self.bodies = []

    def post(self, url, headers, body, timeout):
        payload = json.loads(body)
        self.bodies.append(payload)
        question = payload["questions"]["q"]
        keys = list(question["criteria"])
        probs = {k: round(1 / len(keys), 4) for k in keys}
        data = {"model": "drex-v2.0", "answers": {"q": {"type": "choice", "choice": keys[0], "probabilities": probs}},
                "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": 1.0}
        return RawResponse(200, {}, json.dumps(data).encode(), 0.0, 0.0)


def test_one_request_logs_reversed_order_and_never_leaks_key():
    from jev_client import JevClient
    transport = FakeTransport()
    client = JevClient(api_key="secret-not-logged", base_url="http://x", transport=transport)
    rec = dp.one_request(client, choice_row(1, "g"), "reversed")
    assert list(transport.bodies[0]["questions"]["q"]["criteria"]) == ["c", "b", "a"]
    assert rec["status"] == 200 and rec["model"] == "drex-v2.0"
    assert "secret-not-logged" not in json.dumps(rec)


def test_analyze_end_to_end(tmp_path):
    rows = [choice_row(i, f"g{i}") for i in range(12)]
    sample = tmp_path / "sample.jsonl"
    dp.write_jsonl(sample, rows)
    responses = []
    for row in rows:
        for variant in ("original", "reversed"):
            probs = {"a": 0.1, "b": 0.7, "c": 0.2}
            responses.append({"id": row["id"], "variant": variant, "status": 200, "model": "drex-v2.0",
                              "client_ms": 5.0, "server_ms": 3.0, "usage": {"input_tokens": 4},
                              # parsed probs are keyed by option, so original order for both variants
                              "parsed": {"probs": [probs["a"], probs["b"], probs["c"]]}})
    resp = tmp_path / "r.jsonl"
    dp.write_jsonl(resp, responses)
    out = tmp_path / "summary.json"
    dp.main(["analyze", "--sample", str(sample), "--responses", str(resp), "--out", str(out)])
    summary = json.loads(out.read_text())
    choice = summary["per_type"]["choice"]
    assert choice["n"] == 12
    assert choice["jev"]["gold_accuracy"] == 1.0 and choice["drex"]["gold_accuracy"] == 1.0
    assert choice["drex_order_sensitivity"]["argmax_flip_rate"] == 0.0
    assert choice["argmax_disagreement_rate"] == 0.0


def test_spearman_and_ece_basics():
    assert math.isclose(dp.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    assert math.isclose(dp.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
    assert dp.spearman([1, 1, 1], [1, 2, 3]) is None
    assert dp.ece([1.0, 1.0], [1, 0]) == 0.5


def test_reversed_answer_is_mapped_back_to_original_option_order():
    from jev_client import JevClient

    class Skewed(FakeTransport):
        def post(self, url, headers, body, timeout):
            payload = json.loads(body)
            self.bodies.append(payload)
            probs = {"a": 0.1, "b": 0.7, "c": 0.2}  # keyed by option, whatever the request order
            data = {"model": "drex-v2.0", "answers": {"q": {"type": "choice", "choice": "b", "probabilities": probs}}}
            return RawResponse(200, {}, json.dumps(data).encode(), 0.0, 0.0)

    client = JevClient(api_key="k", base_url="http://x", transport=Skewed())
    rec = dp.one_request(client, choice_row(1, "g"), "reversed")
    assert rec["parsed"]["probs"] == [0.1, 0.7, 0.2]
