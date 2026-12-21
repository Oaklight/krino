"""Regression tests seeded with the Canonical V2 leakage-audit failures.

Evidence: research/73-canonical-v2-leakage-audit.md and
research/74-canonical-v2-leakage-remediation-review.md (leakage worktree).
Each test names the V2 root cause it guards. V2 itself is never read.
"""

import json
from pathlib import Path

import pytest

from data.intake import pipeline
from data.intake.leakage import ReferenceIndex, grams8, leakage_gate
from data.intake.verify import verify_dir

from test_intake import FIX, _inv  # noqa: E402  (shared fixture helper)

MAP = {"type": "choice", "state": "doc", "instructions_field": "q", "options": "opts", "label": "ans", "split_field": "split", "id_field": "rid"}


def _write(tmp_path, rows, name="raw.jsonl"):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _cfg(tmp_path, rows, mapping=MAP, refs=None):
    return {"mode": "build", "seed": 1, "sources": [{"source": "fixture_spec", "path": str(_write(tmp_path, rows)), "mapping": mapping}],
            "reference_files": [str(r) for r in (refs if refs is not None else [FIX / "reference.jsonl"])]}


def _row(i, q="Which header carries the bearer credential?", split="train", rid=None, **kw):
    return {"q": q, "opts": ["Accept", "Authorization", "Host", "Etag"], "ans": 1, "doc": i, "split": split, "rid": rid or f"spec-{split}-{i:05d}", **kw}


def test_rc1_source_split_labels_never_become_splits_and_cross_split_twins_collapse(tmp_path):
    # V2: banking77-test-00976 == banking77-train-03103 (identical item across legacy splits).
    rows = [_row(1, split="train"), _row(1, split="test"), _row(2, q="Which verb deletes a hook?", split="validation")]
    out = tmp_path / "o"
    m = pipeline.build(_cfg(tmp_path, rows), out, _inv(tmp_path))
    kept = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert {r["split"] for r in kept} == {"unassigned"}
    assert m["exclusions"]["by_reason"].get("exact_duplicate") == 1
    meta = [json.loads(x) for x in (out / "meta.jsonl").read_text().splitlines()]
    assert {x["origin_split"] for x in meta} == {"train", "validation"}


@pytest.mark.parametrize("rid", ["arc-arc-easy-test-00493", "banking77-test-00976", "contractnli-contractnli_a-test-00411", "stsb-test-00001", "agnews-test-00291"])
def test_rc2_v2_benchmark_ids_are_quarantined_at_row_level(tmp_path, rid):
    out = tmp_path / "o"
    pipeline.build(_cfg(tmp_path, [_row(1, rid=rid), _row(2, q="Another question about retry headers?")]), out, _inv(tmp_path))
    reasons = [json.loads(x)["reason"] for x in (out / "quarantine.jsonl").read_text().splitlines()]
    assert any(r.startswith("benchmark_family") for r in reasons)


def _ref(tmp_path, text, rid="hard-opus-c-long_policy-05"):
    p = tmp_path / "jev.jsonl"
    p.write_text(json.dumps({"id": rid, "state": text, "question": {"type": "choice", "instructions": "Is this clause present?", "criteria": {"A": "yes", "B": "no"}}, "label": "A"}) + "\n")
    return p


L19 = "entities controlling, controlled by or under common control with the"


def test_rc3_distinct_gram_count_not_occurrences():
    # V2 audit reported 15 and 54 "shared shingles" by summing occurrences over rows.
    assert len(grams8(L19)) == 3
    assert len(grams8((L19 + " ") * 40)) == len(grams8(L19 + " " + L19)) or len(grams8((L19 + " ") * 40)) < 20


def test_rc3_three_distinct_grams_fail_and_one_or_two_need_adjudication(tmp_path):
    ref = ReferenceIndex(adjudications=[])
    ref.add_file(_ref(tmp_path, f"Clause: {L19} such party. Unique ref tail alpha."))
    mk = lambda txt: {"id": "x", "state": txt, "question": {"type": "choice", "instructions": "Different task wording entirely here.", "criteria": {"A": "p", "B": "q"}}, "label": "A"}
    leaked, gate = leakage_gate([mk(f"Our agreement says {L19} the parent. Other words follow here today.")], ref)
    assert leaked[0][1].startswith("leakage:shingle8:") and leaked[0][1].endswith(":3")
    leaked, _ = leakage_gate([mk("controlling controlled by or under common control with the parent company clause number seven")], ref)
    assert leaked and leaked[0][1].startswith("leakage:shingle8_unadjudicated:") and leaked[0][1].endswith(":2")
    assert not leakage_gate([mk("A wholly unrelated question about invoices and refunds in the billing system.")], ref)[0]


def test_rc3_only_approved_adjudication_waives_and_proposed_does_not(tmp_path):
    entry = {"phrase": L19, "evidence": "research/74 L19", "approved_by": None, "status": "proposed"}
    mk = {"id": "x", "state": f"Our agreement says {L19} the parent. Other words follow here today.", "question": {"type": "choice", "instructions": "Different task wording entirely here.", "criteria": {"A": "p", "B": "q"}}, "label": "A"}
    for status, by, waived in (("proposed", None, False), ("approved", None, False), ("approved", "owner", True)):
        ref = ReferenceIndex(adjudications=[{**entry, "status": status, "approved_by": by}])
        ref.add_file(_ref(tmp_path, f"Clause: {L19} such party. Unique ref tail alpha."))
        leaked, gate = leakage_gate([dict(mk)], ref)
        assert (not leaked) is waived
        if waived:
            assert gate["shingle_waived_rows"] == 1


def test_rc4_hidden_label_sentinel_rows_excluded_even_from_neutral_sources(tmp_path):
    # V2: 1,379 stsb-test-* rows with label 0.0 because GLUE test labels are hidden.
    mapping = {"type": "score", "state": "doc", "instructions_field": "q", "levels": ["none", "low", "mid", "high", "full", "max"], "label": "ans", "split_field": "split", "id_field": "rid"}
    zeros = [{"q": "Rate similarity", "doc": f"sentence pair {i} about topic {i * 7}", "ans": 0, "split": "test", "rid": f"pair-test-{i}"} for i in range(25)]
    real = [{"q": "Rate similarity", "doc": f"validation pair {i} about subject {i * 11}", "ans": i % 5, "split": "validation", "rid": f"pair-val-{i}"} for i in range(10)]
    out = tmp_path / "o"
    inv = _inv(tmp_path)
    m = pipeline.build({**_cfg(tmp_path, zeros + real, mapping)}, out, inv)
    assert m["exclusions"]["by_reason"]["hidden_label_sentinel"] == 25
    assert m["rows_written"] == 10


def test_rc5_verify_passes_a_clean_build_and_fails_closed_on_tamper_and_empty_protection(tmp_path):
    rows = [_row(i, q=f"Distinct question number {i} about endpoint family {i * 13}?") for i in range(6)]
    out = tmp_path / "o"
    pipeline.build(_cfg(tmp_path, rows), out, _inv(tmp_path))
    assert verify_dir(out) == []
    (out / "rows.jsonl").write_text((out / "rows.jsonl").read_text().replace("Distinct", "Changed", 1))
    assert any("sha256 differs" in e for e in verify_dir(out))
    out2 = tmp_path / "o2"
    pipeline.build(_cfg(tmp_path, rows, refs=[]), out2, _inv(tmp_path))
    errs = verify_dir(out2)
    assert any("protected hash list is empty" in e for e in errs) and any("gates_passed" in e for e in errs)
