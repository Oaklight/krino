"""Offline tests for the V3 intake pipeline. Fixtures only; no collected data."""

import json
from pathlib import Path

import pytest

from data.intake import families, order, pipeline, quality
from data.intake.inventory import load_inventory, raw_entries
from data.intake.normalize import normalise_text

FIX = Path(__file__).parent / "fixtures" / "intake"
MAPPING = {"type": "choice", "state": "doc", "instructions_field": "q", "options": "opts", "label": "ans"}


def _inv(tmp_path, **overrides):
    """A tiny inventory with one cleared source and one benchmark."""
    clear = {
        "task_types": ["choice"], "licence": "MIT", "verdict": "permissive", "licence_status": "verified",
        "evidence": "x", "split_policy": "train_ok", "source_kind": "api_tool_spec", "family": "fixture_spec",
        "label_basis": "spec_programmatic", "tool_api": True, "benchmark_family": None,
        "benchmark_screen": {"verdict": "not_benchmark", "evidence": "fixture"}, "derived_from": [],
    }
    clear.update(overrides)
    bench = {**clear, "family": "arc", "split_policy": "evaluation_only", "source_kind": "benchmark", "benchmark_family": "arc",
             "benchmark_screen": {"verdict": "benchmark_family", "evidence": "x"}}
    p = tmp_path / "inv.json"
    p.write_text(json.dumps({"sources": {"fixture_spec": clear, "arc": bench}}))
    return p


def _cfg(tmp_path, mode="build", source="fixture_spec", refs=True):
    raw = tmp_path / "raw.jsonl"
    raw.write_text((FIX / "choice_rows.jsonl").read_text())
    return {"mode": mode, "seed": 3, "sources": [{"source": source, "path": str(raw), "mapping": MAPPING}],
            "reference_files": [str(FIX / "reference.jsonl")] if refs else []}


def test_shipped_inventory_has_no_ingestable_source_and_no_benchmark_train_ok():
    sources, _ = load_inventory()
    assert not any(s.ingestable for s in sources.values())
    for s in sources.values():
        if s.source_kind in ("benchmark", "benchmark_derivative"):
            assert s.split_policy == "evaluation_only"
    entries = raw_entries()
    assert not check_pass(entries)  # unverified candidates fail closed


def check_pass(entries):
    return families.check_sources((n, e) for n, e in entries.items() if e["split_policy"] == "train_ok")["passed"]


@pytest.mark.parametrize("name", ["ai2_arc", "MMLU-pro", "glue_stsb", "squad_v2", "BEIR_nq", "bfcl_v3", "commonsense_qa", "RACE-h"])
def test_family_denylist_catches_variants(name):
    assert families.match_families(name)


def test_unknown_source_and_missing_screen_fail_closed():
    assert not families.check_sources([("mystery", None)])["passed"]
    e = {"split_policy": "train_ok", "family": "ok", "benchmark_screen": {"verdict": "unknown", "evidence": ""}}
    assert not families.check_sources([("ok", e)])["passed"]
    e["benchmark_screen"] = {"verdict": "not_benchmark", "evidence": "checked"}
    assert families.check_sources([("ok", e)])["passed"]
    e["derived_from"] = ["glue"]
    assert not families.check_sources([("ok", e)])["passed"]


def test_benchmark_source_refused_even_in_sample_mode(tmp_path):
    cfg = _cfg(tmp_path, mode="sample", source="arc")
    with pytest.raises(pipeline.IntakeRefused):
        pipeline.build(cfg, tmp_path / "o", _inv(tmp_path))


def test_unverified_licence_refused_in_build_but_sample_is_uncounted(tmp_path):
    inv = _inv(tmp_path, licence_status="unverified_claim")
    with pytest.raises(pipeline.IntakeRefused):
        pipeline.build(_cfg(tmp_path), tmp_path / "o", inv)
    m = pipeline.build(_cfg(tmp_path, mode="sample"), tmp_path / "s", inv)
    assert m["rows_written"] > 0 and sum(m["retained_toward_target"].values()) == 0


def test_build_quarantines_pii_dups_near_dups_and_leaks(tmp_path):
    out = tmp_path / "o"
    m = pipeline.build(_cfg(tmp_path), out, _inv(tmp_path))
    reasons = {q["id"]: q["reason"] for q in map(json.loads, (out / "quarantine.jsonl").read_text().splitlines())}
    assert reasons["fixture_spec-0000005"].startswith("pii:email")
    assert reasons["fixture_spec-0000003"] == "exact_duplicate"
    assert reasons["fixture_spec-0000006"] == "near_duplicate"
    assert reasons["fixture_spec-0000007"].startswith("leakage:")
    assert m["rows_written"] == 4 and m["gates_passed"] is True
    assert m["gates"]["train_eval_leakage"]["passed"] is True
    assert m["benchmark_family_audit"] == {"checked": True, "benchmark_family_rows": 0, "quarantined_benchmark_family_rows": 0}
    assert m["rows_without_lineage"] == 0 and m["fabricated_rows"] == 0
    assert m["retained_toward_target"]["choice"] == 4


def test_missing_reference_fails_the_leakage_gate(tmp_path):
    m = pipeline.build(_cfg(tmp_path, refs=False), tmp_path / "o", _inv(tmp_path))
    assert m["gates"]["train_eval_leakage"]["passed"] is False and not m["gates_passed"]


def test_build_is_deterministic(tmp_path):
    a = pipeline.build(_cfg(tmp_path), tmp_path / "a", _inv(tmp_path))
    b = pipeline.build(_cfg(tmp_path), tmp_path / "b", _inv(tmp_path))
    assert a["files_sha256"] == b["files_sha256"]


def test_meta_contract_fields(tmp_path):
    out = tmp_path / "o"
    pipeline.build(_cfg(tmp_path), out, _inv(tmp_path))
    meta = [json.loads(x) for x in (out / "meta.jsonl").read_text().splitlines()]
    need = {"id", "source", "source_kind", "benchmark_family", "norm_sha256", "license_status", "provenance_tier", "task_type", "tool_api", "cluster_id"}
    assert all(need <= m.keys() for m in meta)
    assert {m["license_status"] for m in meta} == {"permissive"} and all(m["tool_api"] for m in meta)
    assert json.loads((out / "benchmark_families.json").read_text()) == families.families_list()
    assert len((out / "protected_hashes.txt").read_text().split()) == 1


def test_shuffle_is_deterministic_rekeys_and_keeps_gold():
    rec = {"id": "x-1", "state": "s", "label": "B", "question": {"type": "choice", "instructions": "i", "criteria": {"A": "a", "B": "b", "C": "c", "D": "d"}}}
    a, b = order.shuffle_options(rec, 1), order.shuffle_options(rec, 1)
    assert a == b and list(a["question"]["criteria"]) == ["A", "B", "C", "D"]
    assert a["question"]["criteria"][a["label"]] == "b"


def test_position_gate_flags_gold_always_first_and_passes_after_shuffle():
    recs = [{"id": f"x-{i}", "state": "s", "label": "A", "question": {"type": "choice", "instructions": "i", "criteria": {"A": "a", "B": "b", "C": "c", "D": "d"}}} for i in range(400)]
    assert not order.position_gate(recs)["passed"]
    assert order.position_gate([order.shuffle_options(r, 0) for r in recs])["passed"]


def test_pii_and_normalisation():
    assert quality.pii_flags("call 415-555-0134 or 4111 1111 1111 1111") == ["card", "phone"]
    assert quality.pii_flags("version 1.2.3 and 4111 1111 1111 1112") == []
    assert normalise_text("  a\u00a0 b\r\n\r\n\r\n\r\nc  ") == "a b\n\nc"


def test_canonical_v2_is_quarantined_and_never_loadable(tmp_path):
    e = raw_entries()["canonical_v2"]
    assert e["split_policy"] == "quarantined" and families.match_families("canonical_v2")
    # Any input whose bytes hash to a pinned freeze sha256 is refused, whatever its name.
    blob = b"pretend canonical bytes"
    import hashlib

    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"canonical_v2": {"sha256": hashlib.sha256(blob).hexdigest()}}))
    disguised = tmp_path / "data.jsonl"
    disguised.write_bytes(blob)
    with pytest.raises(pipeline.IntakeRefused):
        pipeline.v2_guard([disguised], freeze)
    named = tmp_path / "canonical_v2.jsonl"
    named.write_text("{}\n")
    with pytest.raises(pipeline.IntakeRefused):
        pipeline.v2_guard([named], freeze)
    pipeline.v2_guard([FIX / "choice_rows.jsonl"], freeze)  # unrelated file passes


def test_v2_reference_and_source_refused_in_build(tmp_path):
    cfg = _cfg(tmp_path)
    bad = tmp_path / "canonical_v2_val.jsonl"
    bad.write_text((FIX / "reference.jsonl").read_text())
    cfg["reference_files"] = [str(bad)]
    with pytest.raises(pipeline.IntakeRefused):
        pipeline.build(cfg, tmp_path / "o", _inv(tmp_path))


def test_manifest_records_exact_exclusions_and_v2_status(tmp_path):
    m = pipeline.build(_cfg(tmp_path), tmp_path / "o", _inv(tmp_path))
    ex = m["exclusions"]
    assert ex["input_rows_read"] == 8 and ex["written"] == 4 and ex["excluded_total"] == 4 and ex["balanced"]
    assert ex["by_reason"] == {"pii": 1, "exact_duplicate": 1, "near_duplicate": 1, "leakage": 1}
    assert m["canonical_v2"]["used"] is False and m["canonical_v2"]["owner_gate_status"].startswith("FAIL")
    assert m["lineage"]["rows_with_lineage"] == m["rows_written"]


def test_corpus_lineage_emitted_and_v2_lineage_quarantined(tmp_path):
    cfg = _cfg(tmp_path)
    rows = [json.loads(x) for x in (FIX / "choice_rows.jsonl").read_text().splitlines()]
    rows[0]["corpus_lineage"] = ["spec-repo@abc"]
    rows[1]["corpus_lineage"] = ["canonical_v2"]
    raw = Path(cfg["sources"][0]["path"])
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "o"
    m = pipeline.build(cfg, out, _inv(tmp_path))
    meta = {x["id"]: x for x in map(json.loads, (out / "meta.jsonl").read_text().splitlines())}
    assert meta["fixture_spec-0000000"]["corpus_lineage"] == ["spec-repo@abc"]
    assert "corpus_lineage" not in meta["fixture_spec-0000002"]
    quar = {q["id"]: q["reason"] for q in map(json.loads, (out / "quarantine.jsonl").read_text().splitlines())}
    assert quar["fixture_spec-0000001"] == "canonical_v2_lineage"
    assert m["exclusions"]["balanced"]
    assert m["quarantine_audit"] == {"checked": True, "canonical_v2_rows": 0, "canonical_v2_rows_quarantined": 1}
