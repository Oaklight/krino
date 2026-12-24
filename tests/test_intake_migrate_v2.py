"""V2 -> V3 row-level migration on a V2-shaped fixture. The real V2 file is never read."""

import hashlib
import json
from pathlib import Path

import pytest

from data.intake import migrate_v2
from data.intake.pipeline import IntakeRefused
from data.intake.verify import verify_dir

OPTS = {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"}


LEGACY = {"A": "mail", "B": "ship", "C": "store", "D": "scrap"}


def ch(i, src="synthetic", rid=None, split="train", state=None, label="B", opts=OPTS, instr="Which action should the planner take?", **kw):
    return {"id": rid or f"synthetic-resource_management-{i:04d}-base", "state": state or f"Depot {i} holds {i * 3} crates and needs a restock order plan number {i * 17}.",
            "question": {"type": "choice", "instructions": instr, "criteria": opts}, "label": label, "source": src, "split": split, **kw}


def noul(i, src="synthetic", rid=None, split="train", **kw):
    return {"id": rid or f"synthetic-resource_management-{200 + i:04d}-noul", "state": f"Ticket {i} reports a duplicate charge on invoice {i * 29}.", "question": {"type": "noul", "instructions": "Is this a billing issue?"}, "label": True, "source": src, "split": split, **kw}


def build_v2(tmp_path):
    rows = [ch(i) for i in range(1, 7)] + [noul(i) for i in range(1, 4)]
    rows += [ch(7, rid="synthetic-resource_management-0002-neg-x", state="Depot two holds crates under template twin number four hundred.")]  # shares template root 0002 with row 2
    rows += [{"id": "synthetic-resource_management-0100-score", "state": "Customer asks politely for a refund of order 1182.", "question": {"type": "score", "instructions": "Rate the urgency.", "criteria": ["none", "low", "mid", "high", "urgent", "critical"]}, "label": 3.0, "label_kind": "level", "source": "synthetic", "split": "train"}]
    rows += [{"id": "synthetic-resource_management-0101-score", "state": "Customer asks again about a delayed parcel numbered 4417.", "question": {"type": "score", "instructions": "Rate the urgency.", "criteria": ["none", "low", "mid", "high", "urgent", "critical"]}, "label": 2.5, "label_kind": "fractional", "source": "synthetic", "split": "train"}]
    rows += [ch(50, src="arc", rid="arc-arc-easy-train-1"), ch(51, src="mmlu", rid="mmlu-1")]
    rows += [noul(9, src="openjev_authored144", rid="authored144-9")]
    rows += [noul(10, src="typed_decisions", rid="typed-10")]
    rows += [ch(52, src="apigen", rid="apigen-1")]
    rows += [{**ch(53), "id": "synthetic-resource_management-0300-t", "provenance": "teacher"}]
    rows += [{**ch(54), "id": "synthetic-resource_management-0301-abstain-x", "answerable": False, "reason": "insufficient"}]
    LEG = dict(instr="Pick the logistics move now", opts=LEGACY, state="Warehouse east received forty pallets needing a routing choice before dawn.")
    rows += [ch(55, rid="synthetic-resource_management-0302-test", split="test", **LEG)]
    rows += [ch(56, rid="synthetic-resource_management-0303-held", state="On call engineer sees disk alarms across three clusters overnight.", instr="Choose the escalation route today", opts={"A": "pager", "B": "email", "C": "ticket", "D": "ignore"})]
    rows += [ch(57, rid="synthetic-resource_management-0304-bad", label="Z")]
    rows += [{**ch(1), "id": "synthetic-resource_management-0305-dup"}]  # exact content duplicate of row 1
    rows += [ch(58, rid="synthetic-resource_management-0306-pii", state="Contact ops@example.com about depot 58 restock plan nine hundred.")]
    rows += [{**ch(55, **LEG), "id": "synthetic-resource_management-0307-leak"}]  # same content as the legacy test row
    rows += [{"id": "stsb-test-00001", "state": "A man plays guitar. A person plays an instrument.", "question": {"type": "score", "instructions": "Rate similarity.", "criteria": ["0", "1", "2", "3", "4", "5"]}, "label": 0.0, "source": "stsb", "split": "test"}]
    p = tmp_path / "v2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def run(tmp_path, **kw):
    p, sha = build_v2(tmp_path)
    return migrate_v2.migrate(p, tmp_path / "out", verdicts_path=tmp_path / "none.json", heldout_ids={"synthetic-resource_management-0303-held"}, pinned_v2_sha256=sha, seed=2, **kw), sha


def test_counts_by_reason_and_type_and_ledger_balance(tmp_path):
    m, _ = run(tmp_path)
    rej, q = m["rejected_by_reason_and_type"], m["quarantined_by_reason_and_type"]
    assert rej["benchmark_family"] == {"choice": 2, "noul": 1}
    assert rej["fractional_score_label"] == {"score": 1}
    assert rej["eval_reference_source"] == {"noul": 1}
    assert rej["licence_restrictive"] == {"choice": 1}
    assert rej["teacher_label_not_hard"] == {"choice": 1}
    assert rej["abstention_constructed"] == {"choice": 1}
    assert rej["legacy_eval_split"] == {"choice": 1, "score": 1}
    assert rej["heldout_protected"] == {"choice": 1}
    assert rej["invalid_label"] == {"choice": 1}
    assert q["exact_duplicate"] == {"choice": 1} and q["pii"] == {"choice": 1}
    assert q["leakage_exact_content"] == {"choice": 1}
    quar = [json.loads(x) for x in (tmp_path / "out" / "batch" / "quarantine.jsonl").read_text().splitlines()]
    assert {q["disposition"] for q in quar} == {"rejected", "quarantined"}
    t = m["totals"]
    assert t["rows_read"] == t["eligible_written"] + t["rejected"] + t["quarantined"] == 26
    assert m["gates"]["ledger_balance"]["passed"] and m["gates_passed"]
    assert m["rows_by_type"] == {"choice": 7, "noul": 3, "score": 1} and t["eligible_written"] == 11


def test_ledger_keeps_old_new_ids_hashes_and_reasons(tmp_path):
    m, sha = run(tmp_path)
    led = [json.loads(x) for x in (tmp_path / "out" / "migration_ledger.jsonl").read_text().splitlines()]
    assert len(led) == 26 and all(e["old_row_sha256"] and e["old_id"] for e in led)
    done = [e for e in led if e["disposition"] == "eligible"]
    assert all(e["new_id"].startswith("v3m-") for e in done) and all(e["new_id"] is None for e in led if e["disposition"] != "eligible")
    assert m["v2"]["path_sha256"] == sha and m["v2"]["is_pinned_file"]


def test_batch_written_only_with_gates_and_meets_registry_interface(tmp_path):
    m, sha = run(tmp_path)
    b = tmp_path / "out" / "batch"
    assert b.is_dir() and not (tmp_path / "out" / "candidate").exists()
    meta = [json.loads(x) for x in (b / "meta.jsonl").read_text().splitlines()]
    assert meta and all(x["label_status"] == "verified" and x["benchmark_family"] is None for x in meta)
    for x in meta:
        mg = x["migration"]
        assert mg["v2_corpus_sha256"] == sha and set(mg["screens"]) == set(migrate_v2.SCREENS)
        assert all(s["passed"] and len(s["evidence_sha256"]) == 64 for s in mg["screens"].values())
    rows = [json.loads(x) for x in (b / "rows.jsonl").read_text().splitlines()]
    assert {r["split"] for r in rows} == {"unassigned"}
    text = [json.loads(x) for x in (b / "TEXT.jsonl").read_text().splitlines()]
    assert {t["row_id"] for t in text} == {x["id"] for x in meta}
    frag = json.loads((b / "catalog_fragment.json").read_text())
    assert {f["source_id"] for f in frag} == {x["source"] for x in meta}  # fragment ids match meta.source
    assert all(f["migration"] and f["corpus_lineage"] == ["canonical_v2"] and f["benchmark_screen"]["verdict"] == "not_benchmark" for f in frag)
    assert verify_dir(b) == []


def test_template_root_shares_one_cluster(tmp_path):
    run(tmp_path)
    meta = {json.loads(x)["migration"]["v2_id"]: json.loads(x)["cluster_id"] for x in (tmp_path / "out" / "batch" / "meta.jsonl").read_text().splitlines()}
    assert meta["synthetic-resource_management-0002-base"] == meta["synthetic-resource_management-0002-neg-x"]
    assert meta["synthetic-resource_management-0001-base"] != meta["synthetic-resource_management-0002-base"]


def test_unpinned_full_file_refused_and_sample_never_writes_batch(tmp_path):
    p, _ = build_v2(tmp_path)
    with pytest.raises(IntakeRefused):
        migrate_v2.migrate(p, tmp_path / "o1", verdicts_path=tmp_path / "none.json", pinned_v2_sha256="0" * 64)
    m = migrate_v2.migrate(p, tmp_path / "o2", verdicts_path=tmp_path / "none.json", pinned_v2_sha256="0" * 64, sample_stride=2)
    assert (tmp_path / "o2" / "candidate").is_dir() and not (tmp_path / "o2" / "batch").exists()
    assert m["v2"]["is_pinned_file"] is False and sum(m["retained_toward_target"].values()) == 0


def test_v2_bytes_are_not_modified(tmp_path):
    p, sha = build_v2(tmp_path)
    migrate_v2.migrate(p, tmp_path / "o", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha


def test_shared_template_phrase_with_a_legacy_test_row_is_quarantined_not_waived(tmp_path):
    # Fail-closed: one shared 8-gram with a protected legacy row needs adjudication.
    rows = [ch(1), ch(2, rid="synthetic-resource_management-0900-test", split="test")]
    p = tmp_path / "v2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    m = migrate_v2.migrate(p, tmp_path / "o", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha)
    assert m["rows_written"] == 0 and any(k.startswith("leakage_shingle8") for k in m["quarantined_by_reason_and_type"])
    assert m["gates"]["train_eval_leakage"]["passed"] is True  # nothing leaked into the output


def test_seeded_synthetic_domains_excluded_by_lineage_and_project_staged_as_restrictive(tmp_path):
    seeded = {**ch(60), "id": "synthetic-scientific_reasoning-0001-base"}  # seed source: arc
    seeded2 = {**ch(61), "id": "synthetic-medical_triage-0002-base", "state": "Patient 61 presents with a mild fever and a clear chest x ray today."}
    p = tmp_path / "v2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in [ch(1), ch(2), seeded, seeded2, noul(1), noul(2, src="typed_decisions", rid="typed-2")]))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    m = migrate_v2.migrate(p, tmp_path / "o", pinned_v2_sha256=sha)  # real verdict file: project=restrictive, typed_decisions=restrictive+benchmark
    assert m["rejected_by_reason_and_type"]["benchmark_family"]["choice"] == 2  # arc, mednli seeds
    assert m["output_tier"] == "staged_owner_decision" and (tmp_path / "o" / "staged_owner_decision").is_dir()
    assert not (tmp_path / "o" / "batch").exists() and sum(m["retained_toward_target"].values()) == 0
    meta = [json.loads(x) for x in (tmp_path / "o" / "staged_owner_decision" / "meta.jsonl").read_text().splitlines()]
    assert meta and {x["license_status"] for x in meta} == {"restrictive"}
    assert m["rejected_by_reason_and_type"]["benchmark_family"]["noul"] == 1  # typed_decisions: benchmark:official on its card


def test_denylist_file_equals_registry_list():
    from data.intake.families import REGISTRY_DENYLIST, match_families
    from data.v3.__main__ import main

    recipe_path = "data/v3/recipe.v3.3.json"
    recipe = json.loads(Path(recipe_path).read_text())
    denylist = recipe["benchmark_exclusion"]["denylist_families"]
    assert len(denylist) == 39
    assert len(set(denylist)) == 39
    intake_denylist = json.loads(Path("data/intake/benchmark_families.json").read_text())
    assert intake_denylist == denylist == REGISTRY_DENYLIST
    assert main(["validate-recipe", recipe_path, "--denylist", "data/intake/benchmark_families.json"]) == 0
    for name in denylist:
        assert match_families(name), name
    assert match_families("SST") == {"sst"}
    assert match_families("DROP") == {"drop"}
    assert match_families("QuALITY") == {"quality"}
    assert match_families("synthetic-drop-source") == {"drop"}
    assert match_families("synthetic-quality-source") == {"quality"}
    assert match_families("qual_review") == set()
    assert match_families("synthetic-qual-source") == set()


def test_original_text_is_stored_and_hash_is_normalisation_invariant(tmp_path):
    # Registry finding: NFKC turned "x²" into "x2" in stored rows and changed the item hash.
    from data.intake.normalize import norm_sha256

    orig = "Depot 70 grid cell is x² wide and holds 70 crates for plan 1190 today."
    row = ch(70, state=orig, rid="synthetic-resource_management-0070-sq")
    p = tmp_path / "v2.jsonl"
    legacy = ch(71, rid="synthetic-resource_management-0071-test", split="test", state="Warehouse west logged nine pallets awaiting a dispatch ruling by noon.", instr="Pick the dispatch ruling", opts=LEGACY)
    p.write_text(json.dumps(row) + "\n" + json.dumps(legacy) + "\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    m = migrate_v2.migrate(p, tmp_path / "o", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha)
    out = tmp_path / "o" / "batch"
    stored = json.loads((out / "rows.jsonl").read_text().splitlines()[0])
    assert stored["state"] == orig and "x²" in json.loads((out / "TEXT.jsonl").read_text().splitlines()[0])["text"]
    meta = json.loads((out / "meta.jsonl").read_text().splitlines()[0])
    assert meta["norm_sha256"] == norm_sha256({**stored, "state": orig.replace("²", "2")})  # same hash as the normalised form
    assert m["gates_passed"] and verify_dir(out) == []


def test_label_kind_is_carried_and_fractional_scores_are_opt_in(tmp_path):
    rows = [
        {"id": "synthetic-resource_management-0500-s1", "state": "Order 5001 arrived late and the customer wrote twice.", "question": {"type": "score", "instructions": "Rate urgency.", "criteria": ["a", "b", "c", "d"]}, "label": 2.0, "label_kind": "level", "source": "synthetic", "split": "train"},
        {"id": "synthetic-resource_management-0501-s2", "state": "Order 5002 arrived damaged and the customer called support.", "question": {"type": "score", "instructions": "Rate urgency.", "criteria": ["a", "b", "c", "d"]}, "label": 1.5, "label_kind": "fractional", "source": "synthetic", "split": "train"},
        ch(80, rid="synthetic-resource_management-0502-t", split="test", instr="Pick the dock", opts=LEGACY, state="East dock reports two idle forklifts and a late truck this morning."),
    ]
    p = tmp_path / "v2.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    off = migrate_v2.migrate(p, tmp_path / "a", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha)
    on = migrate_v2.migrate(p, tmp_path / "b", verdicts_path=tmp_path / "none.json", pinned_v2_sha256=sha, include_fractional_scores=True)
    assert off["rows_written"] == 1 and on["rows_written"] == 2
    kept = [json.loads(x) for x in (tmp_path / "a" / "batch" / "rows.jsonl").read_text().splitlines()]
    assert kept[0]["label_kind"] == "level"
