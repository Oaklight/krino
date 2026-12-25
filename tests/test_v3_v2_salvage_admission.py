import pytest

from data.v3.v2_salvage_admission import _migration_record, _typed_row, select_stratified


def _row(old_id, task="choice", label="A", domain="synthetic_pure:x"):
    state = "state-" + old_id
    if task == "choice":
        question = {"type": "choice", "instructions": "q", "criteria": {"A": "a", "B": "b"}}
    elif task == "noul":
        question = {"type": "noul", "instructions": "q"}
        label = True
    else:
        question = {"type": "score", "instructions": "q", "criteria": ["0", "1"]}
        label = 1.0
    return {
        "id": "v2is-" + old_id,
        "old_id": old_id,
        "task_type": task,
        "state": state,
        "question": question,
        "label": label,
        "source": "synthetic",
        "derivation_recipe": domain,
        "upstream_dataset": "project_pure_generation",
        "research_use_tier": "d_provider_terms_owner_decision",
        "internal_research_authorization": "owner-2026-12-24-internal-research-v2",
    }


def test_stratified_selection_excludes_known_hashes():
    rows = [_row(f"c{i}", "choice") for i in range(4)]
    known = {_typed_row(row)["content_sha256"] for row in rows[:2]}
    selected, report = select_stratified(rows, {"choice": 2, "noul": 0, "score": 0}, "seed", known)
    assert len(selected) == 2
    assert {row["old_id"] for row in selected}.isdisjoint({"c0", "c1"})
    assert report["skipped_known_duplicates"] == 2


def test_stratified_selection_is_deterministic_and_capped():
    rows = [_row(f"c{i}", "choice", domain=f"d{i % 2}") for i in range(10)]
    rows += [_row(f"n{i}", "noul", domain=f"d{i % 2}") for i in range(10)]
    rows += [_row(f"s{i}", "score", domain=f"d{i % 2}") for i in range(10)]
    slots = {"choice": 4, "noul": 3, "score": 2}
    first, report = select_stratified(rows, slots, "seed")
    second, _ = select_stratified(rows, slots, "seed")
    assert [row["old_id"] for row in first] == [row["old_id"] for row in second]
    assert len(first) == 9
    assert report["by_task"]["choice"]["selected"] == 4
    assert report["by_task"]["noul"]["selected"] == 3
    assert report["by_task"]["score"]["selected"] == 2
    with pytest.raises(ValueError, match="invalid choice slot"):
        select_stratified(rows, {"choice": 99, "noul": 0, "score": 0}, "seed")


def test_typed_row_and_migration_record_bind_original_hash():
    source = _row("old-1")
    typed = _typed_row(source)
    assert typed["task_type"] == "choice"
    assert typed["content_sha256"]
    assert typed["public_release"] == "not_cleared"
    record = _migration_record(typed, source, {name: "evidence" for name in (
        "clean_ledger_sha256", "registry_verify_all_sha256", "triage_manifest_sha256",
        "authorization_sha256", "protected_screen_sha256", "registry_screen_sha256",
    )})
    assert record["v2_id"] == "old-1"
    assert record["v2_row_sha256"]
    assert set(record["screens"]) == {
        "exact_dedup", "near_dup", "benchmark_family", "license",
        "protected_refs", "label_validity", "sentinel_labels", "template_cluster",
    }
    assert all(screen["passed"] is True and screen["evidence_sha256"] for screen in record["screens"].values())
