import argparse
import json
from pathlib import Path

import pytest

from data.v3.persistent_admission_worker import (
    active_stage_processes,
    corpus_dir_name,
    discover_known_seed_manifests,
    discover_seed_batches,
    ensure_dedup_chain,
    initialize_worker_state,
    merge_verification,
    process_seed_batch,
    sha256_file,
    strict_complete,
    validate_admission_report,
)


def test_worker_restart_preserves_batches_and_binds_exact_backup(tmp_path):
    path = tmp_path / "worker-state.json"
    previous = {
        "schema": "krino.v3.persistent_admission_worker/v1",
        "pid": 3042399, "started": "2026-12-25T06:48:59Z",
        "last_error": "historical pytest false positive",
        "batches": {
            "C014": {"batch": "C014", "status": "already_admitted", "registry_accepted": 120},
            "C015": {"batch": "C015", "status": "quarantined", "error": "zero exact"},
        },
    }
    original = (json.dumps(previous, indent=1, sort_keys=True) + "\n").encode()
    path.write_bytes(original)
    state, backup = initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert backup is not None and backup.read_bytes() == original
    assert state["batches"] == previous["batches"]
    assert state["pid"] == 4242 and state["started"] == "2026-12-26T12:00:00Z"
    assert "last_error" not in state
    assert state["historical_errors"][0]["error"] == "historical pytest false positive"
    binding = state["previous_state"]
    assert binding["sha256"] == sha256_file(backup) == binding["backup_sha256"]
    assert binding["pid"] == 3042399 and Path(binding["backup_path"]) == backup
    assert json.loads(path.read_text()) == state

    first_restart_bytes = path.read_bytes()
    second, second_backup = initialize_worker_state(path, pid=4243, started="2026-12-26T12:01:00Z")
    assert second_backup is not None and second_backup.read_bytes() == first_restart_bytes
    assert second["batches"] == previous["batches"]
    assert second["state_history"] == [binding]
    assert second["previous_state"]["sha256"] == sha256_file(second_backup)


def test_worker_restart_rejects_invalid_state_without_writes(tmp_path):
    path = tmp_path / "worker-state.json"
    original = b'{"schema":"wrong","batches":{}}\n'
    path.write_bytes(original)
    with pytest.raises(ValueError, match="refusing startup"):
        initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]

    path.write_text(json.dumps({"schema": "krino.v3.persistent_admission_worker/v1",
                                "batches": {}, "historical_errors": {}}))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="refusing startup"):
        initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_worker_main_rejects_active_zero_before_state_mutation(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    root.mkdir()
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "discover_known_seed_manifests",
                        lambda *args: (_ for _ in ()).throw(ValueError("explicit zero")))
    monkeypatch.setattr(worker, "initialize_worker_state",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("state must not change before decision validation")))
    with pytest.raises(ValueError, match="explicit zero"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), "--batch", "hs1=plan",
            "--previous", "hs1=previous", "--verify-script", "verify.py",
            "--admission-script", "admission.py", "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []


def test_worker_fresh_state_has_no_backup(tmp_path):
    path = tmp_path / "worker-state.json"
    state, backup = initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert backup is None and state["batches"] == {} and state["pid"] == 4242
    assert json.loads(path.read_text()) == state


def test_dedup_chain_is_idempotent_and_verifies_hashes(tmp_path):
    root = tmp_path
    previous = "scale-r6"
    batch = "scale-r7"
    previous_corpus = root / corpus_dir_name(previous)
    previous_corpus.mkdir()
    (previous_corpus / "corpus-a.jsonl").write_text("a\n")
    digest = sha256_file(previous_corpus / "corpus-a.jsonl")
    (root / f"wave3-{previous}-dedup-hashes.json").write_text(json.dumps({"corpus-a.jsonl": digest}))
    previous_rows = root / f"wave3-{previous}-merged" / "rows.jsonl"
    previous_rows.parent.mkdir()
    previous_rows.write_text("row\n")
    rows_hash = sha256_file(previous_rows)
    dedup_path, corpus_dir, dedup = ensure_dedup_chain(root, batch, previous, previous_rows, rows_hash)
    assert dedup["corpus-a.jsonl"] == digest
    assert dedup[f"wave3-{previous}-rows.jsonl"] == sha256_file(previous_rows)
    assert (corpus_dir / "corpus-a.jsonl").is_symlink()
    first = dedup_path.read_bytes()
    again_path, again_dir, again = ensure_dedup_chain(root, batch, previous, previous_rows, rows_hash)
    assert again_path == dedup_path
    assert again_dir == corpus_dir
    assert again == dedup
    assert dedup_path.read_bytes() == first


def test_merge_verification_reuses_matching_existing_report(tmp_path):
    root = tmp_path
    merged = root / "merged"
    merged.mkdir()
    (merged / "prompts.jsonl").write_text("p\n")
    (merged / "calls.jsonl").write_text("c\n")
    evidence = {
        "prompts_sha256": sha256_file(merged / "prompts.jsonl"),
        "ledger_sha256": sha256_file(merged / "calls.jsonl"),
    }
    (merged / "generation_admission_evidence.json").write_text(json.dumps(evidence))
    path = merge_verification(root, "hs1", merged)
    first = path.read_bytes()
    assert merge_verification(root, "hs1", merged) == path
    assert path.read_bytes() == first


def test_active_stage_processes_includes_seed_admission(monkeypatch):
    seed = "123 python3 /tmp/seed_scenario_admission.py --verify-existing"
    finalize = "456 python3 -m data.v3.gen_stage finalize"
    output = "\n".join((seed, finalize, "789 python3 /tmp/persistent_admission_worker.py", "ps -eo pid,args"))
    monkeypatch.setattr("data.v3.persistent_admission_worker.subprocess.run", lambda *args, **kwargs: argparse.Namespace(stdout=output))
    assert active_stage_processes() == [seed, finalize]


def test_strict_completion_rejects_truthy_and_missing_markers():
    assert strict_complete({"complete": True}) is True
    assert strict_complete({"complete": "true"}) is False
    assert strict_complete({"complete": 1}) is False
    assert strict_complete({}) is False


def test_admission_report_requires_current_hash_bindings(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    for name in ("rows.jsonl", "manifest.json", "prompts.jsonl", "calls.jsonl"):
        (merged / name).write_text(name)
    final = tmp_path / "final.json"
    artifacts = {
        "prompts.jsonl": sha256_file(merged / "prompts.jsonl"),
        "calls.jsonl": sha256_file(merged / "calls.jsonl"),
        "generation_admission_evidence.json": "missing",
        "rows.jsonl": sha256_file(merged / "rows.jsonl"),
        "rejected.jsonl": "missing",
        "manifest.json": sha256_file(merged / "manifest.json"),
    }
    (merged / "generation_admission_evidence.json").write_text("evidence")
    (merged / "rejected.jsonl").write_text("rejected")
    artifacts["generation_admission_evidence.json"] = sha256_file(merged / "generation_admission_evidence.json")
    artifacts["rejected.jsonl"] = sha256_file(merged / "rejected.jsonl")
    final.write_text(json.dumps({"verification": "PASS", "artifact_sha256": artifacts}))
    report = tmp_path / "admission.json"
    report.write_text(json.dumps({
        "verification": "PASS",
        "batch_id": "wave3-hs1",
        "registry_accepted": 1,
        "independent_exact_gold": 1,
        "inputs": {
            "source_rows_sha256": sha256_file(merged / "rows.jsonl"),
            "source_manifest_sha256": sha256_file(merged / "manifest.json"),
            "source_prompts_sha256": sha256_file(merged / "prompts.jsonl"),
            "source_ledger_sha256": sha256_file(merged / "calls.jsonl"),
            "final_verification_sha256": sha256_file(final),
        },
    }))
    validate_admission_report(report, "hs1", merged, final)
    (merged / "rows.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="binding mismatch|artifact mismatch"):
        validate_admission_report(report, "hs1", merged, final)


def _complete_seed(root, batch):
    batch_dir = root / batch
    batch_dir.mkdir(parents=True)
    (batch_dir / "COMPLETE.json").write_text(json.dumps({"complete": True}))
    (batch_dir / "prompts.jsonl").write_text("{}\n")
    (batch_dir / "generations.jsonl").write_text("{}\n")
    return batch_dir


def _decision(root, batch, status, accepted):
    directory = "admitted" if status == "PASS" else status.lower()
    out = root / f"{batch}-{directory}"
    out.mkdir()
    (out / "admission-verification.json").write_text(json.dumps({
        "batch_id": batch,
        "verification": status,
        "registry_accepted": accepted,
        "independent_exact_gold": accepted,
    }))
    return out


def test_root_reservoir_decision_prevents_readmission(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    source = tmp_path / "source"
    batch_dir = _complete_seed(source, "C007")
    admitted = _decision(output, "C007", "PASS", 90)
    _decision(output, "C007", "RESERVOIR", 0)

    assert discover_seed_batches([source], {}, output_root=output) == []
    args = argparse.Namespace(
        root=output,
        seed_admission_script=tmp_path / "unused.py",
        seed_recipe=tmp_path / "recipe",
        seed_protected_dir=tmp_path / "refs",
        seed_protected_manifest=tmp_path / "manifest",
        seed_protected_hashes=tmp_path / "hashes",
    )
    result = process_seed_batch(args, "C007", batch_dir, [])
    assert result["status"] == "reservoir_skipped"
    assert result["registry_accepted"] == 0
    assert json.loads((admitted / "admission-verification.json").read_text())["registry_accepted"] == 90


def test_discovery_returns_existing_batch_for_reverification(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    source = tmp_path / "source"
    batch_dir = _complete_seed(source, "C008")
    _decision(output, "C008", "PASS", 120)
    assert discover_seed_batches([source], {}, output_root=output) == [("C008", batch_dir)]


def test_existing_admission_is_reverified_before_reuse(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    source = tmp_path / "source"
    batch_dir = _complete_seed(source, "C008")
    _decision(output, "C008", "PASS", 120)
    calls = []
    monkeypatch.setattr("data.v3.persistent_admission_worker.run_command", lambda command, **kwargs: calls.append(command))
    args = argparse.Namespace(
        root=output,
        repo=tmp_path / "repo",
        seed_admission_script=tmp_path / "admission.py",
        seed_recipe=tmp_path / "recipe",
        seed_protected_dir=tmp_path / "refs",
        seed_protected_manifest=tmp_path / "manifest",
        seed_protected_hashes=tmp_path / "hashes",
    )
    result = process_seed_batch(args, "C008", batch_dir, [])
    assert result["status"] == "already_admitted"
    assert len(calls) == 1
    assert calls[0][-1] == "--verify-existing"


def test_new_admission_is_binding_checked_before_return(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    source = tmp_path / "source"
    batch_dir = _complete_seed(source, "C008")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if "--verify-existing" not in command:
            out = output / "C008-admitted"
            out.mkdir()
            (out / "admission-verification.json").write_text(json.dumps({
                "batch_id": "C008",
                "verification": "PASS",
                "registry_accepted": 120,
                "independent_exact_gold": 120,
            }))

    monkeypatch.setattr("data.v3.persistent_admission_worker.run_command", fake_run)
    args = argparse.Namespace(
        root=output,
        repo=tmp_path / "repo",
        seed_admission_script=tmp_path / "admission.py",
        seed_recipe=tmp_path / "recipe",
        seed_protected_dir=tmp_path / "refs",
        seed_protected_manifest=tmp_path / "manifest",
        seed_protected_hashes=tmp_path / "hashes",
    )
    result = process_seed_batch(args, "C008", batch_dir, [])
    assert result["status"] == "admitted"
    assert len(calls) == 2
    assert "--verify-existing" not in calls[0]
    assert calls[1][-1] == "--verify-existing"


def test_known_manifests_exclude_reservoir_superseded_and_salvage(tmp_path):
    for batch, status, accepted in (("C006", "PASS", 120), ("C007", "PASS", 90), ("C008", "PASS", 120)):
        out = _decision(tmp_path, batch, status, accepted)
        (out / "m3-split.json").write_text("{}\n")
    _decision(tmp_path, "C007", "RESERVOIR", 0)
    superseded = tmp_path / "C007-admitted.superseded-audit"
    superseded.mkdir()
    (superseded / "m3-split.json").write_text("{}\n")
    (superseded / "admission-verification.json").write_text(json.dumps({"batch_id": "C007", "verification": "SUPERSEDED"}))
    salvage = _decision(tmp_path, "V2-SALVAGE-S003", "PASS", 300)
    (salvage / "m3-split.json").write_text("{}\n")

    known = discover_known_seed_manifests(tmp_path)
    assert [path.parent.name for path in known] == ["C006-admitted", "C008-admitted"]


def test_invalid_reservoir_decision_fails_closed(tmp_path):
    reservoir = _decision(tmp_path, "C007", "RESERVOIR", 90)
    admitted = _decision(tmp_path, "C007", "PASS", 90)
    (admitted / "m3-split.json").write_text("{}\n")
    with pytest.raises(ValueError, match="invalid reservoir decision"):
        discover_known_seed_manifests(tmp_path)
    assert reservoir.is_dir()


def test_active_stage_processes_ignores_pytest_export_and_shell_text(monkeypatch):
    output = "\n".join((
        "101 python3 -m pytest -q tests/test_v3_seed_scenario_admission.py",
        "102 python3 /tmp/pytest tests/test_v3_seed_scenario_admission.py",
        "103 python3 /tmp/snapshot_export.py",
        "104 bash -c 'python3 /tmp/seed_scenario_admission.py --verify-existing'",
        "105 python3 -c 'print(\"seed_scenario_admission.py\")'",
        "106 python3 /tmp/seed_scenario_admission.py --verify-existing",
        "107 python3 -m data.v3.gen_stage finalize",
        "108 python3 /tmp/persistent_admission_worker.py",
        "109 ps -eo pid,args",
    ))
    monkeypatch.setattr(
        "data.v3.persistent_admission_worker.subprocess.run",
        lambda *args, **kwargs: argparse.Namespace(stdout=output),
    )
    assert active_stage_processes() == [
        "106 python3 /tmp/seed_scenario_admission.py --verify-existing",
        "107 python3 -m data.v3.gen_stage finalize",
    ]
