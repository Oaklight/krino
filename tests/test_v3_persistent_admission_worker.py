import argparse
import hashlib
import json
from pathlib import Path

import pytest

from data.v3 import registry as REG
from data.v3 import persistent_admission_worker as worker
from data.v3.persistent_admission_worker import (
    active_stage_processes,
    corpus_dir_name,
    discover_known_seed_manifests,
    discover_seed_batches,
    ensure_dedup_chain,
    initialize_worker_state,
    merge_verification,
    validate_startup_decisions,
    process_seed_batch,
    sha256_file,
    strict_complete,
    validate_admission_report,
    _stage_process_kind,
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
    monkeypatch.setattr(worker, "_discover_known_seed_manifests",
                        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("explicit zero")))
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


def test_worker_restart_rejects_null_and_corrupt_backup_without_writes(tmp_path):
    path = tmp_path / "worker-state.json"
    path.write_bytes(b"null\n")
    with pytest.raises(ValueError, match="refusing startup"):
        initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert path.read_bytes() == b"null\n"
    assert list(tmp_path.iterdir()) == [path]

    path.unlink()
    state, backup = initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    # Create a valid prior generation, then corrupt its referenced backup.
    first, first_backup = initialize_worker_state(path, pid=4242, started="2026-12-26T12:00:00Z")
    assert first_backup is not None
    second, second_backup = initialize_worker_state(path, pid=4243, started="2026-12-26T12:01:00Z")
    assert second_backup is not None
    second_backup.write_bytes(b"corrupted")
    before = path.read_bytes()
    files_before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="backup binding is invalid"):
        initialize_worker_state(path, pid=4244, started="2026-12-26T12:02:00Z")
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == files_before


def _startup_args(root, batches=()):
    return argparse.Namespace(
        root=root, repo=root / "repo", reconciliation=None, reconciliation_sha256=None,
        checkpoint=None, seed_root=[], seed_namespace_prefix=[],
        seed_admission_script=None, seed_recipe=None,
        seed_protected_dir=None, seed_protected_manifest=None, seed_protected_hashes=None,
    )


def test_startup_prevalidation_rejects_generic_registry_zero(tmp_path):
    root = tmp_path / "root"
    report_dir = root / "wave3-hs1-registry-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "m3-split.json").write_text("{}\n")
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "wave3-hs1", "verification": "PASS",
        "registry_accepted": 0, "independent_exact_gold": 0,
    }))
    with pytest.raises(ValueError, match="explicit zero"):
        validate_startup_decisions(_startup_args(root), [("hs1", tmp_path / "missing-plan")])


def test_startup_prevalidation_rejects_seed_zero_without_manifest(tmp_path):
    root = tmp_path / "root"
    source = tmp_path / "source/C015"
    source.mkdir(parents=True)
    (source / "COMPLETE.json").write_text(json.dumps({"complete": True}))
    (source / "prompts.jsonl").write_text("{}\n")
    (source / "generations.jsonl").write_text("{}\n")
    report_dir = root / "C015-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C015", "verification": "PASS",
        "registry_accepted": 0, "independent_exact_gold": 0,
    }))
    args = _startup_args(root)
    args.seed_root = [tmp_path / "source"]
    with pytest.raises(ValueError, match="explicit zero"):
        validate_startup_decisions(args, [])


def test_startup_rejects_unconfigured_generic_zero_without_writes(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    report_dir = root / "wave3-old-registry-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "m3-split.json").write_text("{}\n")
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "wave3-old", "verification": "PASS",
        "registry_accepted": 0, "independent_exact_gold": 0,
    }))
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    with pytest.raises(ValueError, match="explicit zero"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), "--batch", "new=plan",
            "--previous", "new=previous", "--verify-script", "verify.py",
            "--admission-script", "admission.py", "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()


def test_startup_rejects_corrupt_seed_binding_before_full_verification(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker
    from data.v3 import seed_scenario_admission as seed

    root = tmp_path / "root"
    source = tmp_path / "source/C015"
    source.mkdir(parents=True)
    for name in ("COMPLETE.json", "prompts.jsonl", "generations.jsonl"):
        (source / name).write_text("{}\n" if name != "COMPLETE.json" else json.dumps({"complete": True}))
    report_dir = root / "C015-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C015", "verification": "PASS",
        "registry_accepted": 1, "independent_exact_gold": 1,
    }))
    for name in ("admission.py", "recipe.json", "protected.json", "hashes.txt"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "refs").mkdir()
    args = _startup_args(root)
    args.seed_root = [tmp_path / "source"]
    args.seed_admission_script = tmp_path / "admission.py"
    args.seed_recipe = tmp_path / "recipe.json"
    args.seed_protected_dir = tmp_path / "refs"
    args.seed_protected_manifest = tmp_path / "protected.json"
    args.seed_protected_hashes = tmp_path / "hashes.txt"

    def incomplete_verification(*verify_args, **kwargs):
        raise FileNotFoundError("seeds.jsonl")

    monkeypatch.setattr(worker, "verify_existing_admission", incomplete_verification)
    with pytest.raises(FileNotFoundError, match="seeds.jsonl"):
        worker.validate_startup_decisions(args, [])
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()

    # The real verifier must also reject this incomplete artifact set, proving
    # the test double exercised the same required prevalidation path.
    monkeypatch.undo()
    with pytest.raises((FileNotFoundError, ValueError)):
        seed.verify_existing_admission(
            report_dir / "admission-verification.json", source, report_dir, "C015",
            tmp_path / "recipe.json")


def test_startup_rejects_unconfigured_generic_zero_in_discovery(tmp_path):
    root = tmp_path / "root"
    report_dir = root / "wave3-old-registry-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "m3-split.json").write_text("{}\n")
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "wave3-old", "verification": "PASS",
        "registry_accepted": 0, "independent_exact_gold": 0,
    }))
    with pytest.raises(ValueError, match="explicit zero"):
        validate_startup_decisions(_startup_args(root), [("new", tmp_path / "plan")])


@pytest.mark.parametrize("accepted", [0, 1])
def test_startup_rejects_orphaned_seed_report_without_writes(tmp_path, monkeypatch, accepted):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    report_dir = root / "C016-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C016", "verification": "PASS",
        "registry_accepted": accepted, "independent_exact_gold": accepted,
    }))
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    monkeypatch.setattr(worker, "process_batch",
                        lambda *args: {"batch": "new", "status": "already_admitted"})
    for name in ("admission.py", "recipe.json", "protected.json", "hashes.txt"):
        (tmp_path / name).write_text("fixture")
    (tmp_path / "refs").mkdir()
    with pytest.raises(ValueError, match="explicit zero|canonical source directories"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), "--batch", "new=plan",
            "--previous", "new=previous", "--verify-script", "verify.py",
            "--admission-script", "admission.py", "--seed-admission-script", str(tmp_path / "admission.py"),
            "--seed-recipe", str(tmp_path / "recipe.json"),
            "--seed-protected-dir", str(tmp_path / "refs"),
            "--seed-protected-manifest", str(tmp_path / "protected.json"),
            "--seed-protected-hashes", str(tmp_path / "hashes.txt"),
            "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()


@pytest.mark.parametrize("accepted", [0, 1])
def test_reservoir_cannot_hide_mismatched_seed_report_identity(tmp_path, monkeypatch, accepted):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    admitted = root / "C016-admitted"
    reservoir = root / "C017-reservoir"
    admitted.mkdir(parents=True)
    reservoir.mkdir()
    (admitted / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C017", "verification": "PASS",
        "registry_accepted": accepted, "independent_exact_gold": accepted,
    }))
    (reservoir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C017", "verification": "RESERVOIR", "registry_accepted": 0,
    }))
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    with pytest.raises(ValueError, match="directory identity mismatch"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), "--batch", "new=plan",
            "--previous", "new=previous", "--verify-script", "verify.py",
            "--admission-script", "admission.py", "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()


def test_mismatched_reservoir_directory_identity_fails_closed(tmp_path):
    root = tmp_path / "root"
    reservoir = root / "C016-reservoir"
    reservoir.mkdir(parents=True)
    (reservoir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C017", "verification": "RESERVOIR", "registry_accepted": 0,
    }))
    with pytest.raises(ValueError, match="directory identity mismatch"):
        validate_startup_decisions(_startup_args(root), [])


@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_batch_names_reject_before_any_validation_or_state_write(tmp_path, monkeypatch, reverse):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    root.mkdir()
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    for name, commit in (("plan1", "commit-one"), ("plan2", "commit-two")):
        plan = tmp_path / name
        plan.mkdir()
        (plan / "plan.json").write_text(json.dumps({"source_commit": commit}))
    pairs = [("current", tmp_path / "plan1"), ("current", tmp_path / "plan2")]
    if reverse:
        pairs.reverse()
    arguments = ["--root", str(root), "--repo", str(tmp_path)]
    for name, plan in pairs:
        arguments += ["--batch", f"{name}={plan}"]
    arguments += [
        "--previous", "current=previous", "--verify-script", "verify.py",
        "--admission-script", "admission.py", "--state", str(state_path), "--once",
    ]
    monkeypatch.setattr(worker, "validate_startup_decisions",
                        lambda *args: (_ for _ in ()).throw(
                            AssertionError("duplicates must be rejected before decision validation")))
    monkeypatch.setattr(worker, "initialize_worker_state",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("duplicates must be rejected before state initialization")))
    with pytest.raises(SystemExit, match="duplicate --batch names are forbidden"):
        worker.main(arguments)
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()


def test_duplicate_or_unconfigured_previous_rejects_before_state_write(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    root.mkdir()
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    base = ["--root", str(root), "--repo", str(tmp_path), "--batch", "current=plan",
            "--verify-script", "verify.py", "--admission-script", "admission.py",
            "--state", str(state_path), "--once"]
    for previous in (["--previous", "current=p1", "--previous", "current=p2"],
                     ["--previous", "other=p1"]):
        with pytest.raises(SystemExit, match="duplicate --previous|not a configured"):
            worker.main(base + previous)
        assert state_path.read_bytes() == original
        assert list(root.glob("*.pre-restart-*.json")) == []


def test_missing_or_invalid_predecessor_rejects_before_validation_or_state_write(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    state_path = tmp_path / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    base = ["--root", str(root), "--repo", str(tmp_path),
            "--verify-script", "verify.py", "--admission-script", "admission.py",
            "--state", str(state_path), "--once"]
    cases = [
        (["--batch", "current=plan"], "no predecessor configured"),
        (["--batch", "current=plan", "--previous", "current=current"], "own predecessor"),
        (["--batch", "first=plan1", "--batch", "second=plan2"], "no predecessor configured for first"),
    ]
    monkeypatch.setattr(worker, "validate_startup_decisions",
                        lambda *args: (_ for _ in ()).throw(
                            AssertionError("invalid graph must reject before decision validation")))
    monkeypatch.setattr(worker, "initialize_worker_state",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("invalid graph must reject before state initialization")))
    for arguments, message in cases:
        with pytest.raises(SystemExit, match=message):
            worker.main(base + arguments)
        assert state_path.read_bytes() == original
        assert not root.exists()
        assert list(tmp_path.glob("*.pre-restart-*.json")) == []


@pytest.mark.parametrize("arguments", [
    ["--batch", "a=pa", "--batch", "b=pb", "--previous", "a=b", "--previous", "b=a"],
    ["--batch", "a=pa", "--batch", "b=pb", "--batch", "c=pc",
     "--previous", "a=external", "--previous", "b=c", "--previous", "c=b"],
])
def test_predecessor_cycles_reject_before_validation_or_filesystem_writes(tmp_path, monkeypatch, arguments):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    state_path = tmp_path / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "validate_startup_decisions",
                        lambda *args: (_ for _ in ()).throw(
                            AssertionError("cycle must reject before decision validation")))
    monkeypatch.setattr(worker, "initialize_worker_state",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("cycle must reject before state initialization")))
    with pytest.raises(SystemExit, match="predecessor cycle is forbidden"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), *arguments,
            "--verify-script", "verify.py", "--admission-script", "admission.py",
            "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert not root.exists()
    assert not list(tmp_path.glob("*.pre-restart-*.json"))


def test_acyclic_forward_predecessor_rejects_before_validation_or_writes(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    state_path = tmp_path / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "validate_startup_decisions",
                        lambda *args: (_ for _ in ()).throw(
                            AssertionError("forward reference must reject before validation")))
    monkeypatch.setattr(worker, "initialize_worker_state",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("forward reference must reject before state initialization")))
    with pytest.raises(SystemExit, match="must appear before"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path),
            "--batch", "a=pa", "--batch", "b=pb", "--batch", "c=pc",
            "--previous", "a=b", "--previous", "b=external", "--previous", "c=a",
            "--verify-script", "verify.py", "--admission-script", "admission.py",
            "--state", str(state_path), "--once",
        ])
    assert state_path.read_bytes() == original
    assert not root.exists()
    assert not list(tmp_path.glob("*.pre-restart-*.json"))


def test_valid_external_and_implicit_predecessors_pass_graph_validation(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    root = tmp_path / "root"
    state_path = tmp_path / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    monkeypatch.setattr(worker, "active_stage_processes", lambda: ["unexpected active stage"])
    base = ["--root", str(root), "--repo", str(tmp_path),
            "--verify-script", "verify.py", "--admission-script", "admission.py",
            "--state", str(state_path), "--once"]
    configurations = [
        ["--batch", "current=plan", "--previous", "current=external"],
        ["--batch", "first=plan1", "--batch", "second=plan2", "--previous", "first=external"],
    ]
    for arguments in configurations:
        with pytest.raises(RuntimeError, match="unexpected active stage"):
            worker.main(base + arguments)
        assert state_path.read_bytes() == original
        assert not list(tmp_path.glob("*.pre-restart-*.json"))


def test_orphaned_reservoir_retains_precedence_over_pass_zero(tmp_path):
    root = tmp_path / "root"
    admitted = root / "C007-admitted"
    reservoir = root / "C007-reservoir"
    admitted.mkdir(parents=True)
    reservoir.mkdir()
    (admitted / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C007", "verification": "PASS",
        "registry_accepted": 0, "independent_exact_gold": 0,
    }))
    (reservoir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C007", "verification": "RESERVOIR", "registry_accepted": 0,
    }))
    assert validate_startup_decisions(_startup_args(root), []) == []


def test_orphaned_invalid_reservoir_fails_closed(tmp_path):
    root = tmp_path / "root"
    reservoir = root / "C007-reservoir"
    reservoir.mkdir(parents=True)
    (reservoir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C007", "verification": "RESERVOIR", "registry_accepted": 1,
    }))
    with pytest.raises(ValueError, match="invalid reservoir decision"):
        validate_startup_decisions(_startup_args(root), [])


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


def test_stage_classifier_parses_module_commands_and_option_values():
    stage_commands = [
        ["python3", "-m", "data.v3.gen_stage", "finalize", "--dir", "relative"],
        ["/usr/bin/python3", "-m", "data.v3.gen_stage", "--dir", "/absolute/path", "finalize"],
        ["python3", "-m", "data.v3.gen_stage", "--dir=/tmp/finalize", "finalize"],
        ["python3", "-m", "data.generator_bakeoff.scale_cli", "merge", "--dirs", "a", "--out", "merge"],
        ["python3", "-m", "data.v3.seeds.run", "build", "--out", "relative", "--namespace", "generate"],
        ["python3", "-m", "data.v3.seeds.run", "generate", "--dir", "/absolute", "--models", "build"],
    ]
    for arguments in stage_commands:
        assert _stage_process_kind(arguments) == "stage", arguments

    ignored = [
        ["python3", "-m", "data.v3.gen_stage", "--dir", "finalize"],
        ["python3", "-m", "data.v3.gen_stage", "--topup", "finalize"],
        ["python3", "-m", "data.v3.gen_stage", "build", "--dir", "finalize"],
        ["python3", "-m", "data.v3.gen_stage", "unknown", "--dir", "finalize"],
        ["python3", "-m", "data.v3.gen_stage", "finalize", "unexpected"],
        ["python3", "-m", "data.generator_bakeoff.scale_cli", "--out", "merge", "merge"],
        ["python3", "-m", "data.v3.gen_stage_extra", "finalize"],
        ["python3", "-m", "data.v3.seeds.run", "--dir", "build"],
        ["python3", "-m", "data.v3.seeds.run", "status", "--dir", "build"],
        ["python3", "-m", "pytest", "data.v3.gen_stage", "finalize"],
        ["bash", "-c", "python3 -m data.v3.gen_stage --dir X finalize"],
        ["pythonic", "-m", "data.v3.gen_stage", "finalize"],
    ]
    for arguments in ignored:
        assert _stage_process_kind(arguments) is None, arguments


def test_stage_classifier_accepts_relative_and_absolute_stage_scripts():
    assert _stage_process_kind(["python3", "scripts/seed_scenario_admission.py", "--verify-existing"]) == "stage"
    assert _stage_process_kind(["/usr/bin/python3", "/absolute/pipeline_verify.py"]) == "stage"
    assert _stage_process_kind(["python3", "/tmp/not_seed_scenario_admission.py"]) is None


def test_strict_completion_rejects_truthy_and_missing_markers():
    assert strict_complete({"complete": True}) is True
    assert strict_complete({"complete": "true"}) is False
    assert strict_complete({"complete": 1}) is False
    assert strict_complete({}) is False


def test_admission_report_requires_current_hash_bindings(tmp_path):
    _, report, merged, final, _ = _generic_admission_fixture(tmp_path)
    validate_admission_report(report, "hs1", merged, final)
    (merged / "rows.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="binding mismatch|artifact mismatch|rows hash"):
        validate_admission_report(report, "hs1", merged, final)


def _generic_admission_fixture(tmp_path, *, registry_state="accepted", report_exact=1):
    root = tmp_path / "root"
    merged = root / "wave3-hs1-merged"
    admitted = root / "wave3-hs1-registry-admitted"
    merged.mkdir(parents=True)
    admitted.mkdir()
    for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json", "rejected.jsonl"):
        (merged / name).write_text(name + "\n")
    (merged / "rows.jsonl").write_text(json.dumps({"id": "row-1"}) + "\n")
    source_manifest = {
        "selected": 1,
        "rows_sha256": sha256_file(merged / "rows.jsonl"),
    }
    (merged / "manifest.json").write_text(json.dumps(source_manifest))
    registry_row = {
        "row_id": "row-1", "source_id": "seed:fixture", "task_type": "choice",
        "content_sha256": hashlib.sha256(b"row-1").hexdigest(), "cluster_id": "cluster-1",
        "state": registry_state, "tags": [],
    }
    if registry_state == "accepted":
        registry_row["split"] = "train"
    registry = REG.seal({
        "schema_version": 1, "kind": "v3_batch_manifest", "batch_id": "wave3-hs1",
        "recipe_sha256": "0" * 64, "catalog_sha256": "0" * 64,
        "parent_sha256": None, "changes": [],
        "screening": {"exact_dedup": True, "protected_hash_count": 1, "unprotected": False},
        "rows": [registry_row],
    })
    registry_path = admitted / "m3-split.json"
    registry_path.write_text(json.dumps(registry, indent=1, sort_keys=True) + "\n")
    artifact_names = (
        "prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json",
        "rows.jsonl", "rejected.jsonl", "manifest.json",
    )
    final = root / "wave3-hs1-final-verification.json"
    final.write_text(json.dumps({
        "verification": "PASS",
        "artifact_sha256": {name: sha256_file(merged / name) for name in artifact_names},
    }))
    accepted = registry_state == "accepted"
    report = {
        "verification": "PASS", "batch_id": "wave3-hs1",
        "registry_accepted": 1, "independent_exact_gold": report_exact,
        "accepted_by_type": {"choice": 1} if accepted else {},
        "accepted_by_split": {"train": 1} if accepted else {},
        "final_manifest_sha256": registry["manifest_sha256"],
        "final_manifest_file_sha256": sha256_file(registry_path),
        "inputs": {
            "source_rows_sha256": sha256_file(merged / "rows.jsonl"),
            "source_manifest_sha256": sha256_file(merged / "manifest.json"),
            "source_prompts_sha256": sha256_file(merged / "prompts.jsonl"),
            "source_ledger_sha256": sha256_file(merged / "calls.jsonl"),
            "final_verification_sha256": sha256_file(final),
        },
    }
    report_path = admitted / "admission-verification.json"
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return root, report_path, merged, final, registry_path


def _generic_checkpoint(root, report_path, registry_path):
    report = json.loads(report_path.read_text())
    registry = json.loads(registry_path.read_text())
    accepted = [row for row in registry["rows"] if row["state"] == "accepted"]
    checkpoint = root / "checkpoint.json"
    checkpoint.write_text(json.dumps({"generic_batches": [{
        "batch": "wave3-hs1", "directory": report_path.parent.name,
        "report_file_sha256": sha256_file(report_path),
        "accepted": len(accepted),
        "by_task": report["accepted_by_type"], "by_split": report["accepted_by_split"],
        "manifest_file_sha256": sha256_file(registry_path),
        "manifest_sha256": registry["manifest_sha256"],
    }]}))
    return checkpoint


def test_generic_admission_rejects_actual_zero_despite_positive_report(tmp_path):
    _, report_path, merged, final, _ = _generic_admission_fixture(tmp_path, registry_state="candidate")
    with pytest.raises(ValueError, match="zero accepted|registry_accepted"):
        validate_admission_report(report_path, "hs1", merged, final)


def test_generic_reconciliation_rejects_conflicting_present_exact_gold(tmp_path):
    root, report_path, merged, final, registry_path = _generic_admission_fixture(tmp_path, report_exact=99)
    checkpoint = _generic_checkpoint(root, report_path, registry_path)
    with pytest.raises(ValueError, match="independent_exact_gold"):
        worker._generic_reconciliation(
            report_path, "hs1", merged, final, checkpoint, sha256_file(report_path),
        )


def test_worker_adds_new_generic_registry_not_source_manifest_to_known(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    source_manifest = root / "wave3-hs1-merged" / "manifest.json"
    source_manifest.parent.mkdir()
    source_manifest.write_text("{}\n")
    registry = root / "wave3-hs1-registry-admitted" / "m3-split.json"
    registry.parent.mkdir()
    registry.write_text("{}\n")
    captured = []

    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    monkeypatch.setattr(worker, "validate_startup_decisions", lambda *args: [])
    monkeypatch.setattr(worker, "process_batch", lambda *args: {
        "batch": "hs1", "status": "admitted", "manifest": str(source_manifest),
        "admission": str(registry.parent / "admission-verification.json"),
    })
    monkeypatch.setattr(worker, "discover_seed_batches", lambda *args, **kwargs: [("C001", tmp_path / "source")])

    def capture_seed(args, batch, batch_dir, known):
        captured.extend(known)
        return {"batch": batch, "status": "reservoir_skipped", "report": str(root / "C001-reservoir/report.json")}

    monkeypatch.setattr(worker, "process_seed_batch", capture_seed)
    assert worker.main([
        "--root", str(root), "--repo", str(tmp_path), "--batch", "hs1=plan",
        "--previous", "hs1=external", "--verify-script", "verify.py",
        "--admission-script", "admission.py", "--once",
    ]) == 0
    assert captured == [registry.resolve()]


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



def test_generic_healthy_report_does_not_inherit_other_report_reconciliation(tmp_path):
    root, report_path, merged, final, registry_path = _generic_admission_fixture(tmp_path)
    checkpoint = _generic_checkpoint(root, report_path, registry_path)
    other = tmp_path / "other-report.json"
    other.write_text('{"batch_id":"wave3-other"}\n')

    # A sidecar for a different report is not applied to this healthy report.
    validated = validate_admission_report(
        report_path, "hs1", merged, final,
        reconciliation_path=checkpoint,
        reconciliation_sha256=sha256_file(other),
    )
    assert validated["registry_accepted"] == 1
    assert validated["independent_exact_gold"] == 1


def test_generic_incomplete_report_rejects_nonmatching_reconciliation(tmp_path):
    root, report_path, merged, final, registry_path = _generic_admission_fixture(tmp_path)
    report = json.loads(report_path.read_text())
    report.pop("independent_exact_gold")
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    checkpoint = _generic_checkpoint(root, report_path, registry_path)
    other = tmp_path / "other-report.json"
    other.write_text('{"batch_id":"wave3-other"}\n')

    with pytest.raises(ValueError, match="reconciliation hash does not match report"):
        validate_admission_report(
            report_path, "hs1", merged, final,
            reconciliation_path=checkpoint,
            reconciliation_sha256=sha256_file(other),
        )


def test_generic_reconciliation_rejects_boolean_present_counts(tmp_path):
    root, report_path, merged, final, registry_path = _generic_admission_fixture(tmp_path)
    report = json.loads(report_path.read_text())
    report["registry_accepted"] = True
    report["independent_exact_gold"] = True
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    checkpoint = _generic_checkpoint(root, report_path, registry_path)

    with pytest.raises(ValueError, match="explicit positive integer"):
        validate_admission_report(
            report_path, "hs1", merged, final,
            reconciliation_path=checkpoint,
            reconciliation_sha256=sha256_file(report_path),
        )


def test_generic_discovery_rejects_nonmatching_hash_for_incomplete_report(tmp_path):
    root, report_path, _, _, registry_path = _generic_admission_fixture(tmp_path)
    report = json.loads(report_path.read_text())
    report.pop("independent_exact_gold")
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    sidecar = tmp_path / "checkpoint.json"
    sidecar.write_text("{}\n")
    other = tmp_path / "other-report.json"
    other.write_text("{}\n")

    with pytest.raises(ValueError, match="reconciliation hash does not match report"):
        discover_known_seed_manifests(
            root, sidecar, sha256_file(other), sidecar,
        )


def test_seed_discovery_defers_absent_counts_only_for_full_startup(tmp_path):
    root = tmp_path / "root"
    report_dir = root / "C014-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "m3-split.json").write_text("{}\n")
    report_path = report_dir / "admission-verification.json"
    report_path.write_text(json.dumps({
        "batch_id": "C014", "verification": "PASS",
    }))
    sidecar = tmp_path / "checkpoint.json"
    sidecar.write_text("{}\n")
    report_hash = sha256_file(report_path)

    with pytest.raises(ValueError, match="registry_accepted requires positive proof"):
        discover_known_seed_manifests(root, sidecar, report_hash, sidecar)
    assert worker._discover_known_seed_manifests(
        root, sidecar, report_hash, sidecar, defer_missing_counts=True,
    ) == [(report_dir / "m3-split.json").resolve()]


def test_seed_discovery_scopes_hash_independently_for_each_report(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    first = _decision(root, "C001", "PASS", 1)
    second = _decision(root, "C002", "PASS", 1)
    for directory in (first, second):
        (directory / "m3-split.json").write_text("{}\n")
    sidecar = tmp_path / "checkpoint.json"
    sidecar.write_text("{}\n")
    other = tmp_path / "other-report.json"
    other.write_text("{}\n")

    # Neither healthy report may inherit the other report's hash.  In
    # particular, the first iteration must not overwrite the CLI arguments
    # used for the second iteration.
    assert discover_known_seed_manifests(
        root, sidecar, sha256_file(other), sidecar,
    ) == [(first / "m3-split.json").resolve(), (second / "m3-split.json").resolve()]


def test_reservoir_precedes_unrelated_reconciliation_hash(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    admitted = _decision(root, "C001", "PASS", 1)
    (admitted / "m3-split.json").write_text("{}\n")
    _decision(root, "C001", "RESERVOIR", 0)
    sidecar = tmp_path / "checkpoint.json"
    sidecar.write_text("{}\n")
    other = tmp_path / "other-report.json"
    other.write_text("{}\n")
    args = _startup_args(root)
    args.reconciliation = sidecar
    args.reconciliation_sha256 = sha256_file(other)
    args.checkpoint = sidecar

    reports, reservoirs = worker._root_seed_reports(args)
    assert reports == {}
    assert reservoirs == {"C001"}
    assert discover_known_seed_manifests(
        root, sidecar, args.reconciliation_sha256, sidecar,
    ) == []


def test_startup_rejects_unmatched_reconciliation_hash_before_state_writes(tmp_path, monkeypatch):
    root = tmp_path / "root"
    report_dir = root / "C014-admitted"
    report_dir.mkdir(parents=True)
    (report_dir / "admission-verification.json").write_text(json.dumps({
        "batch_id": "C014", "verification": "PASS",
        "registry_accepted": 120, "independent_exact_gold": 120,
    }))
    state_path = root / "worker-state.json"
    original = b'{"schema":"krino.v3.persistent_admission_worker/v1","batches":{}}\n'
    state_path.write_bytes(original)
    sidecar = tmp_path / "checkpoint.json"
    sidecar.write_text("{}")
    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    monkeypatch.setattr(
        worker, "initialize_worker_state",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("state initialization must not be reached")),
    )

    with pytest.raises(ValueError, match="does not match any active report"):
        worker.main([
            "--root", str(root), "--repo", str(tmp_path), "--batch", "new=plan",
            "--previous", "new=external", "--verify-script", "verify.py",
            "--admission-script", "admission.py", "--state", str(state_path), "--once",
            "--reconciliation", str(sidecar), "--reconciliation-sha256", "0" * 64,
        ])
    assert state_path.read_bytes() == original
    assert list(root.glob("*.pre-restart-*.json")) == []
    assert not (root / "logs").exists()
