import copy
import hashlib
import json
from pathlib import Path

import pytest

from data.v3.quarantine_runtime import (
    CANDIDATE_SCHEMA,
    QuarantineError,
    canonical_sha256,
    load_runtime_registry,
    migrate,
    pretty_bytes,
    pretty_sha256,
    sha256_file,
    verify_candidate_file,
)
from data.v3.registry import seal
from data.v3.recipe import sha256_json
from data.v3.seed_scenario_admission import SCHEMA as SEED_SCHEMA
from tests.test_seed_controller import _producer, _prompt_hash
from tests.test_v3_seed_scenario_admission import _prompt


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pretty_bytes(value))


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _document(value, schema):
    value = copy.deepcopy(value)
    value["schema"] = schema
    value["content_sha256"] = canonical_sha256({k: v for k, v in value.items() if k != "content_sha256"})
    return value


def _tree(root: Path):
    return {str(path.relative_to(root)): _sha(path) for path in sorted(root.rglob("*")) if path.is_file()}


def _zero_case(root: Path, batch="C015", complete=True):
    source_parent = root / "public_seeds" / "continuous"
    directory = source_parent / batch
    report_dir = root / "wave3_alcf" / f"{batch}-admitted"
    prompt = _prompt("choice")
    prompt["prompt_id"] = f"{batch}:choice:00000"
    _jsonl(directory / "prompts.jsonl", [prompt])
    _jsonl(directory / "seeds.jsonl", [{"seed_id": "s1"}])
    _jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt["prompt_id"], "attempt": 1, "status": "network", "answer": None,
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(), "exact_gold": False,
    }])
    _jsonl(directory / "rejections.jsonl", [])
    prompt_hash = _prompt_hash([prompt["prompt_id"]])
    _write(directory / "build_report.json", {"round": batch, "namespace": batch, "prompt_ids_sha256": prompt_hash})
    _write(directory / "generation_report.json", {
        "prompt_total": 1, "attempted_prompts": 1, "exact_gold": 0,
        "pending_after_run": 0, "max_attempts": 1,
        "by_task": {"choice": {"n": 1, "exact": 0}},
        "by_source": {"fixture": {"n": 1, "exact": 0}},
    })
    files = {name: _sha(directory / name) for name in (
        "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json", "generation_report.json", "rejections.jsonl")}
    if complete:
        _write(directory / "COMPLETE.json", {
            "complete": True, "prompt_total": 1, "exact_gold": 0,
            "failed_prompts": 1, "failed_prompt_ids": [prompt["prompt_id"]], "files": files,
        })
        files["COMPLETE.json"] = _sha(directory / "COMPLETE.json")
    from data.v3.seed_scenario_admission import recompute_gold, to_typed_question
    from data.intake.normalize import norm_sha256
    typed = to_typed_question(prompt, recompute_gold(prompt)).to_dict()
    typed["id"] = prompt["prompt_id"]
    typed["task_type"] = prompt["task"]
    content_sha256 = norm_sha256(typed)
    manifest = seal({
        "schema_version": 1, "kind": "v3_batch_manifest", "batch_id": batch,
        "recipe_sha256": "0" * 64, "catalog_sha256": "0" * 64,
        "parent_sha256": None, "changes": [],
        "screening": {"exact_dedup": True, "protected_hash_count": 1, "unprotected": False},
        "rows": [{
            "row_id": prompt["prompt_id"], "source_id": "seed:fixture", "task_type": "choice",
            "content_sha256": content_sha256, "cluster_id": "c:1", "state": "rejected",
            "reason": "generation_or_gold_mismatch", "tags": [],
        }],
    })
    if complete:
        _write(report_dir / "m3-split.json", manifest)
    report = None
    if complete:
        report = {
            "schema": SEED_SCHEMA, "batch_id": batch, "verification": "PASS",
            "registry_accepted": 0, "independent_exact_gold": 0,
            "independent_failed": [prompt["prompt_id"]],
            "accepted_by_type": {}, "accepted_by_split": {},
            "final_manifest_sha256": manifest["manifest_sha256"],
            "final_manifest_file_sha256": _sha(report_dir / "m3-split.json"),
            "artifact_sha256": files,
        }
        local_manifest = {"batch_id": batch, "namespace": batch,
                          "prompt_ids_sha256": _prompt_hash([prompt["prompt_id"]]),
                          "artifacts_sha256": {name: _sha(directory / name) for name in (
                              "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
                              "generation_report.json", "rejections.jsonl", "COMPLETE.json")}}
        digest = sha256_json(local_manifest)
        local_manifest["manifest_sha256"] = digest
        local_manifest["content_sha256"] = digest
        _write(directory / "admission/manifest.json", local_manifest)
        report["admission_manifest_sha256"] = _sha(directory / "admission/manifest.json")
        report["admission_manifest_content_sha256"] = digest
        _write(report_dir / "admission-verification.json", report)
    return directory, report_dir, report


def _candidate(root: Path, complete=True, apply=False):
    batch = "C015"
    directory, report_dir, report = _zero_case(root, batch, complete)
    evidence = {
        "batch_dir": str(directory), "batch_artifacts_sha256": _tree(directory),
        "report_path": str(report_dir / "admission-verification.json") if complete else None,
        "report_sha256": _sha(report_dir / "admission-verification.json") if complete else None,
        "report_dir_artifacts_sha256": _tree(report_dir) if complete else {},
        "prompt_rows": 1, "generation_rows": 1,
        "latest_attempt_status_counts": {"network": 1},
        "producer_verifier_exact": 0, "admission_verifier_exact": 0, "independent_failed": 1,
    }
    producer_path = root / "public_seeds" / "continuous" / "producer-state.json"
    worker_path = root / "wave3_alcf" / "persistent-admission-worker-state.json"
    build_report = json.loads((directory / "build_report.json").read_text())
    producer_before_row = {
        "round": batch, "namespace": batch, "dir": str(directory), "status": "complete" if complete else "generating",
        "admitted": complete, "pid": None if complete else 1234, "exact_gold": 0,
        "prompt_ids_sha256": build_report["prompt_ids_sha256"], "by_task": {},
        "admission_report_path": str(report_dir / "admission-verification.json") if complete else None,
        "admission_verification_sha256": _sha(report_dir / "admission-verification.json") if complete else None,
        "registry_manifest_sha256": json.loads((report_dir / "m3-split.json").read_text())["manifest_sha256"] if complete else None,
        "admission_manifest_sha256": _sha(directory / "admission/manifest.json") if complete else None,
        "admission_manifest_content_sha256": json.loads((directory / "admission/manifest.json").read_text())["content_sha256"] if complete else None,
    }
    producer_after_row = copy.deepcopy(producer_before_row)
    producer_after_row.update(status="failed", terminal=True, admitted=False, quarantined=True, pid=None,
                              failure_category="zero_exact_generation",
                              invalidated_admission_fields=["admission_report_path"] if complete else [])
    worker_before = {"batch": batch, "status": "already_admitted" if complete else None,
                     "report": str(report_dir / "admission-verification.json") if complete else None}
    worker_after = {"batch": batch, "status": "quarantined", "report": worker_before["report"],
                    "registry_accepted": 0, "independent_exact_gold": 0, "by_task": {}}
    producer_before = {"next_seq": 16, "batches": [producer_before_row, {"round": "C014", "status": "complete", "dir": str(root / "public_seeds/continuous/C014")}]}
    producer_after = {"next_seq": 16, "batches": [producer_after_row, {"round": "C014", "status": "complete", "dir": str(root / "public_seeds/continuous/C014")}]}
    worker_before_state = {"schema": "krino.v3.persistent_admission_worker/v1", "pid": 99,
                           "last_error": "stale pytest", "batches": {batch: worker_before, "C014": {"status": "already_admitted"}}}
    worker_after_state = copy.deepcopy(worker_before_state)
    worker_after_state["batches"][batch] = worker_after
    worker_after_state["stale_runtime"] = {
        "pid": worker_before_state.get("pid"), "started": worker_before_state.get("started"),
        "last_error": worker_before_state.get("last_error"), "archived": True,
    }
    worker_after_state["pid"] = None
    worker_after_state.pop("last_error", None)
    candidate = {
        "status": "quarantined", "restoration_authorized": False,
        "production_restore_authorized": False, "apply_authorized": apply,
        "created": "2026-12-26T00:00:00Z", "batches": [{
            "batch_id": batch, "reason": "zero_exact_generation", "evidence": evidence,
            "producer_transition": {"before": producer_before_row, "after": producer_after_row},
            "worker_transition": {"before": worker_before, "after": worker_after},
        }],
        "producer_state": {"path": str(producer_path),
                           "lane_roots": {"continuous": str(root / "public_seeds/continuous"),
                                          "controller": str(root / "public_seeds/controller")},
                           "before_sha256": pretty_sha256(producer_before),
                           "before": producer_before, "after": producer_after,
                           "after_content_sha256": canonical_sha256(producer_after)},
        "worker_state": {"path": str(worker_path), "worker_root": str(root / "wave3_alcf"),
                         "before_sha256": pretty_sha256(worker_before_state),
                         "before": worker_before_state, "after": worker_after_state,
                         "after_content_sha256": canonical_sha256(worker_after_state)},
    }
    (root / "public_seeds/controller").mkdir(parents=True, exist_ok=True)
    candidate = _document(candidate, CANDIDATE_SCHEMA)
    _write(producer_path, producer_before)
    _write(worker_path, worker_before_state)
    candidate_path = root / "candidate.json"
    _write(candidate_path, candidate)
    approval = _document({
        "candidate_sha256": sha256_file(candidate_path), "migration_authorized": True,
        "runtime_quarantine_authorized": True, "production_restore_authorized": False,
        "code_heads": {"producer": "1" * 40, "worker": "2" * 40},
        "worker_root": str(root / "wave3_alcf"),
        "producer_lane_roots": {"continuous": str(root / "public_seeds/continuous"),
                                "controller": str(root / "public_seeds/controller")},
        "restoration_authorized": False,
    }, "krino.v3.restoration_approval/v1")
    approval_path = root / "approval.json"
    _write(approval_path, approval)
    return candidate_path, approval_path, producer_path, worker_path


def _migrate(root: Path, complete=True, apply=True):
    candidate, approval, producer, worker = _candidate(root, complete, apply)
    receipt, registry = migrate(
        candidate, approval, producer, worker, root / "receipt.json", root / "registry.json",
        expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
        expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
        code_heads={"producer": "1" * 40, "worker": "2" * 40}, worker_root=worker.parent,
        active_processes=lambda: [], created="2026-12-26T01:02:03Z")
    return candidate, approval, producer, worker, receipt, registry


def test_end_to_end_migration_and_runtime_classification(tmp_path):
    candidate, approval, producer_path, worker_path, receipt, registry = _migrate(tmp_path)
    original_report = (tmp_path / "wave3_alcf/C015-admitted/admission-verification.json").read_bytes()
    original_batch = _tree(tmp_path / "public_seeds/continuous/C015")
    view = load_runtime_registry(
        tmp_path / "registry.json", sha256_file(tmp_path / "registry.json"),
        producer_state=json.loads(producer_path.read_text()), worker_state=json.loads(worker_path.read_text()))
    assert view["batch_ids"] == {"C015"} and view["production_restore_authorized"] is False
    assert json.loads(producer_path.read_text())["batches"][0]["invalidated_admission"]["admission_report_path"]
    assert (tmp_path / "wave3_alcf/C015-admitted/admission-verification.json").read_bytes() == original_report
    assert _tree(tmp_path / "public_seeds/continuous/C015") == original_batch
    assert json.loads(worker_path.read_text())["pid"] is None
    assert json.loads(worker_path.read_text())["stale_runtime"]["last_error"] == "stale pytest"

    # Runtime state can evolve in unrelated batches without invalidating covered evidence.
    evolved = json.loads(producer_path.read_text())
    evolved["next_seq"] += 1
    evolved["batches"].append({"round": "C016", "status": "complete", "admitted": True, "dir": str(tmp_path / "public_seeds/continuous/C016")})
    view = load_runtime_registry(tmp_path / "registry.json", sha256_file(tmp_path / "registry.json"), producer_state=evolved)
    assert view["batch_ids"] == {"C015"}

    producer = _producer(tmp_path / "wave3_alcf", tmp_path / "public_seeds/continuous")
    producer.cfg["artifact_roots"] = [str(tmp_path / "public_seeds/continuous"), str(tmp_path / "public_seeds/controller")]
    producer.state_path = producer_path
    producer.quarantine_registry_path = tmp_path / "registry.json"
    producer.quarantine_registry_sha256 = sha256_file(tmp_path / "registry.json")
    producer._quarantine_view_for_state(evolved)
    assert producer._is_quarantined(evolved["batches"][0])
    assert producer.inflight(evolved) == {}
    seeds, prompts = producer.exclusion_paths(evolved)
    assert str(tmp_path / "public_seeds/continuous/C015/seeds.jsonl") in seeds
    assert str(tmp_path / "public_seeds/continuous/C015/prompts.jsonl") in prompts


def test_review_candidate_apply_false_is_never_migrated(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=False)
    before = (producer.read_bytes(), worker.read_bytes())
    with pytest.raises(QuarantineError, match="apply_authorized=false"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt", tmp_path / "registry",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)
    assert (producer.read_bytes(), worker.read_bytes()) == before
    assert not (tmp_path / "receipt").exists() and not (tmp_path / "registry").exists()


def test_active_process_or_changed_state_aborts_without_writes(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    with pytest.raises(QuarantineError, match="processes are active"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt", tmp_path / "registry",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: ["123 python producer.py"], worker_root=worker.parent)
    assert (producer.read_bytes(), worker.read_bytes()) == before
    worker.write_bytes(b"{}" + bytes([10]))
    with pytest.raises(QuarantineError, match="changed before migration|does not match"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt", tmp_path / "registry",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=before[0] and sha256_file(producer),
                expected_worker_state_sha256=sha256_file(worker), code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)


@pytest.mark.parametrize("mutation", ["artifact", "report_copy", "accepted_row", "positive_gold", "registry_hash", "receipt", "approval"])
def test_mutations_never_override_zero_or_bindings(tmp_path, mutation):
    candidate, approval, producer, worker, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    if mutation == "artifact":
        (batch_dir / "generations.jsonl").write_text("{}" + "\n")
    elif mutation == "report_copy":
        copied = tmp_path / "wave3_alcf/C015-admitted-copy"
        copied.mkdir()
        (copied / "admission-verification.json").write_bytes(report_path.read_bytes())
        data = json.loads(candidate.read_text())
        data["batches"][0]["evidence"]["report_path"] = str(copied / "admission-verification.json")
        data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
        candidate.write_bytes(pretty_bytes(data))
        with pytest.raises(QuarantineError, match="hash mismatch|substitution|samefile"):
            verify_candidate_file(candidate, sha256_file(candidate))
        return
    elif mutation == "accepted_row":
        manifest_path = report_path.parent / "m3-split.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["rows"][0]["state"] = "accepted"
        manifest.pop("manifest_sha256")
        manifest = seal(manifest)
        manifest_path.write_bytes(pretty_bytes(manifest))
    elif mutation == "positive_gold":
        prompt_path = batch_dir / "prompts.jsonl"
        prompt = json.loads(prompt_path.read_text())
        prompt["gold"]["value"] = "POST /b"
        prompt_path.write_text(json.dumps(prompt) + "\n")
    elif mutation == "registry_hash":
        data = json.loads(registry_path.read_text())
        data["receipt_sha256"] = "0" * 64
        data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
        registry_path.write_bytes(pretty_bytes(data))
    elif mutation == "receipt":
        data = json.loads(registry_path.read_text())
        data["receipt"]["candidate_sha256"] = "0" * 64
        data["receipt"]["content_sha256"] = canonical_sha256({k: v for k, v in data["receipt"].items() if k != "content_sha256"})
        data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
        registry_path.write_bytes(pretty_bytes(data))
    elif mutation == "approval":
        data = json.loads(registry_path.read_text())
        data["approval"]["production_restore_authorized"] = True
        data["approval"]["content_sha256"] = canonical_sha256({k: v for k, v in data["approval"].items() if k != "content_sha256"})
        data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
        registry_path.write_bytes(pretty_bytes(data))
    with pytest.raises((QuarantineError, ValueError, KeyError, OSError)):
        load_runtime_registry(registry_path, sha256_file(registry_path))


def test_missing_complete_c017_shape_can_be_quarantined_without_report(tmp_path):
    candidate, approval, producer, worker, receipt, registry = _migrate(tmp_path, complete=False)
    view = load_runtime_registry(tmp_path / "registry.json", sha256_file(tmp_path / "registry.json"))
    assert view["report_paths"]["C015"] is None
    assert not (tmp_path / "public_seeds/continuous/C015/COMPLETE.json").exists()


def test_backup_corruption_and_covered_state_change_fail_closed(tmp_path):
    *_, producer, worker, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    data = json.loads(registry_path.read_text())
    backup = Path(data["receipt"]["producer_state"]["backup_path"])
    backup.write_bytes(b"corrupt")
    with pytest.raises(QuarantineError, match="backup binding"):
        load_runtime_registry(registry_path, sha256_file(registry_path))


def test_worker_decision_and_discovery_use_pinned_history(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    view = load_runtime_registry(tmp_path / "registry.json", sha256_file(tmp_path / "registry.json"))
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    assert worker._seed_decision(tmp_path / "wave3_alcf", "C015", batch_dir, quarantine_view=view)[0] == "quarantined"
    assert worker.discover_known_seed_manifests(tmp_path / "wave3_alcf", quarantine_view=view) == []
    assert worker.discover_seed_batches(
        [tmp_path / "public_seeds/continuous"], {}, output_root=tmp_path / "wave3_alcf",
        quarantine_view=view) == []
    args = type("Args", (), {})()
    args.quarantine_view = view
    args.current_worker_state = json.loads(worker_state.read_text())
    args.root = tmp_path / "wave3_alcf"
    args.seed_admission_script = tmp_path / "unused"
    args.seed_recipe = tmp_path / "unused"
    args.seed_protected_dir = tmp_path / "unused"
    args.seed_protected_manifest = tmp_path / "unused"
    args.seed_protected_hashes = tmp_path / "unused"
    result = worker.process_seed_batch(args, "C015", batch_dir, [])
    assert result["status"] == "quarantined"
    assert result == view["worker_batches"]["C015"]
    assert report_path.is_file()


def test_worker_registry_startup_and_unrelated_write_do_not_nest_stage_lock(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    monkeypatch.setattr(worker, "active_stage_processes", lambda: [])
    monkeypatch.setattr(worker, "validate_startup_decisions", lambda *args: [])
    monkeypatch.setattr(worker, "discover_seed_batches", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        worker, "process_batch",
        lambda _args, batch, _plan, _previous: {
            "batch": batch, "status": "already_admitted",
            "report": str(tmp_path / "new-report.json"),
        },
    )

    assert worker.main([
        "--root", str(tmp_path / "wave3_alcf"), "--repo", str(tmp_path),
        "--batch", "new=plan", "--previous", "new=external",
        "--verify-script", "verify", "--admission-script", "admission",
        "--state", str(worker_state), "--quarantine-registry", str(registry_path),
        "--quarantine-registry-sha256", sha256_file(registry_path), "--once",
    ]) == 0
    state = json.loads(worker_state.read_text())
    assert state["batches"]["C015"]["status"] == "quarantined"
    assert state["batches"]["new"]["status"] == "already_admitted"


def test_worker_registry_rejects_changed_covered_state_before_root_write(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    state = json.loads(worker_state.read_text())
    state["batches"]["C015"]["status"] = "already_admitted"
    worker_state.write_bytes(pretty_bytes(state))
    with pytest.raises(QuarantineError, match="transition mismatch"):
        worker.main([
            "--root", str(tmp_path / "wave3_alcf"), "--repo", str(tmp_path),
            "--batch", "new=plan", "--previous", "new=external",
            "--verify-script", "verify", "--admission-script", "admission",
            "--state", str(worker_state), "--quarantine-registry", str(registry_path),
            "--quarantine-registry-sha256", sha256_file(registry_path), "--once",
        ])
    assert json.loads(worker_state.read_text())["batches"]["C015"]["status"] == "already_admitted"


def test_reports_cannot_be_reactivated_by_registry_rehash(tmp_path):
    *_, producer, worker, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    data = json.loads(registry_path.read_text())
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    report = json.loads(report_path.read_text())
    report["registry_accepted"] = 1
    report["independent_exact_gold"] = 1
    report_path.write_bytes(pretty_bytes(report))
    # Recomputing only the registry's outer content hash cannot make the changed
    # original report valid: candidate/report tree and zero evidence are rechecked.
    data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
    registry_path.write_bytes(pretty_bytes(data))
    with pytest.raises((QuarantineError, ValueError)):
        load_runtime_registry(registry_path, sha256_file(registry_path))


def test_migration_rolls_back_state_when_receipt_replace_fails(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    real_replace = __import__("os").replace
    calls = []

    def fail_receipt(source, destination):
        calls.append((str(source), str(destination)))
        if str(destination).endswith("receipt.json"):
            raise OSError("injected receipt replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", fail_receipt)
    with pytest.raises(OSError, match="injected receipt"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], created="2026-12-26T01:02:03Z", worker_root=worker.parent)
    assert (producer.read_bytes(), worker.read_bytes()) == before
    assert not (tmp_path / "receipt.json").exists()
    assert not (tmp_path / "registry.json").exists()
    backups = list(tmp_path.glob("**/*.pre-migration-*.json"))
    assert len(backups) == 2
    assert {path.read_bytes() for path in backups} == set(before)


def _rehash_document(path: Path, data=None) -> None:
    if data is None:
        data = json.loads(path.read_text())
    data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
    path.write_bytes(pretty_bytes(data))


def _rehash_registry(path: Path, data=None) -> None:
    if data is None:
        data = json.loads(path.read_text())
    for key in ("candidate", "approval", "receipt"):
        value = data[key]
        value["content_sha256"] = canonical_sha256({k: v for k, v in value.items() if k != "content_sha256"})
        data[f"{key}_sha256"] = pretty_sha256(value)
    data["content_sha256"] = canonical_sha256({k: v for k, v in data.items() if k != "content_sha256"})
    path.write_bytes(pretty_bytes(data))


def _rebind_producer_hashes(data, producer, report_path, manifest_path=None, local_manifest_path=None):
    entry = data["batches"][0]
    before = data["producer_state"]["before"]["batches"][0]
    after = data["producer_state"]["after"]["batches"][0]
    for row in (before, after):
        row["admission_verification_sha256"] = sha256_file(report_path)
        if manifest_path is not None:
            row["registry_manifest_sha256"] = json.loads(manifest_path.read_text())["manifest_sha256"]
        if local_manifest_path is not None and local_manifest_path.is_file():
            local = json.loads(local_manifest_path.read_text())
            row["admission_manifest_sha256"] = sha256_file(local_manifest_path)
            row["admission_manifest_content_sha256"] = local.get("content_sha256")
    # The candidate deliberately embeds transitions twice; keep both copies exact.
    entry["producer_transition"]["before"] = copy.deepcopy(before)
    entry["producer_transition"]["after"] = copy.deepcopy(after)
    data["producer_state"]["before_sha256"] = pretty_sha256(data["producer_state"]["before"])
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    producer.write_bytes(pretty_bytes(data["producer_state"]["before"]))


def _reseal_local_admission(batch_dir: Path) -> Path:
    from data.v3.seeds.admission import write_admission_manifest

    write_admission_manifest(batch_dir)
    return batch_dir / "admission/manifest.json"


def _rebind_generation_mutation(candidate, producer, batch_dir, admission_path):
    local_path = _reseal_local_admission(batch_dir)
    local = json.loads(local_path.read_text())
    admission = json.loads(admission_path.read_text())
    admission["admission_manifest_sha256"] = sha256_file(local_path)
    admission["admission_manifest_content_sha256"] = local["content_sha256"]
    admission_path.write_bytes(pretty_bytes(admission))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["batch_artifacts_sha256"] = _tree(batch_dir)
    evidence["report_sha256"] = sha256_file(admission_path)
    evidence["report_dir_artifacts_sha256"] = _tree(admission_path.parent)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(admission_path.parent)
    _rebind_producer_hashes(data, producer, admission_path,
                            admission_path.parent / "m3-split.json", local_path)
    _rehash_document(candidate, data)


def test_relabelled_source_identity_cannot_quarantine_another_batch(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, complete=False, apply=True)
    data = json.loads(candidate.read_text())
    entry = data["batches"][0]
    entry["batch_id"] = "C016"
    # Keep the original C015 directory/build/prompt evidence and relabel only the
    # candidate/state identity. All dependent hashes are consistently recomputed.
    for prefix in ("producer", "worker"):
        before = data[f"{prefix}_state"]["before"]
        after = data[f"{prefix}_state"]["after"]
        if prefix == "producer":
            before["batches"][0]["round"] = before["batches"][0]["namespace"] = "C016"
            after["batches"][0]["round"] = after["batches"][0]["namespace"] = "C016"
            entry[f"{prefix}_transition"]["before"]["round"] = "C016"
            entry[f"{prefix}_transition"]["before"]["namespace"] = "C016"
            entry[f"{prefix}_transition"]["after"]["round"] = "C016"
            entry[f"{prefix}_transition"]["after"]["namespace"] = "C016"
        else:
            before["batches"] = {"C016": before["batches"].pop("C015")}
            after["batches"] = {"C016": after["batches"].pop("C015")}
            entry[f"{prefix}_transition"]["before"]["batch"] = "C016"
            entry[f"{prefix}_transition"]["after"]["batch"] = "C016"
        data[f"{prefix}_state"]["after_content_sha256"] = canonical_sha256(after)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="directory/batch identity|build report/batch identity|required regular file|pinned producer lane"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_alternate_source_directory_is_rejected_even_with_identical_bytes(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, complete=False, apply=True)
    original = tmp_path / "public_seeds/continuous/C015"
    alternate = tmp_path / "alternate/C015"
    alternate.parent.mkdir()
    import shutil
    shutil.copytree(original, alternate)
    data = json.loads(candidate.read_text())
    data["batches"][0]["evidence"]["batch_dir"] = str(alternate)
    data["batches"][0]["evidence"]["batch_artifacts_sha256"] = _tree(alternate)
    data["batches"][0]["producer_transition"]["before"]["dir"] = str(alternate)
    data["batches"][0]["producer_transition"]["after"]["dir"] = str(alternate)
    data["producer_state"]["before"]["batches"][0]["dir"] = str(alternate)
    data["producer_state"]["after"]["batches"][0]["dir"] = str(alternate)
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="canonical producer evidence|alternate source directory|pinned producer lane"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_worker_rejects_covered_generic_batch_before_processing(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    before = worker_state.read_bytes()
    with pytest.raises(RuntimeError, match="covered quarantine batches cannot be configured"):
        worker.main([
            "--root", str(tmp_path / "wave3_alcf"), "--repo", str(tmp_path),
            "--batch", "C015=missing-plan", "--previous", "C015=external",
            "--verify-script", "verify", "--admission-script", "admission",
            "--state", str(worker_state), "--quarantine-registry", str(registry_path),
            "--quarantine-registry-sha256", sha256_file(registry_path), "--once",
        ])
    assert worker_state.read_bytes() == before


def test_migration_output_inside_evidence_tree_is_refused(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    evidence_output = tmp_path / "public_seeds/continuous/C015/receipt.json"
    with pytest.raises(QuarantineError, match="immutable evidence tree|required regular file"):
        migrate(candidate, approval, producer, worker, evidence_output, tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)
    assert not evidence_output.exists()
    assert (producer.read_bytes(), worker.read_bytes()) == before


def test_migration_uses_actual_controller_and_stage_locks(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    held = []

    class Lock:
        def __init__(self, path): self.path = Path(path)
        def __enter__(self):
            held.append(self.path.name)
            if self.path.name == "producer.lock":
                raise QuarantineError("actual producer lock is held")
        def __exit__(self, *args): pass

    monkeypatch.setattr("data.v3.quarantine_runtime._locked", Lock)
    with pytest.raises(QuarantineError, match="actual producer lock"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)
    assert held == ["producer.lock"]


def test_producer_revalidates_before_every_recovery(tmp_path, monkeypatch):
    from data.v3.seeds.producer import Producer

    *_, producer_path, worker_path, receipt, registry = _migrate(tmp_path)
    producer = Producer.__new__(Producer)
    producer.cfg = {"poll_seconds": 0}
    producer.state_path = producer_path
    producer.stop_path = tmp_path / "STOP"
    producer.log_path = tmp_path / "producer.log"
    producer.quarantine_registry_path = tmp_path / "registry.json"
    producer.quarantine_registry_sha256 = sha256_file(tmp_path / "registry.json")
    state = json.loads(producer_path.read_text())
    producer.stop_path.write_text("")
    loads = []

    def load():
        loads.append(len(loads))
        if len(loads) > 1:
            state["batches"][0]["status"] = "generating"
        return state

    producer.load = load
    producer.log = lambda message: None
    recoveries = []
    producer._recover_batches = lambda value: recoveries.append(value)
    assert producer.run() == 2
    assert len(loads) >= 2 and recoveries == []


def test_extra_batch_dirs_and_missing_code_heads_are_rejected(tmp_path):
    *_, producer, worker, receipt, registry = _migrate(tmp_path)
    path = tmp_path / "registry.json"
    data = json.loads(path.read_text())
    data["batch_dirs"]["C018"] = str(tmp_path / "public_seeds/continuous/C018")
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="batch_dirs covered batch set"):
        load_runtime_registry(path, sha256_file(path))

    *_, producer, worker, receipt, registry = _migrate(tmp_path / "second")
    path = tmp_path / "second/registry.json"
    data = json.loads(path.read_text())
    data["code_heads"] = {}
    data["receipt"]["code_heads"] = {}
    data["approval"]["code_heads"] = {}
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="code heads|code-head"):
        load_runtime_registry(path, sha256_file(path))


def test_rehashed_approval_and_substitute_backup_are_rejected(tmp_path):
    *_, producer, worker, receipt, registry = _migrate(tmp_path)
    path = tmp_path / "registry.json"
    data = json.loads(path.read_text())
    data["approval"]["migration_authorized"] = False
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="both reviewed migration"):
        load_runtime_registry(path, sha256_file(path))

    *_, producer, worker, receipt, registry = _migrate(tmp_path / "second")
    path = tmp_path / "second/registry.json"
    data = json.loads(path.read_text())
    backup = Path(data["receipt"]["producer_state"]["backup_path"])
    substitute = copy.deepcopy(data["candidate"]["producer_state"]["before"])
    substitute["next_seq"] += 100
    backup.write_bytes(pretty_bytes(substitute))
    data["receipt"]["producer_state"]["before_sha256"] = sha256_file(backup)
    data["receipt"]["producer_state"]["backup_sha256"] = sha256_file(backup)
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="backup binding"):
        load_runtime_registry(path, sha256_file(path))


def test_producer_supplied_state_path_must_match_registry(tmp_path):
    *_, producer_path, worker_path, receipt, registry = _migrate(tmp_path)
    from data.v3.seeds.producer import Producer

    producer = Producer.__new__(Producer)
    producer.state_path = tmp_path / "copied-state.json"
    producer.state_path.write_bytes(producer_path.read_bytes())
    producer.quarantine_registry_path = tmp_path / "registry.json"
    producer.quarantine_registry_sha256 = sha256_file(tmp_path / "registry.json")
    from data.v3.seeds.producer import AdmissionError
    with pytest.raises(AdmissionError, match="state path does not match"):
        producer._quarantine_view_for_state(json.loads(producer_path.read_text()))


def test_manifest_identity_failed_ids_and_conflicting_no_report_are_rejected(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    manifest_path = report_path.parent / "m3-split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["batch_id"] = "C016"
    manifest.pop("manifest_sha256")
    manifest = seal(manifest)
    manifest_path.write_bytes(pretty_bytes(manifest))
    # Update report/candidate trees so verification reaches manifest identity,
    # rather than failing earlier on a stale file hash.
    report = json.loads(report_path.read_text())
    report["final_manifest_sha256"] = manifest["manifest_sha256"]
    report["final_manifest_file_sha256"] = sha256_file(manifest_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    approval_data = json.loads(approval.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="manifest/batch identity|hash binding"):
        verify_candidate_file(candidate, sha256_file(candidate))

    *_, producer, worker, receipt, registry = _migrate(tmp_path / "failed-ids")
    candidate = tmp_path / "failed-ids/candidate.json"
    report_path = tmp_path / "failed-ids/wave3_alcf/C015-admitted/admission-verification.json"
    report = json.loads(report_path.read_text())
    report["independent_failed"] = []
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    data["batches"][0]["evidence"]["report_sha256"] = sha256_file(report_path)
    data["batches"][0]["evidence"]["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="independent_failed"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "orphan", complete=False, apply=True)
    conflicting = tmp_path / "orphan/wave3_alcf/C015-admitted/admission-verification.json"
    conflicting.parent.mkdir(parents=True, exist_ok=True)
    conflicting.write_text(json.dumps({"batch_id": "C015", "verification": "PASS",
                                       "registry_accepted": 99, "independent_exact_gold": 99}))
    with pytest.raises(QuarantineError, match="conflicts with canonical"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_worker_transition_and_unrelated_top_level_history_are_preserved(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["worker_transition"]["after"]["status"] = "already_admitted"
    data["worker_state"]["after"]["batches"]["C015"]["status"] = "already_admitted"
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="must end in quarantined|must quarantine"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "history", apply=True)
    data = json.loads(candidate.read_text())
    data["worker_state"]["before"]["historical_errors"] = [{"error": "keep"}]
    data["worker_state"]["before"]["state_history"] = [{"sha256": "1" * 64}]
    data["worker_state"]["before"]["previous_state"] = {"sha256": "2" * 64}
    data["worker_state"]["before_sha256"] = pretty_sha256(data["worker_state"]["before"])
    worker.write_bytes(pretty_bytes(data["worker_state"]["before"]))
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="unreviewed top-level worker field"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_registry_replace_failure_also_rolls_back(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    real_replace = __import__("os").replace

    def fail_registry(source, destination):
        if str(destination).endswith("registry.json"):
            raise OSError("injected registry replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", fail_registry)
    with pytest.raises(OSError, match="injected registry"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent,
                created="2026-12-26T01:02:03Z")
    assert (producer.read_bytes(), worker.read_bytes()) == before
    assert not (tmp_path / "receipt.json").exists() and not (tmp_path / "registry.json").exists()


def test_unreviewed_batch_and_embedded_restore_flag_are_rejected(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["batch_id"] = "C018"
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="only reviewed C015/C016/C017"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "flag", apply=True)
    data = json.loads(candidate.read_text())
    data["production_restore_authorized"] = True
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="authorization flags"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_custom_worker_root_lock_is_required(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    custom_root = tmp_path / "custom-root"
    custom_root.mkdir()
    source_report_dir = tmp_path / "wave3_alcf/C015-admitted"
    target_report_dir = custom_root / "C015-admitted"
    target_report_dir.mkdir()
    for source in source_report_dir.iterdir():
        (target_report_dir / source.name).hardlink_to(source)
    candidate_data = json.loads(candidate.read_text())
    candidate_data["worker_state"]["worker_root"] = str(custom_root)
    evidence = candidate_data["batches"][0]["evidence"]
    evidence["report_path"] = str(target_report_dir / "admission-verification.json")
    evidence["registry_manifest_path"] = str(target_report_dir / "m3-split.json")
    evidence["report_dir_artifacts_sha256"] = _tree(target_report_dir)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(target_report_dir)
    _rehash_document(candidate, candidate_data)
    approval_data = json.loads(approval.read_text())
    approval_data["worker_root"] = str(custom_root)
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    held = []

    class Lock:
        def __init__(self, path): self.path = Path(path)
        def __enter__(self):
            held.append(self.path)
            if self.path == custom_root / "persistent-admission-worker.lock":
                raise QuarantineError("actual root worker lock is held")
        def __exit__(self, *args): pass

    monkeypatch.setattr("data.v3.quarantine_runtime._locked", Lock)
    with pytest.raises(QuarantineError, match="actual root worker lock"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=custom_root)
    assert custom_root / "persistent-admission-worker.lock" in held


def test_state_and_locks_inside_evidence_tree_are_refused(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    moved = batch_dir / "producer-state.json"
    moved.write_bytes(producer.read_bytes())
    data = json.loads(candidate.read_text())
    data["producer_state"]["path"] = str(moved)
    data["producer_state"]["before_sha256"] = sha256_file(moved)
    data["batches"][0]["evidence"]["batch_artifacts_sha256"] = _tree(batch_dir)
    _rehash_document(candidate, data)
    approval_data = json.loads(approval.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="immutable evidence tree|required regular file"):
        migrate(candidate, approval, moved, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(moved), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)
    assert not (batch_dir / "producer.lock").exists()
    assert list(batch_dir.glob("*.pre-migration-*")) == []


def test_receipt_after_state_and_sequence_floor_must_match_candidate(tmp_path):
    *_, producer, worker, receipt, registry = _migrate(tmp_path)
    path = tmp_path / "registry.json"
    data = json.loads(path.read_text())
    data["receipt"]["worker_state"]["after"]["batches"]["C015"]["status"] = "already_admitted"
    data["worker_batches"]["C015"]["status"] = "already_admitted"
    worker.write_bytes(pretty_bytes(data["receipt"]["worker_state"]["after"]))
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="deterministic transition|transition mismatch"):
        load_runtime_registry(path, sha256_file(path))

    *_, producer, worker, receipt, registry = _migrate(tmp_path / "sequence")
    path = tmp_path / "sequence/registry.json"
    data = json.loads(path.read_text())
    data["producer_next_seq"] = 0
    producer.write_bytes(pretty_bytes({**json.loads(producer.read_text()), "next_seq": 0}))
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="sequence moved backwards"):
        load_runtime_registry(path, sha256_file(path))


def test_producer_transition_must_explicitly_contain_applied_fields(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    after = data["batches"][0]["producer_transition"]["after"]
    for key in ("status", "terminal", "admitted", "quarantined", "pid", "failure_category"):
        after.pop(key, None)
    data["producer_state"]["after"]["batches"][0] = after
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    approval_data = json.loads(approval.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="lacks required fields"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)


def test_existing_stale_runtime_cannot_be_deleted(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["worker_state"]["before"]["stale_runtime"] = {"audit": "must survive"}
    data["worker_state"]["before"]["pid"] = None
    data["worker_state"]["before"].pop("last_error", None)
    data["worker_state"]["after"].pop("stale_runtime", None)
    data["worker_state"]["before_sha256"] = pretty_sha256(data["worker_state"]["before"])
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    worker.write_bytes(pretty_bytes(data["worker_state"]["before"]))
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="preserve existing stale_runtime"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_contradictory_complete_generation_report_and_manifest_rows_reject(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    complete_path = batch_dir / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete.update(exact_gold=1, failed_prompts=0, failed_prompt_ids=[])
    complete_path.write_bytes(pretty_bytes(complete))
    generation_path = batch_dir / "generation_report.json"
    generation = json.loads(generation_path.read_text())
    generation["exact_gold"] = 1
    generation_path.write_bytes(pretty_bytes(generation))
    # Rebind every dependent tree/report hash so semantic contradiction is reached.
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    report = json.loads(report_path.read_text())
    for name in ("COMPLETE.json", "generation_report.json"):
        report["artifact_sha256"][name] = sha256_file(batch_dir / name)
    complete["files"]["generation_report.json"] = sha256_file(generation_path)
    complete_path.write_bytes(pretty_bytes(complete))
    report["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["batch_artifacts_sha256"] = _tree(batch_dir)
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="COMPLETE contradicts|artifact binding mismatch|generation report contradicts"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "rows", apply=True)
    report_path = tmp_path / "rows/wave3_alcf/C015-admitted/admission-verification.json"
    manifest_path = report_path.parent / "m3-split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["rows"][0]["row_id"] = "unrelated-prompt"
    manifest.pop("manifest_sha256")
    manifest = seal(manifest)
    manifest_path.write_bytes(pretty_bytes(manifest))
    report = json.loads(report_path.read_text())
    report["final_manifest_sha256"] = manifest["manifest_sha256"]
    report["final_manifest_file_sha256"] = sha256_file(manifest_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="rows do not match covered source prompts|hash binding"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_evidence_mutation_after_locks_aborts_before_commit(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    real_verify = __import__("data.v3.quarantine_runtime", fromlist=["verify_candidate_file"]).verify_candidate_file
    calls = []

    def mutate_on_second_verify(path, expected):
        calls.append(1)
        if len(calls) == 2:
            (tmp_path / "public_seeds/continuous/C015/new-evidence.json").write_text("{}")
        return real_verify(path, expected)

    monkeypatch.setattr("data.v3.quarantine_runtime.verify_candidate_file", mutate_on_second_verify)
    with pytest.raises(QuarantineError, match="artifact tree mismatch"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent)
    assert (producer.read_bytes(), worker.read_bytes()) == before
    assert not (tmp_path / "receipt.json").exists() and not (tmp_path / "registry.json").exists()


def test_secondary_rollback_failure_is_reported_and_cleanup_continues(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    real_replace = __import__("os").replace
    phase = {"registry_failed": False, "producer_commits": 0}

    def controlled_replace(source, destination):
        destination_path = Path(destination)
        if destination_path.name == "registry.json" and not phase["registry_failed"]:
            phase["registry_failed"] = True
            raise OSError("injected registry failure")
        if destination_path == producer:
            phase["producer_commits"] += 1
            if phase["registry_failed"] and phase["producer_commits"] >= 2:
                raise OSError("injected producer rollback failure")
        return real_replace(source, destination)

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", controlled_replace)
    with pytest.raises(QuarantineError, match="rollback also failed") as error:
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [], worker_root=worker.parent,
                created="2026-12-26T01:02:03Z")
    assert "injected producer rollback failure" in str(error.value)
    # Worker rollback and receipt cleanup continue despite producer rollback failure.
    assert worker.read_bytes() == before[1]
    assert not (tmp_path / "receipt.json").exists()


def test_worker_polling_rereads_disk_and_never_restores_stale_snapshot(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    args = type("Args", (), {})()
    args.quarantine_registry = registry_path
    args.quarantine_registry_sha256 = sha256_file(registry_path)
    args.root = tmp_path / "wave3_alcf"
    args.quarantine_view = None

    first = worker.refresh_quarantine_from_disk(args, worker_state, ["new"])
    assert first["batches"]["C015"]["status"] == "quarantined"
    stale = copy.deepcopy(first)
    changed = copy.deepcopy(first)
    changed["batches"]["C015"]["status"] = "already_admitted"
    worker_state.write_bytes(pretty_bytes(changed))
    with pytest.raises((RuntimeError, ValueError), match="transition mismatch"):
        worker.refresh_quarantine_from_disk(args, worker_state, ["new"])
    assert json.loads(worker_state.read_text())["batches"]["C015"]["status"] == "already_admitted"
    assert stale["batches"]["C015"]["status"] == "quarantined"


def test_worker_root_is_required_and_bound(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    with pytest.raises(TypeError, match="worker_root"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [])

    wrong_root = tmp_path / "wrong-root"
    with pytest.raises(QuarantineError, match="worker root differs"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=wrong_root)


def test_covered_producer_identity_cannot_redirect_exclusions(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    after = data["batches"][0]["producer_transition"]["after"]
    after["namespace"] = "C016"
    after["dir"] = str(tmp_path / "public_seeds/continuous/C016")
    data["producer_state"]["after"]["batches"][0] = after
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="identity field changed"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_samefile_report_alias_works_in_candidate_and_worker(tmp_path):
    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    from data.v3 import persistent_admission_worker as worker

    canonical = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    alias = tmp_path / "alias" / "admission-verification.json"
    alias.parent.mkdir(exist_ok=True)
    alias.hardlink_to(canonical)
    candidate_path = tmp_path / "candidate.json"
    candidate_data = json.loads(candidate_path.read_text())
    candidate_data["batches"][0]["evidence"]["report_path"] = str(alias)
    candidate_data["batches"][0]["evidence"]["report_dir_artifacts_sha256"] = _tree(alias.parent)
    candidate_data["batches"][0]["evidence"]["canonical_report_dir_artifacts_sha256"] = _tree(canonical.parent)
    candidate_data["batches"][0]["evidence"]["registry_manifest_path"] = str(canonical.parent / "m3-split.json")
    _rehash_document(candidate_path, candidate_data)
    approval_path = tmp_path / "approval.json"
    approval_data = json.loads(approval_path.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate_path)
    _rehash_document(approval_path, approval_data)
    # Rebuild a registry with the alias bound through the normal migration path.
    producer = tmp_path / "public_seeds/continuous/producer-state.json"
    worker_state = tmp_path / "wave3_alcf/persistent-admission-worker-state.json"
    # Restore pre-migration bytes from the exact backups for a clean alias migration.
    registry_data = json.loads((tmp_path / "registry.json").read_text())
    producer.write_bytes(Path(registry_data["receipt"]["producer_state"]["backup_path"]).read_bytes())
    worker_state.write_bytes(Path(registry_data["receipt"]["worker_state"]["backup_path"]).read_bytes())
    migrate(candidate_path, approval_path, producer, worker_state,
            tmp_path / "alias-receipt.json", tmp_path / "alias-registry.json",
            expected_candidate_sha256=sha256_file(candidate_path), expected_approval_sha256=sha256_file(approval_path),
            expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker_state),
            code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
            worker_root=worker_state.parent)
    view = load_runtime_registry(tmp_path / "alias-registry.json", sha256_file(tmp_path / "alias-registry.json"))
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    # The registry's own path map is pinned, so direct decision uses a view with
    # the alias only after independently checking samefile and original bytes.
    assert alias.samefile(canonical)
    assert worker._seed_decision(tmp_path / "wave3_alcf", "C015", batch_dir, quarantine_view=view)[0] == "quarantined"


def test_restoration_flag_true_rejected_on_all_documents(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    approval_data = json.loads(approval.read_text())
    approval_data["restoration_authorized"] = True
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="restoration authorization"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)

    *_, producer, worker, receipt, registry = _migrate(tmp_path / "registry-flag")
    path = tmp_path / "registry-flag/registry.json"
    data = json.loads(path.read_text())
    data["restoration_authorized"] = True
    _rehash_registry(path, data)
    with pytest.raises(QuarantineError, match="must not authorize restoration"):
        load_runtime_registry(path, sha256_file(path))


def test_generation_pending_and_summary_are_recomputed(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = batch_dir / "generation_report.json"
    report = json.loads(report_path.read_text())
    report["max_attempts"] = 2
    report["pending_after_run"] = 1
    report_path.write_bytes(pretty_bytes(report))
    # Rebind artifact and candidate trees to reach semantic pending validation.
    admission_report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    admission_report = json.loads(admission_report_path.read_text())
    admission_report["artifact_sha256"]["generation_report.json"] = sha256_file(report_path)
    complete_path = batch_dir / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["files"]["generation_report.json"] = sha256_file(report_path)
    complete_path.write_bytes(pretty_bytes(complete))
    admission_report["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    _reseal_local_admission(batch_dir)
    admission_report_path.write_bytes(pretty_bytes(admission_report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["batch_artifacts_sha256"] = _tree(batch_dir)
    evidence["report_sha256"] = sha256_file(admission_report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(admission_report_path.parent)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(admission_report_path.parent)
    _rebind_producer_hashes(data, producer, admission_report_path,
                            admission_report_path.parent / "m3-split.json",
                            batch_dir / "admission/manifest.json")
    _rehash_document(candidate, data)
    verify_candidate_file(candidate, sha256_file(candidate))

    report["by_task"]["choice"]["exact"] = 1
    report_path.write_bytes(pretty_bytes(report))
    admission_report["artifact_sha256"]["generation_report.json"] = sha256_file(report_path)
    complete["files"]["generation_report.json"] = sha256_file(report_path)
    complete_path.write_bytes(pretty_bytes(complete))
    admission_report["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    _reseal_local_admission(batch_dir)
    admission_report_path.write_bytes(pretty_bytes(admission_report))
    evidence["batch_artifacts_sha256"] = _tree(batch_dir)
    evidence["report_sha256"] = sha256_file(admission_report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(admission_report_path.parent)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(admission_report_path.parent)
    _rebind_producer_hashes(data, producer, admission_report_path,
                            admission_report_path.parent / "m3-split.json",
                            batch_dir / "admission/manifest.json")
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="task/source counts contradict"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_manifest_content_task_source_and_report_schema_are_checked(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    manifest_path = report_path.parent / "m3-split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["rows"][0]["content_sha256"] = "f" * 64
    manifest.pop("manifest_sha256")
    manifest = seal(manifest)
    manifest_path.write_bytes(pretty_bytes(manifest))
    report = json.loads(report_path.read_text())
    report["final_manifest_sha256"] = manifest["manifest_sha256"]
    report["final_manifest_file_sha256"] = sha256_file(manifest_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="content/task/source mismatch|hash binding"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "schema", apply=True)
    report_path = tmp_path / "schema/wave3_alcf/C015-admitted/admission-verification.json"
    report = json.loads(report_path.read_text())
    report["schema"] = "unsupported.report/v9"
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    data["batches"][0]["evidence"]["report_sha256"] = sha256_file(report_path)
    data["batches"][0]["evidence"]["report_dir_artifacts_sha256"] = _tree(report_path.parent)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="schema is unsupported"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_worker_row_map_identity_is_checked(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["worker_transition"]["after"]["batch"] = "C016"
    data["worker_state"]["after"]["batches"]["C015"]["batch"] = "C016"
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="worker row/map identity"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_approval_mutation_during_commit_aborts_and_rolls_back(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes(), approval.read_bytes())
    real_document = __import__("data.v3.quarantine_runtime", fromlist=["_document"])._document
    calls = []

    def mutate_approval(path, schema, expected):
        calls.append(1)
        if len(calls) >= 2:
            changed = json.loads(approval.read_text())
            changed["runtime_quarantine_authorized"] = False
            changed["content_sha256"] = canonical_sha256({k: v for k, v in changed.items() if k != "content_sha256"})
            approval.write_bytes(pretty_bytes(changed))
        return real_document(path, schema, expected)

    monkeypatch.setattr("data.v3.quarantine_runtime._document", mutate_approval)
    with pytest.raises((QuarantineError, ValueError), match="approval|hash mismatch|authorize"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=before[2] and sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)
    assert (producer.read_bytes(), worker.read_bytes()) == before[:2]


def test_commit_cannot_revert_to_pre_migration_bytes(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    real_replace = __import__("os").replace
    restored = []

    def restore_producer(source, destination):
        if Path(destination) == producer and not restored:
            restored.append(True)
            return real_replace(source, destination)
        if Path(destination) == worker and restored:
            producer.write_bytes(before[0])
        return real_replace(source, destination)

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", restore_producer)
    with pytest.raises(QuarantineError, match="changed or reverted"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)
    assert producer.read_bytes() == before[0]
    assert worker.read_bytes() == before[1]


def test_sequence_must_be_positive_integer(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["producer_state"]["before"]["next_seq"] = "16"
    data["producer_state"]["after"]["next_seq"] = "16"
    data["producer_state"]["before_sha256"] = pretty_sha256(data["producer_state"]["before"])
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    producer.write_bytes(pretty_bytes(data["producer_state"]["before"]))
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="positive integer producer sequence"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_external_manifest_cannot_hide_canonical_accepted_rows(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    report_dir = tmp_path / "wave3_alcf/C015-admitted"
    canonical_manifest_path = report_dir / "m3-split.json"
    canonical = json.loads(canonical_manifest_path.read_text())
    canonical["rows"][0]["state"] = "accepted"
    canonical["rows"][0]["split"] = "train"
    canonical.pop("manifest_sha256")
    canonical = seal(canonical)
    canonical_manifest_path.write_bytes(pretty_bytes(canonical))
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    external_manifest = copy.deepcopy(canonical)
    external_manifest["rows"][0]["state"] = "rejected"
    external_manifest["rows"][0].pop("split", None)
    external_manifest.pop("manifest_sha256")
    external_manifest = seal(external_manifest)
    external_path = external_dir / "m3-split.json"
    external_path.write_bytes(pretty_bytes(external_manifest))
    report_path = report_dir / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["final_manifest_sha256"] = external_manifest["manifest_sha256"]
    report["final_manifest_file_sha256"] = sha256_file(external_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["registry_manifest_path"] = str(external_path)
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_dir)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(report_dir)
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="not canonical|accepted rows|hash binding"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_output_cannot_collide_with_lock_or_backup(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    common = dict(
        expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
        expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
        code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
        worker_root=worker.parent, created="2026-12-26T01:02:03Z")
    lock_output = producer.parent / "producer.lock"
    with pytest.raises(QuarantineError, match="collides with a migration lock or exact backup"):
        migrate(candidate, approval, producer, worker, lock_output, tmp_path / "registry.json", **common)
    assert not lock_output.exists()

    backup_output = producer.with_name(f"{producer.name}.pre-migration-20261226T010203Z-{__import__('os').getpid()}.json")
    with pytest.raises(QuarantineError, match="collides with a migration lock or exact backup"):
        migrate(candidate, approval, producer, worker, backup_output, tmp_path / "registry.json", **common)
    assert not backup_output.exists()


def test_candidate_and_approval_worker_root_are_mandatory(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["worker_state"].pop("worker_root")
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="worker_root is required"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "approval-root", apply=True)
    approval_data = json.loads(approval.read_text())
    approval_data.pop("worker_root")
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="worker_root"):
        migrate(candidate, approval, producer, worker, tmp_path / "approval-root/receipt.json", tmp_path / "approval-root/registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)


def test_producer_admission_index_excludes_covered_report_without_error(tmp_path):
    *_, producer_path, worker_path, receipt, registry = _migrate(tmp_path)
    from data.v3.seeds.producer import Producer

    producer = Producer.__new__(Producer)
    producer.cfg = {"admission_root": str(tmp_path / "wave3_alcf"),
                    "artifact_roots": [str(tmp_path / "public_seeds/continuous"), str(tmp_path / "public_seeds/controller")],
                    "admission_lane": "public_seed"}
    producer.yields = {"choice": 1.0, "noul": 1.0, "score": 1.0}
    producer.state_path = producer_path
    producer.quarantine_registry_path = tmp_path / "registry.json"
    producer.quarantine_registry_sha256 = sha256_file(tmp_path / "registry.json")
    state = json.loads(producer_path.read_text())
    producer._current_state = state
    index, total = producer.admission_index()
    assert index == {} and total == {}


def test_custom_state_parent_does_not_replace_pinned_admission_root(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, complete=False, apply=True)
    custom_state = tmp_path / "custom-state/worker.json"
    custom_state.parent.mkdir()
    custom_state.write_bytes(worker.read_bytes())
    data = json.loads(candidate.read_text())
    data["worker_state"]["path"] = str(custom_state)
    data["worker_state"]["before_sha256"] = sha256_file(custom_state)
    _rehash_document(candidate, data)
    approval_data = json.loads(approval.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    conflicting = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    conflicting.parent.mkdir(parents=True, exist_ok=True)
    conflicting.write_text(json.dumps({"batch_id": "C015", "verification": "PASS",
                                       "registry_accepted": 99, "independent_exact_gold": 99}))
    with pytest.raises(QuarantineError, match="conflicts with canonical"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_empty_historical_zero_manifest_and_terminal_rows_are_supported(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    report_dir = tmp_path / "wave3_alcf/C015-admitted"
    manifest_path = report_dir / "m3-split.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["rows"] = []
    manifest.pop("manifest_sha256")
    manifest = seal(manifest)
    manifest_path.write_bytes(pretty_bytes(manifest))
    report_path = report_dir / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["final_manifest_sha256"] = manifest["manifest_sha256"]
    report["final_manifest_file_sha256"] = sha256_file(manifest_path)
    report_path.write_bytes(pretty_bytes(report))
    data = json.loads(candidate.read_text())
    evidence = data["batches"][0]["evidence"]
    evidence["report_sha256"] = sha256_file(report_path)
    evidence["report_dir_artifacts_sha256"] = _tree(report_dir)
    evidence["canonical_report_dir_artifacts_sha256"] = _tree(report_dir)
    _rebind_producer_hashes(data, producer, report_path, manifest_path,
                            tmp_path / "public_seeds/continuous/C015/admission/manifest.json")
    _rehash_document(candidate, data)
    verify_candidate_file(candidate, sha256_file(candidate))

    manifest["rows"] = [dict(row, state="candidate") for row in json.loads(candidate.read_text())["batches"][0]["evidence"].get("rows", [])]
    # Use the original rejected row from a fresh fixture for unresolved-state test.
    candidate2, approval2, producer2, worker2 = _candidate(tmp_path / "unresolved", apply=True)
    manifest_path2 = tmp_path / "unresolved/wave3_alcf/C015-admitted/m3-split.json"
    manifest2 = json.loads(manifest_path2.read_text())
    manifest2["rows"][0]["state"] = "candidate"
    manifest2["rows"][0].pop("reason", None)
    manifest2.pop("manifest_sha256")
    manifest2 = seal(manifest2)
    manifest_path2.write_bytes(pretty_bytes(manifest2))
    report_path2 = manifest_path2.parent / "admission-verification.json"
    report2 = json.loads(report_path2.read_text())
    report2["final_manifest_sha256"] = manifest2["manifest_sha256"]
    report2["final_manifest_file_sha256"] = sha256_file(manifest_path2)
    report_path2.write_bytes(pretty_bytes(report2))
    data2 = json.loads(candidate2.read_text())
    evidence2 = data2["batches"][0]["evidence"]
    evidence2["report_sha256"] = sha256_file(report_path2)
    evidence2["report_dir_artifacts_sha256"] = _tree(report_path2.parent)
    evidence2["canonical_report_dir_artifacts_sha256"] = _tree(report_path2.parent)
    _rebind_producer_hashes(data2, producer2, report_path2, manifest_path2,
                            tmp_path / "unresolved/public_seeds/continuous/C015/admission/manifest.json")
    _rehash_document(candidate2, data2)
    with pytest.raises(QuarantineError, match="accepted or unresolved"):
        verify_candidate_file(candidate2, sha256_file(candidate2))


def test_legacy_pending_requires_reconstructable_ceiling(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = batch_dir / "generation_report.json"
    report = json.loads(report_path.read_text())
    report.pop("max_attempts")
    report["pending_after_run"] = 1
    report_path.write_bytes(pretty_bytes(report))
    # Rebind dependent hashes to reach pending semantics.
    admission_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    admission = json.loads(admission_path.read_text())
    admission["artifact_sha256"]["generation_report.json"] = sha256_file(report_path)
    complete_path = batch_dir / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["files"]["generation_report.json"] = sha256_file(report_path)
    complete_path.write_bytes(pretty_bytes(complete))
    admission["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    admission_path.write_bytes(pretty_bytes(admission))
    _rebind_generation_mutation(candidate, producer, batch_dir, admission_path)
    with pytest.raises(QuarantineError, match="not independently reconstructable"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_malformed_summary_entries_fail_closed(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = batch_dir / "generation_report.json"
    report = json.loads(report_path.read_text())
    report["by_task"]["noul"] = "garbage"
    report_path.write_bytes(pretty_bytes(report))
    admission_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    admission = json.loads(admission_path.read_text())
    admission["artifact_sha256"]["generation_report.json"] = sha256_file(report_path)
    complete_path = batch_dir / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["files"]["generation_report.json"] = sha256_file(report_path)
    complete_path.write_bytes(pretty_bytes(complete))
    admission["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    admission_path.write_bytes(pretty_bytes(admission))
    _rebind_generation_mutation(candidate, producer, batch_dir, admission_path)
    with pytest.raises(QuarantineError, match="task/source counts contradict"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_no_registry_refresh_preserves_in_memory_state(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    args = type("Args", (), {})()
    args.quarantine_registry = None
    args.current_worker_state = {"batches": {"C015": {"status": "quarantined"}}}
    state_path = tmp_path / "missing-state.json"
    assert worker.refresh_quarantine_from_disk(args, state_path, []) is args.current_worker_state


def test_covered_after_state_cannot_rebind_reports_or_counts(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    unrelated = tmp_path / "unrelated/admission-verification.json"
    unrelated.parent.mkdir()
    unrelated.write_text(json.dumps({"registry_accepted": 999, "independent_exact_gold": 999}))
    data["batches"][0]["worker_transition"]["after"]["report"] = str(unrelated)
    data["worker_state"]["after"]["batches"]["C015"]["report"] = str(unrelated)
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="after-state report binding mismatch"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "counts", apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["worker_transition"]["after"]["registry_accepted"] = 999
    data["worker_state"]["after"]["batches"]["C015"]["registry_accepted"] = 999
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="contradictory registry_accepted"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "producer-counts", apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["producer_transition"]["after"]["exact_gold"] = 999
    data["producer_state"]["after"]["batches"][0]["exact_gold"] = 999
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="contradictory exact_gold"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_canonical_alias_report_tree_is_also_write_protected(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    canonical_dir = tmp_path / "wave3_alcf/C015-admitted"
    moved = canonical_dir / "producer-state.json"
    moved.write_bytes(producer.read_bytes())
    data = json.loads(candidate.read_text())
    data["producer_state"]["path"] = str(moved)
    data["producer_state"]["before_sha256"] = sha256_file(moved)
    data["batches"][0]["evidence"]["batch_artifacts_sha256"] = _tree(tmp_path / "public_seeds/continuous/C015")
    _rehash_document(candidate, data)
    approval_data = json.loads(approval.read_text())
    approval_data["candidate_sha256"] = sha256_file(candidate)
    _rehash_document(approval, approval_data)
    with pytest.raises(QuarantineError, match="immutable evidence tree|required regular file|canonical report directory tree mismatch"):
        migrate(candidate, approval, moved, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(moved), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)
    assert not (canonical_dir / "producer.lock").exists()


def test_approval_worker_root_must_be_absolute(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(approval.read_text())
    data["worker_root"] = "wave3_alcf"
    _rehash_document(approval, data)
    with pytest.raises(QuarantineError, match="absolute path"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent)


def test_direct_producer_recovery_revalidates_covered_rows(tmp_path):
    from data.v3.seeds.producer import Producer, AdmissionError

    *_, producer_path, worker_path, receipt, registry = _migrate(tmp_path)
    producer = Producer.__new__(Producer)
    producer.state_path = producer_path
    producer.quarantine_registry_path = tmp_path / "registry.json"
    producer.quarantine_registry_sha256 = sha256_file(tmp_path / "registry.json")
    state = json.loads(producer_path.read_text())
    state["batches"][0]["status"] = "built"
    state["batches"][0]["pid"] = None
    producer.complete = lambda *args: (_ for _ in ()).throw(AssertionError("covered row must not complete"))
    producer.launch_generate = lambda *args: (_ for _ in ()).throw(AssertionError("covered row must not launch"))
    with pytest.raises(AdmissionError, match="transition mismatch"):
        producer._recover_batches(state)


def test_worker_write_revalidates_after_child_mutation(tmp_path, monkeypatch):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    args = type("Args", (), {})()
    args.quarantine_registry = registry_path
    args.quarantine_registry_sha256 = sha256_file(registry_path)
    args.root = tmp_path / "wave3_alcf"
    args.quarantine_view = None
    state = json.loads(worker_state.read_text())
    state["batches"]["new"] = {"status": "failed"}
    report_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    report = json.loads(report_path.read_text())
    report["registry_accepted"] = 99
    report["independent_exact_gold"] = 99
    report_path.write_bytes(pretty_bytes(report))
    with pytest.raises((RuntimeError, ValueError), match="artifact|zero|transition|hash|tree mismatch"):
        worker.write_worker_state(args, worker_state, state, ["new"])
    assert json.loads(worker_state.read_text())["batches"]["C015"]["status"] == "quarantined"
    assert "new" not in json.loads(worker_state.read_text())["batches"]


def test_generation_counts_reject_bool_and_float(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    batch_dir = tmp_path / "public_seeds/continuous/C015"
    report_path = batch_dir / "generation_report.json"
    report = json.loads(report_path.read_text())
    report["exact_gold"] = False
    report["attempted_prompts"] = True
    report["pending_after_run"] = False
    report["by_task"]["choice"] = {"n": True, "exact": False}
    report_path.write_bytes(pretty_bytes(report))
    admission_path = tmp_path / "wave3_alcf/C015-admitted/admission-verification.json"
    admission = json.loads(admission_path.read_text())
    admission["artifact_sha256"]["generation_report.json"] = sha256_file(report_path)
    complete_path = batch_dir / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete["files"]["generation_report.json"] = sha256_file(report_path)
    complete_path.write_bytes(pretty_bytes(complete))
    admission["artifact_sha256"]["COMPLETE.json"] = sha256_file(complete_path)
    admission_path.write_bytes(pretty_bytes(admission))
    _rebind_generation_mutation(candidate, producer, batch_dir, admission_path)
    with pytest.raises(QuarantineError, match="invalid exact_gold|invalid attempted_prompts|task/source"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_post_commit_cleanup_failure_has_distinct_error(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    real_unlink = Path.unlink

    def fail_cleanup(self, *args, **kwargs):
        if self.name.endswith(".tmp"):
            raise OSError("injected temporary cleanup failure")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_cleanup)
    with pytest.raises(QuarantineError, match="committed but temporary cleanup failed"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent, created="2026-12-26T01:02:03Z")
    assert (tmp_path / "receipt.json").is_file() and (tmp_path / "registry.json").is_file()


def test_multi_lane_candidate_uses_explicit_pinned_roots(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, complete=False, apply=True)
    data = json.loads(candidate.read_text())
    original = tmp_path / "public_seeds/continuous/C015"
    controller = tmp_path / "public_seeds/controller/C015"
    controller.parent.mkdir(exist_ok=True)
    import shutil
    shutil.copytree(original, controller, dirs_exist_ok=True)
    data["batches"][0]["evidence"]["batch_dir"] = str(controller)
    data["batches"][0]["evidence"]["batch_artifacts_sha256"] = _tree(controller)
    data["batches"][0]["producer_transition"]["before"]["dir"] = str(controller)
    data["batches"][0]["producer_transition"]["after"]["dir"] = str(controller)
    data["producer_state"]["before"]["batches"][0]["dir"] = str(controller)
    data["producer_state"]["after"]["batches"][0]["dir"] = str(controller)
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    verify_candidate_file(candidate, sha256_file(candidate))


def test_final_replacement_evidence_mutation_is_reported(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    real_replace = __import__("os").replace
    replacements = []

    def mutate_on_final(source, destination):
        result = real_replace(source, destination)
        replacements.append(str(destination))
        if str(destination).endswith("registry.json"):
            (tmp_path / "public_seeds/continuous/C015/final-mutation.json").write_text("{}")
        return result

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", mutate_on_final)
    with pytest.raises(QuarantineError, match="artifact tree mismatch|final migration replacement"):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent, created="2026-12-26T01:02:03Z")


def test_remaining_accounting_fields_are_bound(tmp_path):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    after = data["batches"][0]["producer_transition"]["after"]
    after["failed_prompts"] = 999
    data["producer_state"]["after"]["batches"][0]["failed_prompts"] = 999
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="historical failed_prompts|failed count mismatch"):
        verify_candidate_file(candidate, sha256_file(candidate))

    candidate, approval, producer, worker = _candidate(tmp_path / "worker-fields", apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["worker_transition"]["after"]["accepted_by_split"] = {"train": 999}
    data["worker_state"]["after"]["batches"]["C015"]["accepted_by_split"] = {"train": 999}
    data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="nonzero split accounting"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_cleanup_error_has_distinct_type(tmp_path, monkeypatch):
    from data.v3.quarantine_runtime import MigrationCommittedCleanupError

    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    real_unlink = Path.unlink

    def fail_cleanup(self, *args, **kwargs):
        if self.name.endswith(".tmp"):
            raise OSError("injected cleanup")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_cleanup)
    with pytest.raises(MigrationCommittedCleanupError):
        migrate(candidate, approval, producer, worker, tmp_path / "receipt.json", tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent, created="2026-12-26T01:02:03Z")


@pytest.mark.parametrize(("field", "value"), [
    ("prompt_rows", True),
    ("generation_rows", 1.0),
    ("producer_verifier_exact", False),
    ("admission_verifier_exact", 0.0),
    ("independent_failed", True),
    ("latest_attempt_status_counts", {"network": True}),
])
def test_candidate_evidence_counts_require_exact_json_types(tmp_path, field, value):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["evidence"][field] = value
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="zero-exact evidence mismatch"):
        verify_candidate_file(candidate, sha256_file(candidate))


@pytest.mark.parametrize(("prefix", "field", "value"), [
    ("worker", "registry_accepted", False),
    ("worker", "exact_gold", 0.0),
    ("worker", "failed_prompts", True),
    ("producer", "exact_gold", False),
    ("producer", "failed_prompts", True),
])
def test_covered_after_state_counts_require_exact_json_types(tmp_path, prefix, field, value):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    if prefix == "worker":
        after = data["batches"][0]["worker_transition"]["after"]
        after[field] = value
        data["worker_state"]["after"]["batches"]["C015"][field] = value
        data["worker_state"]["after_content_sha256"] = canonical_sha256(data["worker_state"]["after"])
    else:
        after = data["batches"][0]["producer_transition"]["after"]
        after[field] = value
        data["producer_state"]["after"]["batches"][0][field] = value
        if field == "failed_prompts":
            before = data["batches"][0]["producer_transition"]["before"]
            before[field] = value
            data["producer_state"]["before"]["batches"][0][field] = value
            data["producer_state"]["before_sha256"] = pretty_sha256(data["producer_state"]["before"])
        data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="contradictory|failed count"):
        verify_candidate_file(candidate, sha256_file(candidate))


@pytest.mark.parametrize("value", [
    "admission_report_path",
    ["unknown_field"],
    ["admission_report_path", "admission_report_path"],
    [1],
])
def test_covered_producer_invalidated_fields_must_be_reviewed_list(tmp_path, value):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    data = json.loads(candidate.read_text())
    data["batches"][0]["producer_transition"]["after"]["invalidated_admission_fields"] = value
    data["producer_state"]["after"]["batches"][0]["invalidated_admission_fields"] = value
    data["producer_state"]["after_content_sha256"] = canonical_sha256(data["producer_state"]["after"])
    _rehash_document(candidate, data)
    with pytest.raises(QuarantineError, match="invalidated admission fields"):
        verify_candidate_file(candidate, sha256_file(candidate))


def test_migration_refuses_output_created_after_initial_check(tmp_path, monkeypatch):
    candidate, approval, producer, worker = _candidate(tmp_path, apply=True)
    before = (producer.read_bytes(), worker.read_bytes())
    receipt_path = tmp_path / "receipt.json"
    preexisting = b"prior receipt evidence\n"
    real_replace = __import__("os").replace
    created = []

    def create_receipt_during_commit(source, destination):
        if not created:
            created.append(True)
            receipt_path.write_bytes(preexisting)
        return real_replace(source, destination)

    monkeypatch.setattr("data.v3.quarantine_runtime.os.replace", create_receipt_during_commit)
    with pytest.raises(QuarantineError, match="refusing to overwrite existing output"):
        migrate(candidate, approval, producer, worker, receipt_path, tmp_path / "registry.json",
                expected_candidate_sha256=sha256_file(candidate), expected_approval_sha256=sha256_file(approval),
                expected_producer_state_sha256=sha256_file(producer), expected_worker_state_sha256=sha256_file(worker),
                code_heads={"producer": "1" * 40, "worker": "2" * 40}, active_processes=lambda: [],
                worker_root=worker.parent, created="2026-12-26T01:02:03Z")
    assert receipt_path.read_bytes() == preexisting
    assert (producer.read_bytes(), worker.read_bytes()) == before
    assert not (tmp_path / "registry.json").exists()


def test_worker_write_merges_reduced_repeat_result_and_preserves_history(tmp_path):
    from data.v3 import persistent_admission_worker as worker

    *_, producer, worker_state, receipt, registry = _migrate(tmp_path)
    registry_path = tmp_path / "registry.json"
    args = type("Args", (), {})()
    args.quarantine_registry = registry_path
    args.quarantine_registry_sha256 = sha256_file(registry_path)
    args.root = tmp_path / "wave3_alcf"
    args.quarantine_view = None
    state = json.loads(worker_state.read_text())
    state["batches"]["new"] = {
        "batch": "new", "status": "admitted", "registry_accepted": 1,
        "manifest": "m", "final_verification": "f", "admission": "a",
    }
    worker.write_worker_state(args, worker_state, state, ["new"])
    state = json.loads(worker_state.read_text())
    state["batches"]["new"] = {"batch": "new", "status": "already_admitted", "report": "r"}
    worker.write_worker_state(args, worker_state, state, ["new"])
    persisted = json.loads(worker_state.read_text())
    assert persisted["batches"]["new"] == {
        "batch": "new", "status": "already_admitted", "report": "r",
        "registry_accepted": 1, "manifest": "m", "final_verification": "f", "admission": "a",
    }
    assert persisted["batches"]["C015"]["status"] == "quarantined"
    attempted = copy.deepcopy(persisted)
    attempted["batches"]["new"]["manifest"] = "other"
    with pytest.raises(RuntimeError, match="unrelated worker history field changed"):
        worker.write_worker_state(args, worker_state, attempted, ["new"])
    assert json.loads(worker_state.read_text()) == persisted
