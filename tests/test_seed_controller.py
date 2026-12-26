"""Offline tests for deterministic seed indexing, routing, and admission accounting."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from data.v3.recipe import sha256_json
from data.v3.registry import seal
from data.v3.seeds.index import SeedIndex
from data.v3.seeds.producer import (
    AdmissionError,
    Producer,
    SEED_ADMISSION_SCHEMA,
    V2_SALVAGE_SCHEMA,
)
from data.v3.seeds.router import ProviderRouter
from tests.test_v3_seeds import _pypi_seeds, _seeds


def _write_json(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return path


def _write_jsonl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(batch_id: str, counts: dict[str, int]):
    rows = []
    for task, count in counts.items():
        for index in range(count):
            row_id = f"{batch_id}:{task}:{index:05d}"
            rows.append({
                "row_id": row_id,
                "source_id": "seed:fixture",
                "task_type": task,
                "content_sha256": hashlib.sha256(row_id.encode()).hexdigest(),
                "cluster_id": "c:" + hashlib.sha256(row_id.encode()).hexdigest()[:16],
                "state": "accepted",
                "split": "train",
                "tags": [],
            })
    return seal({
        "schema_version": 1,
        "kind": "v3_batch_manifest",
        "batch_id": batch_id,
        "recipe_sha256": "0" * 64,
        "catalog_sha256": "0" * 64,
        "parent_sha256": None,
        "changes": [],
        "screening": {"exact_dedup": True, "protected_hash_count": 1, "unprotected": False},
        "rows": rows,
    })


def _prompt_hash(prompt_ids) -> str:
    return hashlib.sha256("\n".join(sorted(prompt_ids)).encode()).hexdigest()


def _write_seed_case(admission_root: Path, artifact_root: Path, batch_id: str,
                     counts: dict[str, int], nested: bool = True):
    from data.v3.seeds.derive import derive

    manifest = _manifest(batch_id, counts)
    report_dir = admission_root / f"{batch_id}-admitted"
    manifest_path = _write_json(report_dir / "m3-split.json", manifest)
    directory = artifact_root / batch_id
    prompt_ids = [row["row_id"] for row in manifest["rows"]]
    prompt_hash = _prompt_hash(prompt_ids)
    seeds = sorted(_seeds() + _pypi_seeds(), key=lambda seed: seed["seed_id"])
    prompts = []
    for task in ("choice", "noul", "score"):
        count = counts.get(task, 0)
        if count:
            requested = {name: count if name == task else 0 for name in ("choice", "noul", "score")}
            prompts.extend(derive(seeds, requested, seed=7, max_template_share=1.0, namespace=batch_id))
    assert [prompt["prompt_id"] for prompt in prompts] == prompt_ids
    _write_jsonl(directory / "prompts.jsonl", prompts)
    _write_jsonl(directory / "seeds.jsonl", seeds)
    _write_jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt["prompt_id"], "attempt": 1, "status": "ok",
        "answer": prompt["gold"]["value"], "exact_gold": True, "model": "ergo",
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    } for prompt in prompts])
    _write_jsonl(directory / "rejections.jsonl", [])
    _write_jsonl(report_dir / "rejected.jsonl", [])
    _write_json(directory / "build_report.json", {
        "round": batch_id,
        "namespace": batch_id,
        "prompt_ids_sha256": prompt_hash,
        "exclusions_sha256": "0" * 64,
        "reservation": None,
        "models": ["ergo"],
    })
    _write_json(directory / "generation_report.json", {
        "prompt_total": len(prompt_ids), "exact_gold": len(prompt_ids), "pending_after_run": 0,
    })
    _write_json(directory / "COMPLETE.json", {
        "complete": True,
        "prompt_total": len(prompt_ids),
        "exact_gold": len(prompt_ids),
        "failed_prompts": 0,
        "failed_prompt_ids": [],
    })
    _write_json(directory / "screen_report.json", {"protected_row_hash_count": 1})
    core_names = (
        "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
        "generation_report.json", "rejections.jsonl", "COMPLETE.json", "screen_report.json",
    )
    if nested:
        local_manifest = {
            "schema": SEED_ADMISSION_SCHEMA,
            "batch_id": batch_id,
            "namespace": batch_id,
            "prompt_ids_sha256": prompt_hash,
            "prompt_total": len(prompt_ids),
            "independently_verified_total": len(prompt_ids),
            "expected_admissible_by_type": dict(Counter(row["task_type"] for row in manifest["rows"])),
            "expected_admissible_by_source": dict(Counter(row["source_name"] for row in prompts)),
            "verified_by_model": {"ergo": len(prompt_ids)},
            "failures": [],
            "artifacts_sha256": {name: _sha(directory / name) for name in core_names},
        }
        digest = sha256_json(local_manifest)
        local_manifest["manifest_sha256"] = digest
        local_manifest["content_sha256"] = digest
        _write_json(directory / "admission" / "manifest.json", local_manifest)
    artifact_names = list(core_names) + (["admission/manifest.json"] if nested else [])
    report = {
        "schema": SEED_ADMISSION_SCHEMA,
        "batch_id": batch_id,
        "verification": "PASS",
        "registry_accepted": len(prompt_ids),
        "accepted_by_type": dict(Counter(row["task_type"] for row in manifest["rows"])),
        "accepted_by_split": {"train": len(prompt_ids)},
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": _sha(manifest_path),
        "artifact_sha256": {name: _sha(directory / name) for name in artifact_names},
        "independent_exact_gold": len(prompt_ids),
        "independent_failed": [],
    }
    _write_json(report_dir / "admission-verification.json", report)
    return {"directory": directory, "report_dir": report_dir, "manifest": manifest,
            "prompt_hash": prompt_hash, "prompts": prompts}


def _write_legacy_case(admission_root: Path, batch_id: str, counts: dict[str, int]):
    manifest = _manifest(batch_id, counts)
    report_dir = admission_root / f"{batch_id}-registry-admitted"
    manifest_path = _write_json(report_dir / "m3-split.json", manifest)
    _write_json(report_dir / "admission-verification.json", {
        "batch_id": batch_id,
        "verification": "PASS",
        "registry_accepted": len(manifest["rows"]),
        "accepted_by_type": dict(Counter(row["task_type"] for row in manifest["rows"])),
        "accepted_by_split": {"train": len(manifest["rows"])},
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": _sha(manifest_path),
    })


def _write_v2_case(admission_root: Path, batch_id: str, counts: dict[str, int]):
    manifest = _manifest(batch_id, counts)
    report_dir = admission_root / f"{batch_id}-admitted"
    manifest_path = _write_json(report_dir / "m3-split.json", manifest)
    _write_json(report_dir / "admission-verification.json", {
        "schema": V2_SALVAGE_SCHEMA,
        "batch_id": batch_id,
        "verification": "PASS",
        "registry_accepted": len(manifest["rows"]),
        "accepted_by_type": dict(Counter(row["task_type"] for row in manifest["rows"])),
        "accepted_by_split": {"train": len(manifest["rows"])},
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": _sha(manifest_path),
        "source_id": None,
    })


def _write_held(admission_root: Path, batch_id: str):
    _write_json(admission_root / f"{batch_id}-reservoir" / "admission-verification.json", {
        "schema": SEED_ADMISSION_SCHEMA,
        "batch_id": batch_id,
        "verification": "RESERVOIR",
        "reservoir": True,
        "registry_accepted": 0,
        "accepted_by_type": {},
        "accepted_by_split": {},
    })


def _producer(admission_root: Path, artifact_root: Path | None, lane: str = "public_seed") -> Producer:
    producer = Producer.__new__(Producer)
    producer.cfg = {
        "admission_root": str(admission_root),
        "artifact_roots": [] if artifact_root is None else [str(artifact_root)],
        "admission_lane": lane,
    }
    producer.yields = {"choice": 1.0, "noul": 1.0, "score": 1.0}
    return producer


def _state_for(case, batch_id: str, prompt_hash: str | None = None):
    return {"batches": [{
        "round": batch_id,
        "namespace": batch_id,
        "dir": str(case["directory"]),
        "status": "complete",
        "admitted": False,
        "prompt_ids_sha256": case["prompt_hash"] if prompt_hash is None else prompt_hash,
        "by_task": dict(Counter(row["task_type"] for row in case["manifest"]["rows"])),
    }]}


def test_seed_index_fresh_and_idempotent_usage(tmp_path):
    seeds = _seeds()
    index = SeedIndex(tmp_path)
    catalog = index.load_catalog([_write_seeds(tmp_path, seeds)])
    index.save_catalog(catalog)
    assert len(index.fresh(catalog)) == len(seeds)
    first = seeds[:3]
    state = index.mark_used("D001", first)
    assert state["added"] == 3
    assert len(index.fresh(catalog)) == len(seeds) - 3
    replay = index.mark_used("D001", first)
    assert replay["added"] == 0
    with pytest.raises(ValueError, match="already used"):
        index.mark_used("D002", first)
    assert len(index.fresh(catalog)) == len(seeds) - 3


def test_seed_index_rejects_conflicting_identity(tmp_path):
    seeds = _seeds()
    path = _write_seeds(tmp_path, seeds)
    changed = dict(seeds[0], attrs=dict(seeds[0]["attrs"], capital="Conflicting"))
    changed["record_sha256"] = "0" * 64
    path.write_text(path.read_text() + json.dumps(changed) + "\n")
    index = SeedIndex(tmp_path)
    with pytest.raises(Exception):
        index.load_catalog([path])


def _write_seeds(tmp_path, seeds):
    path = tmp_path / "seeds.jsonl"
    path.write_text("".join(json.dumps(seed) + "\n" for seed in seeds))
    return path


class Clock:
    def __init__(self): self.now = 1000.0
    def __call__(self): return self.now


def test_router_excludes_deepseek_and_rotates_authorized_models(tmp_path):
    with pytest.raises(ValueError, match="DeepSeek"):
        ProviderRouter(tmp_path/"state.json", ["deepseek-v4.1-flash", "ergo"])
    clock = Clock()
    router = ProviderRouter(tmp_path/"state.json", ["ergo", "nemo"+"chonk-nano"], clock=clock)
    assert router.choose(0) == "ergo"
    assert router.choose(1) == "nemo"+"chonk-nano"
    assert router.choose(2) == "ergo"


def test_router_circuit_opens_and_recovers_after_cooldown(tmp_path):
    clock = Clock()
    router = ProviderRouter(tmp_path/"state.json", ["ergo", "nemo"+"chonk-nano"],
                            failure_threshold=2, cooldown_s=60, clock=clock)
    router.record("ergo", "http_503")
    router.record("ergo", "http_503")
    assert router.choose(0) == "nemo"+"chonk-nano"
    assert router.choose(1) == "nemo"+"chonk-nano"
    router.record("nemo"+"chonk-nano", "http_503")
    router.record("nemo"+"chonk-nano", "http_503")
    with pytest.raises(RuntimeError, match="circuit-open"):
        router.choose(0)
    clock.now += 61
    assert router.choose(0) == "ergo"
    router.record("ergo", "ok")
    state = json.loads((tmp_path/"state.json").read_text())
    assert state["models"]["ergo"]["consecutive_failures"] == 0


def test_router_state_survives_restart(tmp_path):
    path = tmp_path/"state.json"
    first = ProviderRouter(path, ["ergo"], failure_threshold=1, cooldown_s=60, clock=Clock())
    first.record("ergo", "network")
    second = ProviderRouter(path, ["ergo", "nemo"+"chonk-nano"], failure_threshold=1, cooldown_s=60, clock=Clock())
    assert second.choose(0) == "nemo"+"chonk-nano"


def test_admission_index_recomputes_manifest_counts_and_separates_lanes(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    _write_seed_case(root, artifacts, "C008", {"choice": 2, "noul": 1, "score": 1})
    _write_legacy_case(root, "wave3-hs1", {"choice": 3, "noul": 2, "score": 1})
    _write_v2_case(root, "V2-SALVAGE-S008", {"choice": 100, "noul": 100, "score": 100})
    _write_held(root, "C007")
    producer = _producer(root, artifacts)
    index, total = producer.admission_index()
    assert total == {"choice": 2, "noul": 1, "score": 1}
    assert index["c008"] == {"choice": 2, "noul": 1, "score": 1}
    assert "c007" not in index and "v2-salvage-s008" not in index
    assert "wave3-hs1" not in index
    _, legacy_total = _producer(root, None, "wave3_legacy").admission_index()
    assert legacy_total == {"choice": 3, "noul": 2, "score": 1}
    salvage = _producer(root, None, "v2_salvage")
    _, salvage_total = salvage.admission_index()
    assert salvage_total == {"choice": 100, "noul": 100, "score": 100}


def test_active_fail_is_not_counted(tmp_path):
    root = tmp_path / "admissions"
    case = _write_seed_case(root, tmp_path / "batches", "C008", {"choice": 2})
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["verification"] = "FAIL"
    report["accepted_by_type"] = {"choice": 9000}
    _write_json(report_path, report)
    with pytest.raises(AdmissionError, match="not PASS"):
        _producer(root, tmp_path / "batches").admission_index()


def test_duplicate_current_and_superseded_records_count_once(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C007", {"choice": 2})
    shutil.copytree(case["report_dir"], root / "C007-copy")
    shutil.copytree(case["report_dir"], root / "C007-admitted.superseded-old")
    producer = _producer(root, artifacts)
    index, total = producer.admission_index()
    assert total == {"choice": 2}
    assert index["c007"] == {"choice": 2}
    conflicting = root / "C007-copy" / "admission-verification.json"
    report = json.loads(conflicting.read_text())
    report["final_manifest_sha256"] = "0" * 64
    _write_json(conflicting, report)
    with pytest.raises(AdmissionError):
        producer.admission_index()


def test_sibling_reservoir_is_held_and_persisted(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C007", {"choice": 2, "noul": 1})
    shutil.rmtree(case["report_dir"])
    _write_held(root, "C007")
    producer = _producer(root, artifacts)
    producer.state_path = tmp_path / "producer-state.json"
    state = _state_for(case, "C007")
    index, total = producer.admission_index()
    assert total == {}
    assert producer.refresh_admissions(state, index) is True
    batch = state["batches"][0]
    assert batch["held"] is True and batch["reservoir"] is True
    assert batch["admitted"] is False
    assert producer.inflight(state) == {}
    producer.save(state)
    assert producer.load()["batches"][0]["held"] is True
    assert producer.refresh_admissions(state, index) is False


def test_explicit_historical_exclusion_needs_no_new_report(tmp_path):
    producer = _producer(tmp_path / "admissions", None)
    producer._admission_records = {}
    producer._held_batch_ids = set()
    state = {"batches": [{
        "round": "PS001", "namespace": "PS001", "dir": str(tmp_path / "PS001"),
        "status": "complete", "admitted": True, "inflight_excluded": True,
        "by_task": {"choice": 12},
    }]}
    assert producer.refresh_admissions(state, {}) is False
    assert producer.inflight(state) == {}


def test_manifest_held_flag_is_honored(tmp_path):
    directory = tmp_path / "C009"
    _write_json(directory / "admission" / "manifest.json", {
        "batch_id": "C009", "namespace": "C009", "held": True,
    })
    producer = _producer(tmp_path / "admissions", tmp_path / "batches")
    producer._admission_records = {}
    producer._held_batch_ids = set()
    state = {"batches": [{
        "round": "C009", "namespace": "C009", "dir": str(directory),
        "status": "complete", "admitted": False, "by_task": {"choice": 2},
    }]}
    assert producer.refresh_admissions(state, {}) is True
    assert state["batches"][0]["held"] is True
    assert producer.inflight(state) == {}


def test_artifact_hash_mismatch_fails_closed(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C010", {"choice": 2})
    complete = case["directory"] / "COMPLETE.json"
    value = json.loads(complete.read_text())
    value["exact_gold"] = 999
    _write_json(complete, value)
    with pytest.raises(AdmissionError, match="artifact hash mismatch"):
        _producer(root, artifacts).admission_index()


def test_prompt_set_substitution_is_rejected(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C011", {"choice": 2})
    producer = _producer(root, artifacts)
    index, _ = producer.admission_index()
    state = _state_for(case, "C011", "0" * 64)
    with pytest.raises(AdmissionError, match="prompt-set hash mismatch"):
        producer.refresh_admissions(state, index)


def test_legacy_seed_report_without_nested_manifest_is_supported(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C001", {"choice": 2, "noul": 1}, nested=False)
    producer = _producer(root, artifacts)
    index, total = producer.admission_index()
    assert total == {"choice": 2, "noul": 1}
    state = _state_for(case, "C001")
    assert producer.refresh_admissions(state, index) is True
    assert state["batches"][0]["admitted"] is True
    assert state["batches"][0]["registry_manifest_sha256"] == case["manifest"]["manifest_sha256"]


def test_verification_only_evidence_does_not_admit_or_hold(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    _write_seed_case(root, artifacts, "C008", {"choice": 2})
    _write_json(root / "C008-current-binding-verification-only" / "admission-verification.json", {
        "batch_id": "C008",
        "verification": "VERIFICATION_ONLY",
        "reservoir": True,
        "held": True,
        "registry_accepted": 0,
    })
    producer = _producer(root, artifacts)
    index, total = producer.admission_index()
    assert total == {"choice": 2}
    assert index["c008"] == {"choice": 2}
    assert producer._held_batch_ids == set()


def test_legacy_manifest_hash_pair_and_complete_binding(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "SCALE001", {"choice": 2})
    manifest_path = case["directory"] / "admission" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["complete_sha256"] = _sha(case["directory"] / "COMPLETE.json")
    legacy_body = {key: value for key, value in manifest.items()
                   if key not in {"manifest_sha256", "content_sha256", "file_sha256"}}
    manifest["content_sha256"] = sha256_json(legacy_body)
    full_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = hashlib.sha256((json.dumps(
        full_body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()).hexdigest()
    _write_json(manifest_path, manifest)
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["artifact_sha256"]["admission/manifest.json"] = _sha(manifest_path)
    _write_json(report_path, report)
    producer = _producer(root, artifacts)
    _, total = producer.admission_index()
    assert total == {"choice": 2}
    manifest["complete_sha256"] = "0" * 64
    legacy_body = {key: value for key, value in manifest.items()
                   if key not in {"manifest_sha256", "content_sha256", "file_sha256"}}
    manifest["content_sha256"] = sha256_json(legacy_body)
    full_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = hashlib.sha256((json.dumps(
        full_body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()).hexdigest()
    _write_json(manifest_path, manifest)
    report["artifact_sha256"]["admission/manifest.json"] = _sha(manifest_path)
    _write_json(report_path, report)
    with pytest.raises(AdmissionError, match="COMPLETE hash mismatch"):
        producer.admission_index()


def test_missing_admission_root_fails_closed(tmp_path):
    producer = _producer(tmp_path / "missing", None)
    with pytest.raises(AdmissionError, match="admission root does not exist"):
        producer.admission_index()


def test_complete_stores_actual_manifest_file_hash(tmp_path):
    directory = tmp_path / "C999"
    from data.v3.seeds.derive import derive

    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C999")[0]
    prompt_id = prompt["prompt_id"]
    _write_jsonl(directory / "prompts.jsonl", [prompt])
    _write_jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt_id, "attempt": 1, "exact_gold": True,
        "answer": prompt["gold"]["value"], "model": "ergo", "status": "ok",
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }])
    _write_jsonl(directory / "seeds.jsonl", [])
    _write_jsonl(directory / "rejections.jsonl", [])
    prompt_hash = _prompt_hash([prompt_id])
    _write_json(directory / "build_report.json", {
        "round": "C999", "namespace": "C999", "prompt_ids_sha256": prompt_hash,
        "exclusions_sha256": "0" * 64, "reservation": None, "models": ["ergo"],
    })
    _write_json(directory / "generation_report.json", {})
    _write_json(directory / "screen_report.json", {})
    producer = Producer.__new__(Producer)
    producer.cfg = {"release_reservation_on_complete": False}
    producer.models = ["ergo"]
    producer.state_path = tmp_path / "producer-state.json"
    producer.log_path = tmp_path / "producer.log"
    batch = {
        "round": "C999", "namespace": "C999", "dir": str(directory),
        "status": "generating", "by_task": {"choice": 1}, "prompt_ids_sha256": prompt_hash,
    }
    producer.complete(batch, {"batches": [batch]})
    manifest_path = directory / "admission" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert batch["admission_manifest_sha256"] == _sha(manifest_path)
    assert batch["admission_manifest_content_sha256"] == manifest["content_sha256"]
    assert batch["admission_manifest_sha256"] is not None


def _rehash_generation_evidence(case, rows) -> None:
    from data.v3.seeds.admission import build_admission_manifest

    directory = case["directory"]
    generation_path = directory / "generations.jsonl"
    _write_jsonl(generation_path, rows)
    manifest_path = directory / "admission" / "manifest.json"
    if manifest_path.exists():
        local = build_admission_manifest(directory)
        body = {key: value for key, value in local.items()
                if key not in {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}}
        digest_body = sha256_json(body)
        local["manifest_sha256"] = digest_body
        local["content_sha256"] = digest_body
        _write_json(manifest_path, local)
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["artifact_sha256"]["generations.jsonl"] = _sha(generation_path)
    if manifest_path.exists():
        report["artifact_sha256"]["admission/manifest.json"] = _sha(manifest_path)
    _write_json(report_path, report)


def test_empty_and_contradictory_generation_ledgers_fail_even_when_rehashed(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C012", {"choice": 2})
    _rehash_generation_evidence(case, [])
    with pytest.raises(AdmissionError, match="independent generation verification failed"):
        _producer(root, artifacts).admission_index()

    root2 = tmp_path / "admissions2"
    artifacts2 = tmp_path / "batches2"
    case = _write_seed_case(root2, artifacts2, "C013", {"choice": 2})
    rows = [json.loads(line) for line in (case["directory"] / "generations.jsonl").read_text().splitlines()]
    rows[0]["answer"] = "deliberately wrong"
    rows[0]["exact_gold"] = True
    _rehash_generation_evidence(case, rows)
    with pytest.raises(AdmissionError, match="not independently exact"):
        _producer(root2, artifacts2).admission_index()


def test_generation_verifier_prefers_recomputed_exact_attempt(tmp_path):
    from data.v3.seeds.verify import recompute_gold, verify_generations

    case = _write_seed_case(tmp_path / "admissions", tmp_path / "batches", "C014", {"choice": 1})
    prompt = case["prompts"][0]
    correct = {
        "prompt_id": prompt["prompt_id"], "attempt": 1, "status": "ok",
        "answer": prompt["gold"]["value"], "exact_gold": False,
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }
    wrong = dict(correct, attempt=2, answer="wrong", exact_gold=True)
    result = verify_generations([prompt], [correct, wrong])
    assert result["exact_ids"] == {prompt["prompt_id"]} and not result["failed_ids"]
    assert result["latest"][prompt["prompt_id"]]["attempt"] == 1
    result = verify_generations([prompt], [dict(correct, answer="wrong"), dict(correct, attempt=2)])
    assert result["exact_ids"] == {prompt["prompt_id"]} and not result["failed_ids"]
    forged_prompt = dict(prompt, gold=dict(prompt["gold"], value="forged"))
    with pytest.raises(ValueError, match="gold value mismatch"):
        recompute_gold(forged_prompt)


def test_partial_admission_uses_report_stage_rejection_evidence(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C015", {"choice": 2})
    manifest = json.loads(json.dumps(case["manifest"]))
    rejected = manifest["rows"][0]
    rejected["state"] = "rejected"
    rejected["reason"] = "protected_test"
    rejected.pop("split", None)
    manifest = seal(manifest)
    manifest_path = case["report_dir"] / "m3-split.json"
    _write_json(manifest_path, manifest)
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report.update({
        "registry_accepted": 1,
        "accepted_by_type": {"choice": 1},
        "accepted_by_split": {"train": 1},
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": _sha(manifest_path),
    })
    _write_json(report_path, report)
    rejected_id = rejected["row_id"]
    _write_jsonl(case["report_dir"] / "rejected.jsonl", [{"id": rejected_id, "reason": "protected_test"}])
    # Build-time rejections deliberately stay empty; report-stage evidence is authoritative.
    assert (case["directory"] / "rejections.jsonl").read_text() == ""
    _, total = _producer(root, artifacts).admission_index()
    assert total == {"choice": 1}
    _write_jsonl(case["report_dir"] / "rejected.jsonl", [])
    with pytest.raises(AdmissionError, match="report-stage rejection evidence"):
        _producer(root, artifacts).admission_index()


def test_release_reservation_handles_new_active_after_historical_release(tmp_path):
    from data.v3.shared_ledger import ReservationLedger

    path = tmp_path / "reservations.json"
    ledger = ReservationLedger(path)
    reservation = dict(round="C999", prefix="C999", prompt_ids_sha256="a" * 64,
                       models=["ergo"], owner="test", prompts=1, shards=1)
    ledger.reserve(**reservation)
    ledger.release(round="C999", owner="test")
    ledger.reserve(**reservation)
    assert [entry["status"] for entry in ledger.entries()] == ["released", "active"]
    producer = Producer.__new__(Producer)
    producer.cfg = {"release_reservation_on_complete": True, "owner": "test"}
    producer.ledger = path
    batch = {"round": "C999"}
    producer._release_reservation(batch)
    assert batch["reservation_released"] is True
    assert [entry["status"] for entry in ledger.entries()] == ["released", "released"]
    producer._release_reservation(batch)


def _failed_build_producer(tmp_path: Path, max_attempts: int = 2) -> Producer:
    producer = Producer.__new__(Producer)
    producer.root = tmp_path
    producer.repo = tmp_path
    producer.cfg = {
        "min_batch": 1, "prompts_per_batch": 2, "enabled_tasks": ["choice"],
        "max_build_attempts": max_attempts, "namespace_prefix": "C", "seed": 100,
        "max_template_share": 0.3, "owner": "test", "sources": {},
    }
    producer.targets = {"choice": 10, "noul": 10, "score": 10}
    producer.yields = {"choice": 1.0, "noul": 1.0, "score": 1.0}
    producer.models = ["ergo"]
    producer.env = {}
    producer.ledger = tmp_path / "reservations.json"
    producer.state_path = tmp_path / "producer-state.json"
    producer.log_path = tmp_path / "producer.log"
    producer.stop_path = tmp_path / "STOP"
    return producer


def test_failed_build_archives_attempts_and_advances_after_terminal(tmp_path, monkeypatch):
    from types import SimpleNamespace

    producer = _failed_build_producer(tmp_path)
    calls = []

    def strict_shortfall(command, **kwargs):
        round_id = command[command.index("--namespace") + 1]
        seed = int(command[command.index("--seed") + 1])
        calls.append((round_id, seed))
        directory = Path(command[command.index("--out") + 1])
        directory.mkdir()
        (directory / "sentinel.txt").write_text(f"seed={seed}")
        _write_json(Path(str(directory) + ".failed.json"), {
            "round": round_id, "namespace": round_id, "seed": seed,
            "expected": 2, "kept": 1, "rejections": [],
        })
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr("data.v3.seeds.producer.subprocess.run", strict_shortfall)
    state = {"next_seq": 15, "batches": []}
    admitted = {"choice": 0, "noul": 0, "score": 0}
    assert producer.build_next(state, admitted) is False
    assert state["next_seq"] == 16
    assert (tmp_path / "C015.attempt-1-failed" / "sentinel.txt").read_text() == "seed=115"
    assert (tmp_path / "C015.attempt-1.failed.json").is_file()
    assert (tmp_path / "C015" / "sentinel.txt").read_text() == "seed=116"
    assert (tmp_path / "C015.failed.json").is_file()
    assert producer.build_next(state, admitted) is False
    assert state["next_seq"] == 17
    assert calls == [("C015", 115), ("C015", 116), ("C016", 116), ("C016", 117)]
    assert [batch["status"] for batch in state["batches"]] == ["failed", "failed"]
    assert all(batch["terminal"] for batch in state["batches"])
    assert len(list(tmp_path.glob("C01[56].failed-*.json"))) == 2


def test_existing_build_directory_is_preserved_and_blocked(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    directory = tmp_path / "C015"
    directory.mkdir()
    sentinel = directory / "sentinel.txt"
    sentinel.write_text("do not delete")

    def unexpected_run(*args, **kwargs):
        raise AssertionError("build must not run over an existing directory")

    monkeypatch.setattr("data.v3.seeds.producer.subprocess.run", unexpected_run)
    state = {"next_seq": 15, "batches": []}
    admitted = {"choice": 0, "noul": 0, "score": 0}
    assert producer.build_next(state, admitted) is False
    assert sentinel.read_text() == "do not delete"
    assert state["next_seq"] == 15 and state["batches"][0]["status"] == "blocked"
    assert producer.build_next(state, admitted) is False
    assert len(state["batches"]) == 1 and sentinel.read_text() == "do not delete"


def test_stop_prevents_recovery_from_relaunching_dead_generation(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0})
    directory = tmp_path / "C017"
    directory.mkdir()
    state = {"next_seq": 18, "batches": [{
        "round": "C017", "namespace": "C017", "dir": str(directory),
        "status": "generating", "pid": 3823151, "generate_rounds": 3,
    }]}
    original = json.loads(json.dumps(state))
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.stop_path.write_text("")

    def unexpected_recovery(value):
        raise AssertionError("STOP must be checked before dead-generation recovery")

    producer._recover_batches = unexpected_recovery
    producer.launch_generate = lambda *args: (_ for _ in ()).throw(
        AssertionError("STOP must not launch generation"))
    monkeypatch.setattr("data.v3.seeds.producer.pid_alive", lambda pid: False)
    assert producer.run() == 0
    assert state == original
    assert list(directory.iterdir()) == []


def test_stop_leaves_existing_child_untouched_without_sleeping(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0})
    state = {"next_seq": 18, "batches": [{
        "round": "C017", "namespace": "C017", "dir": str(tmp_path / "C017"),
        "status": "generating", "pid": 3823151, "generate_rounds": 3,
        "pid_start_ticks": 100, "pid_command_sha256": "a" * 64,
    }]}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.stop_path.write_text("")
    producer._recover_batches = lambda value: (_ for _ in ()).throw(
        AssertionError("STOP must not recover a child"))
    monkeypatch.setattr("data.v3.seeds.producer.pid_alive", lambda *args, **kwargs: True)
    monkeypatch.setattr("data.v3.seeds.producer.time.sleep", lambda seconds: (_ for _ in ()).throw(
        AssertionError("STOP must precede PID waiting")))
    assert producer.run() == 0
    assert state["batches"][0]["pid"] == 3823151


def test_verified_live_child_is_awaited_without_stop(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 7})
    state = {"next_seq": 18, "batches": [{
        "round": "C017", "namespace": "C017", "dir": str(tmp_path / "C017"),
        "status": "generating", "pid": 3823151, "generate_rounds": 3,
        "pid_start_ticks": 100, "pid_command_sha256": "a" * 64,
    }]}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer._recover_batches = lambda value: (_ for _ in ()).throw(
        AssertionError("live child must not be recovered"))
    calls = []

    def alive(pid, **kwargs):
        calls.append((pid, kwargs))
        return True

    def stop_after_sleep(seconds):
        assert seconds == 7
        producer.stop_path.write_text("")

    monkeypatch.setattr("data.v3.seeds.producer.pid_alive", alive)
    monkeypatch.setattr("data.v3.seeds.producer.time.sleep", stop_after_sleep)
    assert producer.run() == 0
    assert calls == [(3823151, {"start_ticks": 100, "command_sha256": "a" * 64})]
    assert state["batches"][0]["pid"] == 3823151

def test_live_pid_on_built_batch_is_an_error_even_with_stop(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0})
    state = {"next_seq": 18, "batches": [{
        "round": "C017", "namespace": "C017", "dir": str(tmp_path / "C017"),
        "status": "built", "pid": 3823151,
    }]}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.stop_path.write_text("")
    producer._recover_batches = lambda value: (_ for _ in ()).throw(
        AssertionError("inconsistent live built PID must not be recovered"))
    monkeypatch.setattr("data.v3.seeds.producer.pid_alive", lambda *args, **kwargs: True)
    assert producer.run() == 2
    assert state["batches"][0]["status"] == "built"


def test_stop_during_build_is_caught_without_generation_launch(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0, "require_admission_before_next": False})
    state = {"next_seq": 18, "batches": []}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.admission_index = lambda: ({}, {})
    producer.refresh_admissions = lambda value, index: False

    def stop_during_build(value, admitted):
        batch = {"round": "C018", "namespace": "C018", "dir": str(tmp_path / "C018"),
                 "status": "built", "pid": None}
        value["batches"].append(batch)
        value["next_seq"] = 19
        producer.stop_path.write_text("")
        producer.launch_generate(batch, value)
        return True

    producer.build_next = stop_during_build
    monkeypatch.setattr("data.v3.seeds.producer.subprocess.Popen",
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            AssertionError("STOP during build must not launch generation")))
    assert producer.run() == 2
    assert state["batches"][0]["status"] == "built"
    assert state["batches"][0]["pid"] is None


def test_run_continues_after_persisted_source_exhaustion(tmp_path, monkeypatch):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0, "require_admission_before_next": False, "max_batches": 0})
    state = {"next_seq": 15, "batches": []}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer._recover_batches = lambda value: None
    producer.admission_index = lambda: ({}, {"choice": 0, "noul": 0, "score": 0})
    producer.refresh_admissions = lambda value, index: False
    calls = []

    class StopLoop(Exception):
        pass

    def build_next(value, admitted):
        calls.append(value["next_seq"])
        if len(calls) == 1:
            value["next_seq"] += 1
            value["batches"].append({"round": "C015", "status": "failed", "terminal": True,
                                      "reason": "strict build shortfall after 2 attempts"})
            return False
        raise StopLoop

    producer.build_next = build_next
    monkeypatch.setattr("data.v3.seeds.producer.time.sleep", lambda seconds: None)
    with pytest.raises(StopLoop):
        producer.run()
    assert calls == [15, 16]


def _zero_accepted_network_case(root: Path, artifacts: Path, batch_id: str):
    case = _write_seed_case(root, artifacts, batch_id, {"choice": 2})
    directory = case["directory"]
    prompt_ids = [prompt["prompt_id"] for prompt in case["prompts"]]
    rows = []
    for prompt in case["prompts"]:
        for attempt in range(1, 4):
            rows.append({
                "prompt_id": prompt["prompt_id"], "attempt": attempt, "status": "network",
                "answer": None, "exact_gold": False,
                "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
            })
    _write_jsonl(directory / "generations.jsonl", rows)
    generation_report_path = directory / "generation_report.json"
    _write_json(generation_report_path, {
        "prompt_total": len(prompt_ids), "exact_gold": 0, "pending_after_run": 0,
        "attempts_this_run": len(prompt_ids), "errors_this_run": {"network": len(prompt_ids)},
    })
    complete_path = directory / "COMPLETE.json"
    complete = json.loads(complete_path.read_text())
    complete.update(exact_gold=0, failed_prompts=len(prompt_ids), failed_prompt_ids=prompt_ids)
    complete["files"] = {path.name: _sha(path) for path in directory.iterdir() if path.is_file()}
    _write_json(complete_path, complete)
    manifest = seal({**case["manifest"], "rows": []})
    manifest_path = case["report_dir"] / "m3-split.json"
    _write_json(manifest_path, manifest)
    _write_jsonl(case["report_dir"] / "rejected.jsonl", [
        {"id": prompt_id, "reason": "generation_or_gold_mismatch"} for prompt_id in prompt_ids
    ])
    local_path = directory / "admission" / "manifest.json"
    from data.v3.seeds.admission import build_admission_manifest
    local = build_admission_manifest(directory)
    assert local["independently_verified_total"] == 0
    for name in local["artifacts_sha256"]:
        local["artifacts_sha256"][name] = _sha(directory / name)
    body = {key: value for key, value in local.items()
            if key not in {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}}
    digest = sha256_json(body)
    local["manifest_sha256"] = digest
    local["content_sha256"] = digest
    _write_json(local_path, local)
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report.update({
        "registry_accepted": 0, "accepted_by_type": {}, "accepted_by_split": {},
        "independent_exact_gold": 0, "independent_failed": prompt_ids,
        "final_manifest_sha256": manifest["manifest_sha256"],
        "final_manifest_file_sha256": _sha(manifest_path),
    })
    for name in report["artifact_sha256"]:
        report["artifact_sha256"][name] = _sha(directory / name)
    _write_json(report_path, report)
    return case


@pytest.mark.parametrize("batch_id", ["C015", "C016"])
def test_zero_accepted_all_network_pass_is_not_releasable(tmp_path, batch_id):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _zero_accepted_network_case(root, artifacts, batch_id)
    producer = _producer(root, artifacts)
    with pytest.raises(AdmissionError, match="zero-accepted seed admission is not releasable"):
        producer.admission_index()
    state = _state_for(case, batch_id)
    producer._admission_records = {batch_id.lower(): {
        "kind": "seed", "registry_accepted": 0, "manifest_sha256": "0" * 64,
        "report_sha256": "0" * 64, "report_path": "fixture", "artifact_dir": str(case["directory"]),
        "prompt_ids_sha256": case["prompt_hash"],
    }}
    producer._held_batch_ids = set()
    with pytest.raises(AdmissionError, match="zero-accepted seed admission is not releasable"):
        producer.refresh_admissions(state, {})
    assert state["batches"][0]["admitted"] is False


def test_all_network_completion_honors_release_opt_out_without_complete(tmp_path):
    from data.v3.seeds.derive import derive

    directory = tmp_path / "C017"
    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C017")[0]
    _write_jsonl(directory / "prompts.jsonl", [prompt])
    _write_jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt["prompt_id"], "attempt": 3, "status": "network",
        "answer": None, "exact_gold": False,
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }])
    producer = Producer.__new__(Producer)
    producer.cfg = {"release_reservation_on_complete": False}
    producer.models = ["ergo"]
    producer.state_path = tmp_path / "producer-state.json"
    producer.log_path = tmp_path / "producer.log"
    batch = {
        "round": "C017", "namespace": "C017", "dir": str(directory), "status": "generating",
        "by_task": {"choice": 1}, "prompt_ids_sha256": _prompt_hash([prompt["prompt_id"]]),
        "pid": 12345,
    }
    with pytest.raises(AdmissionError, match="zero exact generations"):
        producer.complete(batch, {"batches": [batch]})
    assert batch["status"] == "failed" and batch["terminal"] is True
    assert batch["failure_category"] == "zero_exact_generation" and batch["pid"] is None
    assert not (directory / "COMPLETE.json").exists()
    assert not (directory / "admission" / "manifest.json").exists()



def test_schema_less_wave3_legacy_lane_is_separate_from_public_seed(tmp_path):
    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    _write_seed_case(root, artifacts, "C008", {"choice": 2})
    _write_legacy_case(root, "wave3-hs1", {"choice": 3})
    _write_legacy_case(root, "wave3-zero", {})

    index, total = _producer(root, artifacts).admission_index()
    assert set(index) == {"c008"}
    assert total == {"choice": 2}

    legacy_index, legacy_total = _producer(root, None, "wave3_legacy").admission_index()
    assert legacy_index == {"wave3-hs1": {"choice": 3}, "wave3-zero": {}}
    assert legacy_total == {"choice": 3}


def test_zero_legacy_wave3_cannot_admit_public_seed_state(tmp_path):
    root = tmp_path / "admissions"
    _write_legacy_case(root, "wave3-zero", {})
    producer = _producer(root, None)
    index, _ = producer.admission_index()
    state = {"batches": [{
        "round": "wave3-zero", "namespace": "wave3-zero",
        "dir": str(tmp_path / "wave3-zero"), "status": "complete",
        "admitted": False, "prompt_ids_sha256": "0" * 64, "by_task": {},
    }]}
    assert producer.refresh_admissions(state, index) is False
    assert state["batches"][0]["admitted"] is False


def test_zero_exact_completion_releases_active_reservation_once(tmp_path, monkeypatch):
    from data.v3.seeds.derive import derive
    from data.v3.shared_ledger import ReservationLedger

    directory = tmp_path / "C017"
    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C017")[0]
    _write_jsonl(directory / "prompts.jsonl", [prompt])
    _write_jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt["prompt_id"], "attempt": 3, "status": "network",
        "answer": None, "exact_gold": False,
        "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }])
    ledger_path = tmp_path / "reservations.json"
    ledger = ReservationLedger(ledger_path)
    ledger.reserve(round="C017", prefix="C017", prompt_ids_sha256="a" * 64,
                   models=["ergo"], owner="test", prompts=1, shards=1)
    original_release = ReservationLedger.release
    releases = []

    def counted_release(self, **kwargs):
        releases.append(kwargs)
        return original_release(self, **kwargs)

    monkeypatch.setattr(ReservationLedger, "release", counted_release)
    producer = Producer.__new__(Producer)
    producer.cfg = {"release_reservation_on_complete": True, "owner": "test"}
    producer.ledger = ledger_path
    producer.models = ["ergo"]
    producer.state_path = tmp_path / "producer-state.json"
    producer.log_path = tmp_path / "producer.log"
    batch = {
        "round": "C017", "namespace": "C017", "dir": str(directory), "status": "generating",
        "by_task": {"choice": 1}, "prompt_ids_sha256": _prompt_hash([prompt["prompt_id"]]),
        "pid": 12345,
    }
    with pytest.raises(AdmissionError, match="zero exact generations"):
        producer.complete(batch, {"batches": [batch]})
    assert len(releases) == 1
    assert [entry["status"] for entry in ledger.entries()] == ["released"]
    assert batch["reservation_released"] is True
    assert batch["status"] == "failed" and batch["terminal"] is True
    assert batch["failure_category"] == "zero_exact_generation" and batch["pid"] is None
    assert producer.load()["batches"][0]["status"] == "failed"
    assert not (directory / "COMPLETE.json").exists()
    assert not (directory / "admission" / "manifest.json").exists()


def test_zero_exact_release_failure_preserves_terminal_state(tmp_path):
    from data.v3.seeds.derive import derive

    directory = tmp_path / "C017"
    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C017")[0]
    _write_jsonl(directory / "prompts.jsonl", [prompt])
    _write_jsonl(directory / "generations.jsonl", [{
        "prompt_id": prompt["prompt_id"], "attempt": 3, "status": "network",
        "answer": None, "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest(),
    }])
    producer = Producer.__new__(Producer)
    producer.cfg = {"release_reservation_on_complete": True}
    producer.models = ["ergo"]
    producer.state_path = tmp_path / "producer-state.json"
    producer.log_path = tmp_path / "producer.log"
    batch = {"round": "C017", "namespace": "C017", "dir": str(directory),
             "status": "generating", "by_task": {"choice": 1}, "pid": 12345}

    def fail_release(value):
        raise OSError("ledger unavailable")

    producer._release_reservation = fail_release
    with pytest.raises(AdmissionError, match="reservation release failed"):
        producer.complete(batch, {"batches": [batch]})
    assert batch["status"] == "failed" and batch["terminal"] is True
    assert batch["failure_category"] == "zero_exact_generation"
    assert "ledger unavailable" in batch["reservation_release_error"]
    saved = producer.load()["batches"][0]
    assert saved["status"] == "failed" and saved["terminal"] is True
    assert "ledger unavailable" in saved["reservation_release_error"]
    assert not (directory / "COMPLETE.json").exists()


def test_restart_zero_exact_failure_blocks_before_admission_and_build(tmp_path):
    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0, "require_admission_before_next": True})
    state = {"next_seq": 15, "batches": [{
        "round": "C014", "namespace": "C014", "dir": str(tmp_path / "C014"),
        "status": "failed", "terminal": True, "failure_category": "zero_exact_generation",
        "admitted": False, "by_task": {"choice": 1},
    }]}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.admission_index = lambda: (_ for _ in ()).throw(
        AssertionError("terminal generation failure must block before admission refresh"))
    producer.build_next = lambda *args: (_ for _ in ()).throw(
        AssertionError("terminal generation failure must block before build"))
    assert producer.run() == 0
    assert state["next_seq"] == 15


def _manifest_generation_case(tmp_path: Path, prompts, rows, batch_id="C020"):
    from data.v3.seeds.admission import build_admission_manifest

    directory = tmp_path / batch_id
    _write_jsonl(directory / "prompts.jsonl", prompts)
    _write_jsonl(directory / "generations.jsonl", rows)
    prompt_hash = _prompt_hash([prompt["prompt_id"] for prompt in prompts])
    _write_json(directory / "build_report.json", {
        "round": batch_id, "namespace": batch_id, "prompt_ids_sha256": prompt_hash,
        "exclusions_sha256": "0" * 64, "reservation": None, "models": ["ergo"],
    })
    return directory, build_admission_manifest(directory)


def _generation(prompt, attempt, status, answer, exact_gold):
    return {"prompt_id": prompt["prompt_id"], "attempt": attempt, "status": status,
            "answer": answer, "exact_gold": exact_gold, "model": "ergo",
            "prompt_sha256": hashlib.sha256(prompt["state"].encode()).hexdigest()}


def test_exact_attempt_selection_is_shared_and_ignores_ledger_flags(tmp_path):
    from data.v3.seeds.derive import derive
    from data.v3.seeds.run import _latest_attempts
    from data.v3.seeds.verify import latest_generations, verify_generations

    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C020")[0]
    rows = [_generation(prompt, 1, "ok", prompt["gold"]["value"], False),
            _generation(prompt, 2, "network", None, True)]
    expected = verify_generations([prompt], rows)
    assert expected["exact_ids"] == {prompt["prompt_id"]}
    assert expected["latest"][prompt["prompt_id"]]["attempt"] == 1
    assert latest_generations(rows, [prompt])[prompt["prompt_id"]]["attempt"] == 1
    assert _latest_attempts(rows, [prompt])[prompt["prompt_id"]]["attempt"] == 1
    _, manifest = _manifest_generation_case(tmp_path, [prompt], rows)
    assert manifest["independently_verified_total"] == 1
    assert manifest["failures"] == []

    conflicting = [rows[0], dict(rows[0], answer="conflicting")]
    for operation in (
        lambda: verify_generations([prompt], conflicting),
        lambda: latest_generations(conflicting, [prompt]),
        lambda: _latest_attempts(conflicting, [prompt]),
    ):
        with pytest.raises(ValueError, match="conflicting duplicate"):
            operation()
    with pytest.raises(ValueError, match="conflicting duplicate"):
        _manifest_generation_case(tmp_path / "conflicting", [prompt], conflicting)


def test_score_verification_uses_live_rounding_and_type_semantics(tmp_path):
    from data.v3.seeds.derive import derive
    from data.v3.seeds.run import check_gold
    from data.v3.seeds.verify import verify_generations

    prompts = derive(_seeds(), {"choice": 0, "noul": 0, "score": 12},
                     seed=9, max_template_share=1.0, namespace="C021")
    prompt = next(row for row in prompts if row["gold"]["value"] == 0.3333)
    rounded = _generation(prompt, 1, "ok", 0.33334, False)
    assert check_gold(prompt, 0.33334) is True
    assert verify_generations([prompt], [rounded])["exact_ids"] == {prompt["prompt_id"]}
    _, manifest = _manifest_generation_case(tmp_path / "rounded", [prompt], [rounded], "C021")
    assert manifest["independently_verified_total"] == 1

    integral = next(row for row in prompts if row["gold"]["value"] == 1.0)
    assert check_gold(integral, 1) is True
    assert verify_generations([integral], [_generation(integral, 1, "ok", 1, False)])["exact_ids"]
    for invalid in (True, float("nan"), float("inf"), float("-inf")):
        assert check_gold(integral, invalid) is False
        assert verify_generations(
            [integral], [_generation(integral, 1, "ok", invalid, True)]
        )["failed_ids"] == {integral["prompt_id"]}

    count_prompt = dict(prompt, gold={"kind": "program_gold", "check": "exact_count_match", "value": 1})
    float_count = _generation(count_prompt, 1, "ok", 1.0, True)
    assert check_gold(count_prompt, 1.0) is False
    assert verify_generations([count_prompt], [float_count])["failed_ids"] == {prompt["prompt_id"]}
    _, count_manifest = _manifest_generation_case(
        tmp_path / "count", [count_prompt], [float_count], "C022")
    assert count_manifest["independently_verified_total"] == 0


def _delimiter_seeds():
    from data.v3.seeds import adapters as A

    seeds = _seeds()
    for seed in seeds:
        seed["attrs"] = {key: f"{value} and {value}; {value}"
                         for key, value in seed["attrs"].items()}
        seed["record_sha256"] = A.sha256_json(
            {key: value for key, value in seed.items() if key != "record_sha256"})
    return seeds


def test_condition_delimiters_recompute_across_derive_verify_and_admission(tmp_path):
    import copy
    from data.v3.seeds.derive import derive
    from data.v3.seeds.schema import validate_question, validate_seed
    from data.v3.seeds.verify import recompute_gold, verify_generations

    seeds = _delimiter_seeds()
    assert all(validate_seed(seed) == [] for seed in seeds)
    prompts = derive(seeds, {"choice": 2, "noul": 2, "score": 2},
                     seed=7, max_template_share=1.0, namespace="C023")
    assert len(prompts) == 6
    assert all(validate_question(prompt) == [] for prompt in prompts)
    for prompt in prompts:
        assert recompute_gold(prompt) == prompt["gold"]["value"]
        legacy = copy.deepcopy(prompt)
        legacy.pop("constraint_attrs", None)
        assert recompute_gold(legacy) == legacy["gold"]["value"]
        reordered = copy.deepcopy(prompt)
        reordered["constraint_attrs"] = dict(reversed(list(reordered["constraint_attrs"].items())))
        assert recompute_gold(reordered) == reordered["gold"]["value"]
    rows = [_generation(prompt, 1, "ok", prompt["gold"]["value"], False) for prompt in prompts]
    assert verify_generations(prompts, rows)["exact_ids"] == {
        prompt["prompt_id"] for prompt in prompts
    }
    _, manifest = _manifest_generation_case(tmp_path, prompts, rows, "C023")
    assert manifest["independently_verified_total"] == len(prompts)

    malformed = copy.deepcopy(prompts[0])
    key = next(iter(malformed["constraint_attrs"]))
    malformed["constraint_attrs"][key] = "forged value"
    with pytest.raises(ValueError, match="constraint_attrs"):
        recompute_gold(malformed)


def test_stop_precedes_pid_wait_and_process_identity_rejects_reuse(tmp_path, monkeypatch):
    from data.v3.seeds import producer as producer_module

    producer = _failed_build_producer(tmp_path)
    producer.cfg.update({"poll_seconds": 0})
    state = {"next_seq": 18, "batches": [{
        "round": "C017", "namespace": "C017", "dir": str(tmp_path / "C017"),
        "status": "generating", "pid": 3823151, "generate_rounds": 3,
        "pid_start_ticks": 100, "pid_command_sha256": "a" * 64,
    }]}
    producer.load = lambda: state
    producer.save = lambda value: None
    producer.log = lambda message: None
    producer.stop_path.write_text("")
    real_pid_alive = producer_module.pid_alive
    monkeypatch.setattr(producer_module, "pid_alive", lambda *args, **kwargs: True)
    monkeypatch.setattr(producer_module.time, "sleep", lambda seconds: (_ for _ in ()).throw(
        AssertionError("STOP must be handled before sleeping for a PID")))
    assert producer.run() == 0
    assert state["batches"][0]["pid"] == 3823151

    monkeypatch.setattr(producer_module, "pid_alive", real_pid_alive)
    identity = {"start_ticks": 100, "command_sha256": "a" * 64}
    monkeypatch.setattr(producer_module, "_process_identity", lambda pid: identity)
    assert producer_module.pid_alive(3823151, start_ticks=100, command_sha256="a" * 64) is True
    assert producer_module.pid_alive(3823151, start_ticks=99, command_sha256="a" * 64) is False
    with pytest.raises(AdmissionError, match="command"):
        producer_module.pid_alive(3823151, start_ticks=100, command_sha256="b" * 64)
    with pytest.raises(AdmissionError, match="identity"):
        producer_module.pid_alive(3823151)

    def uncertain(pid):
        raise OSError("proc unavailable")

    monkeypatch.setattr(producer_module, "_process_identity", uncertain)
    with pytest.raises(AdmissionError, match="identity"):
        producer_module.pid_alive(3823151, start_ticks=100, command_sha256="a" * 64)



def test_launch_generate_records_verified_child_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    producer = _failed_build_producer(tmp_path)
    producer.rate_file = tmp_path / "rate.json"
    state = {"next_seq": 19, "batches": []}
    batch = {"round": "C018", "namespace": "C018", "dir": str(tmp_path / "C018"),
             "status": "built", "generate_rounds": 0}
    state["batches"].append(batch)
    monkeypatch.setattr("data.v3.seeds.producer.subprocess.Popen",
                        lambda *args, **kwargs: SimpleNamespace(pid=4242))
    monkeypatch.setattr("data.v3.seeds.producer._process_identity", lambda pid: {
        "start_ticks": 12345, "command_sha256": "b" * 64,
    })
    producer.launch_generate(batch, state)
    assert batch["status"] == "generating" and batch["pid"] == 4242
    assert batch["pid_start_ticks"] == 12345
    assert batch["pid_command_sha256"] == "b" * 64
    saved = producer.load()["batches"][0]
    assert saved["pid_start_ticks"] == 12345
    assert saved["pid_command_sha256"] == "b" * 64


def test_run_report_verify_and_manifest_share_exact_attempt_without_requests(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from data.v3.seeds.admission import build_admission_manifest
    from data.v3.seeds.derive import derive
    from data.v3.seeds.run import _run
    from data.v3.seeds.verify import verify_generations

    directory = tmp_path / "C024"
    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C024")[0]
    rows = [_generation(prompt, 1, "ok", prompt["gold"]["value"], False),
            _generation(prompt, 2, "network", None, True)]
    for row in rows:
        row.update(task=prompt["task"], source_name=prompt["source_name"],
                   template_id=prompt["template_id"], latency_s=0.1,
                   started_monotonic=1.0)
    _write_jsonl(directory / "prompts.jsonl", [prompt])
    _write_jsonl(directory / "generations.jsonl", rows)
    _write_json(directory / "build_report.json", {
        "round": "C024", "namespace": "C024",
        "prompt_ids_sha256": _prompt_hash([prompt["prompt_id"]]),
        "exclusions_sha256": "0" * 64, "reservation": None, "models": ["ergo"],
    })
    args = SimpleNamespace(
        dir=str(directory), models="ergo", n=0, rate=1, timeout=1.0,
        max_tokens=16, max_attempts=3, retries=0, only_failures=False,
        reasoning_effort=None, shared_rate_file=None, shared_rate_per_s=18.0,
        shared_rate_burst=None, provider_state=None, circuit_threshold=5,
        circuit_cooldown_s=60,
    )
    monkeypatch.setenv("LLM_API_KEY", "offline-test")
    monkeypatch.setattr("data.generator_allowlist.require_allowed_generator", lambda model: None)
    # Pin the clock: cumulative rates include the historical exact attempt and
    # must not depend on the CI runner's uptime or monotonic-clock origin.
    monkeypatch.setattr("data.v3.seeds.run.time.monotonic", lambda: 101.0)

    class NoRequests:
        def post(self, *args, **kwargs):
            raise AssertionError("exact attempt must not be requested again")

    monkeypatch.setattr("data.v3.gateway.TunnelTransport", NoRequests)
    assert asyncio.run(_run(args)) == 0
    assert len((directory / "generations.jsonl").read_text().splitlines()) == 2
    report = json.loads((directory / "generation_report.json").read_text())
    assert report["exact_gold"] == 1 and report["pending_after_run"] == 0
    assert report["attempts_this_run"] == 0
    assert report["by_model"]["ergo"]["exact_attempts"] == 1
    assert report["accepted_per_min"] == 0.0
    assert report["cumulative_elapsed_s"] == 100.0
    assert report["cumulative_requests_per_min"] == 1.2
    # One independently exact historical attempt / 100 seconds, despite the
    # misleading ledger exact_gold flags on the two input rows.
    assert report["cumulative_accepted_per_min"] == 0.6
    assert verify_generations([prompt], rows)["exact_ids"] == {prompt["prompt_id"]}
    assert build_admission_manifest(directory)["independently_verified_total"] == 1


def test_typed_conflicting_duplicate_and_local_manifest_count_mismatch(tmp_path):
    from data.v3.seeds.derive import derive
    from data.v3.seeds.verify import verify_generations

    prompt = derive(_seeds(), {"choice": 1, "noul": 0, "score": 0},
                    max_template_share=1.0, namespace="C025")[0]
    first = _generation(prompt, 1, "ok", prompt["gold"]["value"], False)
    first["metadata"] = {"value": 1}
    second = dict(first, metadata={"value": True})
    assert first == second
    with pytest.raises(ValueError, match="conflicting duplicate"):
        verify_generations([prompt], [first, second])

    root = tmp_path / "admissions"
    artifacts = tmp_path / "batches"
    case = _write_seed_case(root, artifacts, "C025", {"choice": 1})
    local_path = case["directory"] / "admission" / "manifest.json"
    local = json.loads(local_path.read_text())
    local["independently_verified_total"] = 2
    _write_json(local_path, local)
    report_path = case["report_dir"] / "admission-verification.json"
    report = json.loads(report_path.read_text())
    report["artifact_sha256"]["admission/manifest.json"] = _sha(local_path)
    _write_json(report_path, report)
    with pytest.raises(AdmissionError, match="generation counts mismatch"):
        _producer(root, artifacts).admission_index()


def test_direct_build_next_honors_persistent_zero_exact_blocker(tmp_path):
    producer = _failed_build_producer(tmp_path)
    state = {"next_seq": 15, "batches": [{
        "round": "C014", "status": "failed", "terminal": True,
        "failure_category": "zero_exact_generation",
    }]}
    assert producer.build_next(state, {"choice": 0}) is False
    assert state["next_seq"] == 15 and len(state["batches"]) == 1



def test_missing_or_malformed_worker_pid_fails_closed(tmp_path):
    from data.v3.seeds.producer import _batch_pid_alive

    for batch in (
        {"round": "C026", "pid": None},
        {"round": "C026", "pid": True},
        {"round": "C026", "pid": 123, "pid_start_ticks": True},
        {"round": "C026", "pid": 123, "pid_command_sha256": "not-a-hash"},
    ):
        with pytest.raises(AdmissionError):
            _batch_pid_alive(batch)

    producer = _failed_build_producer(tmp_path)
    state = {"next_seq": 27, "batches": [{
        "round": "C026", "namespace": "C026", "dir": str(tmp_path / "C026"),
        "status": "generating", "pid": None,
    }]}
    with pytest.raises(AdmissionError, match="no worker PID"):
        producer._recover_batches(state)
