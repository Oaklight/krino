"""Read-only real-artifact restoration checks; run on lambda10 with repo on sys.path.

Usage: python3 -I tests/test_v3_restoration_real_artifacts.py /path/to/controller-repo
The script writes temporary report copies only beneath a fresh TemporaryDirectory and never calls
an admission writer. It expects the deployed layout under ~/ml_lab/krino/v3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(REPO))

from data.v3 import seed_scenario_admission as seed
from data.v3 import persistent_admission_worker as worker
from data.v3.legacy_reconciliation import reconcile_legacy_report

BASE = Path.home() / "ml_lab/krino/v3"
WAVE = BASE / "wave3_alcf"
PUBLIC = BASE / "public_seeds"
RECIPE = WAVE / "main-1305e70d/repo/data/v3/recipe.v3.3.json"
CHECKPOINT = WAVE / "shared/wave3-canonical-admission-totals-2026-12-25.json"
SNAPSHOT_MANIFEST = WAVE / "snapshots/v3-checkpoint1-20840/manifest.json"
RESULTS: list[tuple[str, str]] = []


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(name: str, detail: str) -> None:
    RESULTS.append((name, detail))
    print(f"PASS {name}: {detail}")


def batch_dir(batch: str) -> Path:
    if batch == "SCALE001":
        return PUBLIC / "SCALE001"
    if batch.startswith("wave3-"):
        return WAVE / f"{batch}-merged"
    return PUBLIC / ("controller" if batch in {"C001", "C002", "C003", "C004", "C005", "C006"} else "continuous") / batch


def report_path(batch: str) -> Path:
    suffix = "registry-admitted" if batch.startswith("wave3-") else "admitted"
    return WAVE / f"{batch}-{suffix}/admission-verification.json"


def expect_rejected(name: str, function, match: str) -> None:
    try:
        function()
    except ValueError as exc:
        assert match in str(exc), (name, str(exc))
        record(name, str(exc))
    else:
        raise AssertionError(f"{name} was not rejected")


def main() -> None:
    assert RECIPE.is_file() and CHECKPOINT.is_file()
    original_snapshot_hash = sha(CHECKPOINT)
    original_stop = (PUBLIC / "continuous/STOP").read_bytes()
    # Keep temporary copies on local disk; NFS cleanup can race newly created files.
    with tempfile.TemporaryDirectory(prefix="krino-restoration-real-", dir="/tmp") as temporary:
        temp = Path(temporary)
        for batch, expected in (("C014", 120), ("SCALE001", 995)):
            path = report_path(batch)
            report = seed.verify_existing_admission(path, batch_dir(batch), path.parent, batch, RECIPE)
            assert report["registry_accepted"] == expected and report["independent_exact_gold"] == expected
            record(f"healthy_{batch}", f"accepted={expected} without sidecar")

        for batch in ("C015", "C016"):
            path = report_path(batch)
            expect_rejected(
                f"explicit_zero_{batch}",
                lambda path=path, batch=batch: seed.verify_existing_admission(path, batch_dir(batch), path.parent, batch, RECIPE),
                "explicit zero",
            )
            expect_rejected(
                f"worker_zero_{batch}",
                lambda batch=batch: worker._seed_decision(WAVE, batch, batch_dir(batch)),
                "explicit zero",
            )

        # Missing independent_exact_gold on a healthy report must fail without proof.
        batch = "C014"
        original_path = report_path(batch)
        original_report = json.loads(original_path.read_text())
        missing_report = dict(original_report)
        missing_report.pop("independent_exact_gold")
        missing_path = temp / "C014-missing.json"
        missing_path.write_text(json.dumps(missing_report, indent=1, sort_keys=True) + "\n")
        expect_rejected(
            "missing_field_without_sidecar",
            lambda: seed.verify_existing_admission(missing_path, batch_dir(batch), original_path.parent, batch, RECIPE),
            "missing legacy counts require a versioned reconciliation sidecar",
        )

        # The pure module binds expected_sha256 to the original report bytes.
        # A missing-field copy must fail checkpoint substitution, while the original
        # healthy report can be reconciled with canonical-totals evidence.
        original_hash = sha(original_path)
        result = reconcile_legacy_report(
            original_path, batch_dir(batch), original_path.parent,
            checkpoint_path=CHECKPOINT, expected_sha256=original_hash,
        )
        assert result["status"] == "verified", result
        reconstructed = result["evidence"]["reconstructed_fields"]
        assert reconstructed["independent_exact_gold"] == 120
        assert reconstructed["registry_accepted"] == 120
        assert result["restoration_authorized"] is False
        record("valid_reconciliation", f"status=verified exact=120 accepted=120 report_sha256={original_hash}")
        verified = seed.verify_existing_admission(
            original_path, batch_dir(batch), original_path.parent, batch, RECIPE,
            reconciliation_path=CHECKPOINT, reconciliation_sha256=original_hash,
            checkpoint_path=CHECKPOINT,
        )
        assert verified["registry_accepted"] == 120
        record("valid_reconciliation_existing_decision", "positive legacy counts verified with canonical checkpoint")

        # Full missing-count reconstruction through the real admission path.
        # Work only on a temporary production-shaped copy and a NEW checkpoint
        # bound to that copy; production report/checkpoint bytes stay untouched.
        production = temp / "v3"
        copied_wave = production / "wave3_alcf"
        copied_public = production / "public_seeds"
        copied_batch = copied_public / "continuous" / batch
        copied_batch.mkdir(parents=True)
        for artifact in (batch_dir(batch) / name for name in (
            "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
            "screen_report.json", "generation_report.json", "rejections.jsonl", "COMPLETE.json",
        )):
            if artifact.is_file():
                target = copied_batch / artifact.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(artifact.read_bytes())
        local_manifest = batch_dir(batch) / "admission" / "manifest.json"
        if local_manifest.is_file():
            target = copied_batch / "admission" / "manifest.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(local_manifest.read_bytes())
        copied_admitted = copied_wave / f"{batch}-admitted"
        copied_admitted.mkdir(parents=True)
        for name in ("m3-split.json",):
            (copied_admitted / name).write_bytes((original_path.parent / name).read_bytes())
        copied_report = dict(original_report)
        copied_report.pop("registry_accepted", None)
        copied_report.pop("independent_exact_gold", None)
        copied_path = copied_admitted / "admission-verification.json"
        copied_path.write_text(json.dumps(copied_report, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        copied_hash = sha(copied_path)
        checkpoint_data = json.loads(CHECKPOINT.read_text())
        for entry in checkpoint_data["public_batches"]:
            if entry.get("batch") == batch:
                entry["report_file_sha256"] = copied_hash
                entry["directory"] = copied_admitted.name
        copied_checkpoint = copied_wave / "shared" / CHECKPOINT.name
        copied_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        copied_checkpoint.write_text(json.dumps(checkpoint_data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        copied_recipe = copied_wave / "main-1305e70d/repo/data/v3/recipe.v3.3.json"
        copied_recipe.parent.mkdir(parents=True, exist_ok=True)
        copied_recipe.write_bytes(RECIPE.read_bytes())
        reconstructed = seed.verify_existing_admission(
            copied_path, copied_batch, copied_admitted, batch, copied_recipe,
            reconciliation_path=copied_checkpoint,
            reconciliation_sha256=copied_hash,
            checkpoint_path=copied_checkpoint,
        )
        assert reconstructed["batch_id"] == batch
        assert "registry_accepted" not in reconstructed
        assert "independent_exact_gold" not in reconstructed
        record(
            "missing_counts_reconstructed_end_to_end",
            f"batch={batch} copied_report_sha256={copied_hash} original_counts_preserved",
        )

        # Exercise the worker's complete read-only startup path on the same
        # production-shaped copy.  Discovery must not reject absent counts
        # before the hash-bound verifier gets a chance to reconstruct them.
        startup_args = argparse.Namespace(
            root=copied_wave,
            repo=REPO,
            reconciliation=copied_checkpoint,
            reconciliation_sha256=copied_hash,
            checkpoint=copied_checkpoint,
            seed_root=[copied_public],
            seed_namespace_prefix=[],
            seed_admission_script=REPO / "data/v3/seed_scenario_admission.py",
            seed_recipe=copied_recipe,
            seed_protected_dir=WAVE / "protected_refs",
            seed_protected_manifest=WAVE / "protected_hashes.json",
            seed_protected_hashes=WAVE / "protected_hashes.json",
        )
        known = worker.validate_startup_decisions(startup_args, [])
        assert known == [(copied_admitted / "m3-split.json").resolve()]
        record(
            "missing_counts_startup_reconstructed_end_to_end",
            f"batch={batch} known_manifests={len(known)} copied_report_sha256={copied_hash}",
        )

        expect_rejected(
            "hash_mismatched_sidecar",
            lambda: seed.verify_existing_admission(
                original_path, batch_dir(batch), original_path.parent, batch, RECIPE,
                reconciliation_path=CHECKPOINT, reconciliation_sha256="0" * 64,
                checkpoint_path=CHECKPOINT,
            ),
            "expected sidecar SHA256",
        )
        expect_rejected(
            "checkpoint_report_substitution",
            lambda: seed.verify_existing_admission(
                missing_path, batch_dir(batch), original_path.parent, batch, RECIPE,
                reconciliation_path=CHECKPOINT, reconciliation_sha256=sha(missing_path),
                checkpoint_path=CHECKPOINT,
            ),
            "checkpoint original report file hash mismatch",
        )

        # C017 has prompts/generations and zero exact but no COMPLETE; zero must win first.
        c017 = batch_dir("C017")
        assert not (c017 / "COMPLETE.json").exists()
        args = type("Args", (), {
            "batch_dir": c017, "repo": REPO, "recipe": RECIPE, "batch_id": "C017",
            "protected_dir": WAVE / "protected_refs", "protected_manifest": WAVE / "protected_hashes.json",
            "protected_hashes": WAVE / "wave3-scale-r7-registry-admitted/protected_hashes.txt",
            "known_manifest": [], "out": temp / "C017-admitted", "reservoir": False,
        })()
        expect_rejected("c017_zero_before_complete", lambda: seed.admit_batch(args), "zero independently exact")

        # Actual stage entry points are recognized; test/export/shell text is not.
        real_seed = ["python3", "/tmp/seed_scenario_admission.py", "--verify-existing"]
        real_finalize = ["python3", "-m", "data.v3.gen_stage", "finalize"]
        assert worker._stage_process_kind(real_seed) == "stage"
        assert worker._stage_process_kind(real_finalize) == "stage"
        ignored = [
            ["python3", "-m", "pytest", "tests/test_v3_seed_scenario_admission.py"],
            ["python3", "/tmp/pytest", "tests/test_v3_seed_scenario_admission.py"],
            ["python3", "/tmp/snapshot_export.py"],
            ["bash", "-c", "python3 /tmp/seed_scenario_admission.py --verify-existing"],
            ["python3", "-c", "print('seed_scenario_admission.py')"],
        ]
        for arguments in ignored:
            assert worker._stage_process_kind(arguments) is None, arguments
        record("stage_classification", "real stages recognized; pytest/export/shell/inline ignored")

        # Generic missing-field reports are quarantined by the seed-specific sidecar,
        # not silently accepted or forced through seed-only gold semantics.
        generic = "wave3-hs1-retry1"
        generic_path = report_path(generic)
        generic_report = json.loads(generic_path.read_text())
        assert "independent_exact_gold" not in generic_report
        result = reconcile_legacy_report(generic_path, batch_dir(generic), generic_path.parent, checkpoint_path=CHECKPOINT)
        assert result["status"] in {"quarantined", "rejected"}, result
        assert result["restoration_authorized"] is False
        record("generic_unverifiable_not_accepted", f"status={result['status']}: {result['reasons'][0]}")

    assert sha(CHECKPOINT) == original_snapshot_hash
    assert sha(SNAPSHOT_MANIFEST) == "578d2119eceeb315e64393532871bf76d1661ff4b4ec5bc428562ff10a2eac34"
    assert (PUBLIC / "continuous/STOP").read_bytes() == original_stop
    record("immutable_state", f"snapshot={original_snapshot_hash} STOP unchanged")
    print(f"REAL_ARTIFACT_RESULTS {len(RESULTS)} passed")


if __name__ == "__main__":
    main()


def generic_real_artifacts() -> None:
    """Run deterministic generic reconciliation against canonical real artifacts."""
    for batch, expected in (("hs1-retry1", 4620), ("scale-r4", 982)):
        full = f"wave3-{batch}"
        path = report_path(full)
        merged = batch_dir(full)
        final = WAVE / f"{full}-final-verification.json"
        result = worker._generic_reconciliation(path, batch, merged, final, CHECKPOINT, sha(path))
        assert result["status"] == "verified"
        assert result["independent_exact_gold"] == expected
        assert result["registry_accepted"] == expected
        assert result["restoration_authorized"] is False
        validated = worker.validate_admission_report(
            path, batch, merged, final,
            reconciliation_path=CHECKPOINT, reconciliation_sha256=sha(path),
        )
        assert validated["registry_accepted"] == expected
        record(f"generic_{full}", f"verified selected/accepted={expected}")


if __name__ == "__main__" and os.environ.get("KRINO_GENERIC_REAL_ARTIFACTS") == "1":
    generic_real_artifacts()
