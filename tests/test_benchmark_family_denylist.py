"""Fail-closed provenance-family denylist, Bench1 freeze, and clean-plan guards."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from data import family_denylist as fd
from scripts import build_training_sample_ladder as ladder

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "benchmark_family_denylist.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic(domain: str, row_id: str, *, kind: str = "choice", answerable=None):
    criteria = {"a": "first", "b": "second"}
    question = {"type": kind, "instructions": "Pick one.", "criteria": criteria}
    if kind == "score":
        question["criteria"] = ["low", "high"]
    row = {
        "id": row_id,
        "state": f"{domain} state {row_id}",
        "question": question,
        "label": "a" if kind == "choice" else (True if kind == "noul" else 0.0),
        "source": "synthetic",
        "split": "train",
        "group": "-".join(row_id.split("-")[:3]),
    }
    if answerable is not None:
        row["answerable"] = answerable
        if answerable is False:
            row["reason"] = "insufficient"
    return row


def _plan_row(row_id: str, source: str, family: str | None = None, **extra):
    row = {
        "row_id": f"corpus:{row_id}",
        "source": source,
        "family": family,
        "answerable": True,
        "q_type": "choice",
        "internal_split": "train",
    }
    row.update(extra)
    return row


def test_manifest_pin_schema_and_audited_totals():
    manifest = fd.load_manifest(MANIFEST)
    assert manifest["schema"] == fd.SCHEMA
    assert manifest["policy"]["fail_closed"] is True
    pin = (ROOT / "data" / "benchmark_family_denylist.json.sha256").read_text().split()[0]
    assert pin == _sha(MANIFEST)
    audit = manifest["audited_artifact"]
    assert audit["sha256"] == (
        "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
    )
    assert audit["rows"] == 234285
    assert audit["ids_sha256"] == (
        "85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2"
    )
    disposition = audit["by_disposition"]
    assert disposition == {"allowed": 62421, "denied": 171864, "unknown": 0}
    assert sum(disposition.values()) == audit["rows"]
    assert sum(audit["by_family"].values()) == audit["rows"]
    assert sum(audit["by_source"].values()) == audit["rows"]
    assert audit["unknown_rows"] == 0
    assert audit["answerable_false_rows"] == 5765
    assert audit["teacher_probs_rows"] == 49281
    assert audit["teacher_probs_by_disposition"]["allowed:project_synthetic"] == 905


def test_required_families_and_descendants_are_denied():
    manifest = fd.load_manifest(MANIFEST)
    required = {
        "mmlu",
        "mmlu_pro",
        "arc",
        "hellaswag",
        "piqa",
        "winogrande",
        "swag",
        "race",
        "commonsenseqa",
        "logiqa",
        "anli",
        "boolq",
        "mednli",
        "contractnli",
        "codesearchnet",
        "tabfact",
        "fever",
        "quality",
        "hotpotqa",
        "musique",
        "drop",
        "longbench",
        "2wiki",
        "banking77",
        "sst2",
        "sst5",
        "stsb",
        "mnli",
        "agnews",
        "yelp",
        "multirc",
        "apigen",
        "typed_decisions",
        "openjev_authored144",
        "constructed_abstention",
        "execution_or_teacher_label",
        "helpsteer",
        "wmt_da",
        "ultrafeedback",
    }
    for family in required:
        assert manifest["families"][family]["status"] == "denied", family
    assert manifest["families"]["project_synthetic"]["status"] == "allowed"
    for source in (
        "mmlu",
        "mmlu_pro_short_reasoning_choice",
        "arc",
        "hellaswag",
        "piqa",
        "helpsteer",
        "wmt_da",
        "ultrafeedback",
        "apigen_tool_choice",
    ):
        assert manifest["source_family"][source] in required
    seeded = {
        domain: spec
        for domain, spec in manifest["synthetic_domains"].items()
        if spec["status"] == "denied"
    }
    assert len(seeded) == 14
    assert seeded["academic_reasoning"]["family"] == "mmlu"
    assert seeded["scientific_reasoning"]["family"] == "arc"
    assert seeded["medical_triage"]["family"] == "mednli"
    pure = {
        domain
        for domain, spec in manifest["synthetic_domains"].items()
        if spec["status"] == "allowed"
    }
    assert pure == {
        "education_assessment",
        "game_strategy",
        "multi_agent_coordination",
        "navigation_planning",
        "product_categorization",
        "resource_management",
        "safety_moderation",
        "sequential_action",
        "spatial_reasoning",
    }
    for family, spec in manifest["families"].items():
        assert spec.get("evidence"), family
        assert spec.get("licence", {}).get("verdict"), family


def test_classify_allowed_denied_unknown_and_abstention_precedence():
    manifest = fd.load_manifest(MANIFEST)
    good = _synthetic("spatial_reasoning", "synthetic-spatial_reasoning-0001-choice-0")
    decision = fd.classify_record(good, manifest)
    assert decision.allowed and decision.family == "project_synthetic"
    assert decision.domain == "spatial_reasoning"

    for source, family in (
        ("mmlu", "mmlu"),
        ("mmlu_pro_short_reasoning_choice", "mmlu_pro"),
        ("arc", "arc"),
        ("hellaswag", "hellaswag"),
        ("piqa", "piqa"),
        ("apigen_tool_argument", "apigen"),
        ("typed_decisions", "typed_decisions"),
    ):
        row = {
            "id": f"{source}-train-00001",
            "state": "benchmark row",
            "question": {"type": "noul"},
            "label": True,
            "source": source,
            "split": "train",
        }
        decision = fd.classify_record(row, manifest)
        assert decision.denied and decision.family == family
        with pytest.raises(fd.DeniedFamilyError):
            fd.assert_allowed_record(row, manifest)

    seeded = _synthetic(
        "academic_reasoning", "synthetic-academic_reasoning-0001-choice-0"
    )
    denied = fd.classify_record(seeded, manifest)
    assert denied.denied and denied.family == "mmlu"
    assert "seeded_from_benchmark:mmlu" == denied.reason

    abstain = _synthetic(
        "spatial_reasoning",
        "synthetic-spatial_reasoning-0002-choice-0",
        answerable=False,
    )
    decision = fd.classify_record(abstain, manifest)
    assert decision.denied and decision.family == "constructed_abstention"
    benchmark_abstain = {
        "id": "arc-train-1-abstain-none_of_these",
        "state": "x",
        "question": {"type": "noul"},
        "label": True,
        "source": "arc",
        "split": "train",
    }
    assert (
        fd.classify_record(benchmark_abstain, manifest).family
        == "constructed_abstention"
    )

    for row in (
        {"id": "x-1", "state": "x", "source": "mystery", "split": "train"},
        _synthetic("mystery_domain", "synthetic-mystery_domain-0001-choice-0"),
        {"id": "malformed", "state": "x", "source": "synthetic", "split": "train"},
        {"id": "x-1", "state": "x", "split": "train"},
    ):
        decision = fd.classify_record(row, manifest)
        assert decision.unknown
        with pytest.raises(fd.UnknownProvenanceError):
            fd.assert_allowed_record(row, manifest)

    execution = _synthetic("spatial_reasoning", "synthetic-spatial_reasoning-0003-choice-0")
    execution["provenance"] = "execution"
    decision = fd.classify_record(execution, manifest)
    assert decision.denied and decision.family == "execution_or_teacher_label"


def test_plan_records_fail_closed_and_clean_plan_passes():
    manifest = fd.load_manifest(MANIFEST)
    clean_plan = _plan_row(
        "synthetic-spatial_reasoning-0001-choice-0", "synthetic", "spatial_reasoning"
    )
    decision = fd.assert_allowed_record(clean_plan, manifest)
    assert decision.allowed and decision.domain == "spatial_reasoning"

    for row, family in (
        (_plan_row("arc-train-1", "arc"), "arc"),
        (
            _plan_row(
                "synthetic-academic_reasoning-0001-choice-0",
                "synthetic",
                "academic_reasoning",
            ),
            "mmlu",
        ),
    ):
        with pytest.raises(fd.DeniedFamilyError) as excinfo:
            fd.assert_allowed_record(row, manifest)
        assert excinfo.value.decision.family == family

    # A malformed synthetic id with an allowed-looking family must fail closed.
    malformed = _plan_row("mmlu-train-1", "synthetic", "spatial_reasoning")
    with pytest.raises(fd.UnknownProvenanceError):
        fd.assert_allowed_record(malformed, manifest)


def test_check_plan_cli_rejects_leaked_family(tmp_path):
    clean = tmp_path / "clean_plan.jsonl"
    clean.write_text(
        json.dumps(
            _plan_row(
                "synthetic-spatial_reasoning-0001-choice-0",
                "synthetic",
                "spatial_reasoning",
            )
        )
        + "\n"
    )
    leaked = tmp_path / "leaked_plan.jsonl"
    leaked.write_text(
        clean.read_text()
        + json.dumps(_plan_row("mmlu-train-00001", "mmlu", None))
        + "\n"
    )
    unknown = tmp_path / "unknown_plan.jsonl"
    unknown.write_text(json.dumps(_plan_row("x-1", "mystery", None)) + "\n")
    command = [
        sys.executable,
        "-m",
        "data.family_denylist",
        "check-plan",
    ]
    assert subprocess.run(
        command + [str(clean)], cwd=ROOT, capture_output=True, text=True
    ).returncode == 0
    denied = subprocess.run(
        command + [str(leaked)], cwd=ROOT, capture_output=True, text=True
    )
    assert denied.returncode == 1
    assert '"denied": 1' in denied.stdout
    unknown_result = subprocess.run(
        command + [str(unknown)], cwd=ROOT, capture_output=True, text=True
    )
    assert unknown_result.returncode == 2
    assert '"unknown": 1' in unknown_result.stdout


def test_bench1_freeze_is_independent_and_matches_committed_assets():
    freeze_path = ROOT / "data" / "bench1_freeze.json"
    freeze = json.loads(freeze_path.read_text())
    pin = (ROOT / "data" / "bench1_freeze.json.sha256").read_text().split()[0]
    assert pin == _sha(freeze_path)
    assert freeze["schema"] == "krino-bench1-freeze/v1"
    assert freeze["overlap"]["public_vs_krino_ids"] == 0
    assert freeze["overlap"]["public_vs_krino_states"] == 0
    assert freeze["sets"]["public_bench1"]["unique_ids"] == 375
    assert freeze["sets"]["krino_bench1"]["unique_ids"] == 6679
    for setname, block in freeze["sets"].items():
        for component in block["components"]:
            path = ROOT / component["path"]
            assert path.is_file(), component["path"]
            assert component["sha256"] == _sha(path), (setname, component["id"])
            assert component["bytes"] == path.stat().st_size
    assert freeze["exclusions"]["sha256"]


def test_ladder_stride_order_is_nested_and_stratified():
    rows = []
    for stratum in ("a", "b", "c"):
        for index in range(4):
            ident = f"synthetic-spatial_reasoning-{index:04d}-choice-{index}"
            rows.append(
                {
                    "id": ident,
                    "stratum": stratum,
                    "priority": hashlib.sha256(f"42:{ident}".encode()).hexdigest(),
                }
            )
    order = ladder._stride_order(rows, 42)
    assert len(order) == 12
    assert {row["id"] for row in order} == {row["id"] for row in rows}
    prefixes = [order[:4], order[:8], order[:12]]
    id_sets = [{row["id"] for row in prefix} for prefix in prefixes]
    assert id_sets[0] <= id_sets[1] <= id_sets[2]
    # Balanced strata: each prefix of 4 contains at least one row per stratum.
    for prefix in prefixes:
        assert {row["stratum"] for row in prefix} == {"a", "b", "c"}
    assert order == ladder._stride_order(list(reversed(rows)), 42)


def test_teacher_agreement_handles_shapes():
    choice = {
        "question": {"type": "choice"},
        "label": "b",
        "teacher_probs": {"a": 0.2, "b": 0.8, "jev": {"a": 0.1, "b": 0.9}},
    }
    assert ladder._teacher_agreement(choice) == (0.9, "jev")
    score = {
        "question": {"type": "score"},
        "label": 2.0,
        "teacher_probs": {"1": 0.2, "2": 0.8},
    }
    assert ladder._teacher_agreement(score) == (0.8, "flat")
    noul = {
        "question": {"type": "noul"},
        "label": False,
        "teacher_probs": {"true": 0.1, "false": 0.9},
    }
    assert ladder._teacher_agreement(noul) == (0.9, "flat")
    assert ladder._teacher_agreement({"question": {"type": "noul"}, "label": True}) == (
        None,
        None,
    )


def test_sample_ladder_end_to_end_pending_rung_and_zero_overlap(tmp_path):
    corpus = tmp_path / "clean.jsonl"
    rows = [
        _synthetic(
            "spatial_reasoning", f"synthetic-spatial_reasoning-{i:04d}-choice-0"
        )
        for i in range(6)
    ]
    # This allowed row is excluded by the frozen Bench1 id set.
    heldout = _synthetic(
        "spatial_reasoning", "synthetic-spatial_reasoning-9999-choice-0"
    )
    corpus_row_ids = [row["id"] for row in rows] + [heldout["id"]]
    corpus.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows + [heldout])
    )
    exclusions = {
        "schema": "krino-bench1-exclusions/v1",
        "public_bench1": {"ids": [], "states": [], "state_keys": [], "groups": []},
        "krino_bench1": {
            "ids": [heldout["id"]],
            "states": [],
            "state_keys": [],
            "groups": [],
        },
        "union": {
            "ids": [heldout["id"]],
            "states": [],
            "state_keys": [],
            "groups": [],
        },
    }
    excl_path = tmp_path / "exclusions.json"
    excl_path.write_text(json.dumps(exclusions))
    freeze = {
        "schema": "krino-bench1-freeze/v1",
        "exclusions": {"sha256": _sha(excl_path)},
    }
    freeze_path = tmp_path / "bench1_freeze.json"
    freeze_path.write_text(json.dumps(freeze))
    freeze_path.with_name(freeze_path.name + ".sha256").write_text(
        f"{_sha(freeze_path)}  {freeze_path.name}\n"
    )
    out_dir = tmp_path / "samples"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "build_training_sample_ladder.py"),
        "--corpus",
        str(corpus),
        "--expected-corpus-sha256",
        _sha(corpus),
        "--bench1-freeze",
        str(freeze_path),
        "--bench1-exclusions",
        str(excl_path),
        "--out-dir",
        str(out_dir),
        "--targets",
        "S0=2,S1=4,S2=50",
        "--workers",
        "1",
    ]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads((out_dir / "ladder_manifest.json").read_text())
    rungs = {rung["name"]: rung for rung in manifest["rungs"]}
    assert rungs["S0"]["status"] == "produced" and rungs["S0"]["actual_rows"] == 2
    assert rungs["S1"]["status"] == "produced" and rungs["S1"]["actual_rows"] == 4
    assert rungs["S2"]["status"] == "pending"
    assert rungs["S2"]["reason"] == "insufficient_clean_rows"
    assert rungs["S2"]["backfill_used"] is False
    assert manifest["eligibility"]["corpus_rows"] == len(corpus_row_ids)
    assert manifest["eligibility"]["bench1_excluded_rows"] == 1
    assert manifest["eligibility"]["eligible_clean_rows"] == 6
    assert manifest["checks"]["strict_nesting_verified"] is True
    assert manifest["checks"]["zero_benchmark_overlap"] is True
    s0 = [json.loads(line) for line in (out_dir / "rungs" / "S0_2.jsonl").read_text().splitlines()]
    s1 = [json.loads(line) for line in (out_dir / "rungs" / "S1_4.jsonl").read_text().splitlines()]
    assert {row["id"] for row in s0} <= {row["id"] for row in s1}
    assert heldout["id"] not in {row["id"] for row in s1}
    assert rungs["S0"]["sha256"] == _sha(out_dir / "rungs" / "S0_2.jsonl")


def test_canonical_v3_manifest_pins_artifacts_ladder_and_plans():
    path = ROOT / "data" / "canonical_v3_manifest.json"
    manifest = json.loads(path.read_text())
    pin = (ROOT / "data" / "canonical_v3_manifest.json.sha256").read_text().split()[0]
    assert pin == _sha(path)
    assert manifest["schema"] == "krino-canonical-v3-freeze/v1"
    artifacts = manifest["artifacts"]
    assert artifacts["denylist_manifest"]["sha256"] == _sha(MANIFEST)
    assert artifacts["bench1_freeze"]["sha256"] == _sha(
        ROOT / "data" / "bench1_freeze.json"
    )
    assert artifacts["audited_canonical_v2"]["sha256"] == (
        "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
    )
    assert artifacts["audited_canonical_v2"]["preserved_unchanged"] is True
    v3 = artifacts["clean_canonical_v3"]
    assert v3["sha256"] == (
        "a27205b99c28049fbeb0bce1643c5f9547e5656ebcb89e762605da559c1a8bdf"
    )
    assert v3["rows"] == 62421 and v3["bytes"] == 120801184
    assert manifest["audit"]["v2_rows"] == 234285
    assert manifest["audit"]["v2_allowed"] == 62421
    assert manifest["audit"]["v2_denied"] == 171864
    assert manifest["audit"]["v2_unknown"] == 0
    assert manifest["audit"]["v3_by_family"] == {"project_synthetic": 62421}
    ladder = manifest["sample_ladder"]
    assert ladder["sha256"] == (
        "af90d06df46436fa6d791f432b108399eda8884ebe159a9c5c6ca76a3b64e7c1"
    )
    rungs = {rung["name"]: rung for rung in ladder["rungs"]}
    assert set(rungs) == {"S0", "S1", "S2", "S3", "S4", "full_1m"}
    assert [rungs[name]["rows"] for name in ("S0", "S1", "S2")] == [
        1024,
        8192,
        32768,
    ]
    assert all(rungs[name]["status"] == "produced" for name in ("S0", "S1", "S2"))
    assert all(rungs[name]["status"] == "pending" for name in ("S3", "S4", "full_1m"))
    assert rungs["S1"]["nested_in_previous"] is True
    assert rungs["S2"]["nested_in_previous"] is True
    for name in ("S0", "S1", "S2"):
        assert rungs[name]["zero_benchmark_overlap"] is True
        assert rungs[name]["bench1_overlap"]["ids"] == 0
        assert rungs[name]["bench1_overlap"]["near_dup_excluded_before_sampling"] == 0
        assert rungs[name]["token_distribution"]["definition"].startswith(
            "whitespace-separated"
        )
        assert rungs[name]["token_distribution"]["estimate"]["count"] == rungs[name][
            "rows"
        ]
        assert "rows_with_teacher_probs" in rungs[name]["teacher_coverage"]
    assert ladder["checks"] == {
        "all_rows_passed_family_guard": True,
        "clean_corpus_sha256_verified": True,
        "no_contaminated_backfill": True,
        "pending_rungs_explicit": True,
        "strict_nesting_verified": True,
        "zero_benchmark_overlap": True,
    }
    plans = {plan["name"]: plan for plan in manifest["plans"]["plans"]}
    assert plans["judgement_plan_v3clean_cap6.jsonl"]["sha256"] == (
        "0327252989ca841bcb4fac5a2f1379b076b05d83006ef4d91317c00b44a32bf8"
    )
    assert plans["judgement_plan_v3clean_cap6_train.jsonl"]["sha256"] == (
        "e8c755085ced1c6cdaba974d4089b7c9e1fcec97b5e60626db7f952a77f78aaf"
    )
    assert plans["judgement_plan_v3clean_cap6_a20k.jsonl"]["status"] == "pending"
    assert plans["judgement_plan_v3clean_cap6_a20k.jsonl"]["backfill_used"] is False
    for check in (
        "full_plan_guard_passed",
        "train_plan_guard_passed",
        "zero_denied_families_or_descendants_in_plans",
        "clean_corpus_verified",
        "bench1_frozen_before_plans",
        "ladder_frozen_before_plans",
        "canonical_v2_untouched",
    ):
        assert manifest["plans"]["checks"][check] is True
    text = path.read_text()
    for forbidden in (
        "lambda10",
        "rbh101",
        "/home/",
        "/homes/",
        "/nfs/",
    ):
        assert forbidden not in text
