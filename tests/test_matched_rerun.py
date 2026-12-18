"""Gate and planner tests for the 0.6B matched controlled rerun.

Torch-free: these tests check the pre-registration contract, not model code.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from model.scripts import matched_rerun as mr

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "model/configs/exp_0p6b_matched_lora.json"

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64


def _pins() -> dict:
    return {
        "freeze_manifest_sha256": None,
        "freeze_handoff_commit": "e" * 40,
        "canonical_sha256": HEX_A,
        "split_variant": "published_v1_split",
        "split_decision": "owner decision recorded in freeze manifest",
        "plan_sha256": HEX_B,
        "eval_plan_sha256": HEX_C,
        "plan_rows": 20000,
        "plan_train_rows": 19392,
        "eval_plan_val_rows": 41232,
        "plan_split_field": "internal_split",
        "noul_gold": "role",
    }


def _manifest(pins: dict) -> dict:
    return {
        "schema_version": 1,
        "state": "frozen",
        "verified": True,
        "canonical_sha256": pins["canonical_sha256"],
        "split_variant": pins["split_variant"],
        "split_decision": pins["split_decision"],
        "plan_sha256": pins["plan_sha256"],
        "eval_plan_sha256": pins["eval_plan_sha256"],
        "plan_rows": pins["plan_rows"],
        "plan_train_rows": pins["plan_train_rows"],
        "eval_plan_val_rows": pins["eval_plan_val_rows"],
        "plan_split_field": pins["plan_split_field"],
        "noul_gold": pins["noul_gold"],
        "unresolved": [],
    }


def _ready_spec(tmp_path: Path) -> tuple[dict, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    pins = _pins()
    manifest_path = tmp_path / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(_manifest(pins), indent=2), encoding="utf-8")
    pins["freeze_manifest_sha256"] = mr.sha256_file(manifest_path)
    spec["data_pins"] = pins
    spec["status"] = "preregistered"
    spec["budget"]["owner_approved"] = True
    for key in spec["gates"]:
        spec["gates"][key] = True
    return spec, manifest_path


def test_shipped_spec_is_preregistered_with_owner_authorization():
    spec = mr.load_json(SPEC_PATH)
    assert mr.validate_spec(spec) == []
    assert spec["status"] == "preregistered"
    assert spec["budget"]["owner_approved"] is False
    auth = spec["budget"]["owner_authorization"]
    assert auth["status"] == "satisfied"
    assert "8x H100" in auth["scope"]
    assert spec["gates"]["code_validation_passed"] is True
    report = mr.evaluate_gates(spec, None)
    assert report["ready"] is False
    assert "status_not_preregistered" not in report["blocked_by"]
    assert "pins_unset" not in report["blocked_by"]
    assert report["pins_missing"] == []
    assert "freeze_handoff_missing" not in report["blocked_by"]
    assert "freeze_manifest_not_supplied" in report["blocked_by"]
    assert "budget_not_approved" not in report["blocked_by"]
    assert "gate_checklist_incomplete" in report["blocked_by"]
    assert "full_ft_memory_preflight" in report["gates_false"]
    assert "gpu_idle_verified" in report["gates_false"]
    assert "no_peer_gpu_job" in report["gates_false"]
    assert "code_validation_passed" not in report["gates_false"]
    assert "owner_launch_approval" not in report["gates_false"]


def test_runtime_evidence_can_satisfy_technical_gates(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["gates"]["full_ft_memory_preflight"] = False
    spec["gates"]["gpu_idle_verified"] = False
    spec["gates"]["no_peer_gpu_job"] = False
    evidence = {
        "full_ft_memory_preflight": {"passed": True},
        "gpu_idle": {"all_idle": True, "checked_utc": "2026-12-18T10:00:00Z"},
        "no_peer_gpu_job": {"clear": True, "checked_utc": "2026-12-18T10:00:00Z"},
    }
    report = mr.evaluate_gates(spec, manifest_path, evidence)
    assert report["ready"] is True, report
    assert report["gates_false"] == []
    assert report["runtime_gate_evidence"]
    # Missing timestamp keeps the gate blocked.
    evidence["gpu_idle"]["checked_utc"] = ""
    blocked = mr.evaluate_gates(spec, manifest_path, evidence)
    assert "gate_checklist_incomplete" in blocked["blocked_by"]
    assert "gpu_idle_verified" in blocked["gates_false"]


def test_owner_authorization_must_be_complete_when_owner_approved_is_false(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["budget"]["owner_approved"] = False
    del spec["budget"]["owner_authorization"]
    report = mr.evaluate_gates(spec, manifest_path)
    assert "budget_not_approved" in report["blocked_by"]
    assert "spec_invalid" in report["blocked_by"]

    spec["budget"]["owner_authorization"] = {
        "status": "satisfied", "scope": "", "evidence": "x", "recorded_date": "2026-12-18"
    }
    assert mr.validate_spec(spec)


def test_shipped_spec_pins_match_the_frozen_manifest_contract():
    spec = mr.load_json(SPEC_PATH)
    pins = spec["data_pins"]
    assert pins["freeze_handoff_commit"] == "312c90ccbad6699fe3ad03c4c5b4f6832fe73e07"
    assert mr.validate_freeze_manifest(_manifest(pins), pins) == []
    assert pins["split_variant"] == "published_v1_split"
    assert pins["plan_split_field"] == "internal_split"
    assert pins["noul_gold"] == "role"
    assert pins["plan_rows"] == 20000
    assert pins["plan_train_rows"] == 19392
    assert pins["eval_plan_val_rows"] == 9923
    assert len(pins["freeze_manifest_sha256"]) == 64
    assert len(pins["canonical_sha256"]) == 64
    assert len(pins["plan_sha256"]) == 64
    assert len(pins["eval_plan_sha256"]) == 64


def test_shipped_spec_exports_power_and_readout_contract():
    spec = mr.load_json(SPEC_PATH)
    power = spec["eval"]["power"]
    assert abs(power["jevbench_one_item_pp"] - 100 / 231) < 1e-9
    assert power["jevbench_detectable_80pct_overall_pp"] == 10.8
    assert spec["eval"]["seeds_pooled_as_items"] is False
    classes = {r["name"]: r["class"] for r in spec["readouts"]}
    assert classes == {
        "trained_vocab_panel2": "trained_readout",
        "native_reranker": "native_reranker_readout",
    }
    native = next(r for r in spec["readouts"] if r["name"] == "native_reranker")
    assert native["orders"] == ["natural"]


def test_validate_spec_does_not_mutate_the_spec():
    spec = mr.load_json(SPEC_PATH)
    before = copy.deepcopy(spec)
    assert mr.validate_spec(spec) == []
    assert spec == before


def test_valid_manifest_and_preregistered_spec_pass_all_gates(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is True, report
    assert report["blocked_by"] == []
    assert report["expected_steps"] == 303
    assert report["budget_initial_gpu_hours"] == pytest.approx(55.0)
    assert report["budget_worst_case_gpu_hours"] == pytest.approx(82.0)


def test_launch_plan_is_matched_across_arms(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    manifest = mr.load_json(manifest_path)
    manifest["_manifest_sha256"] = mr.sha256_file(manifest_path)
    plan = mr.build_launch_plan(spec, manifest)

    frozen = [a for a in plan["arms"] if a["kind"] == "frozen"]
    assert len(frozen) == 1
    assert frozen[0]["readouts"] == ["trained_vocab_panel2", "native_reranker"]

    trained = [a for a in plan["arms"] if a["kind"] in {"lora", "full_ft"}]
    assert len(trained) == 3 * 3  # three arms x two initial seeds + optional seed
    assert {a["kind"] for a in trained} == {"lora", "full_ft"}

    def shared(argv: list[str]) -> dict:
        out = {}
        cursor = 0
        while cursor < len(argv):
            token = argv[cursor]
            if token.startswith("--"):
                value = argv[cursor + 1] if cursor + 1 < len(argv) and not argv[cursor + 1].startswith("--") else True
                out[token] = value
                cursor += 2 if value is not True else 1
            else:
                cursor += 1
        return out

    common_keys = (
        "--model", "--plan", "--plan-sha256", "--eval-plan",
        "--eval-plan-sha256", "--noul-gold", "--epochs", "--batch-rows",
        "--world", "--max-row-tokens", "--weight-decay", "--max-grad-norm",
        "--warmup-fraction", "--score-loss", "--score-target",
        "--optimizer-precision",
    )
    signatures = set()
    for arm in trained:
        train = next(c for c in arm["commands"] if c["step"] == "train")
        args = shared(train["command"])
        assert args["--model"] == "Qwen/Qwen3-Reranker-0.6B"
        assert args["--plan-sha256"] == HEX_B
        assert args["--eval-plan-sha256"] == HEX_C
        assert args["--noul-gold"] == "role"
        assert args["--max-row-tokens"] == "4096"
        assert args["--batch-rows"] == "8"
        assert args["--world"] == "8"
        assert args["--epochs"] == "1"
        assert args["--weight-decay"] == "0.01"
        assert args["--max-grad-norm"] == "1.0"
        assert args["--warmup-fraction"] == "0.0"
        assert args["--score-loss"] == "ce"
        assert args["--score-target"] == "onehot"
        assert args["--optimizer-precision"] == "fp32-master"
        signatures.add(tuple((key, args[key]) for key in common_keys))
        if arm["kind"] == "lora":
            assert args["--lora-rank"] == "16"
            assert args["--lora-alpha"] == "32"
            assert args["--lora-layers"] == "8"
            assert args["--lora-targets"] == "q_proj,k_proj,v_proj,o_proj"
            assert "--full-ft" not in args
        else:
            assert args["--full-ft"] is True
            assert args["--save-weights"] is True
            assert "--lora-rank" not in args
        steps = [c["step"] for c in arm["commands"]]
        assert steps == [
            "train", "materialize_hf", "panel2_val_eval",
            "panel2_jevbench_eval", "native_jevbench_eval",
        ]
    assert len(signatures) == 1, "all trained arms must share every matched field"
    assert [a["seed"] for a in trained] == [42, 43, 44, 42, 43, 44, 42, 43, 44]


def test_missing_handoff_commit_blocks_even_with_a_valid_manifest(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["data_pins"]["freeze_handoff_commit"] = None
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "freeze_handoff_missing" in report["blocked_by"]
    assert "freeze_handoff_commit" in report["pins_missing"]


def test_manifest_hash_mismatch_blocks(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["data_pins"]["freeze_manifest_sha256"] = "f" * 64
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "freeze_manifest_sha_mismatch" in report["blocked_by"]


def test_unverified_or_unresolved_manifest_blocks(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    manifest = mr.load_json(manifest_path)
    manifest["verified"] = False
    manifest["unresolved"] = ["canonical split variant 565 rows"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    spec["data_pins"]["freeze_manifest_sha256"] = mr.sha256_file(manifest_path)
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "freeze_manifest_invalid" in report["blocked_by"]
    errors = " ".join(report["freeze_manifest_errors"])
    assert "verified=true" in errors
    assert "unresolved" in errors


def test_split_variant_mismatch_blocks(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    manifest = mr.load_json(manifest_path)
    manifest["split_variant"] = "rebuilt_v1_split"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    spec["data_pins"]["freeze_manifest_sha256"] = mr.sha256_file(manifest_path)
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "freeze_manifest_invalid" in report["blocked_by"]
    assert any("split_variant" in e for e in report["freeze_manifest_errors"])


def test_steps_must_follow_frozen_plan_rows(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    manifest = mr.load_json(manifest_path)
    manifest["plan_train_rows"] = 19000  # ceil(19000/64) = 297 steps, not 303
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    spec["data_pins"]["freeze_manifest_sha256"] = mr.sha256_file(manifest_path)
    spec["data_pins"]["plan_train_rows"] = 19000
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "steps_mismatch" in report["blocked_by"]


def test_budget_must_be_approved_and_within_total(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["budget"]["owner_approved"] = False
    spec["budget"].pop("owner_authorization", None)
    report = mr.evaluate_gates(spec, manifest_path)
    assert "budget_not_approved" in report["blocked_by"]

    spec, manifest_path = _ready_spec(tmp_path / "b")
    spec["budget"]["max_gpu_hours_total"] = 9.0
    report = mr.evaluate_gates(spec, manifest_path)
    assert "budget_exceeded" in report["blocked_by"]
    assert "spec_invalid" in report["blocked_by"]

    spec, manifest_path = _ready_spec(tmp_path / "c")
    spec["budget"]["max_concurrent_jobs"] = 2
    report = mr.evaluate_gates(spec, manifest_path)
    assert "concurrency_not_serial" in report["blocked_by"]


def test_unset_pin_blocks_even_with_a_manifest(tmp_path):
    spec, manifest_path = _ready_spec(tmp_path)
    spec["data_pins"]["plan_sha256"] = None
    report = mr.evaluate_gates(spec, manifest_path)
    assert report["ready"] is False
    assert "pins_unset" in report["blocked_by"]


@pytest.mark.parametrize("mutation", [
    lambda spec: spec["model"].__setitem__("id", "Qwen/Qwen3-Reranker-4B"),
    lambda spec: spec["training"].__setitem__("seeds", [42]),
    lambda spec: spec["training"].__setitem__("seeds", [42, 42]),
    lambda spec: spec["training"].__setitem__("max_row_tokens", 0),
    lambda spec: spec["eval"].__setitem__("seeds_pooled_as_items", True),
    lambda spec: spec["eval"].__setitem__("jevbench_items", 200),
    lambda spec: spec["readouts"][1].__setitem__("orders", ["natural", "reversed"]),
    lambda spec: spec["provenance"]["required_fields"].remove("checkpoint_sha256"),
    lambda spec: spec["arms"].pop(0),
    lambda spec: spec["arms"][1].__setitem__("lr", 0.0),
])
def test_invalid_specs_are_rejected(mutation):
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    mutation(spec)
    assert mr.validate_spec(spec), "mutated spec should fail validation"


def test_freeze_manifest_requires_planned_fields():
    pins = _pins()
    manifest = _manifest(pins)
    del manifest["plan_split_field"]
    errors = mr.validate_freeze_manifest(manifest, pins)
    assert any("plan_split_field" in error for error in errors)

    manifest = _manifest(pins)
    manifest["noul_gold"] = "unknown"
    errors = mr.validate_freeze_manifest(manifest, pins)
    assert any("noul_gold" in error for error in errors)

    manifest = _manifest(pins)
    manifest["canonical_sha256"] = "short"
    errors = mr.validate_freeze_manifest(manifest, pins)
    assert any("canonical_sha256" in error for error in errors)


def test_cli_report_and_plan_exit_codes(tmp_path):
    blocked = subprocess.run(
        [sys.executable, "-m", "model.scripts.matched_rerun",
         "--spec", str(SPEC_PATH), "--mode", "report"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert blocked.returncode == 0
    payload = json.loads(blocked.stdout)
    assert payload["ready"] is False

    required = subprocess.run(
        [sys.executable, "-m", "model.scripts.matched_rerun",
         "--spec", str(SPEC_PATH), "--mode", "report", "--require-ready"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert required.returncode == 2

    plan_blocked = subprocess.run(
        [sys.executable, "-m", "model.scripts.matched_rerun",
         "--spec", str(SPEC_PATH), "--mode", "plan"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert plan_blocked.returncode == 2

    spec, manifest_path = _ready_spec(tmp_path)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out_path = tmp_path / "launch_plan.json"
    ready = subprocess.run(
        [sys.executable, "-m", "model.scripts.matched_rerun",
         "--spec", str(spec_path), "--freeze-manifest", str(manifest_path),
         "--mode", "plan", "--output", str(out_path)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert ready.returncode == 0, ready.stderr
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["experiment"] == spec["experiment"]
    assert saved["data"]["plan_train_rows"] == 19392
