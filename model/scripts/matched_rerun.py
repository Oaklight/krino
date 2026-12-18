"""Pre-registration gate and launch planner for matched rerun experiments.

This module is deliberately torch-free and standard-library only.  It does not
run training.  It answers three questions before any GPU job may start:

1. Is the experiment specification internally matched (same backbone, plan
   hashes, split, evaluation, readouts, seeds and row budget across arms)?
2. Does a verified frozen-data manifest exist and agree with every pin in the
   specification?
3. Is the compute budget declared and approved, and are the pre-launch checks
   (code validation, idle GPU, no peer job, owner approval) all signed off?

A blocked report is the normal state before the canonical freeze lands.  The
planner emits deterministic commands only when every gate passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
FREEZE_MANIFEST_SCHEMA_VERSION = 1
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_STATUSES = {
    "blocked_on_data_freeze",
    "blocked_on_budget",
    "preregistered",
    "running",
    "complete",
    "abandoned",
}
SPEC_ONLY_PINS = ("freeze_handoff_commit",)
REQUIRED_PINS = (
    "freeze_handoff_commit",
    "freeze_manifest_sha256",
    "canonical_sha256",
    "split_variant",
    "split_decision",
    "plan_sha256",
    "eval_plan_sha256",
    "plan_rows",
    "plan_train_rows",
    "eval_plan_val_rows",
    "plan_split_field",
    "noul_gold",
)
REQUIRED_MANIFEST_FIELDS = (
    "canonical_sha256",
    "split_variant",
    "split_decision",
    "plan_sha256",
    "eval_plan_sha256",
    "plan_rows",
    "plan_train_rows",
    "eval_plan_val_rows",
    "plan_split_field",
    "noul_gold",
)
REQUIRED_GATES = (
    "code_validation_passed",
    "gpu_idle_verified",
    "no_peer_gpu_job",
    "owner_launch_approval",
    "full_ft_memory_preflight",
)
REQUIRED_PROVENANCE = (
    "git_sha",
    "worktree_clean",
    "canonical_sha256",
    "plan_sha256",
    "eval_plan_sha256",
    "split_variant",
    "freeze_manifest_sha256",
    "hyperparameters",
    "seed",
    "checkpoint_sha256",
    "eval_output_sha256",
    "environment",
)
REQUIRED_READOUTS = {
    "trained_vocab_panel2": "trained_readout",
    "native_reranker": "native_reranker_readout",
}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    """Return the sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    """Canonical sha256 of a JSON-serialisable object."""
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _has_placeholder(value: Any) -> bool:
    return isinstance(value, str) and (
        not value.strip() or "unresolved" in value.lower()
        or "todo" in value.lower() or value.strip().startswith("<")
    )


def validate_freeze_manifest(manifest: Any, pins: dict) -> list[str]:
    """Check a frozen-data manifest itself and its agreement with the pins."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["freeze manifest must be a JSON object"]
    if manifest.get("schema_version") != FREEZE_MANIFEST_SCHEMA_VERSION:
        errors.append(
            "freeze manifest schema_version must be "
            f"{FREEZE_MANIFEST_SCHEMA_VERSION}"
        )
    if manifest.get("state") != "frozen":
        errors.append("freeze manifest state must be 'frozen'")
    if manifest.get("verified") is not True:
        errors.append("freeze manifest must carry verified=true")
    unresolved = manifest.get("unresolved")
    if not isinstance(unresolved, list) or unresolved:
        errors.append(
            "freeze manifest unresolved must be an empty list; "
            f"got {unresolved!r}"
        )
    for key in REQUIRED_MANIFEST_FIELDS:
        value = manifest.get(key)
        if value is None:
            errors.append(f"freeze manifest is missing {key}")
    for key in ("canonical_sha256", "plan_sha256", "eval_plan_sha256"):
        value = manifest.get(key)
        if value is not None and not _is_hex64(value):
            errors.append(f"freeze manifest {key} must be a 64-hex sha256")
    for key in ("split_variant", "split_decision"):
        value = manifest.get(key)
        if value is not None and _has_placeholder(value):
            errors.append(f"freeze manifest {key} is empty or unresolved")
    for key in ("plan_rows", "plan_train_rows", "eval_plan_val_rows"):
        value = manifest.get(key)
        if value is not None and (not _is_int(value) or value <= 0):
            errors.append(f"freeze manifest {key} must be a positive integer")
    if manifest.get("plan_split_field") not in {"internal_split", "split"}:
        errors.append(
            "freeze manifest plan_split_field must be 'internal_split' or 'split'"
        )
    if manifest.get("noul_gold") not in {"role", "position"}:
        errors.append("freeze manifest noul_gold must be 'role' or 'position'")
    if isinstance(manifest.get("plan_rows"), int) and isinstance(
        manifest.get("plan_train_rows"), int
    ) and manifest["plan_train_rows"] > manifest["plan_rows"]:
        errors.append("freeze manifest plan_train_rows exceeds plan_rows")
    # Every pin must be set and agree with the manifest.
    for key in REQUIRED_PINS:
        if key == "freeze_manifest_sha256" or key in SPEC_ONLY_PINS:
            continue
        pinned = pins.get(key)
        if pinned is None:
            errors.append(f"specification pin {key} is not set")
            continue
        value = manifest.get(key)
        if value != pinned:
            errors.append(
                f"freeze manifest {key}={value!r} does not match pinned "
                f"{pinned!r}"
            )
    return errors


def budget_authorized(spec: dict) -> bool:
    """Whether the owner approval or recorded server authorization is present."""
    budget = spec.get("budget") or {}
    if budget.get("owner_approved") is True:
        return True
    auth = budget.get("owner_authorization")
    if not isinstance(auth, dict):
        return False
    return (
        auth.get("status") == "satisfied"
        and bool(str(auth.get("scope", "")).strip())
        and bool(str(auth.get("evidence", "")).strip())
        and bool(str(auth.get("recorded_date", "")).strip())
    )


def runtime_gate_satisfied(evidence: dict | None, key: str) -> bool:
    """Check one launch-time technical gate from runtime evidence."""
    if not isinstance(evidence, dict):
        return False
    if key == "full_ft_memory_preflight":
        block = evidence.get("full_ft_memory_preflight")
        return isinstance(block, dict) and block.get("passed") is True
    if key == "gpu_idle_verified":
        block = evidence.get("gpu_idle")
        return (
            isinstance(block, dict)
            and block.get("all_idle") is True
            and bool(str(block.get("checked_utc", "")).strip())
        )
    if key == "no_peer_gpu_job":
        block = evidence.get("no_peer_gpu_job")
        return (
            isinstance(block, dict)
            and block.get("clear") is True
            and bool(str(block.get("checked_utc", "")).strip())
        )
    return False


def validate_spec(spec: Any) -> list[str]:
    """Validate the experiment specification, without reading any manifest."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return ["specification must be a JSON object"]
    if spec.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"spec schema_version must be {SCHEMA_VERSION}")
    if not isinstance(spec.get("experiment"), str) or not spec["experiment"].strip():
        errors.append("spec experiment must be a non-empty string")
    status = spec.get("status")
    if status not in ALLOWED_STATUSES:
        errors.append(f"spec status must be one of {sorted(ALLOWED_STATUSES)}")

    model = spec.get("model")
    if not isinstance(model, dict) or not str(model.get("id", "")).strip():
        errors.append("spec model.id must be non-empty")
    elif model.get("id") != "Qwen/Qwen3-Reranker-0.6B":
        errors.append(
            "this specification is for Qwen/Qwen3-Reranker-0.6B; "
            f"got {model.get('id')!r}"
        )

    pins = spec.get("data_pins")
    if not isinstance(pins, dict):
        errors.append("spec data_pins must be an object")
    else:
        for key in REQUIRED_PINS:
            if key not in pins:
                errors.append(f"spec data_pins is missing {key}")
                continue
            value = pins[key]
            if value is None:
                continue
            if key in ("canonical_sha256", "plan_sha256", "eval_plan_sha256",
                       "freeze_manifest_sha256"):
                if not _is_hex64(value):
                    errors.append(f"spec data_pins.{key} must be a 64-hex sha256")
            elif key == "freeze_handoff_commit":
                if not isinstance(value, str) or not re.fullmatch(
                    r"[0-9a-f]{40}", value
                ):
                    errors.append(
                        "spec data_pins.freeze_handoff_commit must be a "
                        "40-hex commit"
                    )
            elif key in ("plan_rows", "plan_train_rows", "eval_plan_val_rows"):
                if not _is_int(value) or value <= 0:
                    errors.append(
                        f"spec data_pins.{key} must be a positive integer"
                    )
            elif key == "plan_split_field" and value not in {
                "internal_split", "split"
            }:
                errors.append(
                    "spec data_pins.plan_split_field must be "
                    "'internal_split' or 'split'"
                )
            elif key == "noul_gold" and value not in {"role", "position"}:
                errors.append("spec data_pins.noul_gold must be 'role' or 'position'")
            elif _has_placeholder(value):
                errors.append(f"spec data_pins.{key} is empty or unresolved")

    training = spec.get("training")
    if not isinstance(training, dict):
        errors.append("spec training must be an object")
        training = {}
    for key in ("epochs", "batch_rows", "world", "steps", "max_row_tokens"):
        value = training.get(key)
        if not _is_int(value) or value <= 0:
            errors.append(f"spec training.{key} must be a positive integer")
    for key in ("weight_decay",):
        value = training.get(key)
        if not _is_number(value) or value < 0:
            errors.append(f"spec training.{key} must be a non-negative number")
    for key in ("max_grad_norm",):
        value = training.get(key)
        if not _is_number(value) or value <= 0:
            errors.append(f"spec training.{key} must be a positive number")
    warmup = training.get("warmup_fraction")
    if not _is_number(warmup) or not (0 <= float(warmup) <= 1):
        errors.append("spec training.warmup_fraction must be in [0, 1]")
    if training.get("optimizer") != "AdamW":
        errors.append("spec training.optimizer must be 'AdamW'")
    if training.get("optimizer_precision") != "fp32-master":
        errors.append("spec training.optimizer_precision must be 'fp32-master'")
    if training.get("score_loss") != "ce" or training.get("score_target") != "onehot":
        errors.append("spec training must pin score_loss=ce and score_target=onehot")
    seeds = training.get("seeds")
    if (not isinstance(seeds, list) or len(seeds) < 2
            or any(not _is_int(seed) or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        errors.append("spec training.seeds must list at least two unique non-negative seeds")
    optional_seed = training.get("optional_seed")
    if optional_seed is not None:
        if not _is_int(optional_seed) or optional_seed < 0:
            errors.append("spec training.optional_seed must be a non-negative integer or null")
        elif isinstance(seeds, list) and optional_seed in seeds:
            errors.append("spec training.optional_seed must differ from the initial seeds")

    lora = spec.get("lora")
    if not isinstance(lora, dict):
        errors.append("spec lora must be an object")
    else:
        for key in ("rank", "alpha", "layers"):
            if not _is_int(lora.get(key)) or lora[key] <= 0:
                errors.append(f"spec lora.{key} must be a positive integer")
        targets = lora.get("targets")
        if (not isinstance(targets, list) or not targets
                or any(not isinstance(item, str) or not item.strip() for item in targets)):
            errors.append("spec lora.targets must be a non-empty list of names")
        dropout = lora.get("dropout", 0.0)
        if not _is_number(dropout) or float(dropout) < 0:
            errors.append("spec lora.dropout must be a non-negative number")

    arms = spec.get("arms")
    if not isinstance(arms, list) or not arms:
        errors.append("spec arms must be a non-empty list")
        arms = []
    names: list[str] = []
    kinds: list[str] = []
    for index, arm in enumerate(arms):
        if not isinstance(arm, dict):
            errors.append(f"spec arms[{index}] must be an object")
            continue
        name = arm.get("name")
        kind = arm.get("kind")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"spec arms[{index}].name must be non-empty")
        else:
            if name in names:
                errors.append(f"duplicate arm name {name!r}")
            names.append(name)
        if kind not in {"frozen", "lora", "full_ft"}:
            errors.append(f"spec arms[{index}].kind is invalid: {kind!r}")
            continue
        kinds.append(kind)
        if kind == "frozen":
            if "lr" in arm and arm["lr"] is not None:
                errors.append(f"frozen arm {name!r} must not declare an lr")
        else:
            if not _is_number(arm.get("lr")) or float(arm["lr"]) <= 0:
                errors.append(f"trained arm {name!r} must declare a positive lr")
    if kinds.count("frozen") != 1:
        errors.append("spec arms must contain exactly one frozen arm")
    if "lora" not in kinds:
        errors.append("spec arms must contain at least one lora arm")
    # A full_ft arm is optional: feasibility is gated by the memory preflight,
    # and the stop rules require an amended pre-registration without it if the
    # preflight fails.

    readouts = spec.get("readouts")
    seen_readouts: dict[str, dict] = {}
    if not isinstance(readouts, list) or not readouts:
        errors.append("spec readouts must be a non-empty list")
    else:
        for readout in readouts:
            if not isinstance(readout, dict):
                errors.append("each readout must be an object")
                continue
            name = readout.get("name")
            if name in seen_readouts:
                errors.append(f"duplicate readout name {name!r}")
            seen_readouts[name] = readout
            expected_class = REQUIRED_READOUTS.get(name)
            if expected_class is None:
                errors.append(f"unknown readout {name!r}")
            elif readout.get("class") != expected_class:
                errors.append(
                    f"readout {name!r} class must be {expected_class!r}"
                )
            if not isinstance(readout.get("script"), str) or not readout["script"].strip():
                errors.append(f"readout {name!r} must name its script")
            orders = readout.get("orders")
            if not isinstance(orders, list) or not orders:
                errors.append(f"readout {name!r} must declare orders")
        for name in REQUIRED_READOUTS:
            if name not in seen_readouts:
                errors.append(f"spec must include the {name!r} readout")
    native = seen_readouts.get("native_reranker")
    if native is not None and native.get("orders") != ["natural"]:
        errors.append(
            "native reranker scores each option independently, so its orders "
            "must be ['natural']"
        )
    trained = seen_readouts.get("trained_vocab_panel2")
    if trained is not None and trained.get("orders") != ["natural", "reversed"]:
        errors.append(
            "trained panel-2 readout must declare ['natural', 'reversed']"
        )

    evaluation = spec.get("eval")
    if not isinstance(evaluation, dict):
        errors.append("spec eval must be an object")
    else:
        for key in ("benchmark_val_rows", "jevbench_items"):
            if not _is_int(evaluation.get(key)) or evaluation[key] <= 0:
                errors.append(f"spec eval.{key} must be a positive integer")
        if evaluation.get("benchmark_val_rows") != 9923:
            errors.append("spec eval.benchmark_val_rows must pin the 9,923 non-synthetic val rows")
        if evaluation.get("jevbench_items") != 231:
            errors.append("spec eval.jevbench_items must pin the 231 public items")
        if evaluation.get("primary_endpoint") != "benchmark_val_paired_accuracy":
            errors.append(
                "spec eval.primary_endpoint must be benchmark_val_paired_accuracy"
            )
        if evaluation.get("secondary_endpoint") != "jevbench_order_averaged_accuracy":
            errors.append(
                "spec eval.secondary_endpoint must be "
                "jevbench_order_averaged_accuracy"
            )
        if evaluation.get("paired_test") != "exact_mcnemar_two_sided":
            errors.append("spec eval.paired_test must be exact_mcnemar_two_sided")
        if evaluation.get("seeds_pooled_as_items") is not False:
            errors.append("spec eval.seeds_pooled_as_items must be false")
        if evaluation.get("eval_world") != 1:
            errors.append("spec eval.eval_world must be 1 (single-device evaluation)")
        power = evaluation.get("power")
        if not isinstance(power, dict):
            errors.append("spec eval.power must be an object")
        else:
            if power.get("jevbench_n") != 231:
                errors.append("spec eval.power.jevbench_n must be 231")
            expected_one = 100.0 / 231.0
            if (not _is_number(power.get("jevbench_one_item_pp"))
                    or abs(float(power["jevbench_one_item_pp"]) - expected_one) > 0.01):
                errors.append(
                    "spec eval.power.jevbench_one_item_pp must be 100/231 pp"
                )
            for key in ("jevbench_detectable_80pct_overall_pp",
                        "jevbench_detectable_80pct_hard_pp"):
                if not _is_number(power.get(key)) or float(power[key]) <= 0:
                    errors.append(f"spec eval.power.{key} must be positive")

    budget = spec.get("budget")
    if not isinstance(budget, dict):
        errors.append("spec budget must be an object")
    else:
        for key in ("max_gpu_hours_total", "max_gpu_hours_per_training_arm",
                    "max_gpu_hours_per_evaluation"):
            if not _is_number(budget.get(key)) or float(budget[key]) <= 0:
                errors.append(f"spec budget.{key} must be a positive number")
        if not isinstance(budget.get("owner_approved"), bool):
            errors.append("spec budget.owner_approved must be a boolean")
        auth = budget.get("owner_authorization")
        if auth is not None:
            if not isinstance(auth, dict):
                errors.append("spec budget.owner_authorization must be an object")
            else:
                if not isinstance(auth.get("status"), str) or not auth["status"].strip():
                    errors.append("spec budget.owner_authorization.status must be non-empty")
                for key in ("scope", "evidence", "recorded_date"):
                    if not isinstance(auth.get(key), str) or not auth[key].strip():
                        errors.append(f"spec budget.owner_authorization.{key} must be non-empty")
        if not budget_authorized(spec):
            errors.append(
                "spec budget must have owner_approved=true or a recorded "
                "owner_authorization with status='satisfied'"
            )
        concurrent = budget.get("max_concurrent_jobs")
        if not _is_int(concurrent) or concurrent != 1:
            errors.append("spec budget.max_concurrent_jobs must be 1 (one GPU job at a time)")
        if all(_is_number(budget.get(key)) for key in (
            "max_gpu_hours_total", "max_gpu_hours_per_training_arm",
            "max_gpu_hours_per_evaluation")):
            worst_case, initial = budget_worst_case(spec)
            if worst_case > float(budget["max_gpu_hours_total"]) + 1e-9:
                errors.append(
                    f"spec budget.max_gpu_hours_total={budget['max_gpu_hours_total']} "
                    f"is below the worst-case envelope {worst_case:.2f} GPU-h"
                )

    stop = spec.get("stop_rules")
    if not isinstance(stop, dict):
        errors.append("spec stop_rules must be an object")
    else:
        for key in ("stop_on_non_finite", "stop_on_loss_rise",
                    "max_gpu_hours_enforced"):
            if stop.get(key) is not True:
                errors.append(f"spec stop_rules.{key} must be true")
        for key in ("flat_band_val_pp", "capacity_gap_val_pp"):
            if not _is_number(stop.get(key)) or float(stop[key]) <= 0:
                errors.append(f"spec stop_rules.{key} must be a positive number")
        if not isinstance(stop.get("third_seed_trigger"), str) or not stop["third_seed_trigger"].strip():
            errors.append("spec stop_rules.third_seed_trigger must be non-empty")
        contrasts = stop.get("primary_contrasts")
        if not isinstance(contrasts, list) or not contrasts:
            errors.append("spec stop_rules.primary_contrasts must be non-empty")

    gates = spec.get("gates")
    if not isinstance(gates, dict):
        errors.append("spec gates must be an object")
    else:
        for key in REQUIRED_GATES:
            if not isinstance(gates.get(key), bool):
                errors.append(f"spec gates.{key} must be a boolean")

    provenance = spec.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(
        provenance.get("required_fields"), list
    ):
        errors.append("spec provenance.required_fields must be a list")
    else:
        missing_fields = [
            field for field in REQUIRED_PROVENANCE
            if field not in provenance["required_fields"]
        ]
        if missing_fields:
            errors.append(
                "spec provenance.required_fields is missing: "
                + ", ".join(missing_fields)
            )
    return errors


def budget_worst_case(spec: dict) -> tuple[float, float]:
    """Return ``(worst_case_gpu_hours, initial_two_seed_gpu_hours)``.

    The envelope counts one evaluation launch per frozen and trained
    checkpoint in addition to each training launch; the optional third seed is
    included in the worst case so escalation is affordable by construction.
    """
    budget = spec["budget"]
    training = spec["training"]
    trained_arms = sum(
        1 for arm in spec["arms"] if arm.get("kind") in {"lora", "full_ft"}
    )
    initial_seeds = len(training.get("seeds") or [])
    optional = 1 if training.get("optional_seed") is not None else 0
    per_train = float(budget["max_gpu_hours_per_training_arm"])
    per_eval = float(budget["max_gpu_hours_per_evaluation"])

    def envelope(seed_count: int) -> float:
        launches = trained_arms * seed_count
        evaluations = 1 + launches
        return launches * per_train + evaluations * per_eval

    return envelope(initial_seeds + optional), envelope(initial_seeds)


def normalize_targets(value: Any) -> str:
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def build_launch_plan(spec: dict, manifest: dict, run_root: str = "{run_root}") -> dict:
    """Deterministic command plan for every arm and seed (no side effects)."""
    errors = validate_spec(spec)
    if errors:
        raise ValueError("spec invalid: " + "; ".join(errors))
    training = spec["training"]
    lora = spec["lora"]
    model_id = spec["model"]["id"]
    plan_sha = manifest["plan_sha256"]
    eval_plan_sha = manifest["eval_plan_sha256"]
    noul_args = ["--noul-gold", manifest["noul_gold"]]
    if manifest["noul_gold"] == "position":
        noul_args.append("--plan-unpermuted-noul")
    phase2 = "model/scripts/train_panel2_lora.py"
    materialize = "model/scripts/panel2_materialize_hf.py"
    native_eval = "model/scripts/eval_jevbench_reranker.py"
    panel2_eval = "model/scripts/eval_jevbench_panel2.py"

    def common_train_args(seed: int, arm_name: str) -> list[str]:
        return [
            "--model", model_id,
            "--plan", f"{run_root}/data/plan.jsonl",
            "--plan-sha256", plan_sha,
            "--eval-plan", f"{run_root}/data/eval_plan.jsonl",
            "--eval-plan-sha256", eval_plan_sha,
            *noul_args,
            "--seed", str(seed),
            "--epochs", str(training["epochs"]),
            "--batch-rows", str(training["batch_rows"]),
            "--world", str(training["world"]),
            "--max-row-tokens", str(training["max_row_tokens"]),
            "--weight-decay", str(training["weight_decay"]),
            "--max-grad-norm", str(training["max_grad_norm"]),
            "--warmup-fraction", str(training["warmup_fraction"]),
            "--score-loss", training["score_loss"],
            "--score-target", training["score_target"],
            "--optimizer-precision", training["optimizer_precision"],
            "--output", f"{run_root}/train/{arm_name}/seed{seed}",
        ]

    arms_plan: list[dict] = []
    for arm in spec["arms"]:
        kind = arm["kind"]
        name = arm["name"]
        if kind == "frozen":
            panel2_out = f"{run_root}/eval/{name}/panel2"
            native_out = f"{run_root}/eval/{name}/native_jevbench.json"
            commands = [
                {
                    "step": "frozen_panel2_eval",
                    "command": [
                        "python", phase2,
                        "--model", model_id,
                        "--plan", f"{run_root}/data/plan.jsonl",
                        "--plan-sha256", plan_sha,
                        "--eval-plan", f"{run_root}/data/eval_plan.jsonl",
                        "--eval-plan-sha256", eval_plan_sha,
                        *noul_args,
                        "--eval-only", "--full-ft",
                        "--world", "1", "--rank", "0",
                        "--seed", str(training["seeds"][0]),
                        "--output", panel2_out,
                    ],
                },
                {
                    "step": "frozen_native_eval",
                    "command": [
                        "python", native_eval,
                        "--model", model_id,
                        "--snapshot", f"{run_root}/models/{model_id.split('/')[-1]}",
                        "--output", native_out,
                    ],
                },
            ]
            arms_plan.append({
                "name": name, "kind": kind,
                "readouts": ["trained_vocab_panel2", "native_reranker"],
                "seed_shared": training["seeds"][0],
                "world": 1,
                "commands": commands,
            })
            continue
        seeds = list(training["seeds"])
        if training.get("optional_seed") is not None:
            seeds.append(training["optional_seed"])
        for seed in seeds:
            out = f"{run_root}/train/{name}/seed{seed}"
            cmd = ["python", phase2, *common_train_args(seed, name),
                   "--lr", str(arm["lr"])]
            if kind == "lora":
                cmd += [
                    "--lora-rank", str(lora["rank"]),
                    "--lora-alpha", str(lora["alpha"]),
                    "--lora-layers", str(lora["layers"]),
                    "--lora-targets", normalize_targets(lora["targets"]),
                ]
            else:
                cmd += ["--full-ft", "--save-weights"]
            merged = f"{run_root}/merged/{name}/seed{seed}"
            mat = [
                "python", materialize,
                "--base-model", model_id,
                "--base-snapshot", f"{run_root}/models/{model_id.split('/')[-1]}",
                "--trainer-output", out,
                "--kind", kind,
                "--output", merged,
            ]
            if kind == "lora":
                mat += [
                    "--lora-rank", str(lora["rank"]),
                    "--lora-alpha", str(lora["alpha"]),
                    "--lora-layers", str(lora["layers"]),
                    "--lora-targets", normalize_targets(lora["targets"]),
                ]
            eval_dir = f"{run_root}/eval/{name}/seed{seed}"
            commands = [
                {"step": "train", "command": cmd},
                {"step": "materialize_hf", "command": mat},
                {
                    "step": "panel2_val_eval",
                    "command": [
                        "python", phase2,
                        "--model", merged,
                        "--plan", f"{run_root}/data/plan.jsonl",
                        "--plan-sha256", plan_sha,
                        "--eval-plan", f"{run_root}/data/eval_plan.jsonl",
                        "--eval-plan-sha256", eval_plan_sha,
                        *noul_args,
                        "--eval-only", "--full-ft",
                        "--world", "1", "--rank", "0",
                        "--seed", str(seed),
                        "--output", f"{eval_dir}/panel2_val",
                    ],
                },
                {
                    "step": "panel2_jevbench_eval",
                    "command": [
                        "python", panel2_eval,
                        "--model", model_id,
                        "--snapshot", merged,
                        "--output", f"{eval_dir}/panel2_jevbench.json",
                    ],
                },
                {
                    "step": "native_jevbench_eval",
                    "command": [
                        "python", native_eval,
                        "--model", model_id,
                        "--snapshot", merged,
                        "--output", f"{eval_dir}/native_jevbench.json",
                    ],
                },
            ]
            arms_plan.append({
                "name": name, "kind": kind, "seed": seed,
                "lr": arm["lr"],
                "world": training["world"],
                "launcher": f"torchrun --nproc_per_node={training['world']}",
                "readouts": ["trained_vocab_panel2", "native_reranker"],
                "commands": commands,
            })
    return {
        "experiment": spec["experiment"],
        "spec_sha256": sha256_json(spec),
        "freeze_manifest_sha256": manifest.get("_manifest_sha256"),
        "data": {
            "canonical_sha256": manifest["canonical_sha256"],
            "split_variant": manifest["split_variant"],
            "plan_sha256": plan_sha,
            "eval_plan_sha256": eval_plan_sha,
            "plan_rows": manifest["plan_rows"],
            "plan_train_rows": manifest["plan_train_rows"],
            "eval_plan_val_rows": manifest["eval_plan_val_rows"],
        },
        "shared_training": dict(training),
        "lora": dict(lora),
        "readouts": list(spec["readouts"]),
        "arms": arms_plan,
        "budget": dict(spec["budget"]),
        "stop_rules": dict(spec["stop_rules"]),
        "provenance_required": list(spec["provenance"]["required_fields"]),
    }


def evaluate_gates(
    spec: dict,
    freeze_manifest_path: Path | None = None,
    runtime_evidence: dict | None = None,
) -> dict:
    """Return a readiness report with every blocking reason named."""
    blocked: list[str] = []
    checks: dict[str, Any] = {}
    errors = validate_spec(spec)
    checks["spec_valid"] = not errors
    checks["spec_errors"] = errors
    if errors:
        blocked.append("spec_invalid")

    if spec.get("status") != "preregistered":
        blocked.append("status_not_preregistered")
    checks["status"] = spec.get("status")

    pins = spec.get("data_pins") or {}
    unset = [key for key in REQUIRED_PINS if pins.get(key) is None]
    checks["pins_missing"] = unset
    if unset:
        blocked.append("pins_unset")

    handoff = pins.get("freeze_handoff_commit")
    checks["freeze_handoff_commit"] = handoff
    if handoff is None:
        blocked.append("freeze_handoff_missing")

    manifest = None
    manifest_sha = None
    manifest_errors: list[str] = []
    if freeze_manifest_path is None:
        blocked.append("freeze_manifest_not_supplied")
        checks["freeze_manifest_path_supplied"] = False
    else:
        path = Path(freeze_manifest_path)
        checks["freeze_manifest_path_supplied"] = True
        if not path.is_file():
            blocked.append("freeze_manifest_missing")
            manifest_errors.append(f"freeze manifest does not exist: {path}")
        else:
            manifest_sha = sha256_file(path)
            checks["freeze_manifest_sha256"] = manifest_sha
            pinned_sha = pins.get("freeze_manifest_sha256")
            if pinned_sha is not None and pinned_sha != manifest_sha:
                blocked.append("freeze_manifest_sha_mismatch")
                manifest_errors.append(
                    f"freeze manifest sha256 {manifest_sha} does not match pin {pinned_sha}"
                )
            try:
                manifest = load_json(path)
            except (OSError, json.JSONDecodeError) as error:
                blocked.append("freeze_manifest_unreadable")
                manifest_errors.append(f"cannot read freeze manifest: {error}")
            else:
                if not pinned_sha:
                    blocked.append("freeze_manifest_pin_unset")
                    manifest_errors.append("freeze_manifest_sha256 pin is not set")
                manifest_errors.extend(validate_freeze_manifest(manifest, pins))
    checks["freeze_manifest_errors"] = manifest_errors
    if manifest_errors:
        blocked.append("freeze_manifest_invalid")
    checks["freeze_manifest"] = manifest

    # Step count must follow the frozen plan row count exactly.
    if manifest is not None:
        training = spec.get("training") or {}
        try:
            rows = int(manifest["plan_train_rows"])
            per_step = int(training["batch_rows"]) * int(training["world"])
            expected = math.ceil(rows / per_step) * int(training["epochs"])
            checks["expected_steps"] = expected
            checks["declared_steps"] = training.get("steps")
            if expected != training.get("steps"):
                blocked.append("steps_mismatch")
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            blocked.append("steps_uncheckable")

    budget = spec.get("budget") or {}
    checks["owner_approved"] = budget.get("owner_approved")
    checks["owner_authorization"] = budget.get("owner_authorization")
    if not budget_authorized(spec):
        blocked.append("budget_not_approved")
    try:
        worst_case, initial = budget_worst_case(spec)
        checks["budget_worst_case_gpu_hours"] = worst_case
        checks["budget_initial_gpu_hours"] = initial
        if worst_case > float(budget.get("max_gpu_hours_total", 0)) + 1e-9:
            blocked.append("budget_exceeded")
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        blocked.append("budget_uncheckable")
    if budget.get("max_concurrent_jobs") != 1:
        blocked.append("concurrency_not_serial")

    gates = spec.get("gates") or {}
    false_gates = [
        key for key in REQUIRED_GATES
        if gates.get(key) is not True and not runtime_gate_satisfied(runtime_evidence, key)
    ]
    checks["gates_false"] = false_gates
    checks["runtime_gate_evidence"] = (
        sha256_json(runtime_evidence) if isinstance(runtime_evidence, dict) else None
    )
    if false_gates:
        blocked.append("gate_checklist_incomplete")

    ready = not blocked
    checks["ready"] = ready
    checks["blocked_by"] = blocked
    checks["spec_sha256"] = sha256_json(spec) if isinstance(spec, dict) else None
    checks["freeze_manifest_sha256"] = manifest_sha
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--freeze-manifest", type=Path, default=None)
    parser.add_argument(
        "--runtime-evidence", type=Path, default=None,
        help="JSON evidence for launch-time technical gates (idle check, "
             "no peer job, full-FT memory preflight)",
    )
    parser.add_argument(
        "--mode", choices=("report", "plan"), default="report",
        help="report prints gate status; plan prints deterministic launch commands",
    )
    parser.add_argument("--require-ready", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    spec = load_json(args.spec)
    runtime_evidence = None
    if args.runtime_evidence is not None:
        runtime_evidence = load_json(args.runtime_evidence)
    report = evaluate_gates(spec, args.freeze_manifest, runtime_evidence)
    if args.mode == "report":
        payload = {
            "experiment": spec.get("experiment"),
            "ready": report["ready"],
            "blocked_by": report["blocked_by"],
            "checks": {key: value for key, value in report.items()
                       if key != "freeze_manifest"},
        }
        text = json.dumps(payload, indent=2, sort_keys=True)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if (report["ready"] or not args.require_ready) else 2

    if not report["ready"]:
        text = json.dumps({
            "experiment": spec.get("experiment"),
            "ready": False,
            "blocked_by": report["blocked_by"],
        }, indent=2, sort_keys=True)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 2
    manifest = dict(report["freeze_manifest"])
    manifest["_manifest_sha256"] = report["freeze_manifest_sha256"]
    plan = build_launch_plan(spec, manifest)
    text = json.dumps(plan, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
