"""Offline tests for configurable candidate-local training recipes."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model.scripts import train_candidate_local_matched as matched  # noqa: E402
from model.training import recipe as recipe_lib  # noqa: E402


def test_certified_baseline_matches_trainer_parser_defaults():
    base = [
        "train", "--arm", "lora", "--train-plan", "a",
        "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
        "--selection-plan-sha256", "1" * 64, "--outdir", "d",
        "--code-commit", "test",
    ]
    args = matched.build_parser().parse_args(base)
    recipe = recipe_lib.CERTIFIED_BASELINE_RECIPE
    assert recipe.steps == args.steps
    assert recipe.batch_rows == args.batch_rows
    assert recipe.item_batch == args.item_batch
    assert recipe.n_perm == args.n_perm
    assert recipe.lam == args.lam
    assert recipe.head_lr == args.head_lr
    assert recipe.backbone_lr == args.backbone_lr
    assert recipe.weight_decay == args.weight_decay
    assert recipe.execution == args.execution
    assert recipe.candidate_batch == args.candidate_batch
    assert recipe.row_batch == args.row_batch
    assert recipe.stage_mode == "joint"


def test_named_direct_joint_recipe_is_bounded_candidate_not_default():
    recipe = recipe_lib.NAMED_RECIPES[recipe_lib.RECIPE_NAME_DIRECT_JOINT]
    assert recipe.backbone_lr == 3e-6
    assert recipe.batch_rows == 32
    assert recipe.n_perm == 1
    assert recipe.lam == 0.0
    assert recipe.stage_mode == "joint"
    assert "single seed" in recipe.limitations.lower()
    assert recipe_lib.CERTIFIED_BASELINE_RECIPE.backbone_lr == 1e-5


def test_no_recipe_flags_preserves_legacy_path():
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "frozen", "--train-plan", "a",
            "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
            "--selection-plan-sha256", "1" * 64, "--outdir", "d",
            "--code-commit", "test",
        ]
    )
    args._recipe_explicit_fields = frozenset()
    assert matched.resolve_training_recipe(args) is None
    assert not hasattr(args, "resolved_recipe")


def test_explicit_cli_override_is_detected_with_both_syntaxes():
    assert matched.explicit_recipe_fields(["--backbone-lr", "3e-6"]) == frozenset(
        {"backbone_lr"}
    )
    assert matched.explicit_recipe_fields(["--backbone-lr=3e-6"]) == frozenset(
        {"backbone_lr"}
    )
    assert matched.explicit_recipe_fields(["--steps", "128", "--lam=0"]) == frozenset(
        {"steps", "lam"}
    )
    assert matched.explicit_recipe_fields(["--unknown", "x"]) == frozenset()


def test_named_recipe_and_explicit_override_resolution():
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "lora", "--recipe", recipe_lib.RECIPE_NAME_DIRECT_JOINT,
            "--backbone-lr", "5e-6", "--train-plan", "a",
            "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
            "--selection-plan-sha256", "1" * 64, "--outdir", "d",
            "--code-commit", "test",
        ]
    )
    args._recipe_explicit_fields = frozenset({"backbone_lr"})
    recipe = matched.resolve_training_recipe(args)
    assert recipe is not None
    assert recipe.backbone_lr == 5e-6
    assert args.backbone_lr == 5e-6
    assert args.batch_rows == 32
    assert args.n_perm == 1
    assert args.execution == "batched"
    assert args.stage_mode == "joint"


def test_recipe_file_roundtrip_and_unknown_rejection(tmp_path):
    path = tmp_path / "recipe.json"
    payload = recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE.to_dict()
    path.write_text(json.dumps(payload))
    loaded = recipe_lib.load_recipe_file(path)
    assert loaded == recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE
    payload["unknown_field"] = 1
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="unknown field"):
        recipe_lib.load_recipe_file(path)
    payload = recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE.to_dict()
    payload["schema"] = "wrong/v0"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="schema"):
        recipe_lib.load_recipe_file(path)
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        recipe_lib.load_recipe_file(path)


def test_invalid_recipe_values_fail_closed():
    for override, message in [
        ({"steps": 0}, "steps"),
        ({"batch_rows": -1}, "batch_rows"),
        ({"item_batch": 0}, "item_batch"),
        ({"lam": -0.1}, "lam"),
        ({"head_lr": 0}, "head_lr"),
        ({"backbone_lr": float("nan")}, "backbone_lr"),
        ({"weight_decay": -1}, "weight_decay"),
        ({"execution": "invalid"}, "execution"),
        ({"stage_mode": "invalid"}, "stage_mode"),
        ({"stage_mode": "joint", "stage_warmup_steps": 1}, "joint"),
        (
            {"stage_mode": "head_then_backbone", "stage_warmup_steps": 0},
            "head_then_backbone",
        ),
        (
            {"stage_mode": "head_then_backbone", "stage_warmup_steps": 128},
            "head_then_backbone",
        ),
        ({"stage_mode": "progressive", "stage_progressive_steps": 0}, "progressive"),
        ({"stage_mode": "progressive", "stage_progressive_blocks": 0}, "progressive"),
    ]:
        with pytest.raises(ValueError, match=message):
            recipe_lib.validate_recipe(
                replace(
                    recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE, **override
                )
            )


def test_frozen_arm_rejects_warmup_stage():
    recipe = replace(
        recipe_lib.CERTIFIED_BASELINE_RECIPE,
        stage_mode="head_then_backbone",
        stage_warmup_steps=2,
        steps=4,
    )
    with pytest.raises(ValueError, match="frozen arm"):
        recipe_lib.validate_recipe_for_arm(recipe, "frozen")
    recipe_lib.validate_recipe_for_arm(recipe, "lora")


def test_stage_plan_boundaries_and_lookup():
    joint = recipe_lib.build_stage_plan(recipe_lib.CERTIFIED_BASELINE_RECIPE)
    assert joint == ({"start_step": 1, "backbone": "all"},)
    warm = recipe_lib.build_stage_plan(
        replace(
            recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE,
            stage_mode="head_then_backbone",
            stage_warmup_steps=32,
        )
    )
    assert warm == (
        {"start_step": 1, "backbone": "none"},
        {"start_step": 33, "backbone": "all"},
    )
    assert recipe_lib.stage_index_for_step(warm, 1) == 0
    assert recipe_lib.stage_index_for_step(warm, 32) == 0
    assert recipe_lib.stage_index_for_step(warm, 33) == 1
    assert recipe_lib.stage_index_for_step(warm, 128) == 1
    progressive = recipe_lib.build_stage_plan(
        replace(
            recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE,
            stage_mode="progressive",
            stage_warmup_steps=8,
            stage_progressive_steps=8,
            stage_progressive_blocks=2,
        )
    )
    assert progressive == (
        {"start_step": 1, "backbone": "none"},
        {"start_step": 9, "backbone": "last2"},
        {"start_step": 17, "backbone": "all"},
    )


def test_accumulation_scaling_matches_full_batch_mean():
    for total in (1, 2, 3, 7, 8, 32):
        for micro in (1, 2, 4, 8, 32):
            if micro > total:
                continue
            scale = recipe_lib.accumulation_scale(micro, total)
            parts = [
                (end - start) * scale
                for start, end in recipe_lib.microbatch_slices(total, micro)
            ]
            assert sum(parts) == pytest.approx(1.0)
    assert recipe_lib.accumulation_scale(4, 32) == pytest.approx(1.0 / 32)
    with pytest.raises(ValueError):
        recipe_lib.accumulation_scale(5, 4)


class _ParamModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [torch.nn.Linear(2, 2, bias=False) for _ in range(3)]
        )
        self.backbone = type("Backbone", (), {"layers": self.layers})()
        self.backbone_params = [
            parameter for layer in self.layers for parameter in layer.parameters()
        ]
        self.shared_embedding_tensors = [torch.nn.Parameter(torch.tensor(4.0))]


def test_apply_stage_freezes_backbone_and_shared_embeddings():
    model = _ParamModel()
    counts = [parameter.numel() for parameter in model.backbone_params]
    assert recipe_lib.apply_stage(model, "none") == 0
    assert [p.requires_grad for p in model.backbone_params] == [False] * 3
    assert model.shared_embedding_tensors[0].requires_grad is False
    assert recipe_lib.apply_stage(model, "last1") == counts[2]
    assert [p.requires_grad for p in model.backbone_params] == [False, False, True]
    assert recipe_lib.apply_stage(model, "last2") == counts[1] + counts[2]
    assert [p.requires_grad for p in model.backbone_params] == [False, True, True]
    assert recipe_lib.apply_stage(model, "all") == sum(counts)
    assert [p.requires_grad for p in model.backbone_params] == [True] * 3
    assert model.shared_embedding_tensors[0].requires_grad is False
    with pytest.raises(ValueError, match="lastN stage requires N >= 1"):
        recipe_lib.apply_stage(model, "last0")
    with pytest.raises(ValueError, match="unknown backbone stage"):
        recipe_lib.apply_stage(model, "bogus")


def test_recipe_fields_are_json_safe():
    for recipe in recipe_lib.NAMED_RECIPES.values():
        payload = recipe.to_dict()
        assert payload["schema"] == recipe_lib.RECIPE_SCHEMA
        json.dumps(payload)
        assert set(payload) >= recipe_lib.OVERRIDABLE_FIELDS


def test_recipe_file_can_drive_train_parser(tmp_path):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE.to_dict()))
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "lora", "--recipe-file", str(path),
            "--train-plan", "a", "--train-plan-sha256", "0" * 64,
            "--selection-plan", "b", "--selection-plan-sha256", "1" * 64,
            "--outdir", "d", "--code-commit", "test",
        ]
    )
    args._recipe_explicit_fields = frozenset()
    recipe = matched.resolve_training_recipe(args)
    assert recipe == recipe_lib.DIRECT_JOINT_LR3E6_B32_CE_RECIPE
    assert args.steps == 128
    assert args.item_batch == 4
    assert args.n_perm == 1
    with pytest.raises(ValueError, match="not both"):
        matched.resolve_training_recipe(
            matched.build_parser().parse_args(
                [
                    "train", "--arm", "lora", "--recipe-file", str(path),
                    "--recipe", recipe_lib.RECIPE_NAME_CERTIFIED,
                    "--train-plan", "a", "--train-plan-sha256", "0" * 64,
                    "--selection-plan", "b", "--selection-plan-sha256", "1" * 64,
                    "--outdir", "d", "--code-commit", "test",
                ]
            )
        )
