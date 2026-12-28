"""Configurable training recipes for candidate-local matched training.

The certified baseline recipe records the existing defaults of
``model.scripts.train_candidate_local_matched``.  Additional named recipes are
explicit, bounded configurations supported by diagnostics; they are not
universal defaults.  A recipe only selects optimization/execution settings:
data plans, roles, model identity and checkpoints keep their existing
fail-closed contracts.

A recipe can be selected by name, loaded from a JSON file, and then overridden
by explicitly supplied CLI flags.  Unknown names, fields, or invalid stage
plans are rejected.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

RECIPE_SCHEMA = "krino.training_recipe/v1"
STAGE_MODES = ("joint", "head_then_backbone", "progressive")
RECIPE_NAME_CERTIFIED = "certified-baseline"
RECIPE_NAME_DIRECT_JOINT = "direct-joint-lr3e-6-b32-ce"


@dataclass(frozen=True)
class TrainingRecipe:
    """One bounded, serializable training recipe.

    ``steps``, ``batch_rows``, ``n_perm``, ``lam`` and the optimizer fields
    mirror the certified trainer CLI.  ``item_batch`` is the microbatch size
    used for gradient accumulation; every microbatch is scaled by its share of
    ``batch_rows`` so the accumulated gradient is the full-step mean gradient.
    """

    name: str = RECIPE_NAME_CERTIFIED
    steps: int = 12
    batch_rows: int = 4
    item_batch: int = 1
    n_perm: int = 2
    lam: float = 0.5
    head_lr: float = 1e-3
    backbone_lr: float = 1e-5
    weight_decay: float = 0.01
    execution: str = "item"
    candidate_batch: int = 8
    row_batch: int = 32
    stage_mode: str = "joint"
    stage_warmup_steps: int = 0
    stage_progressive_steps: int = 0
    stage_progressive_blocks: int = 0
    description: str = ""
    evidence: str = ""
    limitations: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"schema": RECIPE_SCHEMA, **asdict(self)}


CERTIFIED_BASELINE_RECIPE = TrainingRecipe(
    name=RECIPE_NAME_CERTIFIED,
    description=(
        "Existing candidate-local matched trainer defaults; no recipe flag is "
        "required and no behavior changes when this recipe is selected."
    ),
    evidence="Preserves model/scripts/train_candidate_local_matched.py defaults.",
    limitations="Default is a compatibility baseline, not a tuned recommendation.",
)

#: Direct joint LoRA at backbone LR 3e-6, effective batch 32, CE-only.
#: Source: epic #480 workstream C, single-seed bounded 128-step choice-only
#: pilot.  It is a supported candidate configuration, not a universal default.
DIRECT_JOINT_LR3E6_B32_CE_RECIPE = TrainingRecipe(
    name=RECIPE_NAME_DIRECT_JOINT,
    steps=128,
    batch_rows=32,
    item_batch=4,
    n_perm=1,
    lam=0.0,
    head_lr=1e-3,
    backbone_lr=3e-6,
    weight_decay=0.01,
    execution="batched",
    candidate_batch=4,
    row_batch=32,
    stage_mode="joint",
    description=(
        "Direct joint LoRA+head adaptation, backbone LR 3e-6, effective batch "
        "32, one order, CE only; no frozen-head warm start and no JS term."
    ),
    evidence=(
        "#480 C supports direct joint LoRA + LR 3e-6 + effective batch 32 "
        "(C wave2 joint, n_perm=2, lam=0.5: selection NLL 0.568752 at step 128); "
        "#480 D supports one-order CE-only as the cheaper loss setting "
        "(D exposure-matched 256-step NLL 0.368766 vs two-order 0.369257)."
    ),
    limitations=(
        "The exact combined recipe (LR 3e-6 + batch32 + one-order CE) was not "
        "run as one diagnostic arm; C and D were separate bounded single seed "
        "choice-only pilots. It is an engineering candidate, not a measured "
        "universal default or a formal/production/acceptance result."
    ),
)

NAMED_RECIPES: dict[str, TrainingRecipe] = {
    recipe.name: recipe
    for recipe in (CERTIFIED_BASELINE_RECIPE, DIRECT_JOINT_LR3E6_B32_CE_RECIPE)
}

_RECIPE_FIELDS = frozenset(field.name for field in fields(TrainingRecipe))
_METADATA_FIELDS = frozenset({"description", "evidence", "limitations"})
_FILE_FIELDS = _RECIPE_FIELDS | {"schema"}
#: Fields that can be overridden from the train CLI.  ``name`` and metadata
#: are recipe identity, not per-run CLI values.
OVERRIDABLE_FIELDS = frozenset(
    {
        "steps",
        "batch_rows",
        "item_batch",
        "n_perm",
        "lam",
        "head_lr",
        "backbone_lr",
        "weight_decay",
        "execution",
        "candidate_batch",
        "row_batch",
        "stage_mode",
        "stage_warmup_steps",
        "stage_progressive_steps",
        "stage_progressive_blocks",
    }
)
_POSITIVE_INT_FIELDS = (
    "steps",
    "batch_rows",
    "item_batch",
    "n_perm",
    "candidate_batch",
    "row_batch",
)
_NONNEGATIVE_INT_FIELDS = (
    "stage_warmup_steps",
    "stage_progressive_steps",
    "stage_progressive_blocks",
)
_FINITE_NONNEGATIVE_FLOAT_FIELDS = ("lam", "weight_decay")
_FINITE_POSITIVE_FLOAT_FIELDS = ("head_lr", "backbone_lr")
_EXECUTIONS = ("item", "batched")


def validate_recipe(recipe: TrainingRecipe) -> TrainingRecipe:
    """Validate one recipe, raising ``ValueError`` with a precise reason."""
    if not isinstance(recipe.name, str) or not recipe.name.strip():
        raise ValueError("recipe name must be a non-empty string")
    for name in _POSITIVE_INT_FIELDS:
        value = getattr(recipe, name)
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"recipe {name} must be a positive integer")
    for name in _NONNEGATIVE_INT_FIELDS:
        value = getattr(recipe, name)
        if isinstance(value, bool) or int(value) != value or value < 0:
            raise ValueError(f"recipe {name} must be a non-negative integer")
    for name in _FINITE_POSITIVE_FLOAT_FIELDS:
        value = float(getattr(recipe, name))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"recipe {name} must be finite and positive")
    for name in _FINITE_NONNEGATIVE_FLOAT_FIELDS:
        value = float(getattr(recipe, name))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"recipe {name} must be finite and non-negative")
    if recipe.execution not in _EXECUTIONS:
        raise ValueError(
            f"recipe execution must be one of {_EXECUTIONS}, got {recipe.execution!r}"
        )
    if recipe.stage_mode not in STAGE_MODES:
        raise ValueError(
            f"recipe stage_mode must be one of {STAGE_MODES}, got {recipe.stage_mode!r}"
        )
    if recipe.stage_mode == "joint" and any(
        (
            recipe.stage_warmup_steps,
            recipe.stage_progressive_steps,
            recipe.stage_progressive_blocks,
        )
    ):
        raise ValueError("joint stage mode requires zero stage warmup/progressive fields")
    if recipe.stage_mode == "head_then_backbone":
        if not 1 <= recipe.stage_warmup_steps < recipe.steps:
            raise ValueError("head_then_backbone requires 1 <= stage_warmup_steps < steps")
        if recipe.stage_progressive_steps or recipe.stage_progressive_blocks:
            raise ValueError("head_then_backbone does not accept progressive stage fields")
    if recipe.stage_mode == "progressive":
        if recipe.stage_warmup_steps < 1 or recipe.stage_progressive_steps < 1:
            raise ValueError(
                "progressive requires stage_warmup_steps>=1 and "
                "stage_progressive_steps>=1"
            )
        if recipe.stage_warmup_steps + recipe.stage_progressive_steps >= recipe.steps:
            raise ValueError(
                "progressive requires stage_warmup_steps + "
                "stage_progressive_steps < steps"
            )
        if recipe.stage_progressive_blocks < 1:
            raise ValueError("progressive requires stage_progressive_blocks>=1")
    return recipe


def validate_recipe_for_arm(recipe: TrainingRecipe, arm: str) -> TrainingRecipe:
    """Reject stage schedules that cannot do anything for a frozen backbone."""
    validate_recipe(recipe)
    if arm == "frozen" and recipe.stage_mode != "joint":
        raise ValueError("frozen arm has no trainable backbone; use stage_mode=joint")
    return recipe


def recipe_from_mapping(
    payload: Mapping[str, Any], *, source: str = "recipe"
) -> TrainingRecipe:
    """Build a recipe from a mapping, rejecting unknown keys/schema."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source} must be a JSON object")
    unknown = sorted(set(payload) - _FILE_FIELDS)
    if unknown:
        raise ValueError(f"{source} has unknown field(s): {', '.join(unknown)}")
    schema = payload.get("schema")
    if schema is not None and schema != RECIPE_SCHEMA:
        raise ValueError(f"{source} schema must be {RECIPE_SCHEMA!r}, got {schema!r}")
    values = {key: payload[key] for key in _RECIPE_FIELDS if key in payload}
    for key in _METADATA_FIELDS:
        if key in payload and not isinstance(payload[key], str):
            raise ValueError(f"{source} {key} must be a string")
    return validate_recipe(TrainingRecipe(**values))


def load_recipe_file(path: str | Path) -> TrainingRecipe:
    """Load and validate a JSON recipe file."""
    recipe_path = Path(path)
    try:
        payload = json.loads(recipe_path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(
            f"recipe file {recipe_path} is not valid JSON: {error}"
        ) from error
    return recipe_from_mapping(payload, source=f"recipe file {recipe_path}")


def resolve_recipe(
    *,
    name: str | None = None,
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TrainingRecipe:
    """Resolve a named/file recipe and apply explicit CLI overrides.

    With neither ``name`` nor ``path`` the certified baseline is used, so the
    no-flag path is exactly the certified trainer defaults.
    """
    if name and path:
        raise ValueError("use either --recipe or --recipe-file, not both")
    if path:
        base = load_recipe_file(path)
    elif name:
        if name not in NAMED_RECIPES:
            known = ", ".join(sorted(NAMED_RECIPES))
            raise ValueError(f"unknown recipe {name!r}; known recipes: {known}")
        base = NAMED_RECIPES[name]
    else:
        base = CERTIFIED_BASELINE_RECIPE
    if not overrides:
        return validate_recipe(base)
    unknown = sorted(set(overrides) - OVERRIDABLE_FIELDS)
    if unknown:
        raise ValueError(f"recipe override field(s) not supported: {', '.join(unknown)}")
    clean = {key: value for key, value in overrides.items() if value is not None}
    return validate_recipe(replace(base, **clean))


def build_stage_plan(recipe: TrainingRecipe) -> tuple[dict[str, Any], ...]:
    """Return explicit stage boundaries for the recipe's adaptation plan."""
    validate_recipe(recipe)
    if recipe.stage_mode == "joint":
        plan = ({"start_step": 1, "backbone": "all"},)
    elif recipe.stage_mode == "head_then_backbone":
        plan = (
            {"start_step": 1, "backbone": "none"},
            {"start_step": recipe.stage_warmup_steps + 1, "backbone": "all"},
        )
    else:
        first = recipe.stage_warmup_steps + 1
        second = first + recipe.stage_progressive_steps
        plan = (
            {"start_step": 1, "backbone": "none"},
            {
                "start_step": first,
                "backbone": f"last{recipe.stage_progressive_blocks}",
            },
            {"start_step": second, "backbone": "all"},
        )
    if plan[-1]["backbone"] != "all":
        raise ValueError("stage plan must end with the full backbone unfrozen")
    return plan


def stage_index_for_step(plan: Sequence[Mapping[str, Any]], step: int) -> int:
    """Return the active stage index (0-based) for a 1-based optimizer step."""
    if step < 1:
        raise ValueError("step must be positive")
    active = [
        index for index, entry in enumerate(plan) if int(entry["start_step"]) <= step
    ]
    if not active:
        raise ValueError(f"stage plan has no stage active at step {step}")
    return max(active)


def parameter_layer_index(model: Any) -> tuple[dict[int, int], int]:
    """Map parameter identity to decoder-layer position for progressive unfreeze."""
    layers = getattr(getattr(model, "backbone", None), "layers", None)
    index: dict[int, int] = {}
    if layers is None:
        return index, 0
    for position, layer in enumerate(layers):
        for parameter in layer.parameters():
            index[id(parameter)] = position
    return index, len(layers)


def apply_stage(model: Any, spec: str) -> int:
    """Set backbone trainability for one stage; return trainable param count.

    Shared input/output embeddings are forced frozen on every transition.
    ``lastN`` requires decoder layers; a missing layer map is rejected rather
    than silently treating every parameter as unassigned.
    """
    if spec == "all":
        wanted = lambda _parameter: True  # noqa: E731
    elif spec == "none":
        wanted = lambda _parameter: False  # noqa: E731
    elif spec.startswith("last") and spec[4:].isdigit():
        keep = int(spec[4:])
        if keep < 1:
            raise ValueError("lastN stage requires N >= 1")
        index, n_layers = parameter_layer_index(model)
        if n_layers < 1:
            raise ValueError(f"stage {spec!r} requires decoder layers")
        wanted = lambda parameter: index.get(id(parameter)) is not None and index[id(parameter)] >= n_layers - keep  # noqa: E731
    else:
        raise ValueError(f"unknown backbone stage {spec!r}")
    backbone_params = list(getattr(model, "backbone_params", []))
    for parameter in backbone_params:
        parameter.requires_grad_(bool(wanted(parameter)))
    for parameter in getattr(model, "shared_embedding_tensors", []):
        parameter.requires_grad_(False)
    return int(
        sum(parameter.numel() for parameter in backbone_params if parameter.requires_grad)
    )


def microbatch_slices(total: int, microbatch: int) -> list[tuple[int, int]]:
    """Return half-open ``(start, end)`` slices covering ``total`` items."""
    if total < 1 or microbatch < 1:
        raise ValueError("total and microbatch must be positive")
    return [
        (start, min(start + microbatch, total))
        for start in range(0, total, microbatch)
    ]


def accumulation_scale(microbatch_items: int, total_items: int) -> float:
    """Scale one microbatch *sum* of item losses by ``1 / total_items``.

    The trainer sums item losses inside each microbatch; multiplying each
    microbatch sum by the same ``1 / total_items`` makes the accumulated
    gradient exactly the full-step mean-loss gradient.  ``microbatch_items``
    is validated so a caller cannot silently pass a mismatched slice.
    """
    if total_items < 1 or not 1 <= microbatch_items <= total_items:
        raise ValueError("microbatch_items must be in [1, total_items]")
    return 1.0 / total_items


def known_recipe_names() -> tuple[str, ...]:
    return tuple(sorted(NAMED_RECIPES))


def iter_recipe_fields() -> Iterable[str]:
    return tuple(field.name for field in fields(TrainingRecipe))
