"""FSDP2 helpers for the panel-2 full-FT prototype.

Scope: the plain Hugging Face causal LM used by ``train_panel2_lora.py`` with
``--full-ft``.  The prototype keeps a high-precision fp32 copy of the trainable
parameters (sharded by FSDP2) and runs forward/backward in bfloat16 with fp32
gradient reduction.  FSDP2's ``MixedPrecisionPolicy`` documents that the
sharded parameters stay in their original dtype for the optimizer step while
the unsharded compute copy uses ``param_dtype``; therefore promoting trainable
parameters to float32 before sharding gives sharded fp32 master parameters and
fp32 AdamW moments without a separate master wrapper.

All ranks must call the collective helpers (``shard_model``,
``full_state_dict`` and ``load_full_state_dict``) in the same order.  The
helpers are deliberately small and dependency-free beyond native PyTorch so
the DP path in ``train_panel2_lora.py`` remains intact behind ``--fsdp2``.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn

DEFAULT_PARAM_DTYPE = torch.bfloat16
DEFAULT_REDUCE_DTYPE = torch.float32
DEFAULT_OUTPUT_DTYPE = torch.bfloat16
DEFAULT_MASTER_DTYPE = torch.float32
#: fp32 gradient (4) + two fp32 Adam moments (8), per sharded parameter.
SHARDED_OPTIMIZER_BYTES_PER_PARAM = 12
#: bf16 model -> fp32 model conversion extra bytes per parameter before sharding.
CONVERSION_EXTRA_BYTES_PER_PARAM = 2
DEFAULT_MEMORY_FRACTION = 0.33
MIN_MEMORY_RESERVE_BYTES = 4 * (1 << 30)


def _dtype_name(dtype: torch.dtype | None) -> str | None:
    if dtype is None:
        return None
    return str(dtype).removeprefix("torch.")


def find_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Return the transformer blocks to shard individually, or ``[]``.

    Plain HF causal LMs expose their stack as ``model.model.layers`` (Qwen,
    Llama and similar) or ``model.transformer.h`` (GPT-style).  Sharding each
    block before the root is the FSDP2 pattern that keeps all-gather buffers
    bounded to one layer.  An unknown layout still shards the root; the report
    records zero sharded blocks rather than guessing.
    """
    for path in (
        "model.layers",
        "layers",
        "transformer.h",
        "model.decoder.layers",
        "decoder.layers",
    ):
        current: Any = model
        for attr in path.split("."):
            current = getattr(current, attr, None)
            if current is None:
                break
        if isinstance(current, (nn.ModuleList, list, tuple)) and current:
            blocks = [block for block in current if isinstance(block, nn.Module)]
            if blocks:
                return blocks
    return []


def promote_trainable_to_fp32(
    model: nn.Module,
    master_dtype: torch.dtype = DEFAULT_MASTER_DTYPE,
) -> int:
    """Convert trainable parameters to ``master_dtype`` in place.

    Frozen parameters are left untouched.  Call this before loading weights so
    an fp32 checkpoint restores exact master values; a bf16 checkpoint copies
    into fp32 and keeps its exact bf16-valued weights.  Returns the number of
    converted parameter elements.
    """
    converted = 0
    with torch.no_grad():
        for param in model.parameters():
            if not param.requires_grad or param.dtype == master_dtype:
                continue
            param.data = param.data.to(dtype=master_dtype)
            converted += param.numel()
    return converted


def mixed_precision_policy(
    *,
    param_dtype: torch.dtype | None = DEFAULT_PARAM_DTYPE,
    reduce_dtype: torch.dtype | None = DEFAULT_REDUCE_DTYPE,
    output_dtype: torch.dtype | None = DEFAULT_OUTPUT_DTYPE,
):
    """Build the FSDP2 mixed-precision policy used by the prototype."""
    from torch.distributed.fsdp import MixedPrecisionPolicy

    return MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
    )


def _local_gradients(
    parameters: Iterable[nn.Parameter], *, distributed: bool
) -> list[tuple[torch.Tensor, bool]]:
    from torch.distributed.tensor import DTensor, Replicate, Shard

    local_gradients = []
    for param in parameters:
        grad = param.grad
        if grad is None:
            continue
        if not isinstance(grad, DTensor):
            if distributed:
                raise RuntimeError(
                    "FSDP2 gradient clipping requires DTensor gradients in distributed mode"
                )
            local_gradients.append((grad, False))
            continue
        placements = grad.placements
        if len(placements) != 1 or not isinstance(placements[0], (Shard, Replicate)):
            raise RuntimeError(
                "FSDP2 gradient clipping requires one-dimensional Shard or Replicate placements"
            )
        local_gradients.append((grad.to_local(), isinstance(placements[0], Shard)))
    return local_gradients


def global_grad_norm(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    """Return the global L2 norm using scalar reductions only."""
    params = list(parameters)
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    local_gradients = _local_gradients(params, distributed=distributed)
    device = params[0].device if params else torch.device("cpu")
    squared_norm = torch.zeros((), dtype=torch.float64, device=device)
    rank = torch.distributed.get_rank() if distributed else 0
    with torch.no_grad():
        for grad, sharded in local_gradients:
            # Replicated gradients are counted once rather than once per rank.
            if sharded or not distributed or rank == 0:
                norm = torch.linalg.vector_norm(grad.detach(), dtype=torch.float64)
                squared_norm += norm.square()
        if distributed:
            torch.distributed.all_reduce(squared_norm)
        return squared_norm.sqrt().float()


def clip_grad_norm_(
    parameters: Iterable[nn.Parameter],
    max_norm: float,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Clip local shards by one globally reduced L2 norm."""
    params = list(parameters)
    total_norm = global_grad_norm(params)
    if error_if_nonfinite and not bool(torch.isfinite(total_norm)):
        raise RuntimeError(
            f"The total norm of order 2.0 for gradients from `parameters` is "
            f"{total_norm}, so it cannot be clipped."
        )
    coefficient = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    with torch.no_grad():
        for grad, _ in _local_gradients(params, distributed=distributed):
            grad.mul_(coefficient.to(device=grad.device, dtype=grad.dtype))
    return total_norm


def shard_model(
    model: nn.Module,
    *,
    device: str | torch.device,
    world_size: int,
    param_dtype: torch.dtype | None = DEFAULT_PARAM_DTYPE,
    reduce_dtype: torch.dtype | None = DEFAULT_REDUCE_DTYPE,
    output_dtype: torch.dtype | None = DEFAULT_OUTPUT_DTYPE,
    master_dtype: torch.dtype = DEFAULT_MASTER_DTYPE,
    ignore_frozen: bool = False,
) -> dict[str, Any]:
    """Shard decoder blocks and the root model with FSDP2.

    Requires an initialized distributed process group and ``world_size > 1``.
    The model's trainable parameters are assumed to be in ``master_dtype``
    already (use :func:`promote_trainable_to_fp32`).  Returns a serialisable
    report for run metadata and payloads.
    """
    if world_size <= 1:
        raise ValueError("FSDP2 requires world_size > 1")
    if not (torch.distributed.is_available()
            and torch.distributed.is_initialized()):
        raise RuntimeError("FSDP2 requires an initialized process group")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    device_text = str(device)
    device_type = "cuda" if device_text.startswith("cuda") else "cpu"
    mesh = init_device_mesh(device_type, (world_size,))
    policy = mixed_precision_policy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
    )
    blocks = find_decoder_layers(model)
    ignored_frozen: set[nn.Parameter] = set()
    if ignore_frozen:
        ignored_frozen = {
            param for param in model.parameters() if not param.requires_grad
        }

    def _ignored_for(module: nn.Module) -> set[nn.Parameter] | None:
        if not ignored_frozen:
            return None
        found = {param for param in module.parameters() if param in ignored_frozen}
        return found or None

    for block in blocks:
        fully_shard(
            block,
            mesh=mesh,
            mp_policy=policy,
            ignored_params=_ignored_for(block),
        )
    fully_shard(
        model,
        mesh=mesh,
        mp_policy=policy,
        ignored_params=_ignored_for(model),
    )

    dtensor_params = 0
    local_parameter_elements = 0
    global_parameter_elements = 0
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - older torch
        DTensor = ()  # type: ignore[assignment]
    for param in model.parameters():
        global_parameter_elements += int(param.numel())
        if DTensor and isinstance(param, DTensor):
            dtensor_params += 1
            local_parameter_elements += int(param.to_local().numel())
        else:
            local_parameter_elements += int(param.numel())

    return {
        "enabled": True,
        "strategy": "fsdp2",
        "world_size": int(world_size),
        "device_type": device_type,
        "mesh_shape": list(mesh.shape),
        "sharded_blocks": len(blocks),
        "root_sharded": True,
        "master_weight_dtype": _dtype_name(master_dtype),
        "param_dtype": _dtype_name(param_dtype),
        "reduce_dtype": _dtype_name(reduce_dtype),
        "output_dtype": _dtype_name(output_dtype),
        "frozen_parameters_ignored": bool(ignore_frozen),
        "ignored_frozen_parameter_elements": sum(
            int(param.numel()) for param in ignored_frozen
        ),
        "dtensor_parameter_count": dtensor_params,
        "global_parameter_elements": global_parameter_elements,
        "local_parameter_elements_this_rank": local_parameter_elements,
    }


def full_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather a rank-0 full CPU state dict from a sharded model.

    Every rank must call this collective.  ``full_state_dict=True`` returns
    ordinary full tensors on rank 0 (other ranks may receive an empty dict);
    ``cpu_offload=True`` moves them off the device.  This is the prototype
    checkpoint path: rank 0 writes the returned state dict with ``torch.save``,
    matching the existing ``--save-weights`` format apart from floating-point
    dtype (fp32 masters).
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )

    state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - older torch
        DTensor = ()  # type: ignore[assignment]
    full: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if DTensor and isinstance(value, DTensor):
            value = value.full_tensor()
        if isinstance(value, torch.Tensor):
            full[key] = value.detach().cpu().clone()
        else:
            full[key] = value  # type: ignore[assignment]
    return full


def load_full_state_dict(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor] | None,
) -> None:
    """Load a full state dict into a sharded model (rank 0 broadcasts).

    Ranks other than 0 may pass ``None``.  Every rank must call this helper.
    """
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        set_model_state_dict,
    )

    # set_model_state_dict may rewrite the mapping's values (for example to
    # DTensors) while loading; copy the mapping so the caller's checkpoint
    # dict stays full CPU tensors for saving or comparison.
    payload = dict(state_dict) if state_dict is not None else None
    set_model_state_dict(
        model,
        payload,
        options=StateDictOptions(
            full_state_dict=True,
            broadcast_from_rank0=True,
        ),
    )


def fsdp2_memory_plan(
    num_params: int,
    world_size: int,
    free_bytes: int,
    total_bytes: int,
    reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Estimate additional memory for FSDP2 fp32-sharded full-FT.

    ``free_bytes`` is free device memory after loading the bf16 model.  The
    estimate counts the transient bf16->fp32 conversion (2 bytes per parameter
    over the loaded bf16 weights) plus sharded fp32 gradients and two Adam
    moments (12 bytes per parameter divided by world size).  The default
    reserve matches the panel-2 preflight: max(4 GiB, one third of total).
    """
    world = max(int(world_size), 1)
    shard_params = (max(int(num_params), 0) + world - 1) // world
    conversion = max(int(num_params), 0) * CONVERSION_EXTRA_BYTES_PER_PARAM
    sharded_state = shard_params * SHARDED_OPTIMIZER_BYTES_PER_PARAM
    required = conversion + sharded_state
    if reserve_gib is not None:
        reserve = int(float(reserve_gib) * (1 << 30))
    else:
        reserve = max(
            MIN_MEMORY_RESERVE_BYTES,
            int(int(total_bytes) * DEFAULT_MEMORY_FRACTION),
        )
    remaining = int(free_bytes) - required
    return {
        "ok": remaining >= reserve,
        "num_params": int(num_params),
        "world_size": world,
        "required_bytes": required,
        "conversion_extra_bytes": conversion,
        "sharded_optimizer_state_bytes": sharded_state,
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "reserve_bytes": reserve,
        "remaining_bytes": remaining,
        "sharded_optimizer_bytes_per_param": SHARDED_OPTIMIZER_BYTES_PER_PARAM,
        "conversion_extra_bytes_per_param": CONVERSION_EXTRA_BYTES_PER_PARAM,
    }


def preflight_fsdp2_memory(
    params: Iterable[nn.Parameter],
    device: str | torch.device | None,
    world_size: int,
    reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Check FSDP2 fp32-master memory on CUDA, or return a CPU note."""
    params = list(params)
    num_params = sum(int(param.numel()) for param in params)
    device_text = (
        str(device) if device is not None
        else str(params[0].device) if params else "cpu"
    )
    if not device_text.startswith("cuda") or not torch.cuda.is_available():
        return {
            "ok": True,
            "device": device_text,
            "num_params": num_params,
            "world_size": max(int(world_size), 1),
            "required_bytes": 0,
            "note": "CPU device: host memory is not checked here",
        }
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    plan = fsdp2_memory_plan(
        num_params, world_size, free_bytes, total_bytes, reserve_gib
    )
    plan["device"] = device_text
    return plan


def memory_error_message(plan: dict[str, Any]) -> str:
    gib = float(1 << 30)
    return (
        "FSDP2 full-ft fp32-master preflight refused the launch: estimated "
        f"{plan['required_bytes']/gib:.1f} GiB additional memory per rank, "
        f"free {plan['free_bytes']/gib:.1f} GiB, reserve "
        f"{plan['reserve_bytes']/gib:.1f} GiB on {plan.get('device')} "
        f"(world_size {plan.get('world_size')}). Reduce batch/sequence or "
        "reserve, choose a larger device, or use LoRA/head training."
    )


def annotate_optimizer_report(
    base_report: dict[str, Any],
    *,
    trainable: Iterable[nn.Parameter],
    world_size: int,
    sharding_report: dict[str, Any],
    memory_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Report that FSDP2 keeps fp32 sharded master parameters.

    ``build_optimizer`` sees fp32 parameters and returns the native AdamW
    path; this annotation records the sharded fp32-master strategy and the
    memory plan in the same field the DP path uses.
    """
    report = dict(base_report)
    report["fsdp2"] = True
    report["sharding"] = "fsdp2"
    report["sharded_world_size"] = int(world_size)
    report["sharding_report"] = dict(sharding_report)
    if memory_plan is not None:
        report["memory_plan"] = memory_plan
    if report.get("mode") == "not_used_eval_only":
        return report
    report.update({
        "mode": "fp32-master",
        "low_precision_parameter_count": 0,
        "master_parameter_count": sum(int(param.numel()) for param in trainable),
        "optimizer_state_dtype": "float32",
        "master_weight_dtype": "float32",
        "note": (
            "FSDP2 shards fp32 master parameters; bf16 compute and fp32 "
            "gradient reduction; native AdamW keeps fp32 sharded moments"
        ),
    })
    return report
