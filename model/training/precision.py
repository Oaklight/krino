"""Mixed-precision optimizer helpers for low-precision trainable parameters.

Panel-2 full fine-tuning loads the 4B backbone in bfloat16.  Passing those
bfloat16 parameters directly to ``torch.optim.AdamW`` makes the Adam moments
bfloat16 too, where eps=1e-8 is not representable and small updates round.
This module keeps the model weights in bfloat16 for forward/backward compute
while giving AdamW fp32 master parameters, fp32 gradients and fp32 moments.
It uses PyTorch's native AdamW and does not add a third-party dependency.

Memory tradeoff: a low-precision parameter of N elements needs an extra
16 bytes/element for the fp32 master weight (4), fp32 master gradient (4) and
two fp32 Adam moments (8).  A 4B full fine-tune would therefore need about
60 GiB of additional state over the already loaded bf16 weights, which does
not fit beside the recorded ~54 GiB activation peak on the training
budget.  The
preflight check refuses that launch by default instead of risking an OOM;
alternatives are LoRA/head training, parameter/optimizer sharding (FSDP2), or
the explicit legacy mode ``bf16-legacy`` when an operator accepts the numeric
risk.
"""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn

LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)
#: fp32 master weight (4) + fp32 master grad (4) + two fp32 Adam moments (8).
MASTER_BYTES_PER_PARAM = 16
DEFAULT_MEMORY_FRACTION = 0.33
MIN_MEMORY_RESERVE_BYTES = 4 * (1 << 30)


class OptimizerMemoryError(RuntimeError):
    """Raised when the verified fp32-master strategy would not fit in memory."""


def master_memory_plan(
    num_params: int,
    free_bytes: int,
    total_bytes: int,
    reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Check whether fp32 master state fits beside a reserve.

    ``free_bytes`` is the memory available after the bf16 model is loaded.
    The reserve defaults to the larger of 4 GiB and one third of total device
    memory, covering activation and allocator headroom; an operator can
    override it explicitly for a measured configuration.
    """
    required = max(0, int(num_params)) * MASTER_BYTES_PER_PARAM
    if reserve_gib is not None:
        reserve = int(float(reserve_gib) * (1 << 30))
    else:
        reserve = max(MIN_MEMORY_RESERVE_BYTES, int(total_bytes * DEFAULT_MEMORY_FRACTION))
    remaining = int(free_bytes) - required
    return {
        "ok": remaining >= reserve,
        "required_bytes": required,
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "reserve_bytes": reserve,
        "remaining_bytes": remaining,
        "bytes_per_param": MASTER_BYTES_PER_PARAM,
    }


def preflight_master_memory(
    params: Iterable[nn.Parameter],
    device: torch.device | str | None,
    reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Plan memory for the low-precision trainable parameters on ``device``."""
    low_precision = [p for p in params if p.dtype in LOW_PRECISION_DTYPES]
    num_params = sum(p.numel() for p in low_precision)
    device_text = str(device) if device is not None else str(low_precision[0].device) if low_precision else "cpu"
    if not device_text.startswith("cuda") or not torch.cuda.is_available():
        return {
            "ok": True,
            "device": device_text,
            "num_params": num_params,
            "required_bytes": 0,
            "note": "CPU device: host memory is not checked here",
        }
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    plan = master_memory_plan(num_params, free_bytes, total_bytes, reserve_gib)
    plan["device"] = device_text
    plan["num_params"] = num_params
    return plan


class FP32MasterAdamW:
    """AdamW over fp32 masters of low-precision model parameters.

    Low-precision model parameters stay in the model for compute.  Their fp32
    master copies are optimizer parameters; fp32 model parameters (heads/LoRA)
    are passed through unchanged.  Call :meth:`load_grads_from_model` after
    backward, clip or reduce the fp32 optimizer gradients, then :meth:`step`
    updates the masters and copies them back to the model.
    """

    def __init__(
        self,
        model_params: Iterable[nn.Parameter],
        *,
        lr: float,
        weight_decay: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        self.model_params = list(model_params)
        if not self.model_params:
            raise ValueError("FP32MasterAdamW needs at least one parameter")
        self.master_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
        self.optimizer_params: list[nn.Parameter] = []
        for param in self.model_params:
            if param.dtype in LOW_PRECISION_DTYPES:
                master = nn.Parameter(
                    param.detach().to(device=param.device, dtype=torch.float32).clone()
                )
                self.master_pairs.append((param, master))
                self.optimizer_params.append(master)
            else:
                self.optimizer_params.append(param)
        self.low_precision_params = [param for param, _ in self.master_pairs]
        self.master_params = [master for _, master in self.master_pairs]
        self.optimizer = torch.optim.AdamW(
            self.optimizer_params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @property
    def state(self):
        return self.optimizer.state

    @property
    def gradient_params(self) -> list[nn.Parameter]:
        """Parameters whose fp32 gradients are reduced and clipped."""
        return self.optimizer_params

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for param in self.low_precision_params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    def load_grads_from_model(self) -> None:
        """Move low-precision gradients to fp32 masters and free them."""
        for model_param, master in self.master_pairs:
            grad = model_param.grad
            if grad is None:
                master.grad = None
                continue
            master.grad = grad.detach().to(
                device=master.device, dtype=torch.float32, copy=True
            )
            model_param.grad = None

    def sync_to_model(self) -> None:
        """Copy master weights back to the model's low-precision dtypes."""
        with torch.no_grad():
            for model_param, master in self.master_pairs:
                model_param.copy_(master)

    def step(self) -> None:
        self.optimizer.step()
        self.sync_to_model()

    def state_dict(self) -> dict[str, Any]:
        """Expose the native AdamW state dict (moments, step, LR groups).

        The fp32 master weight values live in the master parameters, not in
        the AdamW state dict.  To resume exactly, load the model weights,
        rebuild this wrapper (which copies them into fp32 masters), and then
        load this optimizer state dict; a weights-only checkpoint cannot keep
        the extra fp32 low bits of the masters.
        """
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.optimizer.load_state_dict(state_dict)

    def state_dtypes(self) -> list[str]:
        dtypes = {
            str(value.dtype)
            for state in self.optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        }
        return sorted(dtypes)


def build_optimizer(
    trainable: Iterable[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    full_ft: bool,
    requested: str = "auto",
    eval_only: bool = False,
    device: torch.device | str | None = None,
    reserve_gib: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build the panel-2 optimizer and return its precision report.

    ``requested`` is one of ``auto``, ``fp32-master`` or ``bf16-legacy``.
    Low-precision trainable parameters get fp32 masters unless ``eval_only``
    (no optimizer step) or the operator explicitly selects ``bf16-legacy``.
    Non-full-ft/LoRA parameters are already fp32 and keep native AdamW.
    """
    trainable = list(trainable)
    low_precision = [p for p in trainable if p.dtype in LOW_PRECISION_DTYPES]
    if requested not in ("auto", "fp32-master", "bf16-legacy"):
        raise ValueError(
            f"unknown optimizer precision {requested!r}; expected auto, "
            "fp32-master or bf16-legacy"
        )
    if not low_precision:
        return (
            torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay),
            {
                "mode": "not_used_eval_only" if eval_only else "fp32-native",
                "requested": requested,
                "low_precision_parameter_count": 0,
                "master_parameter_count": 0,
            },
        )
    if eval_only:
        return (
            torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay),
            {
                "mode": "not_used_eval_only",
                "requested": requested,
                "low_precision_parameter_count": sum(p.numel() for p in low_precision),
                "master_parameter_count": 0,
            },
        )
    if not full_ft:
        # LoRA/frozen-backbone training should have no low-precision trainable
        # parameters; keep native AdamW rather than silently creating masters.
        return (
            torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay),
            {
                "mode": "fp32-native",
                "requested": requested,
                "low_precision_parameter_count": sum(p.numel() for p in low_precision),
                "master_parameter_count": 0,
                "warning": "low-precision trainable parameters outside full-ft",
            },
        )
    chosen = "fp32-master" if requested == "auto" else requested
    if chosen == "bf16-legacy":
        return (
            torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay),
            {
                "mode": "bf16-legacy",
                "requested": requested,
                "low_precision_parameter_count": sum(p.numel() for p in low_precision),
                "master_parameter_count": 0,
                "optimizer_state_dtype": "low_precision",
                "warning": (
                    "legacy path: AdamW updates and moments use bfloat16; "
                    "numerically unsafe and kept only as an explicit fallback"
                ),
            },
        )
    plan = preflight_master_memory(
        trainable, device if device is not None else low_precision[0].device,
        reserve_gib=reserve_gib,
    )
    if not plan["ok"]:
        gib = float(1 << 30)
        raise OptimizerMemoryError(
            "full-ft on low-precision parameters needs fp32 master weights and "
            f"optimizer state: estimated {plan['required_bytes']/gib:.1f} GiB "
            f"additional memory, free {plan['free_bytes']/gib:.1f} GiB, "
            f"reserve {plan['reserve_bytes']/gib:.1f} GiB on {plan.get('device')}. "
            "This does not fit safely; alternatives: use LoRA/head training, "
            "shard parameters/optimizer with FSDP2, or explicitly pass "
            "--optimizer-precision bf16-legacy to accept the legacy numeric risk."
        )
    return (
        FP32MasterAdamW(trainable, lr=lr, weight_decay=weight_decay),
        {
            "mode": "fp32-master",
            "requested": requested,
            "low_precision_parameter_count": sum(p.numel() for p in low_precision),
            "master_parameter_count": sum(p.numel() for p in low_precision),
            "optimizer_state_dtype": "float32",
            "master_weight_dtype": "float32",
            "memory_plan": plan,
        },
    )
