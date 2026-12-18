"""Numerical tests for fp32 master weights and full-FT optimizer precision."""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from model.training.precision import (  # noqa: E402
    FP32MasterAdamW,
    OptimizerMemoryError,
    build_optimizer,
    master_memory_plan,
)


class _MixedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Parameter(torch.tensor([1.0, -0.5], dtype=torch.bfloat16))
        self.high = nn.Parameter(torch.tensor([0.25], dtype=torch.float32))


def test_master_memory_plan_blocks_4b_full_ft_and_allows_small_model():
    gib = 1 << 30
    blocked = master_memory_plan(
        num_params=4_020_000_000,
        free_bytes=int(85 * gib),
        total_bytes=int(96 * gib),
    )
    assert blocked["ok"] is False
    assert blocked["required_bytes"] / gib == pytest.approx(59.9, abs=0.2)
    assert blocked["remaining_bytes"] > 0

    allowed = master_memory_plan(
        num_params=100_000_000,
        free_bytes=int(85 * gib),
        total_bytes=int(96 * gib),
    )
    assert allowed["ok"] is True

    explicit = master_memory_plan(
        num_params=4_020_000_000,
        free_bytes=int(85 * gib),
        total_bytes=int(96 * gib),
        reserve_gib=1.0,
    )
    assert explicit["ok"] is True


def test_build_optimizer_modes_and_memory_refusal(monkeypatch):
    model = _MixedModel()
    params = list(model.parameters())
    optimizer, report = build_optimizer(
        params, lr=1e-3, weight_decay=0.01, full_ft=True, requested="auto"
    )
    assert isinstance(optimizer, FP32MasterAdamW)
    assert report["mode"] == "fp32-master"
    assert report["optimizer_state_dtype"] == "float32"
    assert report["master_parameter_count"] == 2

    native, native_report = build_optimizer(
        params, lr=1e-3, weight_decay=0.01, full_ft=False
    )
    assert not isinstance(native, FP32MasterAdamW)
    assert native_report["mode"] == "fp32-native"

    eval_opt, eval_report = build_optimizer(
        params, lr=1e-3, weight_decay=0.01, full_ft=True, eval_only=True
    )
    assert not isinstance(eval_opt, FP32MasterAdamW)
    assert eval_report["mode"] == "not_used_eval_only"

    legacy, legacy_report = build_optimizer(
        params, lr=1e-3, weight_decay=0.01, full_ft=True,
        requested="bf16-legacy", device="cpu",
    )
    assert not isinstance(legacy, FP32MasterAdamW)
    assert legacy_report["mode"] == "bf16-legacy"
    assert legacy_report["optimizer_state_dtype"] == "low_precision"

    with pytest.raises(ValueError):
        build_optimizer(params, lr=1e-3, weight_decay=0.01, full_ft=True,
                        requested="something-else")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device: (int(1 * (1 << 30)), int(16 * (1 << 30)))
    )
    with pytest.raises(OptimizerMemoryError, match="fp32 master weights"):
        build_optimizer(
            params,
            lr=1e-3,
            weight_decay=0.01,
            full_ft=True,
            requested="auto",
            device="cuda:0",
        )


def test_fp32_master_matches_direct_fp32_adamw_and_syncs_model():
    torch.manual_seed(0)
    model = _MixedModel()
    wrapper = FP32MasterAdamW(
        model.parameters(), lr=0.05, weight_decay=0.02
    )
    # Reference: fp32 copies of the bf16 and fp32 model parameters.
    ref_params = [
        nn.Parameter(p.detach().float().clone()) for p in model.parameters()
    ]
    ref = torch.optim.AdamW(ref_params, lr=0.05, weight_decay=0.02)

    for step in range(2):
        grads = [
            torch.tensor([0.5, -0.25], dtype=torch.bfloat16),
            torch.tensor([-0.125], dtype=torch.float32),
        ]
        for p, grad in zip(model.parameters(), grads):
            p.grad = grad.clone()
        wrapper.load_grads_from_model()
        for param, master in zip(ref_params, wrapper.gradient_params):
            param.grad = master.grad.detach().float().clone()
        torch.nn.utils.clip_grad_norm_(ref_params, 0.2)
        torch.nn.utils.clip_grad_norm_(wrapper.gradient_params, 0.2)
        for param, master in zip(ref_params, wrapper.gradient_params):
            assert torch.allclose(param.grad, master.grad, atol=1e-7, rtol=1e-7)
        ref.step()
        wrapper.step()
        wrapper.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
        assert model.low.grad is None
        assert model.high.grad is None
        assert model.low.dtype == torch.bfloat16
        assert model.low.detach().float().equal(
            wrapper.master_params[0].detach().to(torch.bfloat16).float()
        )
        assert torch.allclose(
            wrapper.master_params[0].detach(), ref_params[0].detach(), atol=1e-6, rtol=1e-6
        )
        assert torch.allclose(
            wrapper.gradient_params[1].detach(), ref_params[1].detach(), atol=1e-6, rtol=1e-6
        )
        assert model.high.detach().equal(wrapper.gradient_params[1].detach())
        state_dtypes = wrapper.state_dtypes()
        assert state_dtypes and all(dtype == "torch.float32" for dtype in state_dtypes)
        # LR updates on the wrapper reach its native optimistic groups.
        wrapper.param_groups[0]["lr"] = 0.01
        ref.param_groups[0]["lr"] = 0.01

    # A reloaded bf16 checkpoint re-creates masters from the saved weights.
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    reloaded = _MixedModel()
    reloaded.load_state_dict(saved)
    rebuilt = FP32MasterAdamW(reloaded.parameters(), lr=0.05, weight_decay=0.02)
    assert torch.allclose(
        rebuilt.master_params[0].detach(),
        reloaded.low.detach().float(),
        atol=0.0,
        rtol=0.0,
    )


def test_low_precision_bucket_reduction_accumulates_in_fp32(monkeypatch):
    pytest.importorskip("transformers")
    module = importlib.import_module("model.scripts.train_panel2_lora")
    seen = []

    def fake_all_reduce(tensor, op=None):
        seen.append(tensor.dtype)
        tensor.mul_(2.0)

    monkeypatch.setattr(module.dist, "all_reduce", fake_all_reduce)
    param = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    param.grad = torch.tensor([1.5, 2.5], dtype=torch.bfloat16)
    count = module.reduce_gradients([param], 2, bucket_bytes=1 << 20)
    assert count == 1
    assert seen == [torch.float32]
    assert param.grad.dtype == torch.bfloat16
    assert torch.equal(
        param.grad, torch.tensor([1.5, 2.5], dtype=torch.bfloat16)
    )


def test_fp32_master_state_dict_round_trip():
    torch.manual_seed(1)
    model = _MixedModel()
    wrapper = FP32MasterAdamW(model.parameters(), lr=0.05, weight_decay=0.02)
    for param, grad in zip(
        model.parameters(),
        (
            torch.tensor([0.5, -0.25], dtype=torch.bfloat16),
            torch.tensor([-0.125], dtype=torch.float32),
        ),
    ):
        param.grad = grad.clone()
    wrapper.load_grads_from_model()
    wrapper.step()
    wrapper.zero_grad(set_to_none=True)
    state = wrapper.state_dict()

    resumed_model = _MixedModel()
    resumed_model.load_state_dict(
        {key: value.detach().clone() for key, value in model.state_dict().items()}
    )
    resumed = FP32MasterAdamW(
        resumed_model.parameters(), lr=0.05, weight_decay=0.02
    )
    resumed.load_state_dict(state)
    assert resumed.param_groups[0]["lr"] == wrapper.param_groups[0]["lr"]
    for original_param, resumed_param in zip(
        wrapper.gradient_params, resumed.gradient_params
    ):
        for key in ("exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(
                wrapper.state[original_param][key],
                resumed.state[resumed_param][key],
            )
    assert resumed.state_dtypes() == wrapper.state_dtypes()
    assert all(dtype == "torch.float32" for dtype in resumed.state_dtypes())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fp32_master_cuda_tiny_smoke():
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    model = _MixedModel().to(device)
    wrapper = FP32MasterAdamW(model.parameters(), lr=0.05, weight_decay=0.02)
    ref_params = [
        nn.Parameter(param.detach().float().clone())
        for param in model.parameters()
    ]
    reference = torch.optim.AdamW(
        ref_params, lr=0.05, weight_decay=0.02
    )
    for _ in range(2):
        grads = [
            torch.tensor([0.5, -0.25], dtype=torch.bfloat16, device=device),
            torch.tensor([-0.125], dtype=torch.float32, device=device),
        ]
        for param, grad in zip(model.parameters(), grads):
            param.grad = grad.clone()
        wrapper.load_grads_from_model()
        for ref_param, master in zip(ref_params, wrapper.gradient_params):
            ref_param.grad = master.grad.detach().clone()
        torch.nn.utils.clip_grad_norm_(ref_params, 0.2)
        torch.nn.utils.clip_grad_norm_(wrapper.gradient_params, 0.2)
        reference.step()
        wrapper.step()
        wrapper.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        assert model.low.dtype == torch.bfloat16
        assert model.low.device == device
        assert model.low.grad is None and model.high.grad is None
        for ref_param, master in zip(ref_params, wrapper.gradient_params):
            assert master.dtype == torch.float32
            assert master.device == device
            assert torch.allclose(
                master.detach(), ref_param.detach(), atol=1e-6, rtol=1e-6
            )
        assert model.low.detach().float().equal(
            wrapper.master_params[0].detach().to(torch.bfloat16).float()
        )
        assert wrapper.state_dtypes() == ["torch.float32"]
    torch.cuda.synchronize(device)
