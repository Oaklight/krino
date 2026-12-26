"""FSDP2 prototype tests: fp32 sharded master state, parity, checkpoints.

CPU tests run real two-process gloo FSDP2 steps and compare against an
unsharded panel-2-style bf16 model with fp32 masters.  A CUDA-only test runs
the same tiny model on two visible GPUs when available; CI skips it.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
mp = torch.multiprocessing

from model.training import fsdp2  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])
        self.lm_head = nn.Linear(8, 3)
        self.register_buffer("dummy", torch.zeros(1))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None):
        x = torch.nn.functional.one_hot(input_ids % 8, 8).float()
        x = x.to(self.model.layers[0].weight.dtype)
        for layer in self.model.layers:
            x = torch.relu(layer(x))
        return torch.nn.functional.log_softmax(self.lm_head(x), dim=-1)


def _initial_state() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    state = _TinyLM().state_dict()
    # Use bf16-representable values so the DP bf16 model and the FSDP2 fp32
    # master copy start from the same numbers.
    return {
        key: value.bfloat16().float() if value.is_floating_point() else value.clone()
        for key, value in state.items()
    }


def _inputs(device=None):
    torch.manual_seed(42)
    return torch.randint(0, 8, (2, 4), device=device)


def _dp_reference(init_path: str, device=None, max_norm=1.0):
    init = torch.load(init_path, weights_only=True)
    if device is not None:
        model = _TinyLM().to(device=device, dtype=torch.bfloat16)
    else:
        model = _TinyLM().bfloat16()
    model.load_state_dict(init)
    masters = [nn.Parameter(p.detach().float().clone())
               for p in model.parameters()]
    optimizer = torch.optim.AdamW(masters, lr=0.05, weight_decay=0.01)
    input_ids = _inputs(device)
    loss = model(input_ids=input_ids).float().pow(2).mean()
    loss.backward()
    for param, master in zip(model.parameters(), masters):
        master.grad = param.grad.detach().float().clone()
    grad_norm = torch.nn.utils.clip_grad_norm_(masters, max_norm)
    optimizer.step()
    with torch.no_grad():
        for param, master in zip(model.parameters(), masters):
            param.copy_(master)
    return {
        "loss": float(loss.detach()),
        "grad_norm": float(grad_norm.detach()),
        "state": {key: value.detach().cpu().clone()
                  for key, value in model.state_dict().items()},
    }


def _fsdp2_worker(rank, world_size, init_file, init_path, output_dir, max_norm=1.0):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _TinyLM().bfloat16()
        model.load_state_dict(torch.load(init_path, weights_only=True))
        converted = fsdp2.promote_trainable_to_fp32(model)
        assert converted > 0
        sharding = fsdp2.shard_model(model, device="cpu", world_size=world_size)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.05,
            weight_decay=0.01,
        )
        input_ids = _inputs()
        loss = model(input_ids=input_ids).float().pow(2).mean()
        loss.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        grad_norm = fsdp2.clip_grad_norm_(params, max_norm)
        post_clip_grad_norm = fsdp2.global_grad_norm(params)
        optimizer.step()
        state_dtypes = sorted({
            str(value.dtype)
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        })
        full = fsdp2.full_state_dict(model)
        if rank == 0:
            torch.save(full, Path(output_dir) / "full.pt")
        # Checkpoint round trip into a fresh sharded model.
        fresh = _TinyLM().float()
        fresh_sharding = fsdp2.shard_model(
            fresh, device="cpu", world_size=world_size
        )
        fsdp2.load_full_state_dict(fresh, full if rank == 0 else None)
        reloaded = fsdp2.full_state_dict(fresh)
        roundtrip = True
        if rank == 0:
            roundtrip = all(
                torch.equal(full[key].detach().cpu(),
                            reloaded[key].detach().cpu())
                for key in full
            )
        torch.save(
            {
                "loss": float(loss.detach()),
                "grad_norm": float(grad_norm.detach()),
                "post_clip_grad_norm": float(post_clip_grad_norm.detach()),
                "state": full,
                "sharding": sharding,
                "fresh_sharding": fresh_sharding,
                "state_dtypes": state_dtypes,
                "roundtrip": roundtrip,
            },
            Path(output_dir) / f"rank{rank}.pt",
        )
    finally:
        torch.distributed.destroy_process_group()


def test_memory_plan_promotes_frozen_and_annotates_optimizer_report():
    gib = 1 << 30
    plan = fsdp2.fsdp2_memory_plan(
        num_params=4_020_000_000,
        world_size=8,
        free_bytes=int(85 * gib),
        total_bytes=int(96 * gib),
    )
    assert plan["ok"] is True
    assert plan["required_bytes"] / gib == pytest.approx(13.1, abs=0.2)
    assert plan["sharded_optimizer_state_bytes"] / gib == pytest.approx(5.62, abs=0.05)
    blocked = fsdp2.fsdp2_memory_plan(
        num_params=4_020_000_000,
        world_size=8,
        free_bytes=int(1 * gib),
        total_bytes=int(16 * gib),
    )
    assert blocked["ok"] is False
    assert "FSDP2 full-ft" in fsdp2.memory_error_message(blocked)

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.trainable = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
            self.frozen = nn.Parameter(
                torch.zeros(3, dtype=torch.bfloat16), requires_grad=False
            )

    model = Mixed()
    assert fsdp2.promote_trainable_to_fp32(model) == 4
    assert model.trainable.dtype == torch.float32
    assert model.frozen.dtype == torch.bfloat16
    assert len(fsdp2.find_decoder_layers(_TinyLM())) == 2

    report = fsdp2.annotate_optimizer_report(
        {"mode": "fp32-native", "requested": "auto"},
        trainable=[p for p in model.parameters() if p.requires_grad],
        world_size=2,
        sharding_report={"strategy": "fsdp2"},
        memory_plan=plan,
    )
    assert report["mode"] == "fp32-master"
    assert report["fsdp2"] is True
    assert report["sharding"] == "fsdp2"
    assert report["master_parameter_count"] == 4
    assert report["optimizer_state_dtype"] == "float32"


def test_two_rank_fsdp2_step_matches_dp_fp32_master_and_roundtrips(tmp_path):
    init_path = tmp_path / "init.pt"
    torch.save(_initial_state(), init_path)
    reference = _dp_reference(str(init_path))
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    mp.spawn(
        _fsdp2_worker,
        args=(2, str(tmp_path / "gloo_init"), str(init_path), str(output_dir)),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        result = torch.load(
            output_dir / f"rank{rank}.pt", weights_only=False
        )
        assert result["loss"] == pytest.approx(reference["loss"], abs=1e-5)
        assert result["grad_norm"] == pytest.approx(
            reference["grad_norm"], abs=1e-5
        )
        assert result["post_clip_grad_norm"] == pytest.approx(
            reference["grad_norm"], abs=1e-5
        )
        assert result["sharding"]["sharded_blocks"] == 2
        assert result["sharding"]["dtensor_parameter_count"] > 0
        assert (
            result["sharding"]["local_parameter_elements_this_rank"]
            < result["sharding"]["global_parameter_elements"]
        )
        assert result["state_dtypes"]
        assert all(dtype == "torch.float32" for dtype in result["state_dtypes"])
        assert result["roundtrip"] is True
        # FSDP2 fp32-master and the panel-2 DP bf16+master reference agree at
        # the bf16 compute tolerance (loss/grad norm are exact above).
        if rank == 0:
            for key, expected in reference["state"].items():
                assert torch.allclose(
                    result["state"][key].float(),
                    expected.float(),
                    atol=2e-3,
                    rtol=2e-3,
                ), (rank, key)


def test_two_rank_fsdp2_global_clip_matches_dp(tmp_path):
    max_norm = 0.5
    init_path = tmp_path / "init.pt"
    torch.save(_initial_state(), init_path)
    reference = _dp_reference(str(init_path), max_norm=max_norm)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    mp.spawn(
        _fsdp2_worker,
        args=(2, str(tmp_path / "gloo_init"), str(init_path), str(output_dir), max_norm),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        result = torch.load(output_dir / f"rank{rank}.pt", weights_only=False)
        assert result["loss"] == pytest.approx(reference["loss"], abs=1e-5)
        assert result["grad_norm"] == pytest.approx(reference["grad_norm"], abs=1e-5)
        assert result["post_clip_grad_norm"] == pytest.approx(max_norm, abs=1e-5)
        assert result["roundtrip"] is True
        if rank == 0:
            for key, expected in reference["state"].items():
                assert torch.allclose(
                    result["state"][key].float(),
                    expected.float(),
                    atol=2e-3,
                    rtol=2e-3,
                ), (rank, key)


def _cuda_worker(rank, world_size, init_file, init_path, output_dir, max_norm=1.0):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        device = torch.device(f"cuda:{rank}")
        model = _TinyLM().to(device=device, dtype=torch.bfloat16)
        model.load_state_dict(torch.load(init_path, weights_only=True))
        params = [p for p in model.parameters() if p.requires_grad]
        preflight = fsdp2.preflight_fsdp2_memory(
            params, device, world_size, reserve_gib=1.0
        )
        converted = fsdp2.promote_trainable_to_fp32(model)
        sharding = fsdp2.shard_model(model, device=device, world_size=world_size)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=0.05, weight_decay=0.01)
        input_ids = _inputs(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        loss = model(input_ids=input_ids).float().pow(2).mean()
        loss.backward()
        grad_norm = fsdp2.clip_grad_norm_(params, max_norm)
        post_clip_grad_norm = fsdp2.global_grad_norm(params)
        optimizer.step()
        torch.cuda.synchronize(device)
        step_seconds = time.perf_counter() - started
        peak_gib = torch.cuda.max_memory_allocated(device) / float(1 << 30)
        reserved_gib = torch.cuda.max_memory_reserved(device) / float(1 << 30)
        full = fsdp2.full_state_dict(model)
        fresh = _TinyLM().to(device=device, dtype=torch.float32)
        fsdp2.shard_model(fresh, device=device, world_size=world_size)
        fsdp2.load_full_state_dict(fresh, full if rank == 0 else None)
        reloaded = fsdp2.full_state_dict(fresh)
        roundtrip = True
        if rank == 0:
            roundtrip = all(
                torch.equal(full[key].detach().cpu(),
                            reloaded[key].detach().cpu())
                for key in full
            )
        result = {
            "rank": rank,
            "world_size": world_size,
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm.detach()),
            "post_clip_grad_norm": float(post_clip_grad_norm.detach()),
            "converted": converted,
            "preflight": preflight,
            "sharding": sharding,
            "step_seconds": step_seconds,
            "peak_memory_gib": peak_gib,
            "peak_reserved_gib": reserved_gib,
            "state_dtypes": sorted({
                str(value.dtype)
                for state in optimizer.state.values()
                for value in state.values()
                if isinstance(value, torch.Tensor)
            }),
            "roundtrip": roundtrip,
            "state": full,
        }
        torch.save(result, Path(output_dir) / f"rank{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)
def test_two_gpu_fsdp2_tiny_smoke(tmp_path):
    init_path = tmp_path / "init.pt"
    torch.save(_initial_state(), init_path)
    reference = _dp_reference(str(init_path), device="cuda:0")
    torch.cuda.empty_cache()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    mp.spawn(
        _cuda_worker,
        args=(2, str(tmp_path / "nccl_init"), str(init_path), str(output_dir)),
        nprocs=2,
        join=True,
    )
    results = [
        torch.load(output_dir / f"rank{rank}.pt", weights_only=False)
        for rank in range(2)
    ]
    rank0 = results[0]
    loss_diff = abs(rank0["loss"] - reference["loss"])
    grad_norm_diff = abs(rank0["grad_norm"] - reference["grad_norm"])
    max_param_diff = max(
        float((rank0["state"][key].float() - expected.float()).abs().max())
        for key, expected in reference["state"].items()
    )
    summary = {
        "world_size": 2,
        "loss": rank0["loss"],
        "grad_norm": rank0["grad_norm"],
        "loss_diff_vs_dp": loss_diff,
        "grad_norm_diff_vs_dp": grad_norm_diff,
        "max_param_diff_vs_dp": max_param_diff,
        "step_seconds_by_rank": [r["step_seconds"] for r in results],
        "peak_memory_gib_by_rank": [r["peak_memory_gib"] for r in results],
        "peak_reserved_gib_by_rank": [r["peak_reserved_gib"] for r in results],
        "roundtrip": [r["roundtrip"] for r in results],
        "state_dtypes": [r["state_dtypes"] for r in results],
        "local_parameter_elements": [
            r["sharding"]["local_parameter_elements_this_rank"]
            for r in results
        ],
        "global_parameter_elements": rank0["sharding"][
            "global_parameter_elements"
        ],
        "preflight_ok": [r["preflight"].get("ok") for r in results],
        "sharding_strategy": rank0["sharding"]["strategy"],
    }
    smoke_out = os.environ.get("KRINO_FSDP2_SMOKE_OUT")
    if smoke_out:
        Path(smoke_out).write_text(json.dumps(summary, indent=2) + "\n")
    assert rank0["roundtrip"] is True
    assert all(r["roundtrip"] is True for r in results)
    assert rank0["sharding"]["strategy"] == "fsdp2"
    assert rank0["sharding"]["device_type"] == "cuda"
    assert (
        rank0["sharding"]["local_parameter_elements_this_rank"]
        < rank0["sharding"]["global_parameter_elements"]
    )
    assert all(r["state_dtypes"] == ["torch.float32"] for r in results)
    assert loss_diff <= 1e-3
    assert grad_norm_diff <= 1e-3
    assert max_param_diff <= 5e-3
    assert all(r["step_seconds"] > 0 for r in results)
    assert all(r["peak_memory_gib"] >= 0 for r in results)
