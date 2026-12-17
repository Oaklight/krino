"""Deterministic CPU gloo tests for multi-rank training normalization.

Runs real two-process data-parallel steps on tiny fp32 models and compares
parameter deltas and merged epoch statistics against a single-rank reference
with the same global optimizer step.

Cases:
* unequal valid/skipped rows plus an all-skipped rank in a step;
* mixed task types with uncertainty log_var weighting active on unequal counts;
* all ranks empty (no optimizer step, no deadlock).
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
mp = torch.multiprocessing

from model.training.distributed import gather_train_stats  # noqa: E402
from model.training.supervised import train_epoch  # noqa: E402


class _Item:
    def __init__(self, item_id, q_type="noul", label=True, n_options=2):
        self.id = item_id
        self.state = "s"
        self.source = "distributed_test"
        self.teacher_probs = None
        if q_type == "choice":
            self.question = {
                "type": "choice",
                "instructions": "pick",
                "criteria": {f"o{i}": f"opt{i}" for i in range(n_options)},
            }
        elif q_type == "score":
            self.question = {
                "type": "score",
                "instructions": "score",
                "criteria": [f"level{i}" for i in range(n_options)],
            }
        else:
            self.question = {"type": "noul", "instructions": "true?"}
        self.label = label


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.noul = nn.Parameter(torch.tensor([[0.2]], dtype=torch.float32))
        self.choice = nn.Parameter(torch.tensor([0.3, -0.1], dtype=torch.float32))
        self.score = nn.Parameter(torch.tensor([0.1, -0.2, 0.05], dtype=torch.float32))

    def forward_noul(self, state, instructions, criteria=None):
        return self.noul

    def forward_choice(self, state, instructions, option_texts):
        return self.choice[: len(option_texts)].unsqueeze(0)

    def forward_score(self, state, instructions, levels):
        return self.score[: len(levels)].unsqueeze(0)


def _log_vars():
    return {
        "noul": nn.Parameter(torch.tensor([0.2], dtype=torch.float32)),
        "choice": nn.Parameter(torch.tensor([-0.3], dtype=torch.float32)),
        "score": nn.Parameter(torch.tensor([0.1], dtype=torch.float32)),
    }


def _scenario(scenario: str):
    """Return rank-local item lists and the global order matching steps."""
    if scenario == "all_empty":
        rank0 = [
            _Item(f"r0s{i}", "choice", "missing") for i in range(4)
        ]
        rank1 = [
            _Item(f"r1s{i}", "choice", "missing") for i in range(4)
        ]
        rank_items = [rank0, rank1]
        local_steps = [(4, 0)]
    elif scenario == "mixed_skips":
        rank0 = [
            _Item("r0s1_noul", "noul", True),
            _Item("r0s1_skip", "choice", "missing"),
            _Item("r0s1_choice", "choice", "o0"),
            _Item("r0s1_skip2", "choice", "missing"),
            _Item("r0s2_skip0", "choice", "missing"),
            _Item("r0s2_skip1", "choice", "missing"),
            _Item("r0s2_skip2", "choice", "missing"),
            _Item("r0s2_skip3", "choice", "missing"),
        ]
        rank1 = [
            _Item("r1s1_noul", "noul", False),
            _Item("r1s1_choice0", "choice", "o0"),
            _Item("r1s1_choice1", "choice", "o1"),
            _Item("r1s1_score", "score", 0, n_options=3),
            _Item("r1s2_noul1", "noul", True),
            _Item("r1s2_noul2", "noul", False),
            _Item("r1s2_score", "score", 1, n_options=3),
            _Item("r1s2_choice", "choice", "o1"),
        ]
        rank_items = [rank0, rank1]
        local_steps = [(4, 0), (4, 4)]
    else:
        raise ValueError(scenario)
    global_items = []
    local_a = 4
    for length, offset in local_steps:
        for rank in range(2):
            global_items.extend(rank_items[rank][offset:offset + length])
    return rank_items, global_items, local_a


def _state(model, log_vars):
    return {
        "model": {key: value.detach().clone() for key, value in model.state_dict().items()},
        "log_vars": (
            {key: value.detach().clone() for key, value in log_vars.items()}
            if log_vars is not None else None
        ),
    }


def _run_one(
    items,
    *,
    accumulation_steps,
    world_size,
    initial_state,
    use_log_vars,
):
    model = _TinyModel()
    model.load_state_dict(initial_state["model"])
    log_vars = None
    params = list(model.parameters())
    if use_log_vars:
        log_vars = _log_vars()
        with torch.no_grad():
            for key, value in initial_state["log_vars"].items():
                log_vars[key].copy_(value)
        params = params + [log_vars[key] for key in sorted(log_vars)]
    optimizer = torch.optim.AdamW(params, lr=0.05, weight_decay=0.01)
    stats = train_epoch(
        model,
        items,
        optimizer,
        accumulation_steps=accumulation_steps,
        log_vars=log_vars,
        world_size=world_size,
    )
    return _state(model, log_vars), stats


def _worker(
    rank,
    world_size,
    init_file,
    scenario,
    use_log_vars,
    initial_state_path,
    output_dir,
):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        rank_items, _, local_a = _scenario(scenario)
        initial_state = torch.load(initial_state_path, weights_only=False)
        model = _TinyModel()
        model.load_state_dict(initial_state["model"])
        log_vars = None
        params = list(model.parameters())
        if use_log_vars:
            log_vars = _log_vars()
            with torch.no_grad():
                for key, value in initial_state["log_vars"].items():
                    log_vars[key].copy_(value)
            params = params + [log_vars[key] for key in sorted(log_vars)]
        optimizer = torch.optim.AdamW(params, lr=0.05, weight_decay=0.01)
        stats = train_epoch(
            model,
            rank_items[rank],
            optimizer,
            accumulation_steps=local_a,
            log_vars=log_vars,
            world_size=world_size,
        )
        merged = gather_train_stats(stats, world_size)
        torch.save(
            {
                "state": _state(model, log_vars),
                "stats_local": stats,
                "stats_merged": merged,
            },
            Path(output_dir) / f"rank{rank}.pt",
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.fixture(scope="module")
def _initial_state(tmp_path_factory):
    path = tmp_path_factory.mktemp("dist_initial") / "state.pt"
    torch.manual_seed(23)
    model = _TinyModel()
    log_vars = _log_vars()
    torch.save(
        {
            "model": model.state_dict(),
            "log_vars": {key: value.detach() for key, value in log_vars.items()},
        },
        path,
    )
    return path


def _spawn_compare(tmp_path, scenario, use_log_vars, initial_state_path):
    rank_items, global_items, local_a = _scenario(scenario)
    initial_state = torch.load(initial_state_path, weights_only=False)
    reference_state, reference_stats = _run_one(
        global_items,
        accumulation_steps=local_a * 2,
        world_size=1,
        initial_state=initial_state,
        use_log_vars=use_log_vars,
    )
    init_file = tmp_path / "gloo_init"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    mp.spawn(
        _worker,
        args=(
            2,
            str(init_file),
            scenario,
            use_log_vars,
            str(initial_state_path),
            str(output_dir),
        ),
        nprocs=2,
        join=True,
    )
    results = [
        torch.load(output_dir / f"rank{rank}.pt", weights_only=False)
        for rank in range(2)
    ]
    return reference_state, reference_stats, results


@pytest.mark.parametrize("use_log_vars", [False, True], ids=["plain", "uncertainty"])
def test_two_rank_mixed_skips_matches_single_rank(
    tmp_path, _initial_state, use_log_vars
):
    reference_state, reference_stats, results = _spawn_compare(
        tmp_path, "mixed_skips", use_log_vars, _initial_state
    )
    for rank, result in enumerate(results):
        assert result["stats_local"]["n_steps"] == reference_stats["n_steps"] == 2
        for key in reference_state["model"]:
            assert torch.allclose(
                result["state"]["model"][key].float(),
                reference_state["model"][key].float(),
                atol=1e-5,
                rtol=1e-5,
            ), (rank, key)
        if use_log_vars:
            assert result["state"]["log_vars"] is not None
            for key in reference_state["log_vars"]:
                assert torch.allclose(
                    result["state"]["log_vars"][key].float(),
                    reference_state["log_vars"][key].float(),
                    atol=1e-5,
                    rtol=1e-5,
                ), (rank, key)
        else:
            assert result["state"]["log_vars"] is None
        merged = result["stats_merged"]
        assert merged["n_steps"] == reference_stats["n_steps"]
        assert merged["n_items"] == reference_stats["n_items"]
        assert merged["n_skipped"] == reference_stats["n_skipped"]
        assert merged["mean_loss"] == pytest.approx(
            reference_stats["mean_loss"], abs=1e-5
        )
        for name, expected in reference_stats.get("by_type", {}).items():
            got = merged["by_type"][name]
            assert got["samples"] == expected["samples"]
            assert got["loss"] == pytest.approx(expected["loss"], abs=1e-5)


def test_all_ranks_empty_skips_step_without_deadlock(tmp_path, _initial_state):
    reference_state, reference_stats, results = _spawn_compare(
        tmp_path, "all_empty", False, _initial_state
    )
    assert reference_stats["n_steps"] == 0
    assert reference_stats["n_items"] == 0
    assert reference_stats["n_skipped"] == 8
    for result in results:
        assert result["stats_local"]["n_steps"] == 0
        assert result["stats_local"]["n_skipped"] == 4
        assert result["stats_merged"]["n_steps"] == 0
        assert result["stats_merged"]["n_items"] == 0
        assert result["stats_merged"]["n_skipped"] == 8
        for key, expected in reference_state["model"].items():
            assert torch.equal(result["state"]["model"][key], expected)


def _judgement_reduce_worker(rank, world_size, init_file, output_dir):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        module = importlib.import_module("model.scripts.train_judgement")
        loss, rows = module.reduce_step(
            0.25 if rank == 0 else 0.75,
            2 if rank == 0 else 3,
            "cpu",
            world_size,
        )
        from model.training import distributed

        summed = distributed.all_reduce_sum(
            1.5 if rank == 0 else 2.25, world_size, "cpu"
        )
        torch.save(
            {"loss": loss, "rows": rows, "sum": summed},
            Path(output_dir) / f"rank{rank}.pt",
        )
    finally:
        torch.distributed.destroy_process_group()


def test_two_rank_judgement_helpers_sum_global_contributions(tmp_path):
    output_dir = tmp_path / "judgement"
    output_dir.mkdir()
    mp.spawn(
        _judgement_reduce_worker,
        args=(2, str(tmp_path / "gloo_judgement"), str(output_dir)),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        result = torch.load(output_dir / f"rank{rank}.pt", weights_only=False)
        assert result["loss"] == pytest.approx(1.0, abs=1e-6)
        assert result["rows"] == 5
        assert result["sum"] == pytest.approx(3.75, abs=1e-9)
