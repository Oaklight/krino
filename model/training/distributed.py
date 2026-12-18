"""Distributed-data-parallel helpers for the training loop.

The training loop calls the model's own forward methods (``forward_noul``,
``forward_choice``, ``forward_score``) instead of ``forward()``, so
``torch.nn.parallel.DistributedDataParallel`` cannot wrap it: DDP arms its
gradient reducer inside ``DDP.forward``, which those calls never reach. The
loop therefore averages gradients explicitly at each optimizer step. That is
what DDP does internally, minus the overlapped prefetch, and it works with any
call pattern.

Two behaviours are worth knowing:

* Every parameter that requires grad is averaged, with a zero gradient for the
  parameters a rank did not touch in that step. A rank's step therefore covers
  the same parameter set as every other rank's, which keeps replicas identical
  after ``optimizer.step()``. It also means an unused head still receives its
  weight decay, as it would under DDP.
* Each rank trains on a stride-sharded slice of the epoch the sampler
  produced, padded to equal length. The global item composition is unchanged,
  but one optimizer step now spans ``world_size x accumulation_steps`` items
  unless ``accumulation_steps`` is divided by ``world_size``.
* Step boundaries depend only on how many items a rank consumed, never on how
  many of them produced a loss. A rank that skips a different number of items
  than its peers must still issue the same all-reduce sequence, or the group
  hangs with no timer to break it.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import torch

from .sharding import shard as _shard, steps_for as _steps_for


def world_info() -> tuple[int, int, int]:
    """Read rank, world size, and local rank from the launcher environment.

    Returns:
        ``(rank, world_size, local_rank)``; ``(0, 1, 0)`` outside a
        ``torchrun``/``mp.spawn`` launch.
    """
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def init_process_group(local_rank: int = 0) -> tuple[int, int]:
    """Initialise the default process group when launched distributed.

    Args:
        local_rank: Index of the GPU this process owns on its node.

    Returns:
        ``(rank, world_size)``.
    """
    rank, world_size, local_rank = world_info()
    if world_size <= 1:
        return rank, world_size

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = "nccl"
    else:
        backend = "gloo"
    torch.distributed.init_process_group(backend=backend)
    return rank, world_size


def is_initialized() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def is_main_process() -> bool:
    """True on rank 0, which owns logging, evaluation output, and checkpoints."""
    return world_info()[0] == 0


def barrier() -> None:
    if is_initialized():
        torch.distributed.barrier()


def shutdown() -> None:
    if is_initialized():
        torch.distributed.destroy_process_group()


def shard(items: Sequence[Any], rank: int, world_size: int) -> list[Any]:
    """This rank's equal-length slice; see :mod:`model.training.sharding`."""
    return _shard(items, rank, world_size)


def steps_for(shard_length: int, accumulation_steps: int) -> int:
    """Optimizer steps for a shard; see :mod:`model.training.sharding`."""
    return _steps_for(shard_length, accumulation_steps)


def average_gradients(params: Sequence[torch.nn.Parameter], world_size: int) -> None:
    """All-reduce ``params`` gradients so every replica sees the global mean.

    Parameters with no gradient on this rank are given a zero gradient first,
    so that all ranks call the collective over the same tensors. The zero
    gradient is not removed afterwards: the optimizer then treats an unused
    parameter exactly as it would after a DDP step.

    Gradients are concatenated per dtype so a step costs one collective, which
    matters because the loop steps per accumulated item rather than per large
    batch.

    Args:
        params: Parameters that require grad.
        world_size: Number of processes in the group.
    """
    if world_size <= 1 or not is_initialized():
        return
    grads: list[torch.Tensor] = []
    for param in params:
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        grads.append(param.grad)

    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for grad in grads:
        by_dtype.setdefault(grad.dtype, []).append(grad)

    for group in by_dtype.values():
        flat = torch.cat([grad.reshape(-1) for grad in group])
        torch.distributed.all_reduce(
            flat, op=torch.distributed.ReduceOp.SUM
        )
        flat.div_(world_size)
        offset = 0
        for grad in group:
            size = grad.numel()
            grad.copy_(flat[offset:offset + size].view_as(grad))
            offset += size


def gather_type_counts(
    local_counts: dict[str, int],
    world_size: int,
    device: torch.device | str | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """Sum per-type counts across ranks and count ranks active per type.

    Returns ``(global_counts, active_ranks)``.  Both dicts use the same key
    order as ``local_counts``.  Every rank must pass the same key set in the
    same step; with ``world_size <= 1`` or no initialized group, the local
    counts are returned unchanged and every positive local count is one active
    rank.

    The collective uses a single fixed-size int64 tensor: the first half is the
    count sum and the second half is the number of ranks whose local count for
    that type is positive.  It is called once per optimizer step when
    uncertainty weighting is enabled, so ranks with zero valid rows still
    participate and cannot deadlock.
    """
    keys = list(local_counts)
    if world_size <= 1 or not is_initialized():
        return (
            {key: int(local_counts[key]) for key in keys},
            {key: (1 if int(local_counts[key]) > 0 else 0) for key in keys},
        )
    values = torch.tensor(
        [int(local_counts[key]) for key in keys]
        + [1 if int(local_counts[key]) > 0 else 0 for key in keys],
        dtype=torch.int64,
        device=device if device is not None else torch.device("cpu"),
    )
    torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
    flat = [int(value) for value in values.tolist()]
    count = len(keys)
    return (
        {key: flat[index] for index, key in enumerate(keys)},
        {key: flat[count + index] for index, key in enumerate(keys)},
    )


def all_reduce_sum(
    value: float,
    world_size: int,
    device: torch.device | str | None = None,
) -> float:
    """Sum one scalar across ranks; a no-op without an initialized group."""
    if world_size <= 1 or not is_initialized():
        return float(value)
    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device if device is not None else torch.device("cpu"),
    )
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return float(tensor.item())


def any_rank_true(
    flag: bool,
    world_size: int,
    device: torch.device | str | None = None,
) -> bool:
    """Return whether any rank's boolean flag is true.

    Every rank must call this at the same step boundary so the collective is
    matched.  With ``world_size <= 1`` or without an initialized process
    group, returns ``flag`` unchanged.
    """
    if world_size <= 1 or not is_initialized():
        return flag
    tensor = torch.tensor(
        [1 if flag else 0],
        dtype=torch.int32,
        device=device if device is not None else torch.device("cpu"),
    )
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return bool(tensor.item())


def _merge_bucket(buckets: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-rank buckets that carry ``n_items``, ``correct``, ``mean_loss``."""
    n_items = sum(b["n_items"] for b in buckets)
    correct = sum(b["correct"] for b in buckets)
    total_loss = sum(b["mean_loss"] * b["n_items"] for b in buckets)
    merged = dict(buckets[0])
    merged.update(
        {
            "mean_loss": total_loss / max(n_items, 1),
            "accuracy": correct / max(n_items, 1),
            "n_items": n_items,
            "correct": int(correct),
        }
    )
    if all("mean_objective_loss" in bucket for bucket in buckets):
        objective = sum(
            bucket["mean_objective_loss"] * bucket["n_items"]
            for bucket in buckets
        )
        merged["mean_objective_loss"] = objective / max(n_items, 1)
    return merged


def merge_eval_stats(stats_list: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combine ``eval_epoch_detailed`` results computed on disjoint item sets.

    Args:
        stats_list: One result dict per rank, each over that rank's shard.

    Returns:
        A result dict with the same shape, weighted by item count.
    """
    if not stats_list:
        return {"aggregate": {"mean_loss": 0.0, "accuracy": 0.0, "n_items": 0, "correct": 0},
                "by_type": {}, "by_source": {}}
    if len(stats_list) == 1:
        return stats_list[0]

    merged: dict[str, Any] = {
        "aggregate": _merge_bucket([s["aggregate"] for s in stats_list]),
        "by_type": {},
        "by_source": {},
    }
    for key in ("by_type", "by_source"):
        names: list[str] = []
        for stats in stats_list:
            for name in stats.get(key, {}):
                if name not in names:
                    names.append(name)
        for name in names:
            buckets = [s[key][name] for s in stats_list if name in s.get(key, {})]
            merged[key][name] = _merge_bucket(buckets)
    return merged


def gather_train_stats(stats: dict[str, float], world_size: int) -> dict[str, float]:
    """Combine ``train_epoch`` statistics computed on disjoint item shards.

    Args:
        stats: This rank's ``{"mean_loss", "n_items", "n_skipped"}``.
        world_size: Number of data-parallel processes.

    Returns:
        Item-weighted statistics over all ranks, so the logged loss is
        comparable with a single-process run.
    """
    if world_size <= 1 or not is_initialized():
        return stats
    gathered: list[dict[str, float] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, stats)
    items = [s for s in gathered if s is not None]
    n_items = sum(s["n_items"] for s in items)
    total_loss = sum(s["mean_loss"] * s["n_items"] for s in items)
    merged = {
        "mean_loss": total_loss / max(n_items, 1),
        "n_items": n_items,
        "n_skipped": sum(s["n_skipped"] for s in items),
    }
    if any("n_steps" in s for s in items):
        step_counts = [int(s.get("n_steps", 0)) for s in items]
        merged["n_steps"] = max(step_counts) if step_counts else 0
        if len(set(step_counts)) > 1:
            merged["n_steps_disagreement"] = sorted(set(step_counts))
    by_type: dict[str, dict[str, float]] = {}
    for s in items:
        for name, entry in (s.get("by_type") or {}).items():
            samples = int(entry.get("samples", 0))
            bucket = by_type.setdefault(name, {"loss": 0.0, "samples": 0})
            bucket["loss"] += float(entry.get("loss", 0.0)) * samples
            bucket["samples"] += samples
    if by_type:
        merged["by_type"] = {
            name: {
                "loss": entry["loss"] / max(entry["samples"], 1),
                "samples": entry["samples"],
            }
            for name, entry in by_type.items()
        }
    return merged


def gather_eval_stats(
    stats: dict[str, Any],
    world_size: int | None = None,
) -> dict[str, Any]:
    """Collect every rank's eval stats and return the merged result.

    All ranks receive the same merged dict, so logging and checkpoint decisions
    stay consistent without an extra broadcast.

    Args:
        stats: This rank's ``eval_epoch_detailed`` result.
        world_size: Group size the caller already knows. Passing it keeps one
            source of truth; ``None`` falls back to the environment, for callers
            that do not thread it through.

    Returns:
        Merged result over all ranks.
    """
    if world_size is None:
        _, world_size, _ = world_info()
    if world_size <= 1 or not is_initialized():
        return stats
    gathered: list[dict[str, Any] | None] = [None] * world_size
    torch.distributed.all_gather_object(gathered, stats)
    return merge_eval_stats([s for s in gathered if s is not None])
