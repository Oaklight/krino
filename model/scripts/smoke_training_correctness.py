"""Tightly bounded CUDA smoke validation for training correctness fixes.

Runs a tiny synthetic model on one GPU (few optimizer steps): accumulation
equivalence, skipped-only windows, objective logging and checkpoint writing.
No dataset download, no full experiment and no online W&B traffic.  Intended
for an explicitly approved GPU-host smoke check; see ``research/60``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from model.training.observability import RunLogger, read_events
from model.training.supervised import train, train_epoch


class _Item:
    def __init__(
        self,
        item_id: str,
        q_type: str = "noul",
        label: Any = True,
        n_options: int = 2,
        teacher_probs: dict[str, float] | None = None,
        source: str = "synthetic_smoke",
    ):
        self.id = item_id
        self.state = "synthetic state"
        self.source = source
        self.split = "train"
        self.teacher_probs = teacher_probs
        if q_type == "choice":
            criteria = {f"o{i}": f"option {i}" for i in range(n_options)}
            self.question = {
                "type": "choice",
                "instructions": "pick one",
                "criteria": criteria,
            }
        else:
            self.question = {"type": "noul", "instructions": "true?"}
        self.label = label


class _TinyCUDA(nn.Module):
    """Deterministic two-head model with real CUDA parameters."""

    def __init__(self):
        super().__init__()
        self.noul_w = nn.Parameter(torch.tensor([[0.4]], dtype=torch.float32))
        self.choice_w = nn.Parameter(torch.tensor([0.3, -0.2], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward_noul(self, state, instructions, criteria=None):
        x = torch.ones(1, 1, dtype=self.noul_w.dtype, device=self.noul_w.device)
        return x @ self.noul_w + self.bias

    def forward_choice(self, state, instructions, option_texts):
        k = len(option_texts)
        base = torch.arange(k, dtype=self.choice_w.dtype, device=self.choice_w.device) * 0.1
        return (self.bias + self.choice_w[0] * base + self.choice_w[1]).unsqueeze(0)

    def save_heads(self, path):
        torch.save(self.state_dict(), path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_torch": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "platform": platform.system(),
    }
    for package in ("transformers", "wandb"):
        try:
            info[package] = __import__("importlib.metadata", fromlist=["version"]).version(package)
        except Exception:
            info[package] = None
    return info


def _equivalence(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(7)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(7)
    base = _TinyCUDA().to(device)
    items = []
    for i in range(10):
        if i % 3 == 2:
            items.append(_Item(f"c{i}", q_type="choice", label="o0", n_options=2))
        else:
            items.append(_Item(f"n{i}", q_type="noul", label=(i % 2 == 0)))

    t0 = time.perf_counter()
    per_item = _TinyCUDA().to(device)
    per_item.load_state_dict(base.state_dict())
    opt_item = torch.optim.SGD(per_item.parameters(), lr=0.1, momentum=0.9)
    stats_item = train_epoch(
        per_item, list(items), opt_item, accumulation_steps=4, batch_backbone=0
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    item_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    batched = _TinyCUDA().to(device)
    batched.load_state_dict(base.state_dict())
    opt_batch = torch.optim.SGD(batched.parameters(), lr=0.1, momentum=0.9)
    stats_batch = train_epoch(
        batched, list(items), opt_batch, accumulation_steps=4, batch_backbone=8
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    batch_seconds = time.perf_counter() - t0

    expected_steps = math.ceil(len(items) / 4)
    diffs = {}
    for name, before in per_item.state_dict().items():
        after = batched.state_dict()[name]
        diffs[name] = float((before - after).abs().max().item())
    max_diff = max(diffs.values())
    assert stats_item["n_steps"] == expected_steps, stats_item
    assert stats_batch["n_steps"] == expected_steps, stats_batch
    assert stats_item["n_items"] == stats_batch["n_items"] == len(items)
    assert abs(stats_item["mean_loss"] - stats_batch["mean_loss"]) < 1e-5
    assert max_diff < 1e-4, diffs
    return {
        "ok": True,
        "n_items": len(items),
        "accumulation_steps": 4,
        "batch_backbone": 8,
        "n_steps": expected_steps,
        "per_item_mean_loss": stats_item["mean_loss"],
        "batched_mean_loss": stats_batch["mean_loss"],
        "max_param_diff": max_diff,
        "per_item_seconds": item_seconds,
        "batched_seconds": batch_seconds,
    }


def _skipped_only(device: torch.device) -> dict[str, Any]:
    results = {}
    for batch_backbone in (0, 2):
        torch.manual_seed(11)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(11)
        model = _TinyCUDA().to(device)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
        records = []
        skipped = [
            _Item(f"s{i}", q_type="choice", label="missing", n_options=2)
            for i in range(4)
        ]
        t0 = time.perf_counter()
        stats = train_epoch(
            model,
            skipped,
            opt,
            accumulation_steps=2,
            batch_backbone=batch_backbone,
            step_callback=records.append,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        unchanged = all(
            torch.equal(before[name], value)
            for name, value in model.state_dict().items()
        )
        assert stats["n_steps"] == 0
        assert stats["n_items"] == 0
        assert stats["n_skipped"] == 4
        assert records == []
        assert unchanged
        assert len(opt.state) == 0
        results[f"batch_backbone_{batch_backbone}"] = {
            "n_steps": stats["n_steps"],
            "n_skipped": stats["n_skipped"],
            "optimizer_state_entries": len(opt.state),
            "params_unchanged": unchanged,
            "seconds": elapsed,
        }
    return {"ok": True, "cases": results}


def _objective_checkpoint(device: torch.device, output: Path) -> dict[str, Any]:
    run_dir = output / "objective_checkpoint"
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = run_dir / "metrics.jsonl"
    torch.manual_seed(13)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(13)
    model = _TinyCUDA().to(device)
    items = [
        _Item("n0", q_type="noul", label=True),
        _Item(
            "c0",
            q_type="choice",
            label="o0",
            n_options=2,
            teacher_probs={"o0": 0.9, "o1": 0.1},
        ),
    ]
    meta = {
        "run_id": "cuda-smoke-objective",
        "name": "cuda-smoke-objective",
        "trainer": "model/scripts/smoke_training_correctness.py",
        "seed": 13,
        "precision": {"heads": "fp32"},
        "optimizer": {"name": "AdamW", "lr": 1e-4, "weight_decay": 1e-4},
        "batch": {
            "per_rank_rows": 1,
            "accumulation_steps": 1,
            "world_size": 1,
            "effective_batch_rows": 1,
        },
        "device_type": device.type,
        "extra": {"smoke": True},
    }
    logger = RunLogger(trace, meta=meta, mode="w")
    t0 = time.perf_counter()
    result = train(
        model,
        items,
        items,
        epochs=1,
        lr=1e-4,
        checkpoint_dir=run_dir,
        logger=logger,
    )
    logger.log_end("completed")
    logger.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    events = read_events(trace)["events"]
    kinds = [event["kind"] for event in events]
    assert "run" in kinds and "step" in kinds and "epoch" in kinds
    assert "checkpoint" in kinds and "end" in kinds
    epoch = next(event for event in events if event["kind"] == "epoch")
    eval_block = epoch.get("eval") or {}
    assert eval_block.get("loss") is not None
    assert eval_block.get("objective_loss") is not None
    assert abs(eval_block["loss"] - eval_block["objective_loss"]) > 1e-6
    history_eval = result["history"][0]["eval"]
    assert abs(history_eval["mean_objective_loss"] - eval_block["objective_loss"]) < 1e-9
    checkpoint_events = [event for event in events if event["kind"] == "checkpoint"]
    best_heads = run_dir / "best_heads.pt"
    training_state = run_dir / "training_state.pt"
    assert best_heads.exists() and best_heads.stat().st_size > 0
    assert training_state.exists() and training_state.stat().st_size > 0
    artifacts = {}
    for path in (trace, best_heads, training_state):
        artifacts[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    return {
        "ok": True,
        "seconds": elapsed,
        "event_kinds": kinds,
        "n_checkpoint_events": len(checkpoint_events),
        "eval_loss": eval_block["loss"],
        "eval_objective_loss": eval_block["objective_loss"],
        "artifacts": artifacts,
        "run_dir": str(run_dir),
    }


def _wandb_offline(device: torch.device, output: Path) -> dict[str, Any]:
    run_dir = output / "wandb_offline"
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = run_dir / "metrics.jsonl"
    wandb_dir = run_dir / "wandb_files"
    torch.manual_seed(17)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(17)
    model = _TinyCUDA().to(device)
    items = [_Item("n0", q_type="noul", label=True)]
    meta = {
        "run_id": "cuda-smoke-wandb-offline",
        "name": "cuda-smoke-wandb-offline",
        "trainer": "model/scripts/smoke_training_correctness.py",
        "seed": 17,
        "config": {"smoke": True},
        "extra": {"note": "synthetic offline smoke; no upload"},
    }
    logger = RunLogger(
        trace,
        meta=meta,
        mode="w",
        wandb_mode="offline",
        wandb_project="krino-smoke",
        wandb_dir=wandb_dir,
    )
    t0 = time.perf_counter()
    try:
        train(
            model,
            items,
            items,
            epochs=1,
            lr=1e-4,
            logger=logger,
        )
        logger.log_end("completed")
    finally:
        logger.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    sink = getattr(logger, "_wandb_sink", None)
    available = bool(sink and sink.available)
    reason = getattr(sink, "reason", None)
    files = sorted(
        str(path.relative_to(run_dir))
        for path in wandb_dir.rglob("*")
        if path.is_file()
    ) if wandb_dir.exists() else []
    if not available:
        return {
            "ok": False,
            "mode": "offline",
            "available": False,
            "reason": reason,
            "seconds": elapsed,
            "files": files,
        }
    assert files, "offline W&B produced no local files"
    return {
        "ok": True,
        "mode": "offline",
        "available": True,
        "seconds": elapsed,
        "n_files": len(files),
        "sample_files": files[:8],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wandb-offline", action="store_true")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to run the CUDA smoke")
    device = torch.device("cuda:0")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "smoke": "training_correctness_cuda",
        "started_at_unix": time.time(),
        "device": "cuda:0",
        "versions": _versions(),
        "checks": {},
    }
    summary["checks"]["accumulation_equivalence"] = _equivalence(device)
    summary["checks"]["skipped_only"] = _skipped_only(device)
    summary["checks"]["objective_checkpoint"] = _objective_checkpoint(
        device, args.output
    )
    if args.wandb_offline:
        summary["checks"]["wandb_offline"] = _wandb_offline(device, args.output)
    summary["total_seconds"] = time.perf_counter() - started
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    summary["summary_path"] = str(summary_path)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
