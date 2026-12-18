"""Training, evaluation, provenance and checkpoints for the R1-R3 matrix.

One ``run_arm`` call trains one arm for a fixed number of optimizer steps on a
fixed row order, evaluates it, and writes four files into ``out_dir``:
``config.json`` (everything needed to rerun), ``train_log.jsonl`` (per-step),
``checkpoint.pt`` (trainable tensors only) and ``result.json`` (metrics plus
provenance and the eval gate). Arms get the same data order, seed, batch size,
step count and learning rates; only the arm's own axes differ.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field

import torch

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import (
    DEFAULT_CEND_TOKEN,
    DEFAULT_DECIDE_TOKEN,
    DecisionV1Batch,
    collate_decision_v1,
)
from data.decision_v1_split import gold_index, permute_item, with_teacher_target
from model.src.joint_variants import (
    ARMS,
    ArmSpec,
    build_arm_model,
    trainable_state,
    trainable_summary,
)
from model.training.decision_v1_losses import hard_choice_loss, soft_kl_loss


@dataclass
class Budget:
    """Identical across arms; the run refuses arms that disagree via a shared config."""

    steps: int = 200
    batch_size: int = 16
    eval_batch_size: int = 16
    lr_head: float = 1e-3
    lr_marker: float = 1e-3
    lr_lora: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    max_length: int = 1024
    seed: int = 42
    # H4 control: permute each training item's candidates anew at every step (eval order is untouched)
    shuffle_train_candidates: bool = False


@dataclass
class LoraConfig:
    targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    last_n_layers: int | None = 8


# ----------------------------------------------------------------- provenance


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str], cwd: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_provenance(repo_root: str) -> dict:
    status = _git(["status", "--porcelain"], repo_root)
    info = {
        "git_head": _git(["rev-parse", "HEAD"], repo_root),
        "git_branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


# ----------------------------------------------------------------- batching


def verify_batch_alignment(batch: DecisionV1Batch, cend_id: int, decide_id: int) -> None:
    """Candidate positions must be strictly increasing [CEND] tokens; [DECIDE] must follow all of them."""
    gathered = batch.input_ids.gather(1, batch.candidate_positions)
    if not bool((gathered[batch.candidate_mask] == cend_id).all()):
        raise AssertionError("a candidate position does not point at a [CEND] token")
    decide = batch.input_ids.gather(1, batch.decision_positions.unsqueeze(1)).squeeze(1)
    if not bool((decide == decide_id).all()):
        raise AssertionError("a decision position does not point at [DECIDE]")
    pos = batch.candidate_positions
    both = batch.candidate_mask[:, 1:] & batch.candidate_mask[:, :-1]
    if not bool(((pos[:, 1:] > pos[:, :-1]) | ~both).all()):
        raise AssertionError("candidate positions are not strictly increasing")
    last = pos.masked_fill(~batch.candidate_mask, -1).max(dim=1).values
    if not bool((batch.decision_positions > last).all()):
        raise AssertionError("[DECIDE] does not come after every candidate")


def _collate(items, tokenizer, max_length, device, cend_id, decide_id) -> DecisionV1Batch:
    batch = collate_decision_v1(
        items,
        tokenizer,
        DEFAULT_CEND_TOKEN,
        DEFAULT_DECIDE_TOKEN,
        max_length=max_length,
    )
    verify_batch_alignment(batch, cend_id, decide_id)
    return batch.to(device)


def _row_order(n_rows: int, steps: int, batch_size: int, seed: int) -> list[list[int]]:
    """Same epoch-shuffled order for every arm: a function of (n_rows, steps, batch, seed) only."""
    rng = random.Random(seed)
    order: list[int] = []
    out = []
    for _ in range(steps):
        while len(order) < batch_size:
            epoch = list(range(n_rows))
            rng.shuffle(epoch)
            order.extend(epoch)
        out.append(order[:batch_size])
        order = order[batch_size:]
    return out


# ----------------------------------------------------------------- train


def _optimizer(model, budget: Budget):
    groups = {"head": [], "marker": [], "lora": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        groups["head" if n.startswith("candidate_head") else "marker" if "marker_rows" in n else "lora"].append(p)
    lrs = {"head": budget.lr_head, "marker": budget.lr_marker, "lora": budget.lr_lora}
    spec = [{"params": ps, "lr": lrs[k]} for k, ps in groups.items() if ps]
    return torch.optim.AdamW(spec, weight_decay=budget.weight_decay)


def shuffled_train_items(items, seed: int, step: int):
    """Per-step candidate permutation; gold and teacher probabilities follow it. Pure function of (seed, step, id)."""
    return [permute_item(it, shuffle_perm(len(it.candidates), seed, f"train|{step}|{it.id}")) for it in items]


def train(
    model,
    arm: ArmSpec,
    train_items,
    tokenizer,
    ids,
    budget: Budget,
    device,
    log_path: str,
) -> dict:
    cend_id, decide_id = ids
    train_view = [with_teacher_target(i) for i in train_items] if arm.loss == "soft_kl" else train_items
    optimizer = _optimizer(model, budget)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    model.train()
    if not arm.lora:
        model.backbone.eval()  # frozen backbone: no train-mode behaviour
    started = time.perf_counter()
    losses = []
    with open(log_path, "w", encoding="utf-8") as log:
        for step, rows in enumerate(_row_order(len(train_view), budget.steps, budget.batch_size, budget.seed)):
            items = [train_view[r] for r in rows]
            if budget.shuffle_train_candidates:
                items = shuffled_train_items(items, budget.seed, step)
            batch = _collate(items, tokenizer, budget.max_length, device, cend_id, decide_id)
            out = model(
                batch.input_ids,
                batch.attention_mask,
                batch.candidate_positions,
                batch.candidate_mask,
                batch.decision_positions,
            )
            if arm.loss == "hard_ce":
                gold = batch.target_probs.argmax(dim=-1)
                loss = hard_choice_loss(out["cand_logits"], gold)
            else:
                loss = soft_kl_loss(out["cand_logits"], batch.target_probs, batch.target_mask)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, budget.grad_clip))
            optimizer.step()
            losses.append(float(loss.detach()))
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": losses[-1],
                        "grad_norm": grad_norm,
                        "rows": rows,
                    }
                )
                + "\n"
            )
    return {
        "steps": budget.steps,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "mean_last_10": sum(losses[-10:]) / len(losses[-10:]),
        "train_seconds": time.perf_counter() - started,
    }


# ----------------------------------------------------------------- eval


@torch.no_grad()
def _probs_for(model, items, tokenizer, ids, max_length, batch_size, device) -> list[list[float]]:
    cend_id, decide_id = ids
    model.eval()
    probs: list[list[float]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        batch = _collate(chunk, tokenizer, max_length, device, cend_id, decide_id)
        out = model(
            batch.input_ids,
            batch.attention_mask,
            batch.candidate_positions,
            batch.candidate_mask,
            batch.decision_positions,
        )
        for row, item in enumerate(chunk):
            probs.append(out["cand_probs"][row, : len(item.candidates)].float().cpu().tolist())
    return probs


def ece(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    total = len(confidences)
    if total == 0:
        return float("nan")
    err = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if idx:
            err += (
                len(idx)
                / total
                * abs(sum(correct[i] for i in idx) / len(idx) - sum(confidences[i] for i in idx) / len(idx))
            )
    return err


def reverse_perm(n: int) -> list[int]:
    return list(range(n - 1, -1, -1))


def shuffle_perm(n: int, seed: int, key: str) -> list[int]:
    rng = random.Random(f"{seed}|{key}")
    perm = list(range(n))
    rng.shuffle(perm)
    return perm


def evaluate(model, val_items, tokenizer, ids, budget: Budget, device) -> dict:
    """Accuracy/NLL/ECE vs hard gold in the given order, plus order-sensitivity checks.

    Order checks rescore each item with candidates reversed and with a seeded
    shuffle, map probabilities back to the original candidate order, and report
    how often the argmax flips and how far the distribution moves.
    """
    base = _probs_for(
        model,
        val_items,
        tokenizer,
        ids,
        budget.max_length,
        budget.eval_batch_size,
        device,
    )
    gold = [gold_index(i) for i in val_items]
    pred = [max(range(len(p)), key=p.__getitem__) for p in base]
    correct = [p == g for p, g in zip(pred, gold)]
    conf = [max(p) for p in base]
    n = len(val_items)
    chance = sum(1.0 / len(i.candidates) for i in val_items) / n
    acc = sum(correct) / n
    metrics = {
        "n": n,
        "accuracy": acc,
        "chance_accuracy": chance,
        "chance_corrected_accuracy": (acc - chance) / (1 - chance) if chance < 1 else float("nan"),
        "nll": -sum(math.log(max(p[g], 1e-12)) for p, g in zip(base, gold)) / n,
        "ece_10bin": ece(conf, correct),
        "mean_confidence": sum(conf) / n,
    }

    order = {}
    for name, make in (
        ("reversed", lambda it: reverse_perm(len(it.candidates))),
        ("shuffled", None),
    ):
        perms = [make(it) if make else shuffle_perm(len(it.candidates), budget.seed, it.id) for it in val_items]
        permuted = [permute_item(it, p) for it, p in zip(val_items, perms)]
        pp = _probs_for(
            model,
            permuted,
            tokenizer,
            ids,
            budget.max_length,
            budget.eval_batch_size,
            device,
        )
        back, flips, shift, acc_perm = [], 0, 0.0, 0
        for it, perm, probs_perm, probs_orig, g in zip(val_items, perms, pp, base, gold):
            restored = [0.0] * len(perm)
            for j, p_old in enumerate(perm):
                restored[p_old] = probs_perm[j]
            back.append(restored)
            flips += max(range(len(restored)), key=restored.__getitem__) != max(
                range(len(probs_orig)), key=probs_orig.__getitem__
            )
            shift += 0.5 * sum(abs(a - b) for a, b in zip(restored, probs_orig))
            acc_perm += max(range(len(restored)), key=restored.__getitem__) == g
        order[name] = {
            "accuracy": acc_perm / n,
            "argmax_flip_rate": flips / n,
            "mean_total_variation": shift / n,
        }
    by_type: dict[str, dict] = {}
    for it, ok in zip(val_items, correct):
        t = str(it.metadata.get("corpus_type", "all"))
        d = by_type.setdefault(t, {"n": 0, "correct": 0, "chance_sum": 0.0})
        d["n"] += 1
        d["correct"] += ok
        d["chance_sum"] += 1.0 / len(it.candidates)
    metrics["by_type"] = {
        t: {"n": d["n"], "accuracy": d["correct"] / d["n"], "chance_accuracy": d["chance_sum"] / d["n"]}
        for t, d in sorted(by_type.items())
    }
    metrics["per_item"] = [
        {"id": it.id, "gold": g, "probs": [round(x, 6) for x in p]} for it, g, p in zip(val_items, gold, base)
    ]
    metrics["order"] = order
    metrics["order_averaged_accuracy"] = (acc + order["reversed"]["accuracy"] + order["shuffled"]["accuracy"]) / 3
    return metrics


# ----------------------------------------------------------------- run


def save_checkpoint(model, path: str, meta: dict) -> str:
    state = trainable_state(model)
    torch.save({"trainable": state, "meta": meta}, path)
    return sha256_file(path)


def load_checkpoint(model, path: str) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    named = dict(model.named_parameters())
    missing = [k for k in payload["trainable"] if k not in named]
    expected = {n for n, p in named.items() if p.requires_grad}
    if missing or expected != set(payload["trainable"]):
        raise ValueError(
            f"checkpoint/model mismatch: missing={missing[:3]} extra={sorted(expected - set(payload['trainable']))[:3]}"
        )
    with torch.no_grad():
        for k, v in payload["trainable"].items():
            named[k].copy_(v.to(named[k].device, named[k].dtype))


def run_arm(
    arm_name: str,
    *,
    backbone,
    tokenizer,
    marker_ids: list[int],
    backbone_info: dict,
    train_items: list[DecisionV1Item],
    val_items: list[DecisionV1Item],
    budget: Budget,
    lora: LoraConfig,
    train_markers: bool,
    out_dir: str,
    device,
    data_provenance: dict,
    gate: dict,
    repo_root: str,
) -> dict:
    arm = ARMS[arm_name]
    os.makedirs(out_dir, exist_ok=True)
    model = build_arm_model(
        arm,
        backbone,
        backbone_info["hidden_size"],
        marker_ids,
        seed=budget.seed,
        lora=asdict(lora),
        train_markers=train_markers,
        device=device,
    )
    summary = trainable_summary(model)
    config = {
        "arm": asdict(arm),
        "budget": asdict(budget),
        "lora": asdict(lora) if arm.lora else None,
        "train_markers": train_markers,
        "backbone": backbone_info,
        "marker_ids": marker_ids,
        "trainable": summary,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)

    ids = tuple(marker_ids)  # (cend_id, decide_id)
    train_stats = train(
        model,
        arm,
        train_items,
        tokenizer,
        ids,
        budget,
        device,
        os.path.join(out_dir, "train_log.jsonl"),
    )
    ckpt_sha = save_checkpoint(
        model,
        os.path.join(out_dir, "checkpoint.pt"),
        {"arm": arm_name, "config": config},
    )

    if gate["scored_eval_allowed"]:
        metrics = evaluate(model, val_items, tokenizer, ids, budget, device)
        # per-item probabilities go to their own file so arms can be compared item by item
        per_item = metrics.pop("per_item")
        pred_path = os.path.join(out_dir, "eval_predictions.jsonl")
        with open(pred_path, "w") as f:
            for row in per_item:
                f.write(json.dumps(row) + "\n")
        metrics["predictions_sha256"] = sha256_file(pred_path)
    else:
        metrics = None
    result = {
        "arm": arm_name,
        "config": config,
        "train": train_stats,
        "metrics": metrics,
        "gate": gate,
        "checkpoint_sha256": ckpt_sha,
        "data": data_provenance,
        "provenance": collect_provenance(repo_root),
    }
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        result["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    return result
