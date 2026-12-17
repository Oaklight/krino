"""Supervised training loop for decision heads.

Phase 1 training: cross-entropy loss on gold labels with frozen backbone.
Only head parameters receive gradients.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .distributed import (
    any_rank_true,
    average_gradients,
    gather_eval_stats,
    gather_train_stats,
    gather_type_counts,
    is_initialized,
    shard,
)
from .losses import rps_from_probs, rps_loss
from .memory import format_epoch_memory, peak_snapshot
from .observability import RunLogger
from ..evaluation.breakdown import build_eval_breakdown


def _score_target(label: Any, n_levels: int, device: torch.device) -> torch.Tensor:
    """Build a score target distribution.

    Integer labels produce one-hot targets. Float labels interpolate between
    adjacent levels (e.g. 2.5 → [0, 0, 0.5, 0.5, 0]).
    """
    label_f = float(label)
    label_f = max(0.0, min(float(n_levels - 1), label_f))
    if label_f == int(label_f):
        return F.one_hot(torch.tensor(int(label_f), device=device), n_levels).float()
    lo = int(label_f)
    hi = min(lo + 1, n_levels - 1)
    frac = label_f - lo
    target = torch.zeros(n_levels, device=device)
    target[lo] = 1.0 - frac
    target[hi] = frac
    return target


def _soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against a soft target distribution."""
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target * log_probs).sum(dim=-1).mean()


def _score_loss_for(
    logits: torch.Tensor,
    label: Any,
    n_levels: int,
    score_loss: str = "ce",
) -> torch.Tensor:
    """Score loss for one item's logits, honouring the configured loss.

    ``"ce"`` treats levels as unordered classes: an integer label becomes a
    one-hot target, a fractional one an interpolated soft target.  ``"rps"``
    uses the ranked probability score, which compares cumulative
    distributions and so still penalises mass placed on the wrong side of the
    gold level when the argmax happens to be right.

    RPS is normalised to at most 1.0 for any number of levels while CE is
    unbounded, so the two produce different loss magnitudes — relevant when
    score losses are summed with other types' losses.  With the remaining
    mass spread over the other levels, CE/RPS runs from ~2.8 (2 levels,
    p_gold=0.5) to ~67 (5 levels, middle level, p_gold=0.9): on fixed weights
    switching to RPS turns score supervision down as the model fits, not just
    reshaping the objective.  Pair it with ``--score-lr`` or
    ``--uncertainty-weighting``.

    Raises:
        ValueError: If ``score_loss`` is neither ``"ce"`` nor ``"rps"``.
    """
    if score_loss not in ("ce", "rps"):
        raise ValueError(
            f"unknown score_loss {score_loss!r}; expected 'ce' or 'rps'"
        )
    target = _score_target(label, n_levels, logits.device)
    if score_loss == "rps":
        return rps_loss(logits, target.unsqueeze(0))
    label_f = float(label)
    if label_f == int(label_f):
        return F.cross_entropy(logits, target.argmax().unsqueeze(0))
    return _soft_cross_entropy(logits, target.unsqueeze(0))


def _teacher_loss(logits: torch.Tensor, teacher_probs: dict, keys: list[str]) -> torch.Tensor:
    """KL-divergence against Jev teacher probability distribution."""
    teacher = torch.tensor([teacher_probs.get(k, 0.0) for k in keys], device=logits.device)
    teacher = teacher / teacher.sum().clamp(min=1e-9)
    log_probs = F.log_softmax(logits, dim=-1)
    return F.kl_div(log_probs, teacher.unsqueeze(0), reduction="batchmean")


def _apply_uncertainty_weight(
    loss: torch.Tensor,
    log_var: nn.Parameter,
    count: int = 1,
) -> torch.Tensor:
    """Return the Kendall data term for one item of a per-type mean loss.

    Computes ``loss / (count * 2 * exp(log_var))``.  The ``log_var / 2``
    regularizer belongs once per active question type per optimizer step, not
    once per item; ``train_epoch`` adds it at the step boundary.  For a
    single-item task pass ``count=1`` and add the regularizer separately.

    Args:
        loss: Scalar raw loss tensor for one item.
        log_var: Learnable log-variance parameter for this task type.
        count: Number of scored items of this type in the optimizer step.
    """
    return loss / (max(int(count), 1) * 2 * torch.exp(log_var))


def _loss_type_for_item(item: Any) -> str | None:
    """Training-objective question type for an item, or None if it is skipped.

    Matches the branch rules in :func:`compute_loss`: augmented noul items use
    the choice head and therefore the ``choice`` uncertainty parameter; invalid
    choice labels are skipped.
    """
    question = getattr(item, "question", {}) or {}
    q_type = question.get("type", "noul")
    if q_type == "noul":
        return "choice" if _is_augmented_noul(item) else "noul"
    if q_type == "choice":
        teacher_probs = getattr(item, "teacher_probs", None)
        criteria = question.get("criteria") or {}
        if teacher_probs or getattr(item, "label", None) in criteria:
            return "choice"
        return None
    if q_type == "score":
        return "score"
    return None


def compute_loss(
    model: nn.Module,
    item: Any,
    log_vars: dict[str, nn.Parameter] | None = None,
    score_loss: str = "ce",
) -> torch.Tensor | None:
    """Compute loss for a single typed-question item.

    Supports three loss modes:
    - Standard: one-hot CE (noul→BCE, choice→CE, score→CE or interpolated
      soft CE, or RPS when ``score_loss="rps"``)
    - Teacher distillation: KL-divergence against item.teacher_probs when available
    - Float score labels: interpolated soft targets between adjacent levels

    When log_vars is provided, applies the Kendall et al. (2018) data term
    using the type-specific log_var.  The ``log_var / 2`` regularizer is added
    once per active type per optimizer step by :func:`train_epoch`.
    """
    state = item.state
    question = item.question
    label = item.label
    q_type = question.get("type", "noul")
    instructions = question.get("instructions", "")
    teacher_probs = getattr(item, "teacher_probs", None)

    loss: torch.Tensor | None = None

    if q_type == "noul":
        augmented_options = question.get("augmented_options")
        if augmented_options and teacher_probs and len(teacher_probs) > 2:
            keys = list(augmented_options.keys())
            option_texts = [augmented_options[k] for k in keys]
            logits = model.forward_choice(state, instructions, option_texts)
            loss = _teacher_loss(logits, teacher_probs, keys)
            # Override q_type so uncertainty weighting uses "choice" log_var
            q_type = "choice"
        else:
            logit = model.forward_noul(state, instructions, question.get("criteria"))
            if isinstance(label, str):
                label = label.lower() in ("true", "yes", "1")
            if teacher_probs and "noul" in teacher_probs:
                teacher_p = float(teacher_probs["noul"])
                target = torch.tensor([[teacher_p]], device=logit.device)
            elif teacher_probs and len(teacher_probs) == 2 and "true" in teacher_probs:
                teacher_p = float(teacher_probs["true"])
                target = torch.tensor([[teacher_p]], device=logit.device)
            else:
                target = torch.tensor([[1.0 if label else 0.0]], device=logit.device)
            loss = F.binary_cross_entropy_with_logits(logit, target)

    elif q_type == "choice":
        criteria = question["criteria"]
        keys = list(criteria.keys())
        option_texts = [v or k for k, v in criteria.items()]
        logits = model.forward_choice(state, instructions, option_texts)
        if teacher_probs:
            loss = _teacher_loss(logits, teacher_probs, keys)
        elif label not in keys:
            return None
        else:
            target_idx = keys.index(label)
            target = torch.tensor([target_idx], device=logits.device)
            loss = F.cross_entropy(logits, target)

    elif q_type == "score":
        criteria = question["criteria"]
        level_texts = criteria
        logits = model.forward_score(state, instructions, level_texts)
        n_levels = len(criteria)
        if teacher_probs:
            level_keys = [str(i) for i in range(n_levels)]
            loss = _teacher_loss(logits, teacher_probs, level_keys)
        else:
            loss = _score_loss_for(logits, label, n_levels, score_loss)

    if loss is not None and log_vars is not None and q_type in log_vars:
        loss = _apply_uncertainty_weight(loss, log_vars[q_type], count=1)

    return loss


def _is_augmented_noul(item: Any) -> bool:
    """Check if a noul item has augmented options with multi-option teacher probs."""
    ao = item.question.get("augmented_options")
    tp = getattr(item, "teacher_probs", None)
    return bool(ao and tp and len(tp) > 2)


def _compute_noul_batch(
    model: nn.Module,
    items: list,
) -> list[torch.Tensor]:
    """Batch-compute noul losses: one backbone call for all contexts.

    Augmented noul items (with augmented_options + multi-option teacher_probs)
    are routed through the choice head instead of the binary noul head.

    When the model uses a unified head (model.noul_head is None), falls back
    to per-item forward_noul calls since noul requires cross-attention with
    "true"/"false" option embeddings rather than a simple linear head.
    """
    standard = []
    augmented = []
    item_order: list[tuple[str, int]] = []
    for item in items:
        if _is_augmented_noul(item):
            item_order.append(("aug", len(augmented)))
            augmented.append(item)
        else:
            item_order.append(("std", len(standard)))
            standard.append(item)

    std_losses = _compute_standard_noul_batch(model, standard) if standard else []
    aug_losses = _compute_augmented_noul_batch(model, augmented) if augmented else []

    return [std_losses[idx] if tag == "std" else aug_losses[idx] for tag, idx in item_order]


def _compute_standard_noul_batch(
    model: nn.Module,
    items: list,
) -> list[torch.Tensor]:
    """Binary noul path: original batch logic."""
    if getattr(model, "noul_head", None) is None:
        losses: list[torch.Tensor] = []
        for item in items:
            instructions = item.question.get("instructions", "")
            logit = model.forward_noul(item.state, instructions, item.question.get("criteria"))
            label = item.label
            if isinstance(label, str):
                label = label.lower() in ("true", "yes", "1")
            teacher_probs = getattr(item, "teacher_probs", None)
            if teacher_probs and "noul" in teacher_probs:
                target = torch.tensor([[float(teacher_probs["noul"])]], device=logit.device)
            elif teacher_probs and len(teacher_probs) == 2 and "true" in teacher_probs:
                target = torch.tensor([[float(teacher_probs["true"])]], device=logit.device)
            else:
                target = torch.tensor([[1.0 if label else 0.0]], device=logit.device)
            losses.append(F.binary_cross_entropy_with_logits(logit, target))
        return losses

    texts = [f"{it.state} {it.question.get('instructions', '')}" for it in items]
    pooled = model._encode_text(texts)  # [N, hidden]
    logits = model.noul_head(pooled)  # [N, 1]

    targets = []
    for item in items:
        label = item.label
        if isinstance(label, str):
            label = label.lower() in ("true", "yes", "1")
        teacher_probs = getattr(item, "teacher_probs", None)
        if teacher_probs and "noul" in teacher_probs:
            targets.append(float(teacher_probs["noul"]))
        elif teacher_probs and len(teacher_probs) == 2 and "true" in teacher_probs:
            targets.append(float(teacher_probs["true"]))
        else:
            targets.append(1.0 if label else 0.0)

    target_t = torch.tensor(targets, device=logits.device).unsqueeze(1)  # [N, 1]
    batch_loss = F.binary_cross_entropy_with_logits(logits, target_t, reduction="none")
    return [batch_loss[i] for i in range(len(items))]


def _compute_augmented_noul_batch(
    model: nn.Module,
    items: list,
) -> list[torch.Tensor]:
    """Route augmented noul items through the choice head with 5-option softmax."""
    losses: list[torch.Tensor] = []
    for item in items:
        ao = item.question["augmented_options"]
        keys = list(ao.keys())
        option_texts = [ao[k] for k in keys]
        teacher_probs = item.teacher_probs

        # Go through forward_choice so the choice head has one caller: a
        # cross-encoder head takes the joint prompts, not (context, options).
        logits = model.forward_choice(
            item.state, item.question.get("instructions", ""), option_texts
        )

        losses.append(_teacher_loss(logits, teacher_probs, keys))
    return losses


def _compute_choice_batch(
    model: nn.Module,
    items: list,
) -> list[torch.Tensor | None]:
    """Batch-compute choice losses: per-item full-sequence context + batched options."""
    losses: list[torch.Tensor | None] = []
    for item in items:
        criteria = item.question["criteria"]
        keys = list(criteria.keys())
        option_texts = [v or k for k, v in criteria.items()]
        teacher_probs = getattr(item, "teacher_probs", None)

        # Same reason as above: forward_choice owns the head's calling
        # convention, so the cross-encoder mode works in training too.
        logits = model.forward_choice(
            item.state, item.question.get("instructions", ""), option_texts
        )

        if teacher_probs:
            losses.append(_teacher_loss(logits, teacher_probs, keys))
        elif item.label not in keys:
            losses.append(None)
        else:
            target_idx = keys.index(item.label)
            target = torch.tensor([target_idx], device=logits.device)
            losses.append(F.cross_entropy(logits, target))
    return losses


def _compute_score_batch(
    model: nn.Module,
    items: list,
    score_loss: str = "ce",
) -> list[torch.Tensor | None]:
    """Batch-compute score losses: per-item full-sequence context + batched levels."""
    losses: list[torch.Tensor | None] = []
    for item in items:
        criteria = item.question["criteria"]
        n_levels = len(criteria)
        teacher_probs = getattr(item, "teacher_probs", None)

        if getattr(model, "option_marker", False):
            logits = model.forward_score(
                item.state, item.question.get("instructions", ""), criteria
            )
        else:
            context_text = f"{item.state} {item.question.get('instructions', '')}"
            context_hidden = model._encode_with_sequence(context_text)  # [1, seq_len, hidden]
            level_pooled = model._encode_text(criteria)  # [L, hidden]
            lvl_hidden = level_pooled.unsqueeze(0)  # [1, L, hidden]
            logits = model.score_head(context_hidden, lvl_hidden)

        if teacher_probs:
            level_keys = [str(j) for j in range(n_levels)]
            losses.append(_teacher_loss(logits, teacher_probs, level_keys))
        else:
            losses.append(_score_loss_for(logits, item.label, n_levels, score_loss))
    return losses


def train_epoch(
    model: nn.Module,
    train_items: list,
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
    accumulation_steps: int = 1,
    batch_backbone: int = 0,
    log_vars: dict[str, nn.Parameter] | None = None,
    score_loss: str = "ce",
    world_size: int = 1,
    step_callback: Callable[[dict[str, Any]], None] | None = None,
    epoch: int = 1,
    global_step_start: int = 0,
    token_counts: Mapping[int, int] | Callable[[Any], int] | None = None,
    log_every: int = 1,
) -> dict[str, Any]:
    """Train for one epoch. Returns loss statistics.

    ``accumulation_steps`` positions always form one optimizer step.  When
    ``batch_backbone > 0``, forwards inside that step may be grouped into
    windows of at most ``batch_backbone`` items, but the gradient divisor and
    the step boundary are unchanged: a window never crosses a step boundary
    and never changes the per-position mean.  A batch larger than
    ``accumulation_steps`` therefore runs several optimizer steps, exactly as
    the per-item path does.

    A step whose positions all produced skipped losses performs no optimizer
    update and is not counted as a step, so AdamW weight decay cannot act on
    an empty accumulation window.  Distributed ranks still agree on the step
    count and collective sequence.

    Args:
        step_callback: Optional observer called once per actual optimizer step
            with loss, per-type losses, LR, gradient norm, rows, tokens and
            timing.
        epoch: Epoch number carried into the observer payload.
        global_step_start: Steps completed before this epoch, so the observer
            can number steps across epochs.
        token_counts: Optional ``{id(item): tokens}`` map or callable returning
            the token count for an item; enables token throughput records.
        log_every: Emit a step record every N optimizer steps (1 = every step).
        accumulation_steps: number of positions per optimizer step. Default 1
            preserves per-item SGD.
        batch_backbone: if > 0, group items by type and batch backbone
            forward passes in chunks of at most this size within a step.
            0 = per-item (legacy).
        log_vars: per-type learnable log-variance parameters for uncertainty
            weighting (Kendall et al. 2018).  The data term is the per-type
            mean ``loss / (2 * exp(log_var))``; one ``log_var / 2`` regularizer
            is added per active type per optimizer step.
        score_loss: ``"ce"`` for cross-entropy over levels, or ``"rps"`` for
            the ranked probability score, which respects the level order.
        world_size: number of data-parallel processes. > 1 averages gradients
            across ranks before each optimizer step; ``train_items`` must
            already be this rank's shard.
    """
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be >= 1")
    if batch_backbone < 0:
        raise ValueError("batch_backbone must be >= 0")

    model.train()
    total_loss = 0.0
    n_items = 0
    n_skipped = 0
    n_steps = 0
    trainable_params = [
        p
        for group in optimizer.param_groups
        for p in group["params"]
        if p.requires_grad
    ]
    # Scaling that cancels average_gradients only applies when the group is
    # really initialized; otherwise every collective is a local no-op.
    allreduce_world = world_size if world_size > 1 and is_initialized() else 1
    grad_flag_device = (
        trainable_params[0].device if trainable_params else torch.device("cpu")
    )

    # Observability accumulators: reset at each optimizer step.  Type buckets
    # hold the same logged loss values that enter total_loss, so the buckets
    # sum back to the step loss (for uncertainty weighting the regularizer is
    # added to its type bucket once per active type).
    step_index = 0
    step_started = time.monotonic()
    rows_since_step = 0
    step_loss_sum = 0.0
    step_n_items = 0
    step_tokens_real = 0
    step_has_tokens = False
    step_type_sums: dict[str, float] = {}
    step_type_counts: dict[str, int] = {}
    epoch_type_sums: dict[str, float] = {}
    epoch_type_counts: dict[str, int] = {}
    step_has_loss = False
    step_size = 1
    weighted_counts: dict[str, int] = {}
    active_ranks: dict[str, int] = {}
    step_weighted_types: set[str] = set()
    log_var_device = (
        next(iter(log_vars.values())).device if log_vars is not None else grad_flag_device
    )

    def _tokens_for(item: Any) -> int | None:
        if token_counts is None:
            return None
        if callable(token_counts):
            return token_counts(item)
        return token_counts.get(id(item), token_counts.get(getattr(item, "id", None)))

    def _zero_grad() -> None:
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:  # minimal custom optimizers without set_to_none
            optimizer.zero_grad()

    def _record_loss(item: Any, q_type: str, value: Any) -> None:
        nonlocal step_loss_sum, step_n_items, step_tokens_real, step_has_tokens
        value = float(value.detach()) if hasattr(value, "detach") else float(value)
        step_loss_sum += value
        step_n_items += 1
        step_type_sums[q_type] = step_type_sums.get(q_type, 0.0) + value
        step_type_counts[q_type] = step_type_counts.get(q_type, 0) + 1
        epoch_type_sums[q_type] = epoch_type_sums.get(q_type, 0.0) + value
        epoch_type_counts[q_type] = epoch_type_counts.get(q_type, 0) + 1
        tokens = _tokens_for(item)
        if tokens is not None:
            step_tokens_real += int(tokens)
            step_has_tokens = True

    def _reset_step_accumulators() -> None:
        nonlocal step_started, rows_since_step, step_loss_sum, step_n_items
        nonlocal step_tokens_real, step_has_tokens, step_type_sums, step_type_counts
        nonlocal step_weighted_types
        step_started = time.monotonic()
        rows_since_step = 0
        step_loss_sum = 0.0
        step_n_items = 0
        step_tokens_real = 0
        step_has_tokens = False
        step_type_sums = {}
        step_type_counts = {}
        step_weighted_types = set()

    def _finish_step(had_loss: bool) -> None:
        nonlocal n_steps, step_index
        global_had_loss = any_rank_true(
            bool(had_loss), world_size, device=grad_flag_device
        )
        if world_size > 1:
            average_gradients(trainable_params, world_size)
        if global_had_loss:
            grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                trainable_params, max_grad_norm
            )
            optimizer.step()
            n_steps += 1
            step_index += 1
            if step_callback is not None and (
                log_every <= 1 or step_index % log_every == 0
            ):
                elapsed = time.monotonic() - step_started
                lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else None
                losses_by_type = {
                    name: sum_val / max(step_type_counts.get(name, 0), 1)
                    for name, sum_val in step_type_sums.items()
                }
                tokens_payload = (
                    {"real": step_tokens_real, "padded": step_tokens_real}
                    if step_has_tokens
                    else None
                )
                step_callback({
                    "epoch": epoch,
                    "step": step_index,
                    "global_step": global_step_start + step_index,
                    "loss": step_loss_sum / max(step_n_items, 1),
                    "losses": losses_by_type,
                    "lr": lr,
                    "grad_norm": float(grad_norm_tensor),
                    "samples": step_n_items,
                    "rows": rows_since_step,
                    "tokens": tokens_payload,
                    "elapsed_s": elapsed,
                    "samples_per_s": step_n_items / elapsed if elapsed > 0 else None,
                    "tokens_per_s": (
                        step_tokens_real / elapsed
                        if step_has_tokens and elapsed > 0
                        else None
                    ),
                })
        _zero_grad()
        _reset_step_accumulators()

    def _handle_loss(item: Any, q_type: str, loss: torch.Tensor | None) -> bool:
        nonlocal total_loss, n_items, step_has_loss
        if loss is None:
            return False
        if log_vars is not None:
            lv_type = _loss_type_for_item(item)
            if lv_type is not None and lv_type in log_vars:
                # The global per-type mean divides by the count of valid items
                # of this type across all ranks in this optimizer step.  Each
                # rank's gradient is then averaged by average_gradients, so
                # the local tensor carries world_size times the global
                # objective contribution; the logged value carries only the
                # objective contribution.
                logged = _apply_uncertainty_weight(
                    loss, log_vars[lv_type], weighted_counts.get(lv_type, 1)
                )
                weighted = logged * allreduce_world
                step_weighted_types.add(lv_type)
            else:
                weighted = loss / max(step_size, 1)
                logged = loss
            weighted.backward()
        else:
            logged = loss
            (loss / max(step_size, 1)).backward()
        total_loss += float(logged.detach())
        n_items += 1
        step_has_loss = True
        _record_loss(item, q_type, logged)
        return True

    _zero_grad()
    item_index = 0
    total_items = len(train_items)
    while item_index < total_items:
        # One optimizer step is exactly the next accumulation_steps positions.
        step_items = train_items[item_index:item_index + accumulation_steps]
        step_size = len(step_items)
        item_index += step_size
        rows_since_step = step_size
        step_has_loss = False
        weighted_counts = {}
        active_ranks = {}
        if log_vars is not None:
            local_type_counts = {name: 0 for name in sorted(log_vars)}
            for item in step_items:
                lv_type = _loss_type_for_item(item)
                if lv_type is not None and lv_type in local_type_counts:
                    local_type_counts[lv_type] += 1
            weighted_counts, active_ranks = gather_type_counts(
                local_type_counts, world_size, device=log_var_device
            )

        if batch_backbone > 0:
            for window_start in range(0, step_size, batch_backbone):
                window = step_items[window_start:window_start + batch_backbone]
                noul_items = [it for it in window if it.question.get("type") == "noul"]
                choice_items = [it for it in window if it.question.get("type") == "choice"]
                score_items = [it for it in window if it.question.get("type") == "score"]

                if noul_items:
                    noul_losses = _compute_noul_batch(model, noul_items)
                    for item_noul, loss in zip(noul_items, noul_losses):
                        if not _handle_loss(
                            item_noul,
                            item_noul.question.get("type", "noul"),
                            loss,
                        ):
                            n_skipped += 1
                if choice_items:
                    choice_losses = _compute_choice_batch(model, choice_items)
                    for item_choice, loss in zip(choice_items, choice_losses):
                        if not _handle_loss(
                            item_choice,
                            item_choice.question.get("type", "choice"),
                            loss,
                        ):
                            n_skipped += 1
                if score_items:
                    score_losses = _compute_score_batch(
                        model, score_items, score_loss=score_loss
                    )
                    for item_score, loss in zip(score_items, score_losses):
                        if not _handle_loss(
                            item_score,
                            item_score.question.get("type", "score"),
                            loss,
                        ):
                            n_skipped += 1
        else:
            for item in step_items:
                loss = compute_loss(
                    model, item, log_vars=None, score_loss=score_loss
                )
                if not _handle_loss(
                    item, item.question.get("type", "noul"), loss
                ):
                    n_skipped += 1

        if log_vars is not None and step_weighted_types:
            active = sorted(
                name
                for name in step_weighted_types
                if weighted_counts.get(name, 0) > 0
            )
            if active:
                reg_terms = []
                reg_log_total = 0.0
                for name in active:
                    # The regularizer is added once for a type globally
                    # active in this step.  Split its gradient across the
                    # ranks with an objective-eligible item of the type,
                    # scaled by the all-reduced world so average_gradients
                    # leaves exactly log_var / 2; the logged shares sum to
                    # the same single regularizer.
                    active_count = max(int(active_ranks.get(name, 1)), 1)
                    reg_terms.append(
                        (log_vars[name] / 2) * (allreduce_world / active_count)
                    )
                    log_share = float((log_vars[name] / 2).detach()) / active_count
                    reg_log_total += log_share
                    step_type_sums[name] = step_type_sums.get(name, 0.0) + log_share
                    epoch_type_sums[name] = epoch_type_sums.get(name, 0.0) + log_share
                reg = (
                    reg_terms[0]
                    if len(reg_terms) == 1
                    else torch.stack(reg_terms).sum()
                )
                reg.backward()
                total_loss += reg_log_total
                step_loss_sum += reg_log_total

        _finish_step(step_has_loss)

    return {
        "mean_loss": total_loss / max(n_items, 1),
        "n_items": n_items,
        "n_skipped": n_skipped,
        "n_steps": n_steps,
        "by_type": {
            name: {
                "loss": total / max(epoch_type_counts.get(name, 0), 1),
                "samples": epoch_type_counts.get(name, 0),
            }
            for name, total in epoch_type_sums.items()
        },
    }


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    eval_items: list,
    choice_from_score: bool = False,
    score_loss: str = "ce",
) -> dict[str, Any]:
    """Evaluate on a set of items. Returns loss and accuracy statistics.

    ``mean_loss`` keeps the historical hard-label CE/soft-CE score.  The
    training objective (teacher KL when present, RPS when ``score_loss="rps"``,
    otherwise the same CE) is reported as ``mean_objective_loss``.
    """
    model.eval()
    total_loss = 0.0
    total_objective = 0.0
    n_items = 0
    correct = 0

    for item in eval_items:
        result = _eval_item(
            model, item, choice_from_score=choice_from_score, score_loss=score_loss
        )
        if result is None:
            continue
        loss_val, is_correct, details = result
        total_loss += loss_val
        total_objective += (
            details.get("objective_loss", loss_val) if details else loss_val
        )
        n_items += 1
        if is_correct:
            correct += 1

    return {
        "mean_loss": total_loss / max(n_items, 1),
        "mean_objective_loss": total_objective / max(n_items, 1),
        "accuracy": correct / max(n_items, 1),
        "n_items": n_items,
        "correct": correct,
    }


def train(
    model: nn.Module,
    train_items: list,
    eval_items: list,
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    checkpoint_dir: Path | None = None,
    eval_every: int = 1,
    accumulation_steps: int = 1,
    mlp_lr: float | None = None,
    logger: RunLogger | None = None,
    token_counts: Mapping[int, int] | Callable[[Any], int] | None = None,
    log_every: int = 1,
) -> dict[str, Any]:
    """Full training loop with evaluation and checkpointing.

    Args:
        mlp_lr: Separate learning rate for the MLP projector. None uses
            ``lr``. Appended after the original parameters so existing
            positional calls keep their meaning.
        logger: Optional observability trace writer.  The caller owns the
            metadata header and closing the logger.
    """
    # `trainable` is printed below and used by the single-group branch; the
    # per-component branch does not define it, which left it unbound.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if mlp_lr is not None and hasattr(model, "projector") and not isinstance(model.projector, nn.Identity):
        projector_params = list(model.projector.parameters())
        projector_ids = {id(p) for p in projector_params}
        head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in projector_ids]
        optimizer = AdamW([
            {"params": head_params, "lr": lr},
            {"params": projector_params, "lr": mlp_lr},
        ], weight_decay=weight_decay)
        print(f"  Per-component LR: heads={lr}, mlp={mlp_lr}", flush=True)
    else:
        optimizer = AdamW(trainable, lr=lr, weight_decay=weight_decay)
    warmup_epochs = max(1, epochs // 10)
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])

    print(f"Training: {sum(p.numel() for p in trainable)} trainable params", flush=True)
    print(f"  {len(train_items)} train items, {len(eval_items)} eval items, {epochs} epochs", flush=True)

    best_eval_loss = float("inf")
    history = []
    if logger is not None:
        logger.ensure_run()
    step_callback = None
    if logger is not None:
        def step_callback(record: dict[str, Any]) -> None:
            logger.log_step(
                record["step"],
                epoch=record["epoch"],
                global_step=record["global_step"],
                loss=record["loss"],
                losses=record["losses"],
                lr=record["lr"],
                grad_norm=record["grad_norm"],
                samples=record["samples"],
                rows=record["rows"],
                tokens=record["tokens"],
                elapsed_s=record["elapsed_s"],
                samples_per_s=record["samples_per_s"],
                tokens_per_s=record["tokens_per_s"],
            )
    global_step_offset = 0

    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()

        shuffled = list(train_items)
        random.shuffle(shuffled)

        train_stats = train_epoch(
            model,
            shuffled,
            optimizer,
            max_grad_norm,
            accumulation_steps,
            step_callback=step_callback,
            epoch=epoch,
            global_step_start=global_step_offset,
            token_counts=token_counts,
            log_every=log_every,
        )
        global_step_offset += int(train_stats.get("n_steps", 0))
        scheduler.step()

        elapsed = time.monotonic() - t0

        log = {"epoch": epoch, "train": train_stats, "elapsed_s": round(elapsed, 2), "lr": scheduler.get_last_lr()[0]}

        if epoch % eval_every == 0 or epoch == epochs:
            eval_stats = eval_epoch(model, eval_items)
            log["eval"] = eval_stats
            print(
                f"  epoch {epoch}/{epochs}: train_loss={train_stats['mean_loss']:.4f} "
                f"eval_loss={eval_stats['mean_loss']:.4f} eval_acc={eval_stats['accuracy']:.4f} "
                f"({elapsed:.1f}s)"
            )

            selection_loss = eval_stats.get(
                "mean_objective_loss", eval_stats["mean_loss"]
            )
            if selection_loss < best_eval_loss:
                best_eval_loss = selection_loss
                log["best"] = True
                if checkpoint_dir:
                    model.save_heads(checkpoint_dir / "best_heads.pt")
                    torch.save({
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "epoch": epoch,
                        "best_eval_loss": best_eval_loss,
                    }, checkpoint_dir / "training_state.pt")
                    if logger is not None:
                        logger.log_checkpoint(
                            checkpoint_dir / "best_heads.pt",
                            epoch=epoch,
                            extra={"role": "best_heads"},
                        )
                        logger.log_checkpoint(
                            checkpoint_dir / "training_state.pt",
                            epoch=epoch,
                            extra={"role": "training_state"},
                        )
        else:
            print(f"  epoch {epoch}/{epochs}: train_loss={train_stats['mean_loss']:.4f} ({elapsed:.1f}s)", flush=True)

        history.append(log)
        if logger is not None:
            eval_payload = None
            if "eval" in log:
                ev = log["eval"]
                eval_payload = {
                    "loss": ev.get("mean_loss"),
                    "objective_loss": ev.get("mean_objective_loss"),
                    "accuracy": ev.get("accuracy"),
                    "n_items": ev.get("n_items"),
                    "correct": ev.get("correct"),
                }
            logger.log_epoch(
                epoch,
                train={
                    "loss": train_stats["mean_loss"],
                    "samples": train_stats["n_items"],
                    "skipped": train_stats["n_skipped"],
                    "steps": train_stats["n_steps"],
                    "by_type": train_stats.get("by_type", {}),
                },
                eval=eval_payload,
                lr=log["lr"],
                elapsed_s=log["elapsed_s"],
                samples=train_stats["n_items"],
                samples_per_s=(
                    train_stats["n_items"] / elapsed if elapsed > 0 else None
                ),
                extra={"best": bool(log.get("best", False))},
            )

    if checkpoint_dir:
        (checkpoint_dir / "history.json").write_text(json.dumps(history, indent=2))

    return {"history": history, "best_eval_loss": best_eval_loss}


def _eval_item(
    model: nn.Module,
    item: Any,
    choice_from_score: bool = False,
    score_loss: str = "ce",
) -> tuple[float, bool, dict[str, float]] | None:
    """Evaluate a single item, returning (loss, is_correct, details).

    ``loss`` is the historical hard-label CE/soft-CE score used by reports.
    ``details["objective_loss"]`` is the per-item loss the trainer optimises
    for this item: teacher KL when teacher probabilities are present, RPS when
    ``score_loss="rps"``, otherwise the hard-label loss.  For score items,
    ``details`` also carries ``rps`` and ``mae``.

    Returns None if the item was skipped (e.g. label not in option keys).
    """
    state = item.state
    question = item.question
    label = item.label
    q_type = question.get("type", "noul")
    instructions = question.get("instructions", "")

    if q_type == "noul":
        if isinstance(label, str):
            label = label.lower() in ("true", "yes", "1")
        augmented_options = question.get("augmented_options")
        teacher_probs = getattr(item, "teacher_probs", None)
        if augmented_options and teacher_probs and len(teacher_probs) > 2:
            keys = list(augmented_options.keys())
            option_texts = [augmented_options[k] for k in keys]
            logits = model.forward_choice(state, instructions, option_texts)
            loss = _teacher_loss(logits, teacher_probs, keys)
            pred_idx = logits.argmax(dim=-1).item()
            pred_key = keys[pred_idx]
            target_key = "true" if label else "false"
            return (
                loss.item(),
                pred_key == target_key,
                {"objective_loss": float(loss.item())},
            )
        else:
            logit = model.forward_noul(state, instructions, question.get("criteria"))
            target = torch.tensor([[1.0 if label else 0.0]], device=logit.device)
            loss = F.binary_cross_entropy_with_logits(logit, target)
            objective_loss = loss
            if teacher_probs and "noul" in teacher_probs:
                teacher_target = torch.tensor(
                    [[float(teacher_probs["noul"])]], device=logit.device
                )
                objective_loss = F.binary_cross_entropy_with_logits(
                    logit, teacher_target
                )
            elif (
                teacher_probs
                and len(teacher_probs) == 2
                and "true" in teacher_probs
            ):
                teacher_target = torch.tensor(
                    [[float(teacher_probs["true"])]], device=logit.device
                )
                objective_loss = F.binary_cross_entropy_with_logits(
                    logit, teacher_target
                )
            pred = torch.sigmoid(logit).item() > 0.5
            return (
                loss.item(),
                pred == label,
                {"objective_loss": float(objective_loss.item())},
            )

    elif q_type == "choice":
        criteria = question["criteria"]
        keys = list(criteria.keys())
        option_texts = [v or k for k, v in criteria.items()]
        if choice_from_score:
            # A `--score-form candidates` run never trained the choice head, so
            # scoring choice items with it would report chance. The log-odds per
            # candidate stand in as logits: cross-entropy softmaxes them, which
            # preserves the argmax and gives a loss on the same scale as a
            # choice item scored by its own head.
            from model.evaluation.choice_candidates import score_candidates

            if label not in keys:
                return None
            logits = torch.tensor(
                [score_candidates(model, item)], dtype=torch.float32
            )
            target = torch.tensor([keys.index(label)], device=logits.device)
            correct = logits.argmax().item() == keys.index(label)
            loss_val = float(F.cross_entropy(logits, target).item())
            return (
                loss_val,
                correct,
                {"objective_loss": loss_val},
            )
        logits = model.forward_choice(state, instructions, option_texts)
        if label not in keys:
            return None
        target_idx = keys.index(label)
        target = torch.tensor([target_idx], device=logits.device)
        loss = F.cross_entropy(logits, target)
        teacher_probs = getattr(item, "teacher_probs", None)
        objective_loss = (
            _teacher_loss(logits, teacher_probs, keys)
            if teacher_probs
            else loss
        )
        pred_idx = logits.argmax(dim=-1).item()
        return (
            loss.item(),
            keys[pred_idx] == label,
            {"objective_loss": float(objective_loss.item())},
        )

    elif q_type == "score":
        criteria = question["criteria"]
        n_levels = len(criteria)
        logits = model.forward_score(state, instructions, criteria)
        label_f = float(label)
        target = _score_target(label, n_levels, logits.device)
        if label_f == int(label_f):
            loss = F.cross_entropy(logits, target.argmax().unsqueeze(0))
        else:
            loss = _soft_cross_entropy(logits, target.unsqueeze(0))
        teacher_probs = getattr(item, "teacher_probs", None)
        if teacher_probs:
            level_keys = [str(i) for i in range(n_levels)]
            objective_loss = _teacher_loss(logits, teacher_probs, level_keys)
        elif score_loss == "rps":
            objective_loss = _score_loss_for(logits, label, n_levels, "rps")
        else:
            objective_loss = loss
        pred_idx = logits.argmax(dim=-1).item()
        gold_idx = int(round(float(label)))
        gold_idx = max(0, min(n_levels - 1, gold_idx))
        probs = torch.softmax(logits, dim=-1)
        rps = rps_from_probs(probs, target.unsqueeze(0)).item()
        expected_level = (probs[0] * torch.arange(n_levels, device=probs.device)).sum()
        mae = (expected_level - float(label)).abs().item()
        return (
            loss.item(),
            pred_idx == gold_idx,
            {
                "rps": rps,
                "mae": mae,
                "objective_loss": float(objective_loss.item()),
            },
        )

    return None


@torch.no_grad()
def eval_epoch_detailed(
    model: nn.Module,
    eval_items: list,
    choice_from_score: bool = False,
    score_loss: str = "ce",
) -> dict[str, Any]:
    """Evaluate with per-type and per-source breakdowns.

    Uses the same per-item logic as eval_epoch (forward pass + loss + prediction)
    and hands rows to :func:`model.evaluation.breakdown.build_eval_breakdown`,
    which owns the arithmetic.  Each row carries the legacy loss, optional
    score ``rps``/``mae`` and the training-objective loss so both meanings are
    reported separately.

    Returns:
        Dict with keys ``aggregate``, ``by_type``, ``by_source`` and
        ``by_source_type``; see :func:`build_eval_breakdown` for their shapes.
        ``by_source[source]["type"]`` is ``None`` for a source that contributes
        more than one question type, rather than naming whichever arrived first.
    """
    model.eval()

    rows: list[tuple[Any, ...]] = []
    for item in eval_items:
        result = _eval_item(
            model, item, choice_from_score=choice_from_score, score_loss=score_loss
        )
        if result is None:
            continue
        loss_val, is_correct, details = result
        rps_val = details.get("rps") if details else None
        mae_val = details.get("mae") if details else None
        objective_val = (
            details.get("objective_loss", loss_val) if details else loss_val
        )
        rows.append((
            item.source,
            item.question.get("type", "noul"),
            loss_val,
            is_correct,
            rps_val,
            mae_val,
            objective_val,
        ))

    return build_eval_breakdown(rows)


def train_multitask(
    model: nn.Module,
    train_items: list,
    eval_items: list,
    sampler_config: "SamplerConfig",
    epochs: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    checkpoint_dir: Path | None = None,
    eval_every: int = 1,
    accumulation_steps: int = 1,
    seed: int = 42,
    batch_backbone: int = 0,
    rank: int = 0,
    world_size: int = 1,
    save_every_epoch: bool = False,
    mlp_lr: float | None = None,
    noul_lr: float | None = None,
    choice_lr: float | None = None,
    score_lr: float | None = None,
    lora_lr: float | None = None,
    uncertainty_weighting: bool = False,
    score_loss: str = "ce",
    k_augment: "KAugmentConfig | None" = None,
    choice_from_score: bool = False,
    logger: RunLogger | None = None,
    token_counts: Mapping[int, int] | Callable[[Any], int] | None = None,
    log_every: int = 1,
) -> dict[str, Any]:
    """Multi-task training loop with type-balanced sampling and detailed eval.

    Same structure as train() but:
    - Uses MultitaskSampler for epoch ordering instead of random.shuffle
    - Calls eval_epoch_detailed() for per-type/per-source breakdowns
    - Prints per-type accuracy summary at each eval checkpoint
    - Uses aggregate training-objective eval loss for best-eval checkpointing
      (falling back to historical mean_loss when no objective is reported)
    - Optionally saves per-epoch checkpoints for post-hoc analysis

    Args:
        sampler_config: SamplerConfig for MultitaskSampler.
        seed: Base seed for the sampler.
        save_every_epoch: If True and checkpoint_dir is set, save head weights
            at every eval epoch (epoch_N.pt) in addition to best_heads.pt.
            Cost: ~4MB per save. Enables post-hoc eval on new benchmarks.
        mlp_lr: Separate learning rate for MLP projector. None uses base lr.
        noul_lr: Separate learning rate for noul head. None uses base lr.
        choice_lr: Separate learning rate for choice head. None uses base lr.
        score_lr: Separate learning rate for score head. None uses base lr.
        lora_lr: Separate learning rate for LoRA adapters. None gives them
            the same lr as the heads.
        uncertainty_weighting: If True, learn per-type homoscedastic uncertainty
            parameters (Kendall et al. 2018) to automatically balance losses.
        score_loss: ``"ce"`` or ``"rps"`` — how score-question levels are
            scored during training.  Evaluation is unaffected.
        rank: This process's rank when ``world_size`` > 1.
        world_size: Number of data-parallel processes. Each rank trains on a
            stride shard of the epoch and gradients are averaged before every
            optimizer step; evaluation is sharded and merged, so the reported
            metrics match a single-process run.
        k_augment: option-count augmentation for choice items.  When set, a
            ``fraction`` of each epoch's choice items are padded to a log-uniform
            target K, with distractors drawn from the training pool.  Eval items
            are never padded.  Selected items lose ``teacher_probs`` whether or
            not they can be widened; ``control=True`` selects the same items and
            drops the same teacher distributions without padding, for an A/B
            baseline.  None (default) leaves the data untouched.
    """
    from data.k_augment import apply_k_augment_with_stats
    from data.sampler import MultitaskSampler

    device = next(model.parameters()).device
    use_per_type_lr = any(x is not None for x in [noul_lr, choice_lr, score_lr])
    has_mlp = hasattr(model, "projector") and not isinstance(model.projector, nn.Identity)
    # LoRA adapters live inside the backbone, so the catch-all group below
    # would otherwise hand them the heads' LR.  They usually need their own.
    lora_ids = {
        id(p)
        for name, p in model.named_parameters()
        if "lora_" in name and p.requires_grad
    }

    # Build optimizer param groups
    if use_per_type_lr or (mlp_lr is not None and has_mlp) or (lora_lr is not None and lora_ids):
        # Collect param id sets for each component.
        # When unified_head is enabled, noul_head is None and choice_head /
        # score_head alias the same UnifiedHead.  Deduplicate via id().
        noul_params = list(model.noul_head.parameters()) if model.noul_head is not None else []
        choice_params = list(model.choice_head.parameters())
        score_params = list(model.score_head.parameters())
        # Deduplicate params that appear in multiple heads (unified or shared attention)
        seen_ids: set[int] = set()
        deduped_choice: list[nn.Parameter] = []
        deduped_score: list[nn.Parameter] = []
        for p in noul_params:
            seen_ids.add(id(p))
        for p in choice_params:
            if id(p) not in seen_ids:
                deduped_choice.append(p)
                seen_ids.add(id(p))
        for p in score_params:
            if id(p) not in seen_ids:
                deduped_score.append(p)
                seen_ids.add(id(p))
        assigned_ids = set(seen_ids)

        if has_mlp:
            projector_params = list(model.projector.parameters())
            assigned_ids.update(id(p) for p in projector_params)

        param_groups: list[dict] = []
        if noul_params:
            param_groups.append({"params": noul_params, "lr": noul_lr or lr})
        if deduped_choice:
            param_groups.append({"params": deduped_choice, "lr": choice_lr or lr})
        if deduped_score:
            param_groups.append({"params": deduped_score, "lr": score_lr or lr})

        if has_mlp:
            param_groups.append({"params": projector_params, "lr": mlp_lr or lr})

        if lora_lr is not None and lora_ids:
            param_groups.append(
                {
                    "params": [p for p in model.parameters() if id(p) in lora_ids],
                    "lr": lora_lr,
                }
            )

        # Remaining trainable params (if any)
        remaining = [
            p
            for p in model.parameters()
            if p.requires_grad and id(p) not in assigned_ids and id(p) not in lora_ids
        ]
        if remaining:
            param_groups.append({"params": remaining, "lr": lr})

        optimizer = AdamW(param_groups, weight_decay=weight_decay)

        if use_per_type_lr:
            print(
                f"  Per-type LR: noul={noul_lr or lr}, choice={choice_lr or lr}, "
                f"score={score_lr or lr}",
                flush=True,
            )
        if mlp_lr is not None and has_mlp:
            print(f"  Per-component LR: mlp={mlp_lr}", flush=True)
        if lora_lr is not None and lora_ids:
            print(f"  Per-component LR: lora={lora_lr}", flush=True)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable, lr=lr, weight_decay=weight_decay)

    # Setup uncertainty weighting (Kendall et al. 2018)
    log_vars: dict[str, nn.Parameter] | None = None
    if uncertainty_weighting:
        log_vars = {
            "noul": nn.Parameter(torch.zeros(1, device=device)),
            "choice": nn.Parameter(torch.zeros(1, device=device)),
            "score": nn.Parameter(torch.zeros(1, device=device)),
        }
        for lv in log_vars.values():
            optimizer.add_param_group({"params": [lv], "lr": lr})
        print("  Uncertainty weighting: enabled (3 learnable log_var params)", flush=True)

    warmup_epochs = max(1, epochs // 10)
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])

    sampler = MultitaskSampler(train_items, sampler_config, seed=seed)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Multi-task training: {trainable_count} trainable params", flush=True)
    print(f"  {len(train_items)} train items, {len(eval_items)} eval items", flush=True)
    print(f"  {epochs} epochs, epoch_size={sampler.epoch_size}, accumulation_steps={accumulation_steps}", flush=True)

    best_eval_loss = float("inf")
    history: list[dict[str, Any]] = []
    if logger is not None and rank == 0:
        logger.ensure_run()
    step_callback = None
    if logger is not None and rank == 0:
        def step_callback(record: dict[str, Any]) -> None:
            logger.log_step(
                record["step"],
                epoch=record["epoch"],
                global_step=record["global_step"],
                loss=record["loss"],
                losses=record["losses"],
                lr=record["lr"],
                grad_norm=record["grad_norm"],
                samples=record["samples"],
                rows=record["rows"],
                tokens=record["tokens"],
                elapsed_s=record["elapsed_s"],
                samples_per_s=record["samples_per_s"],
                tokens_per_s=record["tokens_per_s"],
            )
    global_step_offset = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()

        epoch_items = sampler.sample_epoch(epoch - 1)
        if k_augment is not None:
            epoch_items, aug_stats = apply_k_augment_with_stats(
                epoch_items, k_augment, epoch=epoch - 1
            )
            if epoch == 1 or epoch % 5 == 0:
                mode = "control" if k_augment.control else "pad"
                print(
                    f"  k_augment ({mode}): choice options {aug_stats.encodes_before} -> "
                    f"{aug_stats.encodes_after} "
                    f"(fraction={k_augment.fraction}, K in [{k_augment.min_k}, "
                    f"{k_augment.max_k}], selected {aug_stats.selected}/"
                    f"{aug_stats.choice_items}, padded {aug_stats.padded}, "
                    f"realised K mean {aug_stats.realised_mean:.1f} max "
                    f"{aug_stats.realised_max}, target mean {aug_stats.target_mean:.1f}, "
                    f"under-filled {aug_stats.under_filled}, "
                    f"teacher_probs dropped {aug_stats.teacher_probs_dropped})",
                    flush=True,
                )
        # Augment the full epoch before sharding: every rank sees the same
        # distractor pool and the same per-item selection, then trains on its
        # stride shard.
        epoch_items = shard(epoch_items, rank, world_size)

        train_stats = train_epoch(
            model, epoch_items, optimizer, max_grad_norm,
            accumulation_steps, batch_backbone, log_vars=log_vars,
            score_loss=score_loss, world_size=world_size,
            step_callback=step_callback,
            epoch=epoch,
            global_step_start=global_step_offset,
            token_counts=token_counts,
            log_every=log_every,
        )
        train_stats = gather_train_stats(train_stats, world_size)
        global_step_offset += int(train_stats.get("n_steps", 0))
        scheduler.step()

        elapsed = time.monotonic() - t0

        log: dict[str, Any] = {
            "epoch": epoch,
            "train": train_stats,
            "elapsed_s": round(elapsed, 2),
            "lr": scheduler.get_last_lr()[0],
        }

        # Device memory per epoch.  An 8B LoRA run reached 89 GiB and OOMed on
        # its fifth epoch (issue #161); without a per-epoch series there is no
        # way to tell growth from fragmentation after the fact.
        #
        # Both numbers are *peaks* over the phase they describe, not point
        # samples: mixing a peak with an instantaneous reading produces pairs
        # where reserved < allocated, which reads as a bug in the model rather
        # than in the logger. `peak_reserved - peak_allocated` is the
        # fragmentation figure the issue is actually about.
        #
        # The counters are reset *between* the phases, not once per epoch, so
        # training and eval are never charged to each other. A single snapshot
        # taken before eval would silently attribute eval's peak to the next
        # epoch, which is exactly the shape that makes a heavier eval look like
        # growth across epochs.
        on_cuda = device.type == "cuda"

        def _peak_snapshot() -> dict[str, Any] | None:
            if not on_cuda:
                return None
            return peak_snapshot(
                torch.cuda.max_memory_allocated,
                torch.cuda.max_memory_reserved,
                torch.cuda.memory_stats,
                torch.cuda.reset_peak_memory_stats,
            )

        train_mem = _peak_snapshot()
        if train_mem is not None:
            log["gpu_mem_gb"] = {"train": train_mem}

        if epoch % eval_every == 0 or epoch == epochs:
            eval_stats = gather_eval_stats(
                eval_epoch_detailed(
                    model,
                    shard(eval_items, rank, world_size),
                    choice_from_score=choice_from_score,
                    score_loss=score_loss,
                ),
                world_size=world_size,
            )
            log["eval"] = eval_stats

            eval_mem = _peak_snapshot()
            if eval_mem is not None:
                log["gpu_mem_gb"]["eval"] = eval_mem

            agg = eval_stats["aggregate"]
            mem_text = format_epoch_memory(train_mem, eval_mem)
            if rank == 0:
                print(
                    f"  epoch {epoch}/{epochs}: train_loss={train_stats['mean_loss']:.4f} "
                    f"eval_loss={agg['mean_loss']:.4f} eval_acc={agg['accuracy']:.4f} "
                    f"({elapsed:.1f}s){mem_text}"
                )

            # Per-type summary
            by_type = eval_stats.get("by_type", {})
            type_parts = []
            for t in sorted(by_type):
                ts = by_type[t]
                type_parts.append(f"{t}={ts['accuracy']:.3f}({ts['n_items']})")
            if type_parts and rank == 0:
                print(f"    by_type: {' | '.join(type_parts)}", flush=True)

            # Log uncertainty weights if enabled
            if log_vars is not None:
                lv_parts = []
                lv_snapshot: dict[str, float] = {}
                for t in sorted(log_vars):
                    val = log_vars[t].item()
                    lv_parts.append(f"{t}={val:.4f}")
                    lv_snapshot[t] = round(val, 6)
                if rank == 0:
                    print(f"    log_var: {' | '.join(lv_parts)}", flush=True)
                log["log_vars"] = lv_snapshot

            selection_loss = agg.get("mean_objective_loss", agg["mean_loss"])
            if selection_loss < best_eval_loss:
                best_eval_loss = selection_loss
                log["best"] = True
                if checkpoint_dir and rank == 0:
                    model.save_heads(checkpoint_dir / "best_heads.pt")
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "epoch": epoch,
                            "best_eval_loss": best_eval_loss,
                        },
                        checkpoint_dir / "training_state.pt",
                    )
                    if logger is not None:
                        logger.log_checkpoint(
                            checkpoint_dir / "best_heads.pt",
                            epoch=epoch,
                            extra={"role": "best_heads"},
                        )
                        logger.log_checkpoint(
                            checkpoint_dir / "training_state.pt",
                            epoch=epoch,
                            extra={"role": "training_state"},
                        )

            if save_every_epoch and checkpoint_dir and rank == 0:
                model.save_heads(checkpoint_dir / f"epoch_{epoch:03d}.pt")
                if logger is not None:
                    logger.log_checkpoint(
                        checkpoint_dir / f"epoch_{epoch:03d}.pt",
                        epoch=epoch,
                        extra={"role": "epoch_weights"},
                    )
        elif rank == 0:
            print(f"  epoch {epoch}/{epochs}: train_loss={train_stats['mean_loss']:.4f} ({elapsed:.1f}s)", flush=True)

        history.append(log)
        if logger is not None and rank == 0:
            entry = history[-1]
            eval_payload = None
            if isinstance(entry.get("eval"), Mapping):
                evd = entry["eval"]
                agg = evd.get("aggregate", {})
                eval_payload = {
                    "loss": agg.get("mean_loss"),
                    "objective_loss": agg.get("mean_objective_loss"),
                    "accuracy": agg.get("accuracy"),
                    "n_items": agg.get("n_items"),
                    "correct": agg.get("correct"),
                    "by_type": {
                        name: {
                            "loss": metrics.get("mean_loss"),
                            "objective_loss": metrics.get("mean_objective_loss"),
                            "accuracy": metrics.get("accuracy"),
                            "n_items": metrics.get("n_items"),
                        }
                        for name, metrics in (evd.get("by_type") or {}).items()
                    },
                    "by_source": {
                        name: {
                            "loss": metrics.get("mean_loss"),
                            "accuracy": metrics.get("accuracy"),
                            "n_items": metrics.get("n_items"),
                            "type": metrics.get("type"),
                        }
                        for name, metrics in (evd.get("by_source") or {}).items()
                    },
                }
            logger.log_epoch(
                epoch,
                train={
                    "loss": train_stats["mean_loss"],
                    "samples": train_stats["n_items"],
                    "skipped": train_stats["n_skipped"],
                    "steps": train_stats["n_steps"],
                    "by_type": train_stats.get("by_type", {}),
                },
                eval=eval_payload,
                lr=entry.get("lr"),
                elapsed_s=entry.get("elapsed_s"),
                samples=train_stats["n_items"],
                samples_per_s=(
                    train_stats["n_items"] / elapsed if elapsed > 0 else None
                ),
                extra={
                    "log_vars": entry.get("log_vars"),
                    "gpu_mem_gb": entry.get("gpu_mem_gb"),
                    "best": bool(entry.get("best", False)),
                },
            )

    if checkpoint_dir and rank == 0:
        (checkpoint_dir / "history.json").write_text(json.dumps(history, indent=2, default=str))

    return {"history": history, "best_eval_loss": best_eval_loss}
