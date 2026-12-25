#!/usr/bin/env python3
"""Bounded differentiable-GDN-branch pilot on Qwen3.5-0.8B-Base.

Compares a matched **batched dense** control with a **functional shared-prefix
branch**.  Dense encodes every candidate as one ``head + suffix`` row in groups
of ``candidate_batch``.  The branch encodes the head once, forks the functional
GDN cache per group, and runs the same suffix rows.  Both arms share the
candidate text, orders, scalar head and loss.  Orders use the native
candidate-local row-order semantics with natural-index markers; raw display and
natural scores plus CE/generalized-JS diagnostics are recorded for independent
recomputation.  This is not a display-marker permutation claim.

Reported: gradient parity at step 0 (loss, cosine, relative L2, max difference
for all trainable tensors, GDN projections only, and the head), a short matched
training run per task with selection/eval NLL and accuracy, forward+backward
latency and peak memory across K, and the stock cache's backward failure on
the same real-model branch.

Text only.  No vision tower is loaded or called, no new data is generated, and
no claim files are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers.cache_utils import DynamicCache  # noqa: E402

from model.evaluation import lmhead_readout as lh  # noqa: E402
from model.evaluation import marker_local as ml  # noqa: E402
from model.evaluation import position_bias as pb  # noqa: E402
from model.scripts.train_candidate_local_matched import (  # noqa: E402
    R5_PLAN_PINS,
    audit_role_disjoint,
    choice_option_pool,
    encode_candidate_texts,
    load_plan,
    permutation_loss,
    resize_choice_item,
    resolve_model_snapshot,
)
from model.src import lora  # noqa: E402
from model.src.backbone import load_qwen35_base_with_head  # noqa: E402
from model.src.functional_hybrid_cache import functional_hybrid_cache  # noqa: E402
from model.src.hybrid_cache import fork_prefix_cache  # noqa: E402
from model.src.isolated_scalar_head import ScalarHead  # noqa: E402

SCHEMA = "krino.qwen35_gdn_functional.pilot/v2"
ORDER_SEMANTICS = (
    "candidate-local row order with natural-index candidate markers; "
    "scores are remapped from display slots to natural candidate order"
)
Q_TYPES = ("choice", "noul", "score")
LORA_TARGETS = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


def _pad_id(tok: Any) -> int:
    value = getattr(tok, "pad_token_id", None)
    if value is None:
        value = getattr(tok, "eos_token_id", None) or 0
    return int(value)


def _unpermute(states: torch.Tensor, order: Sequence[int]) -> torch.Tensor:
    natural: list[torch.Tensor | None] = [None] * len(order)
    for slot, candidate in enumerate(order):
        natural[int(candidate)] = states[slot]
    return torch.stack(natural)  # type: ignore[arg-type]


def encode_ordered_candidate_texts(
    tok: Any, item: dict[str, Any], order: Sequence[int], *, display_markers: bool
) -> tuple[list[int], list[list[int]]]:
    """Encode one order with native or display-slot candidate markers.

    Native mode returns natural-index suffixes for the established row-order
    protocol.  Display mode binds each marker to its display slot, so distinct
    orders genuinely change candidate text while preserving natural gold IDs.
    """
    k = len(item["texts"])
    if sorted(int(candidate) for candidate in order) != list(range(k)):
        raise ValueError("order is not a permutation of the candidates")
    if not display_markers:
        head_tokens, natural_suffixes = encode_candidate_texts(tok, item)
        return head_tokens, [natural_suffixes[int(candidate)] for candidate in order]
    ids = lh.stable_ids(k)
    head_text = ml.head_text(str(item["state"]), str(item["instr"]))
    head_tokens = tok.encode(head_text, add_special_tokens=False)
    suffixes = []
    for slot, candidate in enumerate(order):
        natural = int(candidate)
        suffix_text = ml.candidate_text([ids[slot]], [item["texts"][natural]], 0)
        suffix_tokens = tok.encode(suffix_text, add_special_tokens=False)
        joined = tok.encode(head_text + suffix_text, add_special_tokens=False)
        if joined != head_tokens + suffix_tokens:
            raise ValueError(
                f"head/candidate tokenization boundary mismatch for {item.get('id')} "
                f"display slot {slot}"
            )
        if not suffix_tokens:
            raise ValueError(f"display slot {slot} of {item.get('id')} is empty")
        suffixes.append(suffix_tokens)
    return head_tokens, suffixes


def _dense_states(
    backbone: Any,
    tok: Any,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> list[torch.Tensor]:
    """Matched batched dense rows, returned in display-slot order."""
    pad_id = _pad_id(tok)
    k = len(item["texts"])
    context = torch.enable_grad() if grad else torch.no_grad()
    out: list[torch.Tensor] = []
    with context:
        for order in orders:
            head_tokens, suffixes = encode_ordered_candidate_texts(
                tok, item, order, display_markers=display_markers
            )
            encoded = [list(head_tokens) + list(suffix) for suffix in suffixes]
            width = max(len(tokens) for tokens in encoded)
            pieces: list[torch.Tensor] = []
            for start in range(0, k, candidate_batch):
                group = encoded[start : start + candidate_batch]
                rows = len(group)
                ids = torch.full((rows, width), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((rows, width), dtype=torch.long, device=device)
                positions = torch.zeros((rows, width), dtype=torch.long, device=device)
                last = torch.zeros(rows, dtype=torch.long, device=device)
                for row, tokens in enumerate(group):
                    n = len(tokens)
                    ids[row, :n] = torch.tensor(tokens, device=device)
                    mask[row, :n] = 1
                    positions[row, :n] = torch.arange(n, device=device)
                    last[row] = n - 1
                output = backbone(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    use_cache=False,
                )
                pieces.append(
                    output.last_hidden_state[torch.arange(rows, device=device), last]
                )
            out.append(torch.cat(pieces, dim=0))
    return out


def _functional_states(
    backbone: Any,
    tok: Any,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> list[torch.Tensor]:
    """One functional prefix pass, then display-order forked suffix groups."""
    pad_id = _pad_id(tok)
    k = len(item["texts"])
    encoded_orders = [
        encode_ordered_candidate_texts(
            tok, item, order, display_markers=display_markers
        )
        for order in orders
    ]
    head_tokens = encoded_orders[0][0]
    if any(head != head_tokens for head, _ in encoded_orders[1:]):
        raise RuntimeError("shared prefix tokens differ across orders")
    prefix_len = len(head_tokens)
    context = torch.enable_grad() if grad else torch.no_grad()
    out: list[torch.Tensor] = []
    with context:
        cache = functional_hybrid_cache(backbone.config)
        backbone(
            input_ids=torch.tensor([head_tokens], dtype=torch.long, device=device),
            attention_mask=torch.ones((1, prefix_len), dtype=torch.long, device=device),
            position_ids=torch.arange(prefix_len, device=device).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
        )
        for order, (_, suffixes) in zip(orders, encoded_orders):
            # Match the dense arm's per-order padding width exactly.
            width = max(len(tokens) for tokens in suffixes)
            pieces: list[torch.Tensor] = []
            for start in range(0, k, candidate_batch):
                group = [
                    list(suffix) for suffix in suffixes[start : start + candidate_batch]
                ]
                rows = len(group)
                ids = torch.full((rows, width), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros(
                    (rows, prefix_len + width), dtype=torch.long, device=device
                )
                mask[:, :prefix_len] = 1
                positions = torch.zeros((rows, width), dtype=torch.long, device=device)
                last = torch.zeros(rows, dtype=torch.long, device=device)
                for row, tokens in enumerate(group):
                    n = len(tokens)
                    ids[row, :n] = torch.tensor(tokens, device=device)
                    mask[row, prefix_len : prefix_len + n] = 1
                    positions[row, :n] = torch.arange(
                        prefix_len, prefix_len + n, device=device
                    )
                    last[row] = n - 1
                output = backbone(
                    input_ids=ids,
                    attention_mask=mask,
                    position_ids=positions,
                    past_key_values=fork_prefix_cache(cache, rows),
                    use_cache=False,
                )
                pieces.append(
                    output.last_hidden_state[torch.arange(rows, device=device), last]
                )
            out.append(torch.cat(pieces, dim=0))
    return out


def _display_states_many(
    representation: str,
    backbone: Any,
    tok: Any,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> list[torch.Tensor]:
    if representation == "dense_batched":
        return _dense_states(
            backbone,
            tok,
            item,
            orders,
            candidate_batch=candidate_batch,
            device=device,
            grad=grad,
            display_markers=display_markers,
        )
    if representation == "functional_gdn":
        return _functional_states(
            backbone,
            tok,
            item,
            orders,
            candidate_batch=candidate_batch,
            device=device,
            grad=grad,
            display_markers=display_markers,
        )
    raise ValueError(representation)


def states_many(
    representation: str,
    backbone: Any,
    tok: Any,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> list[torch.Tensor]:
    """Return candidate states in natural order for existing callers."""
    display_states = _display_states_many(
        representation,
        backbone,
        tok,
        item,
        orders,
        candidate_batch=candidate_batch,
        device=device,
        grad=grad,
        display_markers=display_markers,
    )
    return [
        _unpermute(candidate_states, order)
        for candidate_states, order in zip(display_states, orders)
    ]


def _scores_many(
    representation: str,
    backbone: Any,
    tok: Any,
    head: ScalarHead,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return natural scores and the actual pre-remap display score vectors."""
    states = _display_states_many(
        representation,
        backbone,
        tok,
        item,
        orders,
        candidate_batch=candidate_batch,
        device=device,
        grad=grad,
        display_markers=display_markers,
    )
    natural_scores: list[torch.Tensor] = []
    display_scores: list[torch.Tensor] = []
    for candidate_states, order in zip(states, orders):
        valid = torch.ones(
            (1, candidate_states.shape[0]), dtype=torch.bool, device=device
        )
        display = head(candidate_states.unsqueeze(0).float(), valid)[0].float()
        display_scores.append(display)
        natural_scores.append(_unpermute(display, order))
    return natural_scores, display_scores


def scores_many(
    representation: str,
    backbone: Any,
    tok: Any,
    head: ScalarHead,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    candidate_batch: int,
    device: Any,
    grad: bool,
    display_markers: bool = False,
) -> list[torch.Tensor]:
    """Score orders and remap display slots to natural candidate order."""
    return _scores_many(
        representation,
        backbone,
        tok,
        head,
        item,
        orders,
        candidate_batch=candidate_batch,
        device=device,
        grad=grad,
        display_markers=display_markers,
    )[0]


class PilotModel:
    def __init__(
        self,
        model_id: str,
        device: str,
        args: argparse.Namespace,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.snapshot, self.revision = resolve_model_snapshot(model_id)
        self.backbone, self.tok, self.lm_head = load_qwen35_base_with_head(
            str(self.snapshot), device=device, dtype=dtype, freeze=True
        )
        self.tok.padding_side = "right"
        self.device = torch.device(device)
        self.dtype = dtype
        self.backbone.train()
        torch.manual_seed(args.seed)
        self.n_adapted = lora.inject_lora(
            self.backbone,
            targets=LORA_TARGETS,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            last_n_layers=args.lora_layers,
        )
        torch.manual_seed(args.seed + 1)
        self.head = ScalarHead(int(self.backbone.config.hidden_size)).to(
            device=self.device, dtype=torch.float32
        )
        self.named_trainable = {
            f"backbone.{name}": parameter
            for name, parameter in self.backbone.named_parameters()
            if parameter.requires_grad
        }
        self.named_trainable.update(
            {
                f"head.{name}": parameter
                for name, parameter in self.head.named_parameters()
            }
        )
        if not self.named_trainable:
            raise RuntimeError("no trainable parameters after LoRA injection")
        self.initial_state = self.snapshot_trainable()

    @property
    def trainable(self) -> list[torch.nn.Parameter]:
        return list(self.named_trainable.values())

    def snapshot_trainable(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().clone() for name, p in self.named_trainable.items()}

    def restore_trainable(self, state: dict[str, torch.Tensor]) -> None:
        if set(state) != set(self.named_trainable):
            raise ValueError("trainable state keys changed")
        with torch.no_grad():
            for name, parameter in self.named_trainable.items():
                parameter.copy_(state[name])

    def set_mode(self, train: bool) -> None:
        self.backbone.train(train)
        self.head.train(train)

    def optimizers(
        self, args: argparse.Namespace
    ) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        backbone_params = [
            p
            for name, p in self.named_trainable.items()
            if name.startswith("backbone.")
        ]
        return (
            torch.optim.AdamW(
                self.head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
            ),
            torch.optim.AdamW(
                backbone_params, lr=args.backbone_lr, weight_decay=args.weight_decay
            ),
        )


def make_batch(
    items: Sequence[dict[str, Any]],
    step: int,
    *,
    batch_items: int,
    n_perm: int,
    seed: int,
    q_type: str,
) -> list[tuple[dict[str, Any], list[list[int]]]]:
    batch = []
    for offset in range(batch_items):
        index = (step * batch_items + offset) % len(items)
        item = items[index]
        k = len(item["texts"])
        orders = pb.training_orders(
            k,
            int(item["gold"]),
            slot=(step * batch_items + offset) % k,
            n_perm=n_perm,
            seed=f"{seed}:{q_type}:{index}",
        )
        batch.append((item, orders))
    return batch


def order_diagnostics(
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    score_list: Sequence[torch.Tensor],
    *,
    loss: torch.Tensor,
    ce: torch.Tensor,
    js: torch.Tensor,
    display_score_list: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Record raw display/natural scores and the item's CE/JS diagnostics.

    The candidate-local encoder keeps natural-index markers, so an order is a
    row-order permutation rather than a rewrite of candidate text.  Recording
    both score orientations makes that semantics explicit and lets an
    independent verifier recompute CE and generalized JS without trusting the
    training loss.
    """
    if len(orders) != len(score_list):
        raise ValueError("orders and score vectors have different lengths")
    if len(display_score_list) != len(score_list):
        raise ValueError("display and natural score vectors have different lengths")
    records = []
    order_keys = []
    for index, (order, scores) in enumerate(zip(orders, score_list)):
        if scores.ndim != 1:
            raise ValueError("each order score vector must be one-dimensional")
        k = int(scores.shape[0])
        if sorted(int(candidate) for candidate in order) != list(range(k)):
            raise ValueError("order is not a permutation of the candidates")
        display = display_score_list[index]
        if display.ndim != 1 or display.shape != scores.shape:
            raise ValueError("display and natural score shapes differ")
        remapped = _unpermute(display, order)
        if not torch.allclose(remapped, scores):
            raise RuntimeError("display/natural score remapping mismatch")
        order_keys.append(tuple(int(candidate) for candidate in order))
        records.append(
            {
                "order": [int(candidate) for candidate in order],
                "display_scores": [float(value) for value in display.detach().cpu()],
                "natural_scores": [float(value) for value in scores.detach().cpu()],
            }
        )
    if len(order_keys) > 1 and len(set(order_keys)) != len(order_keys):
        raise ValueError("duplicate order in permutation diagnostics")
    return {
        "id": str(item["id"]),
        "gold": int(item["gold"]),
        "orders": records,
        "loss": float(loss.detach()),
        "ce": float(ce.detach()),
        "js": float(js.detach()),
    }


def batch_loss(
    representation: str,
    model: PilotModel,
    batch: Sequence[tuple[dict[str, Any], Sequence[Sequence[int]]]],
    *,
    candidate_batch: int,
    lam: float,
    grad: bool,
    record_diagnostics: bool = True,
    display_markers: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    total = None
    diagnostics: list[dict[str, Any]] = []
    for item, orders in batch:
        score_list, display_score_list = _scores_many(
            representation,
            model.backbone,
            model.tok,
            model.head,
            item,
            orders,
            candidate_batch=candidate_batch,
            device=model.device,
            grad=grad,
            display_markers=display_markers,
        )
        loss, ce, js = permutation_loss(score_list, int(item["gold"]), lam)
        total = loss if total is None else total + loss
        if record_diagnostics:
            diagnostics.append(
                order_diagnostics(
                    item,
                    orders,
                    score_list,
                    loss=loss,
                    ce=ce,
                    js=js,
                    display_score_list=display_score_list,
                )
            )
    if total is None:
        raise ValueError("empty batch")
    return total / len(batch), diagnostics


@torch.no_grad()
def evaluate(
    representation: str,
    model: PilotModel,
    items: Sequence[dict[str, Any]],
    *,
    candidate_batch: int,
) -> dict[str, Any]:
    model.set_mode(False)
    correct = 0
    nll = 0.0
    rows = []
    for item in items:
        order = list(range(len(item["texts"])))
        scores = scores_many(
            representation,
            model.backbone,
            model.tok,
            model.head,
            item,
            [order],
            candidate_batch=candidate_batch,
            device=model.device,
            grad=False,
        )[0]
        probs = torch.softmax(scores.float(), dim=-1).cpu().tolist()
        gold = int(item["gold"])
        prediction = max(range(len(probs)), key=probs.__getitem__)
        correct += int(prediction == gold)
        nll -= math.log(max(probs[gold], 1e-12))
        rows.append(
            {
                "id": item["id"],
                "gold": gold,
                "K": len(probs),
                "probs": probs,
                "prediction": prediction,
            }
        )
    return {
        "n": len(items),
        "accuracy": correct / max(len(items), 1),
        "mean_gold_nll": nll / max(len(items), 1),
        "per_item": rows,
    }


def gradient_stats(
    first: dict[str, torch.Tensor | None],
    second: dict[str, torch.Tensor | None],
) -> dict[str, Any]:
    dot = norm_first = norm_second = diff = max_abs = 0.0
    elements = 0
    nonfinite = 0
    for name in sorted(first):
        left, right = first[name], second[name]
        if left is None or right is None:
            raise RuntimeError(f"missing gradient for {name}")
        lf = left.detach().float().reshape(-1)
        rf = right.detach().float().reshape(-1)
        if not (torch.isfinite(lf).all() and torch.isfinite(rf).all()):
            nonfinite += 1
            continue
        dot += float(torch.dot(lf, rf))
        norm_first += float(torch.dot(lf, lf))
        norm_second += float(torch.dot(rf, rf))
        delta = lf - rf
        diff += float(torch.dot(delta, delta))
        max_abs = max(max_abs, float(delta.abs().max()))
        elements += int(lf.numel())
    return {
        "tensors": len(first),
        "elements": elements,
        "dot": dot,
        "norm_dense": math.sqrt(norm_first),
        "norm_functional": math.sqrt(norm_second),
        "diff_norm": math.sqrt(diff),
        "cosine": dot / math.sqrt(max(norm_first * norm_second, 1e-30)),
        "relative_l2": math.sqrt(diff) / max(math.sqrt(norm_first), 1e-30),
        "max_abs_diff": max_abs,
        "nonfinite_tensors": nonfinite,
    }


def layer_counts(backbone: Any) -> dict[str, int]:
    kinds = list(backbone.config.layer_types)
    return {
        "linear_attention": kinds.count("linear_attention"),
        "full_attention": kinds.count("full_attention"),
    }


def grad_state_flags(cache: Any) -> dict[str, Any]:
    """State-graph flags for the last linear layer (an adapted block)."""
    linear_layers = [
        (index, layer)
        for index, layer in enumerate(cache.layers)
        if isinstance(getattr(layer, "recurrent_states", None), dict)
    ]
    index, linear = linear_layers[-1]
    recurrent = linear.recurrent_states[0]
    conv = linear.conv_states[0]
    layers_with_recurrent_grad = sum(
        1
        for _, layer in linear_layers
        if layer.recurrent_states[0] is not None
        and layer.recurrent_states[0].grad_fn is not None
    )
    return {
        "layer_index": index,
        "linear_layers": len(linear_layers),
        "layers_with_recurrent_grad": layers_with_recurrent_grad,
        "recurrent_requires_grad": bool(recurrent.requires_grad),
        "recurrent_has_grad_fn": recurrent.grad_fn is not None,
        "conv_requires_grad": bool(conv.requires_grad),
        "conv_has_grad_fn": conv.grad_fn is not None,
    }


def standard_cache_failure(
    model: PilotModel, item: dict[str, Any], candidate_batch: int
) -> dict[str, Any]:
    head_tokens, suffixes = encode_candidate_texts(model.tok, item)
    prefix_len = len(head_tokens)
    width = max(len(tokens) for tokens in suffixes)
    rows = min(candidate_batch, len(suffixes))
    pad_id = _pad_id(model.tok)
    cache = DynamicCache(config=model.backbone.config)
    try:
        with torch.enable_grad():
            model.backbone(
                input_ids=torch.tensor(
                    [head_tokens], dtype=torch.long, device=model.device
                ),
                attention_mask=torch.ones(
                    (1, prefix_len), dtype=torch.long, device=model.device
                ),
                position_ids=torch.arange(prefix_len, device=model.device).unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
            )
            ids = torch.full(
                (rows, width), pad_id, dtype=torch.long, device=model.device
            )
            mask = torch.zeros(
                (rows, prefix_len + width), dtype=torch.long, device=model.device
            )
            mask[:, :prefix_len] = 1
            positions = torch.zeros(
                (rows, width), dtype=torch.long, device=model.device
            )
            last = torch.zeros(rows, dtype=torch.long, device=model.device)
            for row, tokens in enumerate(suffixes[:rows]):
                ids[row, : len(tokens)] = torch.tensor(tokens, device=model.device)
                mask[row, prefix_len : prefix_len + len(tokens)] = 1
                positions[row, : len(tokens)] = torch.arange(
                    prefix_len, prefix_len + len(tokens), device=model.device
                )
                last[row] = len(tokens) - 1
            output = model.backbone(
                input_ids=ids,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=fork_prefix_cache(cache, rows),
                use_cache=False,
            )
            output.last_hidden_state[
                torch.arange(rows, device=model.device), last
            ].float().sum().backward()
        return {"status": "ok_unexpectedly"}
    except Exception as error:  # noqa: BLE001 - the failure is the evidence
        return {"status": "failed", "type": type(error).__name__, "error": str(error)}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def env_info() -> dict[str, Any]:
    import transformers

    def present(name: str) -> bool:
        try:
            __import__(name)
        except Exception:  # noqa: BLE001
            return False
        return True

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "fla": present("fla"),
        "causal_conv1d": present("causal_conv1d"),
    }


def scaling_run(
    model: PilotModel,
    representation: str,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    args: argparse.Namespace,
) -> None:
    """One forward+backward on one item for the scaling cell."""
    model.set_mode(True)
    for parameter in model.trainable:
        parameter.grad = None
    loss, _ = batch_loss(
        representation,
        model,
        [(item, orders)],
        candidate_batch=args.candidate_batch,
        lam=args.lam,
        grad=True,
        record_diagnostics=False,
    )
    loss.backward()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-plan", type=Path, required=True)
    parser.add_argument("--selection-plan", type=Path, required=True)
    parser.add_argument("--eval-plan", type=Path, required=True)
    parser.add_argument("--train-sha256", default=R5_PLAN_PINS["train"]["sha256"])
    parser.add_argument(
        "--selection-sha256", default=R5_PLAN_PINS["model_selection"]["sha256"]
    )
    parser.add_argument("--eval-sha256", default=R5_PLAN_PINS["eval"]["sha256"])
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-type", type=int, default=24)
    parser.add_argument("--selection-per-type", type=int, default=16)
    parser.add_argument("--eval-per-type", type=int, default=16)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-items", type=int, default=2)
    parser.add_argument("--n-perm", type=int, default=2)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-layers", type=int, default=4)
    parser.add_argument("--ks", default="2,4,8,32")
    parser.add_argument("--scaling-reps", type=int, default=2)
    parser.add_argument("--no-fp32-parity", action="store_true")
    parser.add_argument("--out-private", type=Path, required=True)
    parser.add_argument("--out-public", type=Path, required=True)
    args = parser.parse_args()

    plans = {
        "train": (args.train_plan, args.train_sha256, args.train_per_type),
        "model_selection": (
            args.selection_plan,
            args.selection_sha256,
            args.selection_per_type,
        ),
        "eval": (args.eval_plan, args.eval_sha256, args.eval_per_type),
    }
    items: dict[str, Sequence[dict[str, Any]]] = {}
    reports: dict[str, dict[str, Any]] = {}
    for role, (path, expected, per_type) in plans.items():
        items[role], reports[role] = load_plan(
            path,
            expected,
            role,
            per_type=per_type,
            subset_seed=args.seed,
            q_types=Q_TYPES,
        )
    disjoint = audit_role_disjoint(items)
    if not disjoint.get("all_disjoint"):
        raise SystemExit("R5 role subsets are not disjoint; refusing to run")

    model = PilotModel(args.model, args.device, args)
    public: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": "exploratory text-only differentiable GDN branch pilot; no claims",
        "order_semantics": ORDER_SEMANTICS,
        "model": {"id": args.model, "revision": model.revision},
        "env": env_info(),
        "data": {
            role: {
                "sha256": report["sha256"],
                "rows_total": report["rows"],
                "selected_rows": report["selected_rows"],
                "subset_seed": args.seed,
            }
            for role, report in reports.items()
        },
        "role_disjointness": {
            "all_disjoint": bool(disjoint["all_disjoint"]),
            "pairs_checked": len(disjoint["pairs"]),
        },
        "config": {
            "steps": args.steps,
            "batch_items": args.batch_items,
            "n_perm": args.n_perm,
            "lam": args.lam,
            "candidate_batch": args.candidate_batch,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "weight_decay": args.weight_decay,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_layers": args.lora_layers,
            "n_lora_modules": model.n_adapted,
            "trainable_tensors": len(model.named_trainable),
            "trainable_parameters": int(sum(p.numel() for p in model.trainable)),
        },
        "cache": {
            "functional_layers": layer_counts(model.backbone),
            "stock_backward": None,
            "functional_state_grad": None,
        },
        "gradient_parity": {},
        "quality": {},
        "scaling": {},
    }
    private: dict[str, Any] = {
        "pid": os.getpid(),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device)
        if str(args.device).startswith("cuda")
        else "cpu",
        "paths": {role: str(path.resolve()) for role, (path, _, _) in plans.items()},
        "argv": sys.argv,
        "scaling_peak_allocated_gib": {},
    }

    by_type = {
        role: {
            q_type: [x for x in items[role] if x["q_type"] == q_type]
            for q_type in Q_TYPES
        }
        for role in items
    }
    first_choice = by_type["train"]["choice"][0]

    public["cache"]["stock_backward"] = standard_cache_failure(
        model, first_choice, args.candidate_batch
    )
    model.set_mode(True)
    cache = functional_hybrid_cache(model.backbone.config)
    head_tokens, _ = encode_candidate_texts(model.tok, first_choice)
    with torch.enable_grad():
        model.backbone(
            input_ids=torch.tensor([head_tokens], device=model.device),
            attention_mask=torch.ones(
                (1, len(head_tokens)), dtype=torch.long, device=model.device
            ),
            position_ids=torch.arange(len(head_tokens), device=model.device).unsqueeze(
                0
            ),
            past_key_values=cache,
            use_cache=True,
        )
        public["cache"]["functional_state_grad"] = grad_state_flags(cache)
    del cache

    def parity_cells(source: PilotModel) -> dict[str, Any]:
        cells: dict[str, Any] = {}
        for q_type in Q_TYPES:
            batch = make_batch(
                by_type["train"][q_type],
                0,
                batch_items=args.batch_items,
                n_perm=args.n_perm,
                seed=args.seed,
                q_type=q_type,
            )
            grads: dict[str, dict[str, torch.Tensor | None]] = {}
            losses: dict[str, float] = {}
            stats: dict[str, Any] = {}
            for representation in ("dense_batched", "functional_gdn"):
                source.restore_trainable(source.initial_state)
                source.set_mode(True)
                for parameter in source.trainable:
                    parameter.grad = None
                loss, diagnostics = batch_loss(
                    representation,
                    source,
                    batch,
                    candidate_batch=args.candidate_batch,
                    lam=args.lam,
                    grad=True,
                )
                loss.backward()
                grads[representation] = {
                    name: (p.grad.clone() if p.grad is not None else None)
                    for name, p in source.named_trainable.items()
                }
                losses[representation] = float(loss.detach())
                stats[representation] = {
                    "loss": losses[representation],
                    "ce": [entry["ce"] for entry in diagnostics],
                    "js": [entry["js"] for entry in diagnostics],
                    "order_diagnostics": diagnostics,
                }
            gdn_names = {
                name for name in grads["dense_batched"] if "linear_attn" in name
            }
            head_names = {
                name for name in grads["dense_batched"] if name.startswith("head.")
            }
            stats["all"] = gradient_stats(
                grads["dense_batched"], grads["functional_gdn"]
            )
            stats["gdn_only"] = gradient_stats(
                {name: grads["dense_batched"][name] for name in gdn_names},
                {name: grads["functional_gdn"][name] for name in gdn_names},
            )
            stats["head"] = gradient_stats(
                {name: grads["dense_batched"][name] for name in head_names},
                {name: grads["functional_gdn"][name] for name in head_names},
            )
            stats["loss_abs_diff"] = abs(
                losses["dense_batched"] - losses["functional_gdn"]
            )
            stats["gdn_grad_nonzero"] = stats["gdn_only"]["norm_dense"] > 0
            cells[q_type] = stats
        return cells

    public["gradient_parity"] = parity_cells(model)
    public["gradient_parity_fp32"] = {}
    if not args.no_fp32_parity:
        fp32_model = PilotModel(args.model, args.device, args, dtype=torch.float32)
        public["gradient_parity_fp32"] = parity_cells(fp32_model)
        del fp32_model
        torch.cuda.empty_cache()

    for q_type in Q_TYPES:
        public["quality"][q_type] = {}
        for representation in ("dense_batched", "functional_gdn"):
            model.restore_trainable(model.initial_state)
            head_opt, backbone_opt = model.optimizers(args)
            model.set_mode(True)
            losses = []
            train_diagnostics = []
            for step in range(args.steps):
                batch = make_batch(
                    by_type["train"][q_type],
                    step,
                    batch_items=args.batch_items,
                    n_perm=args.n_perm,
                    seed=args.seed,
                    q_type=q_type,
                )
                head_opt.zero_grad(set_to_none=True)
                backbone_opt.zero_grad(set_to_none=True)
                loss, diagnostics = batch_loss(
                    representation,
                    model,
                    batch,
                    candidate_batch=args.candidate_batch,
                    lam=args.lam,
                    grad=True,
                )
                if not math.isfinite(float(loss.detach())):
                    raise FloatingPointError(
                        f"{q_type}/{representation} non-finite loss"
                    )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.trainable, args.max_grad_norm
                )
                if not math.isfinite(float(norm)):
                    raise FloatingPointError(
                        f"{q_type}/{representation} non-finite grad norm"
                    )
                head_opt.step()
                backbone_opt.step()
                losses.append(float(loss.detach()))
                train_diagnostics.append(diagnostics)
            selection = evaluate(
                representation,
                model,
                by_type["model_selection"][q_type],
                candidate_batch=args.candidate_batch,
            )
            evaluation = evaluate(
                representation,
                model,
                by_type["eval"][q_type],
                candidate_batch=args.candidate_batch,
            )
            public["quality"][q_type][representation] = {
                "train_losses": losses,
                "train_diagnostics": train_diagnostics,
                "selection": {
                    "n": selection["n"],
                    "accuracy": selection["accuracy"],
                    "mean_gold_nll": selection["mean_gold_nll"],
                    "per_item": selection["per_item"],
                },
                "eval": {
                    "n": evaluation["n"],
                    "accuracy": evaluation["accuracy"],
                    "mean_gold_nll": evaluation["mean_gold_nll"],
                    "per_item": evaluation["per_item"],
                },
            }
        dense = public["quality"][q_type]["dense_batched"]
        functional = public["quality"][q_type]["functional_gdn"]
        public["quality"][q_type]["deltas"] = {
            "selection_nll": functional["selection"]["mean_gold_nll"]
            - dense["selection"]["mean_gold_nll"],
            "eval_nll": functional["eval"]["mean_gold_nll"]
            - dense["eval"]["mean_gold_nll"],
            "eval_accuracy": functional["eval"]["accuracy"] - dense["eval"]["accuracy"],
        }

    pool = choice_option_pool(by_type["train"]["choice"])
    model.restore_trainable(model.initial_state)
    model.set_mode(True)
    for k in [int(value) for value in args.ks.split(",")]:
        item = resize_choice_item(
            first_choice, k, pool, random.Random(f"scaling:{args.seed}:{k}"), "random"
        )
        order = [list(range(k))]
        public["scaling"][str(k)] = {}
        private["scaling_peak_allocated_gib"][str(k)] = {}
        for representation in ("dense_batched", "functional_gdn"):
            scaling_run(model, representation, item, order, args)
            samples = []
            for _ in range(args.scaling_reps):
                torch.cuda.synchronize(model.device)
                torch.cuda.reset_peak_memory_stats(model.device)
                started = time.perf_counter()
                scaling_run(model, representation, item, order, args)
                torch.cuda.synchronize(model.device)
                samples.append(
                    {
                        "wall_s": time.perf_counter() - started,
                        "peak_gib": torch.cuda.max_memory_allocated(model.device)
                        / 2**30,
                    }
                )
            best = min(sample["wall_s"] for sample in samples)
            peak = max(sample["peak_gib"] for sample in samples)
            public["scaling"][str(k)][representation] = {
                "K": k,
                "wall_s": best,
                "samples": len(samples),
            }
            private["scaling_peak_allocated_gib"][str(k)][representation] = peak
        dense = public["scaling"][str(k)]["dense_batched"]
        functional = public["scaling"][str(k)]["functional_gdn"]
        public["scaling"][str(k)]["wall_ratio_dense_over_functional"] = (
            dense["wall_s"] / functional["wall_s"]
        )
        public["scaling"][str(k)]["memory_ratio_functional_over_dense"] = (
            private["scaling_peak_allocated_gib"][str(k)]["functional_gdn"]
            / private["scaling_peak_allocated_gib"][str(k)]["dense_batched"]
        )

    args.out_private.parent.mkdir(parents=True, exist_ok=True)
    args.out_public.parent.mkdir(parents=True, exist_ok=True)
    args.out_private.write_text(
        json.dumps({"public": public, "private": private}, indent=2, sort_keys=True)
        + "\n"
    )
    args.out_public.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    print(json.dumps(public["gradient_parity"], indent=2, sort_keys=True))
    print(json.dumps({k: v["deltas"] for k, v in public["quality"].items()}, indent=2))
    print(
        json.dumps(
            {
                k: {r: v[r]["wall_s"] for r in ("dense_batched", "functional_gdn")}
                for k, v in public["scaling"].items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
