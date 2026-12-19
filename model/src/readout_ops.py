"""Torch kernels shared by every readout: hidden-only reads, tree mask, forward guard.

* **Hidden states only.** ``encode`` runs the bare transformer and ``read_logits``
  applies LM-head rows only at the read positions and only for the wanted token
  ids, so a K = 256 prompt of 7k tokens never builds ``[B, L, vocab]`` logits
  (151k vocabulary: 4 GB in bf16 at L = 13k). ``JointDecisionModel`` v0 does build
  them; large-K paths should not.
* **Tree mask.** ``tree_inputs`` builds the one-forward layout where slots see the
  shared prefix and themselves only. The mask is handed to the backbone as an
  *additive float* mask: SDPA accepts it and eager attention needs it (eager
  *adds* the mask to the scores, so a boolean mask would add 1.0 to allowed
  positions and 0.0 to forbidden ones, i.e. silently mask nothing).
  ``flash_attention_2`` cannot take an arbitrary mask; ``forward_tree`` raises there
  and ``forward_tree_replicated`` is the exact, slower fallback.
* **Forward guard.** ``ForwardGuard`` counts backbone calls and sequences, so "one
  joint forward" is checked rather than asserted. A batch of K pointwise rows is one
  *call* but K *sequences*; the joint check requires one sequence per item.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn


class JointForwardViolation(RuntimeError):
    """A readout declared as one joint forward ran more calls or more sequences."""


def bare_backbone(model: nn.Module) -> nn.Module:
    """The transformer without an LM head (``AutoModel`` itself, or ``.model`` of a causal LM)."""
    return (
        model.base_model
        if hasattr(model, "base_model") and model.base_model is not model
        else model
    )


def encode(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Final hidden states ``[B, L, H]``; no LM head, no ``output_hidden_states``."""
    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    return bare_backbone(model)(**kwargs).last_hidden_state


def head_weight(model: nn.Module) -> torch.Tensor:
    """Output matrix ``[V, H]``; for tied models this is the input embedding."""
    out = model.get_output_embeddings()
    if out is None:
        raise ValueError(
            "model has no output embeddings; pass a causal LM or supply the head explicitly"
        )
    return out.weight


def gather_states(hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``hidden[b, positions[b, j]]`` -> ``[B, J, H]``."""
    idx = positions.unsqueeze(-1).expand(*positions.shape, hidden.shape[-1])
    return torch.gather(hidden, 1, idx)


def read_logits(
    states: torch.Tensor, weight: torch.Tensor, token_ids: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    """fp32 logits of ``token_ids`` for ``states [..., H]``: only those rows of the head are touched."""
    idx = torch.as_tensor(token_ids, device=weight.device, dtype=torch.long)
    return (states.to(weight.dtype) @ weight[idx].T).float()


def yes_no_margin(
    states: torch.Tensor, weight: torch.Tensor, yes_id: int, no_id: int
) -> torch.Tensor:
    z = read_logits(states, weight, [yes_id, no_id])
    return z[..., 0] - z[..., 1]


# --------------------------------------------------------------------------
# Tree mask
# --------------------------------------------------------------------------


@dataclass
class TreeInputs:
    allowed: torch.Tensor  # [T, T] bool, True = may attend
    position_ids: torch.Tensor  # [T]; every slot restarts at prefix_len
    read_positions: list[int]  # last token of each slot
    prefix_len: int

    def attention_bias(self, dtype: torch.dtype) -> torch.Tensor:
        """Additive float mask ``[1, 1, T, T]``: 0 where allowed, dtype-min elsewhere."""
        bias = torch.zeros(self.allowed.shape, dtype=dtype, device=self.allowed.device)
        bias.masked_fill_(~self.allowed, torch.finfo(dtype).min)
        return bias[None, None]


def mask_bytes(total_tokens: int, dtype: torch.dtype) -> int:
    """Memory of the explicit ``[T, T]`` mask. Part of the cost of a tree layout, not of causal ones."""
    return total_tokens * total_tokens * torch.empty((), dtype=dtype).element_size()


def tree_inputs(
    prefix_len: int, slot_widths: Sequence[int], device: torch.device | str = "cpu"
) -> TreeInputs:
    """Mask for ``prefix, slot_1, ..., slot_K``: slots see the prefix and themselves, never each other."""
    total = prefix_len + sum(slot_widths)
    allowed = torch.zeros(total, total, dtype=torch.bool, device=device)
    allowed[:prefix_len, :prefix_len] = torch.tril(
        torch.ones(prefix_len, prefix_len, dtype=torch.bool, device=device)
    )
    pos = list(range(prefix_len))
    reads: list[int] = []
    start = prefix_len
    for width in slot_widths:
        end = start + width
        allowed[start:end, :prefix_len] = True
        allowed[start:end, start:end] = torch.tril(
            torch.ones(width, width, dtype=torch.bool, device=device)
        )
        pos += list(range(prefix_len, prefix_len + width))
        reads.append(end - 1)
        start = end
    return TreeInputs(allowed, torch.tensor(pos, device=device), reads, prefix_len)


def attn_implementation(model: nn.Module) -> str:
    cfg = bare_backbone(model).config
    return str(getattr(cfg, "_attn_implementation", None) or "eager")


def forward_tree(
    model: nn.Module, ids: Sequence[int], prefix_len: int, slot_widths: Sequence[int]
) -> torch.Tensor:
    """One forward under the tree mask; hidden states ``[K, H]`` at each slot's last token.

    Raises:
        NotImplementedError: Under ``flash_attention_2``, which cannot take an arbitrary mask.
            Use ``forward_tree_replicated``.
    """
    impl = attn_implementation(model)
    if impl.startswith("flash_attention"):
        raise NotImplementedError(
            "flash attention cannot apply a tree mask; use forward_tree_replicated"
        )
    if len(ids) != prefix_len + sum(slot_widths):
        raise ValueError("ids length must equal prefix_len + sum(slot_widths)")
    param = next(bare_backbone(model).parameters())
    tree = tree_inputs(prefix_len, slot_widths, param.device)
    tensor = torch.tensor([list(ids)], device=param.device)
    h = encode(model, tensor, tree.attention_bias(param.dtype), tree.position_ids[None])
    return h[0, tree.read_positions]


def forward_tree_replicated(
    model: nn.Module,
    ids: Sequence[int],
    prefix_len: int,
    slot_widths: Sequence[int],
    chunk: int = 16,
) -> torch.Tensor:
    """Exact fallback: K sequences ``prefix + slot_i``, plain causal, right-padded in chunks.

    Same visibility as the tree mask, K times the prefix tokens, no custom mask, works
    under any attention kernel. Also the reference the tree path is tested against.
    """
    param = next(bare_backbone(model).parameters())
    prefix = list(ids[:prefix_len])
    slots, start = [], prefix_len
    for width in slot_widths:
        slots.append(list(ids[start : start + width]))
        start += width
    out = []
    for lo in range(0, len(slots), chunk):
        batch = [prefix + s for s in slots[lo : lo + chunk]]
        width = max(len(s) for s in batch)
        tensor = torch.zeros(len(batch), width, dtype=torch.long, device=param.device)
        mask = torch.zeros(len(batch), width, dtype=torch.long, device=param.device)
        for i, seq in enumerate(batch):
            tensor[i, : len(seq)] = torch.tensor(seq, device=param.device)
            mask[i, : len(seq)] = 1
        h = encode(model, tensor, mask)
        out.append(torch.stack([h[i, len(seq) - 1] for i, seq in enumerate(batch)]))
    return torch.cat(out)


# --------------------------------------------------------------------------
# Forward guard and parity
# --------------------------------------------------------------------------


@dataclass
class ForwardStats:
    calls: int = 0
    sequences: int = 0
    tokens: int = 0
    shapes: list[tuple[int, int]] = field(default_factory=list)


class ForwardGuard:
    """Count calls, sequences and tokens that enter the bare backbone.

    Use as a context manager around a scoring call for ``n_items`` items::

        with ForwardGuard(model) as guard:
            scores = score(...)
        guard.require_joint(n_items=1)
    """

    def __init__(self, model: nn.Module):
        self._module = bare_backbone(model)
        self.stats = ForwardStats()
        self._handle = None

    def _hook(self, _module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise JointForwardViolation(
                "backbone called without input_ids; cannot count sequences"
            )
        self.stats.calls += 1
        self.stats.sequences += int(ids.shape[0])
        self.stats.shapes.append((int(ids.shape[0]), int(ids.shape[1])))
        self.stats.tokens += int(ids.numel())

    def __enter__(self) -> ForwardGuard:
        self._handle = self._module.register_forward_pre_hook(
            self._hook, with_kwargs=True
        )
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def require_joint(self, n_items: int) -> None:
        """One call and one sequence per item; a batch of K pointwise rows fails on ``sequences``."""
        s = self.stats
        if s.calls != 1 or s.sequences != n_items:
            raise JointForwardViolation(
                f"joint readout must be 1 backbone call and {n_items} sequence(s) for {n_items} item(s); "
                f"saw {s.calls} call(s) over {s.sequences} sequence(s) (shapes {s.shapes})"
            )


def parity(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Max absolute difference, relative to the scale of ``a``, and argmax agreement along the last dim."""
    a32, b32 = a.float(), b.float()
    scale = a32.abs().max().clamp_min(1e-12)
    return {
        "max_abs": float((a32 - b32).abs().max()),
        "max_rel": float((a32 - b32).abs().max() / scale),
        "argmax_agree": bool((a32.argmax(-1) == b32.argmax(-1)).all())
        if a32.ndim
        else True,
    }
