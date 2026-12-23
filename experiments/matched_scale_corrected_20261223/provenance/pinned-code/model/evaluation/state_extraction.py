"""One definition of candidate slot states for list-then-score layouts.

The P0-C factorial compares two state representations: ``tree`` (candidates
are causal in sequence) and ``cand_tree`` (each candidate sees the head and
itself only, with candidate-local positions).  A head trained on one
representation must be evaluated on that same representation, so extraction
and evaluation share this module instead of each rebuilding a mask.

``attention_spec`` is the torch-free semantic definition; this module only
materialises its visibility and position ids as an additive attention bias.
The module imports torch lazily so the layout tests stay torch-free.
"""

from __future__ import annotations

from typing import Any

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb

STATE_MASKS = ("tree", "cand_tree")


def layout_attention(
    layout: lh.Layout,
    spans: list[tuple[int, int]],
    mask: str,
    *,
    dtype: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Additive attention bias and position ids for one tokenised layout.

    Args:
        layout: The list-then-score layout the states are read from.
        spans: ``(start, end)`` token span per segment, from
            :func:`lmhead_pilot.tokenize_layout`.
        mask: ``"tree"`` or ``"cand_tree"``; must equal ``layout.mask``.
        dtype: Torch dtype of the additive bias.
        device: Torch device.

    Returns:
        ``(bias, position)`` where ``bias`` is ``(1, 1, T, T)`` and
        ``position`` is ``(1, T)``, both ready for the backbone call.

    Raises:
        ValueError: If ``mask`` is unknown or disagrees with the layout.
    """
    import torch

    if mask not in STATE_MASKS:
        raise ValueError(f"mask must be one of {STATE_MASKS}, got {mask!r}")
    if layout.mask != mask:
        raise ValueError(
            f"layout was built with mask {layout.mask!r}, not {mask!r}; "
            "refusing to read a different representation"
        )
    roles = [segment.role for segment in layout.segments]
    lens = [end - start for start, end in spans]
    sees, start = pb.attention_spec(roles, lens, mask)
    total = spans[-1][1] if spans else 0
    visible = torch.zeros(total, total, dtype=torch.bool, device=device)
    pos = [0] * total
    for i, (begin, end) in enumerate(spans):
        width = end - begin
        pos[begin:end] = range(start[i], start[i] + width)
        visible[begin:end, begin:end] = torch.tril(
            torch.ones(width, width, dtype=torch.bool, device=device)
        )
        for j in sees[i]:
            if j != i:
                other_begin, other_end = spans[j]
                visible[begin:end, other_begin:other_end] = True
    bias = torch.zeros(total, total, dtype=dtype, device=device)
    bias.masked_fill_(~visible, torch.finfo(dtype).min)
    return bias[None, None], torch.tensor([pos], device=device)


def slot_hidden_states(
    lp: Any,
    reader: Any,
    layout: lh.Layout,
    mask: str,
    *,
    grad: bool = False,
) -> Any:
    """Hidden state at the last token of every slot of ``layout``.

    Args:
        lp: The ``lmhead_pilot`` module (for ``tokenize_layout``).
        reader: Object with ``enc``, ``max_ctx``, ``device``, ``model`` and
            ``hidden``; the real reader is ``lmhead_pilot.Reader``.
        layout: List-then-score layout built with ``mask``.
        mask: ``"tree"`` or ``"cand_tree"``.
        grad: Run with autograd for training; otherwise use the reader's
            inference path.

    Returns:
        ``(K, H)`` tensor in slot order.
    """
    import torch

    ids, spans = lp.tokenize_layout(reader, layout)
    dtype = reader.model.dtype
    bias, position = layout_attention(
        layout, spans, mask, dtype=dtype, device=reader.device
    )
    tensor = torch.tensor([ids], device=reader.device)
    if grad:
        hidden = reader.model.model(
            input_ids=tensor, attention_mask=bias, position_ids=position
        ).last_hidden_state[0]
    else:
        hidden = reader.hidden(
            tensor, attention_mask=bias, position_ids=position
        )[0]
    return hidden[[spans[i][1] - 1 for i in layout.slot_indices()]]
