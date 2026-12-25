"""Candidate-local marker states and the shared-prefix way to compute them.

The proposed "Marker+Tree hybrid" has two separable claims: a new interaction
mechanism, and a cheaper way to obtain candidate-local states.  This module
implements the second and makes the representation identity explicit.

Layout (the same head and candidate text as ``list_score_cand_tree``)::

    head       State: {state}\nQuestion: {instructions}\nCandidates:\n
    block i    {id_i}. {text_i}\n          read at the last candidate token

Every block sees the head and itself only, and starts at the head length.
The read position is the candidate's last token, i.e. the candidate-end
marker.  There is no judge block and no question slot: those belong to the
P0-C readout, not to this one.

Representation identity (Qwen3-0.6B, fp32, checked on real rows):

* The candidate-end state here equals the candidate-end state of
  ``layout_list_score(..., "cand_tree")`` (max abs diff about 6.5e-5, fp32
  reduction noise).  The existing tree machinery already contains the
  candidate-local representation; P0-C did not read it.
* P0-C reads cand_tree *slot* states.  Every such slot sees head + all
  candidates + judge + itself, so those states are not candidate-local.  They
  differ from candidate-end states by several logits.
* ``marker_causal`` uses the same candidate text but a causal block order and
  a question slot after each candidate; its marker state is not this state.
* The native ``DecisionModel`` marker path uses a different prompt
  (``state + " " + instructions``) and an EOS marker after the candidate.
  It is the same efficient mechanism (shared prefix + candidate rows), not
  the same token layout.

The efficient implementation is one prefix pass plus one batched suffix pass
over ``candidate`` rows.  A dense ``(T, T)`` additive mask over the full
candidate list is a correctness reference only.  The optional set interaction
is the existing :class:`model.src.set_head.SetHead` (note 41); it is
end-to-end equivariant only when its input states are candidate-local.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from model.evaluation import lmhead_readout as lh
from model.src.feature_flags import feature_disabled

MARKER_LOCAL_ARM = "marker_local"
MARKER_LOCAL_TEMPLATE = "plain"
#: Kill switch for the mutation-checked isolation test.
MARKER_LOCAL_ISOLATION_SWITCH = "KRINO_DISABLE_MARKER_LOCAL_ISOLATION"


def head_text(state: str, instructions: str) -> str:
    """The shared head text, identical to the list-score layouts."""
    return f"State: {state}\nQuestion: {instructions}\nCandidates:\n"


def candidate_text(ids: Sequence[str], texts: Sequence[str], natural: int) -> str:
    """One candidate block, identical to the list-score candidate segment."""
    return f"{ids[natural]}. {texts[natural]}\n"


def layout_marker_local(
    state: str,
    instructions: str,
    texts: Sequence[str],
    ids: Sequence[str],
    display_to_natural: Sequence[int],
) -> lh.Layout:
    """Candidate-local marker layout: shared head, then candidate blocks.

    The segment text is the head plus every candidate segment in display
    order.  It is a prefix of ``layout_list_score(..., "cand_tree")`` up to
    the judge block.  The read position is the last token of each candidate
    segment, so a caller must use :func:`candidate_states`, not
    ``Layout.slot_indices()``.
    """
    lh._check_unique(texts)
    segs = [lh.Segment(head_text(state, instructions), "context")]
    for natural in display_to_natural:
        segs.append(lh.Segment(candidate_text(ids, texts, natural), "cand", natural))
    return lh.Layout(
        segs,
        MARKER_LOCAL_ARM,
        MARKER_LOCAL_ARM,
        MARKER_LOCAL_TEMPLATE,
        len(texts),
        list(display_to_natural),
    )


def candidate_attention_spec(
    roles: Sequence[str], seg_lens: Sequence[int]
) -> tuple[list[list[int]], list[int]]:
    """Private candidate visibility and positions for a marker-local layout.

    Segments before the first candidate form the shared head.  Every
    candidate sees the head and itself only, and starts at the head length.

    Raises:
        ValueError: If the layout is not head + candidate segments.
    """
    n = len(roles)
    cands = [i for i, r in enumerate(roles) if r == "cand"]
    if not cands:
        raise ValueError("marker_local layout needs candidates")
    head = list(range(cands[0]))
    if any(roles[i] != "context" for i in head):
        raise ValueError("marker_local head must be context segments")
    if len(cands) + len(head) != n:
        raise ValueError("marker_local layout must contain only head and candidates")
    sees: list[list[int]] = [[] for _ in range(n)]
    start = [0] * n
    pos = 0
    for i in head:
        start[i] = pos
        pos += seg_lens[i]
        sees[i] = [j for j in head if j <= i]
    head_len = pos
    isolated = not feature_disabled(MARKER_LOCAL_ISOLATION_SWITCH)
    for cand in cands:
        start[cand] = head_len
        # With isolation disabled the candidate sees every earlier candidate,
        # which is the causal candidate path the mutation check must reject.
        sees[cand] = head + [cand] if isolated else head + list(range(cand + 1))
    return [sorted(set(s)) for s in sees], start


def candidate_indices(layout: lh.Layout) -> list[int]:
    """Segment indices read for the candidate-end marker states."""
    return [i for i, s in enumerate(layout.segments) if s.role == "cand"]


def layout_attention(
    layout: lh.Layout,
    spans: Sequence[tuple[int, int]],
    *,
    dtype: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Dense additive bias and position ids for a marker-local layout."""
    import torch

    if layout.mask != MARKER_LOCAL_ARM:
        raise ValueError(f"layout mask is {layout.mask!r}, not {MARKER_LOCAL_ARM!r}")
    roles = [segment.role for segment in layout.segments]
    lens = [end - start for start, end in spans]
    sees, start = candidate_attention_spec(roles, lens)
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


def candidate_states(lp: Any, reader: Any, layout: lh.Layout) -> Any:
    """Dense-reference candidate-end states for a marker-local layout.

    Returns:
        ``(K, H)`` states in candidate display order.
    """
    import torch

    ids, spans = lp.tokenize_layout(reader, layout)
    bias, position = layout_attention(
        layout, spans, dtype=reader.model.dtype, device=reader.device
    )
    hidden = reader.hidden(
        torch.tensor([ids], device=reader.device),
        attention_mask=bias,
        position_ids=position,
    )[0]
    return hidden[[spans[i][1] - 1 for i in candidate_indices(layout)]]


def candidate_states_from_cand_tree(lp: Any, reader: Any, layout: lh.Layout) -> Any:
    """Candidate-end states from a ``list_score_cand_tree`` layout.

    This is the representation P0-C did not read.  It uses the same shared
    extractor as P0-C, so a layout/mask mismatch cannot silently change the
    representation.
    """
    import torch

    from model.evaluation.state_extraction import layout_attention as tree_attention

    if layout.mask != "cand_tree":
        raise ValueError(f"expected a cand_tree layout, got {layout.mask!r}")
    ids, spans = lp.tokenize_layout(reader, layout)
    bias, position = tree_attention(
        layout, spans, "cand_tree", dtype=reader.model.dtype, device=reader.device
    )
    hidden = reader.hidden(
        torch.tensor([ids], device=reader.device),
        attention_mask=bias,
        position_ids=position,
    )[0]
    return hidden[[spans[i][1] - 1 for i in candidate_indices(layout)]]


def shared_prefix_candidate_states(
    lp: Any,
    reader: Any,
    state: str,
    instructions: str,
    texts: Sequence[str],
    ids: Sequence[str],
    *,
    chunk: int = 16,
    check_boundary: bool = False,
    suffix_width: int | None = None,
    prefix_bucket: int | None = None,
    display_to_natural: Sequence[int] | None = None,
) -> Any:
    """Candidate-end states through one shared-prefix pass.

    The head is encoded once; every candidate then runs as one row over that
    prefix, with positions starting at the head length.  This is the same
    cache mechanism as ``RawReranker.score_many`` and
    ``DecisionModel._forward_options_batched``.  Full-attention caches are
    repeated and cropped; hybrid (GDN) caches are forked per group.

    Warning:
        This is a latency/throughput path, not an evaluation-parity path.
        On Qwen3-0.6B in bf16 the dense extraction is bit-identical to the
        training cache on all 139 test rows, while this path differs on
        139/139 (max abs diff 1.5) and changes 25 of 556 head predictions.
        Use :func:`candidate_states` for any trained-head evaluation unless
        parity is re-established in the target precision and shape.

    Args:
        display_to_natural: Optional display-order mapping.  When provided,
            suffixes are computed in display order and returned in that same
            order, matching :func:`candidate_states`.  The historical default
            returns natural order and is retained for existing latency callers.

    Returns:
        ``(K, H)`` states in natural order by default, or display order when
        ``display_to_natural`` is provided.
    """
    import torch

    from model.src.hybrid_cache import fork_prefix_cache

    def inner(**kwargs: Any) -> Any:
        if hasattr(reader, "raw"):
            return reader.raw(**kwargs)
        return reader.model.model(**kwargs)

    head = head_text(state, instructions)
    prefix = reader.enc(head)
    order = (
        list(range(len(texts)))
        if display_to_natural is None
        else list(display_to_natural)
    )
    if sorted(order) != list(range(len(texts))):
        raise ValueError("display_to_natural must be a permutation of candidates")
    suffixes = []
    for natural in order:
        suffix = candidate_text(ids, texts, natural)
        if check_boundary and reader.enc(head + suffix) != prefix + reader.enc(suffix):
            raise ValueError(
                "marker-local head/candidate tokenisation boundary is unstable"
            )
        suffixes.append(reader.enc(suffix))
    lh.check_budget(
        len(prefix) + max(len(s) for s in suffixes),
        reader.max_ctx,
        "marker-local shared-prefix prompt",
    )
    prefix_len = len(prefix)
    width = max(len(s) for s in suffixes)
    if suffix_width is not None:
        width = max(width, suffix_width)
    if width >= reader.max_ctx:
        raise ValueError("marker-local suffix does not fit the context window")
    if prefix_bucket is not None:
        prefix_width = max(prefix_len, prefix_bucket)
    else:
        prefix_width = prefix_len
    if prefix_width + width > reader.max_ctx:
        prefix_width = prefix_len
    pad_id = getattr(reader.tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(reader.tok, "eos_token_id", None) or 0
    prefix_ids = torch.full(
        (1, prefix_width), pad_id, dtype=torch.long, device=reader.device
    )
    prefix_ids[0, :prefix_len] = torch.tensor(prefix, device=reader.device)
    prefix_mask = torch.zeros((1, prefix_width), dtype=torch.long, device=reader.device)
    prefix_mask[0, :prefix_len] = 1
    prefix_positions = torch.zeros(
        (1, prefix_width), dtype=torch.long, device=reader.device
    )
    prefix_positions[0, :prefix_len] = torch.arange(prefix_len, device=reader.device)
    prefix_out = inner(
        input_ids=prefix_ids,
        attention_mask=prefix_mask,
        position_ids=prefix_positions,
        use_cache=True,
    )
    cache = prefix_out.past_key_values
    hybrid = bool(getattr(reader, "is_hybrid", False))
    if not hybrid and not hasattr(cache, "batch_repeat_interleave"):
        raise RuntimeError("prefix cache cannot be shared across candidates")
    rows = min(max(1, chunk), len(suffixes))
    if not hybrid and rows > 1:
        cache.batch_repeat_interleave(rows)
    pieces = []
    for start in range(0, len(suffixes), rows):
        group = suffixes[start : start + rows]
        batch = group + [group[-1]] * (rows - len(group))
        ids_tensor = torch.zeros((rows, width), dtype=torch.long, device=reader.device)
        mask = torch.zeros(
            (rows, prefix_width + width), dtype=torch.long, device=reader.device
        )
        mask[:, :prefix_width] = prefix_mask
        positions = torch.zeros((rows, width), dtype=torch.long, device=reader.device)
        last = torch.zeros(rows, dtype=torch.long, device=reader.device)
        for row, suffix in enumerate(batch):
            n = len(suffix)
            ids_tensor[row, :n] = torch.tensor(suffix, device=reader.device)
            mask[row, prefix_width : prefix_width + n] = 1
            positions[row, :n] = torch.arange(
                prefix_len, prefix_len + n, device=reader.device
            )
            last[row] = n - 1
        group_cache = fork_prefix_cache(cache, rows) if hybrid else cache
        out = inner(
            input_ids=ids_tensor,
            attention_mask=mask,
            position_ids=positions,
            past_key_values=group_cache,
            use_cache=True,
        )
        pieces.append(
            out.last_hidden_state[torch.arange(rows, device=reader.device), last]
        )
        if not hybrid:
            try:
                cache.crop(-width)
            except (TypeError, ValueError):
                cache.crop(cache.get_seq_length() - width)
        del group_cache, out
    return torch.cat(pieces, dim=0)[: len(suffixes)]


def parity_metrics(reference: Any, candidate: Any) -> dict[str, Any]:
    """Measure original-dtype equality and float32 error for aligned states.

    Args:
        reference: Dense-reference states in candidate display order.
        candidate: Candidate states in the same order and shape.

    Returns:
        Exact/tolerance measurements.  No tolerance is declared acceptable here.

    Raises:
        ValueError: If state shapes differ or values are not finite.
    """
    import torch

    if reference.shape != candidate.shape:
        raise ValueError(
            f"parity shape mismatch: {reference.shape} != {candidate.shape}"
        )
    if reference.dtype != candidate.dtype:
        raise ValueError(
            f"parity dtype mismatch: {reference.dtype} != {candidate.dtype}"
        )
    if reference.ndim != 2 or reference.shape[0] == 0 or reference.shape[1] == 0:
        raise ValueError("parity expects a nonempty (K, H) state matrix")
    reference_float = reference.float()
    candidate_float = candidate.float()
    if not bool(torch.isfinite(reference_float).all()) or not bool(
        torch.isfinite(candidate_float).all()
    ):
        raise ValueError("parity states must be finite")
    difference = (reference_float - candidate_float).abs()
    per_row = difference.max(dim=-1).values
    equal_rows = (reference == candidate).all(dim=-1)
    return {
        "reference_dtype": str(reference.dtype),
        "candidate_dtype": str(candidate.dtype),
        "exact": bool(torch.equal(reference, candidate)),
        "exact_rows": int(equal_rows.sum()),
        "rows": int(reference.shape[0]),
        "exact_elements": int((reference == candidate).sum()),
        "elements": int(reference.numel()),
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "per_row_max_abs": [float(value) for value in per_row.cpu()],
    }


@dataclass(frozen=True)
class LocalRowCost:
    """Cost accounting for the shared-prefix local encoding of one item."""

    prefix_tokens: int
    candidate_tokens: int
    forwards: int
    processed_tokens: int
    attention_pairs: int

    def as_dict(self) -> dict[str, int]:
        return {
            "prefix_tokens": self.prefix_tokens,
            "candidate_tokens": self.candidate_tokens,
            "forwards": self.forwards,
            "processed_tokens": self.processed_tokens,
            "attention_pairs": self.attention_pairs,
        }


def shared_prefix_cost(
    prefix_tokens: int, candidate_tokens: Sequence[int]
) -> LocalRowCost:
    """Cost of the efficient shared-prefix local path.

    The prefix is encoded once.  Each candidate runs as one row over that
    prefix, so the suffix attention is linear in the candidate count for a
    fixed prefix.  The dense reference materialises the full
    ``(prefix + sum(candidate))^2`` visibility matrix instead.
    """
    prefix_pairs = prefix_tokens * (prefix_tokens + 1) // 2
    row_pairs = sum(
        (prefix_tokens + n) * (prefix_tokens + n + 1) // 2 - prefix_pairs
        for n in candidate_tokens
    )
    return LocalRowCost(
        prefix_tokens=prefix_tokens,
        candidate_tokens=sum(candidate_tokens),
        forwards=2,
        processed_tokens=prefix_tokens + sum(candidate_tokens),
        attention_pairs=prefix_pairs + row_pairs,
    )


def dense_reference_pairs(prefix_tokens: int, candidate_tokens: Sequence[int]) -> int:
    """Attention pairs of one dense candidate-local sequence."""
    total = prefix_tokens + sum(candidate_tokens)
    return total * (total + 1) // 2
