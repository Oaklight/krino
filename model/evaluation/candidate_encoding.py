"""Tokenization contract for candidate-local head and suffix sequences."""

from __future__ import annotations

from typing import Any

from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml

_RENDERER_LAYOUT = ml.layout_marker_local(
    state="",
    instructions="",
    texts=["candidate"],
    ids=lh.stable_ids(1),
    display_to_natural=[0],
)
TEMPLATE_ID = _RENDERER_LAYOUT.arm
TEMPLATE_REVISION = _RENDERER_LAYOUT.template


def encode_candidate_texts(
    tok: Any, item: dict[str, Any]
) -> tuple[list[int], list[list[int]]]:
    """Tokenise the shared head once and every candidate suffix separately.

    The head plus each suffix must tokenise exactly like the concatenation, so
    the cached prefix and the suffix rows describe the same token sequence the
    dense path uses.
    """
    k = len(item["texts"])
    ids = lh.stable_ids(k)
    head_text = ml.head_text(str(item["state"]), str(item["instr"]))
    head_tokens = tok.encode(head_text, add_special_tokens=False)
    suffixes: list[list[int]] = []
    for natural in range(k):
        suffix_text = ml.candidate_text(ids, item["texts"], natural)
        suffix_tokens = tok.encode(suffix_text, add_special_tokens=False)
        joined = tok.encode(head_text + suffix_text, add_special_tokens=False)
        if joined != head_tokens + suffix_tokens:
            raise ValueError(
                f"head/candidate tokenization boundary mismatch for {item.get('id')} "
                f"candidate {natural}"
            )
        if not suffix_tokens:
            raise ValueError(f"candidate {natural} of {item.get('id')} is empty")
        suffixes.append(suffix_tokens)
    return head_tokens, suffixes
