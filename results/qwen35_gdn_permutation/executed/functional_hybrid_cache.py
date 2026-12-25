"""Functional (out-of-place) cache updates for differentiable GDN branching.

Qwen3.5 linear-attention layers keep two states per layer: a convolution
buffer and a recurrent matrix.  The stock ``LinearAttentionLayer`` writes both
in place (``copy_`` into preallocated buffers).  A shared-prefix branch runs
the prefix once, forks the cache to candidate rows and then updates each
forked state.  The forked recurrent state is an autograd input saved by the
delta-rule kernel, so the in-place suffix write invalidates it and backward
raises ``modified by an inplace operation``.

``FunctionalLinearAttentionLayer`` performs the same state arithmetic with
out-of-place assignment.  The model math, state shapes and cache interface are
unchanged; only the update mutation is removed.  Full-attention layers already
concatenate keys and values out of place (``DynamicLayer.update``), so the
factory keeps the stock ``DynamicLayer`` for them.

Use :func:`functional_hybrid_cache` instead of ``DynamicCache(config=...)``
when gradients must flow through a forked prefix cache.  Standard caches
remain the right choice for inference-only paths.
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer

_VERIFIED_TRANSFORMERS = (5, 21)


def _require_supported_transformers() -> None:
    """Fail closed on cache APIs whose linear-attention state semantics differ.

    The functional layer overrides the two update methods of the transformers
    5.21 ``LinearAttentionLayer``.  Newer releases add extra counters or
    list-valued recurrent histories that these overrides do not carry, so an
    unguarded use there would silently drop state.
    """
    import transformers

    match = re.match(r"(\d+)\.(\d+)", str(transformers.__version__))
    version = (int(match.group(1)), int(match.group(2))) if match else None
    if version != _VERIFIED_TRANSFORMERS:
        raise RuntimeError(
            "functional_hybrid_cache is verified against transformers "
            f"{'.'.join(map(str, _VERIFIED_TRANSFORMERS))}.x, found "
            f"{transformers.__version__}; extend the functional layer before use"
        )


class FunctionalLinearAttentionLayer(LinearAttentionLayer):
    """A linear-attention cache layer whose state updates are out of place.

    The arithmetic mirrors ``LinearAttentionLayer``: the first update pads a
    short prefill buffer to the convolution kernel, later updates concatenate
    the previous buffer with the new sequence, and the cached convolution
    state keeps the trailing kernel window.  Every state assignment creates a
    new tensor instead of copying into a static buffer.  The class is eager
    only: static-address/cudagraph compilation assumes in-place buffers.
    """

    is_compileable = False

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        state_idx: int = 0,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Return the full convolution input and store the trailing window."""
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(
                conv_states=conv_states,
                state_idx=state_idx,
                conv_kernel_size=conv_kernel_size,
            )
        kernel_size = self.conv_kernel_size[state_idx]
        if not self.has_previous_state[state_idx]:
            full_conv_states = conv_states
            self.has_previous_state[state_idx] = True
            if not self.record_past and full_conv_states.shape[-1] < kernel_size:
                padding = kernel_size - full_conv_states.shape[-1]
                full_conv_states = F.pad(full_conv_states, (padding, 0), value=0)
        else:
            full_conv_states = torch.cat(
                [self.conv_states[state_idx], conv_states], dim=-1
            )
        if self.record_past:
            self.conv_states[state_idx] = full_conv_states
        else:
            # Clone the window so the cached state does not keep the whole
            # prefill activation storage alive through a slice view.
            self.conv_states[state_idx] = full_conv_states[..., -kernel_size:].clone()
        return full_conv_states

    def update_recurrent_state(
        self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        """Store the recurrent matrix by reassignment, never by in-place copy."""
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(
                recurrent_states=recurrent_states, state_idx=state_idx
            )
        self.recurrent_states[state_idx] = recurrent_states
        return recurrent_states


def functional_hybrid_cache(config: Any) -> Cache:
    """Return an empty cache whose linear-attention layers update functionally.

    Args:
        config: A Qwen3.5 text config (or a wrapper exposing ``text_config``
            and ``layer_types``).

    Returns:
        A ``Cache`` with one layer per entry of ``layer_types``:
        ``FunctionalLinearAttentionLayer`` for ``linear_attention`` and the
        stock ``DynamicLayer`` for ``full_attention``.

    Raises:
        ValueError: If the config has no layer types or names an unsupported
            layer kind.
    """
    _require_supported_transformers()
    get_text = getattr(config, "get_text_config", None)
    text_config = get_text() if callable(get_text) else config
    layer_types = getattr(text_config, "layer_types", None) or getattr(
        config, "layer_types", None
    )
    if not layer_types:
        raise ValueError("config has no layer_types; cannot build a hybrid cache")
    layers: list[Any] = []
    for index, kind in enumerate(layer_types):
        if kind == "linear_attention":
            layers.append(FunctionalLinearAttentionLayer())
        elif kind == "full_attention":
            layers.append(DynamicLayer())
        else:
            raise ValueError(
                f"unsupported layer type {kind!r} at layer {index}; expected "
                "'linear_attention' or 'full_attention'"
            )
    return Cache(layers=layers)
