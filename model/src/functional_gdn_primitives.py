"""Experimental eager GDN primitives with no dispatcher or global mutation.

These functions do not install an adapter or alter a model. Callers own their
invocation and cache state. Packed sequences and fused kernels are unsupported.
"""

import torch
import torch.nn.functional as F


def causal_conv_step(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor,
                     bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply depthwise causal SiLU convolution and return a new trailing state.

    Args:
        x: New values, shaped [batch, channels, sequence].
        state: Previous input window, shaped [batch, channels, kernel size].
        weight: Depthwise weights, shaped [channels, kernel size].
        bias: Optional per-channel bias.

    Returns:
        Activated outputs for the new values and an independent new state.
    """
    if x.ndim != 3 or state.ndim != 3 or weight.ndim != 2:
        raise ValueError("expected x and state rank 3 and weight rank 2")
    if (x.shape[:2] != state.shape[:2] or weight.shape[0] != x.shape[1]
            or state.shape[-1] != weight.shape[-1] or x.shape[-1] == 0
            or weight.shape[-1] == 0):
        raise ValueError("incompatible convolution shapes")
    full = torch.cat((state, x), dim=-1)
    out = F.conv1d(full, weight.unsqueeze(1), bias, groups=x.shape[1])
    return F.silu(out[..., -x.shape[-1]:]), full[..., -weight.shape[-1]:].clone()


def recurrent_delta_rule(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                         g: torch.Tensor, beta: torch.Tensor,
                         initial_state: torch.Tensor | None = None,
                         *, normalize_qk: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the eager recurrent gated delta rule without modifying inputs.

    Args:
        query: Query tensor [batch, sequence, heads, key dimension].
        key: Key tensor with the same shape as query.
        value: Value tensor [batch, sequence, heads, value dimension].
        g: Log decay [batch, sequence, heads].
        beta: Update coefficient with the same shape as g.
        initial_state: Optional [batch, heads, key dimension, value dimension].
        normalize_qk: Apply the reference L2 normalization in float32.

    Returns:
        Output in query dtype and the final float32 recurrent state.
    """
    if query.ndim != 4 or query.shape != key.shape or value.ndim != 4:
        raise ValueError("incompatible query, key, or value shapes")
    batch, length, heads, key_dim = query.shape
    if not length or not key_dim or value.shape[:3] != (batch, length, heads):
        raise ValueError("incompatible or empty sequence shapes")
    if g.shape != (batch, length, heads) or beta.shape != g.shape:
        raise ValueError("incompatible gate shapes")
    state_shape = (batch, heads, key_dim, value.shape[-1])
    if initial_state is not None and initial_state.shape != state_shape:
        raise ValueError("incompatible initial state shape")
    q, k, v = (t.transpose(1, 2).float() for t in (query, key, value))
    decay, updates = (t.transpose(1, 2).float() for t in (g, beta))
    if normalize_qk:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (key_dim ** -0.5)
    state = (torch.zeros(state_shape, device=value.device, dtype=torch.float32)
             if initial_state is None else initial_state.float())
    outputs = []
    for i in range(length):
        state = state * decay[:, :, i].exp()[..., None, None]
        kt = k[:, :, i]
        delta = (v[:, :, i] - (state * kt.unsqueeze(-1)).sum(dim=-2))
        delta = delta * updates[:, :, i].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q[:, :, i].unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outputs, dim=2).transpose(1, 2).contiguous().to(query.dtype), state
