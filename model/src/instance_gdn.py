"""Opt-in, instance-local eager Qwen3.5 GDN forward.

Experimental only. This does not patch transformers or select itself for models.
"""
from types import MethodType

import torch
import torch.nn.functional as F

from model.src.functional_gdn_primitives import causal_conv_step, recurrent_delta_rule
from model.src.functional_hybrid_cache import FunctionalLinearAttentionLayer, _require_supported_transformers


def install_instance_gdn(layer, *, conv=causal_conv_step, delta=recurrent_delta_rule):
    """Bind owned eager operations to one GDN layer, without modifying its class."""
    _require_supported_transformers()
    if layer.activation != "silu":
        raise ValueError("instance GDN supports only SiLU")
    layer._instance_gdn_conv = conv
    layer._instance_gdn_delta = delta
    layer.forward = MethodType(_forward, layer)
    return layer


def _forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    use_cache = kwargs.pop("use_cache", None)
    if use_cache is not None and not isinstance(use_cache, bool):
        raise ValueError("use_cache must be boolean")
    if any(value is not None for value in kwargs.values()):
        raise ValueError("instance GDN does not support extra or packed-sequence arguments")
    if cache_params is not None:
        layer = cache_params.layers[self.layer_idx]
        if not isinstance(layer, FunctionalLinearAttentionLayer) or layer.record_past:
            raise ValueError("instance GDN requires a non-recording functional linear cache")
        conv_state = cache_params.get_conv_state(self.layer_idx, state_idx=0)
        recurrent_state = cache_params.get_recurrent_state(self.layer_idx, state_idx=0)
        if (conv_state is None) != (recurrent_state is None):
            raise ValueError("inconsistent functional cache state")
    else:
        conv_state = recurrent_state = None
    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape != hidden_states.shape[:2]:
            raise ValueError("instance GDN requires a 2D matching attention mask")
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    batch, length, _ = hidden_states.shape
    if length == 0:
        raise ValueError("empty GDN sequence")
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
    raw_mixed = mixed
    z = self.in_proj_z(hidden_states).reshape(batch, length, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)
    if conv_state is None:
        conv_state = mixed.new_zeros(batch, mixed.shape[1], self.conv_kernel_size)
    mixed, new_conv = self._instance_gdn_conv(mixed, conv_state, self.conv1d.weight.squeeze(1), self.conv1d.bias)
    query, key, value = torch.split(mixed.transpose(1, 2), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch, length, -1, self.head_k_dim)
    key = key.reshape(batch, length, -1, self.head_k_dim)
    value = value.reshape(batch, length, -1, self.head_v_dim)
    if self.num_v_heads % self.num_k_heads:
        raise ValueError("incompatible GDN head counts")
    query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    out, new_recurrent = self._instance_gdn_delta(query, key, value, g, b.sigmoid(), recurrent_state)
    if cache_params is not None:
        # The cache owns bookkeeping, while the callable owns the state arithmetic.
        cache_params.update_conv_state(raw_mixed, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
        cache_params.layers[self.layer_idx].conv_states[0] = new_conv
        cache_params.update_recurrent_state(new_recurrent, self.layer_idx)
    out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(out.reshape(batch, length, -1))


def install_model_gdn(model):
    """Opt a native Qwen3.5 text causal LM into instance-local eager GDN.

    The operation validates every target before modifying any layer. Multimodal
    wrappers, custom model subclasses and models without GDN layers are rejected.
    This experimental path does not select itself or change global dispatch.
    """
    _require_supported_transformers()
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM, Qwen3_5GatedDeltaNet,
    )

    if type(model) is not Qwen3_5ForCausalLM:
        raise ValueError("expected native Qwen3.5 text causal LM")
    layers = model.model.layers
    targets = []
    for index, decoder in enumerate(layers):
        if decoder.block_type == "linear_attention":
            layer = decoder.linear_attn
            if type(layer) is not Qwen3_5GatedDeltaNet or layer.layer_idx != index:
                raise ValueError("unsupported GDN layer layout")
            if layer.activation != "silu":
                raise ValueError("instance GDN supports only SiLU")
            targets.append(layer)
        elif decoder.block_type != "full_attention":
            raise ValueError("unsupported decoder layer type")
    if not targets:
        raise ValueError("model has no GDN layers")
    for layer in targets:
        install_instance_gdn(layer)
    return model
