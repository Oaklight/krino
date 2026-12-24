"""Differentiable branching through a functional Qwen3.5 GDN cache.

A tiny random Qwen3.5 text model runs on CPU in float32.  The functional
cache must reproduce the dense batched control's loss and gradients through a
forked prefix, while the stock cache must still fail backward with its
in-place recurrent-state update.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
qwen35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from transformers.cache_utils import DynamicCache  # noqa: E402

from model.src.functional_hybrid_cache import (  # noqa: E402
    FunctionalLinearAttentionLayer,
    functional_hybrid_cache,
)
from model.src.hybrid_cache import fork_prefix_cache  # noqa: E402

VOCAB = 128
PREFIX_LEN = 24
SUFFIX_LEN = 8
ROWS = 3
TOL = 2e-4


class _Ids:
    def __init__(self, input_ids):
        self.input_ids = input_ids


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=True, return_tensors=None):
        ids = [2 + (byte % (VOCAB - 4)) for byte in str(text).encode()] or [2]
        return _Ids(torch.tensor([ids], dtype=torch.long))


def _tiny_model():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    return qwen35.Qwen3_5ForCausalLM(config).eval()


def _ids(seed: int, length: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(2, VOCAB - 2, (1, length), generator=generator)


def _probe(hidden_size: int) -> torch.nn.Linear:
    torch.manual_seed(1)
    probe = torch.nn.Linear(hidden_size, 1).eval()
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    return probe


def _dense_loss(model, probe, prefix_ids, suffix_ids):
    embed = model.get_input_embeddings()
    full = torch.cat([prefix_ids, suffix_ids], dim=1).repeat(ROWS, 1)
    embeds = embed(full).detach().requires_grad_(True)
    hidden = model(
        inputs_embeds=embeds,
        position_ids=torch.arange(full.shape[1]).unsqueeze(0).repeat(ROWS, 1),
    ).last_hidden_state[:, -1]
    loss = probe(hidden.float()).sum()
    loss.backward()
    return loss, embeds.grad


def _branch_loss(model, probe, prefix_ids, suffix_ids, functional: bool):
    embed = model.get_input_embeddings()
    cache = (
        functional_hybrid_cache(model.config)
        if functional
        else DynamicCache(config=model.config)
    )
    prefix_embeds = embed(prefix_ids).detach().requires_grad_(True)
    prefix_out = model(
        inputs_embeds=prefix_embeds,
        position_ids=torch.arange(prefix_ids.shape[1]).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    assert prefix_out.past_key_values is cache
    suffix = suffix_ids.repeat(ROWS, 1)
    suffix_embeds = embed(suffix).detach().requires_grad_(True)
    mask = torch.ones(
        (ROWS, prefix_ids.shape[1] + suffix_ids.shape[1]), dtype=torch.long
    )
    positions = (
        torch.arange(prefix_ids.shape[1], prefix_ids.shape[1] + suffix_ids.shape[1])
        .unsqueeze(0)
        .repeat(ROWS, 1)
    )
    forked = fork_prefix_cache(cache, ROWS)
    hidden = model(
        inputs_embeds=suffix_embeds,
        attention_mask=mask,
        position_ids=positions,
        past_key_values=forked,
        use_cache=False,
    ).last_hidden_state[:, -1]
    loss = probe(hidden.float()).sum()
    loss.backward()
    return loss, prefix_embeds.grad, suffix_embeds.grad


def test_functional_cache_layer_layout():
    model = _tiny_model().model
    cache = functional_hybrid_cache(model.config)
    assert len(cache.layers) == 4
    assert isinstance(cache.layers[0], FunctionalLinearAttentionLayer)
    assert type(cache.layers[3]).__name__ == "DynamicLayer"


def test_functional_branch_matches_dense_batched_loss_and_gradients():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(10, PREFIX_LEN)
    suffix_ids = _ids(11, SUFFIX_LEN)
    dense_loss, dense_grad = _dense_loss(model, probe, prefix_ids, suffix_ids)
    branch_loss, prefix_grad, suffix_grad = _branch_loss(
        model, probe, prefix_ids, suffix_ids, functional=True
    )
    assert float(branch_loss.detach()) == pytest.approx(
        float(dense_loss.detach()), abs=TOL
    )
    assert prefix_grad is not None and torch.isfinite(prefix_grad).all()
    # The branch encodes the prefix once, the dense control once per row.
    dense_prefix = dense_grad[:, :PREFIX_LEN].sum(dim=0, keepdim=True)
    assert torch.allclose(prefix_grad, dense_prefix, atol=TOL, rtol=TOL)
    dense_suffix = dense_grad[:, PREFIX_LEN:]
    assert torch.allclose(suffix_grad, dense_suffix, atol=TOL, rtol=TOL)


def test_standard_cache_still_fails_backward():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(20, PREFIX_LEN)
    suffix_ids = _ids(21, SUFFIX_LEN)
    with pytest.raises(RuntimeError, match="inplace operation"):
        _branch_loss(model, probe, prefix_ids, suffix_ids, functional=False)


def test_functional_branch_gives_gdn_parameter_gradients():
    model = _tiny_model().model
    parameter = model.layers[0].linear_attn.out_proj.weight
    parameter.requires_grad_(True)
    prefix_ids = _ids(30, PREFIX_LEN)
    suffix_ids = _ids(31, SUFFIX_LEN)
    embed = model.get_input_embeddings()
    cache = functional_hybrid_cache(model.config)
    with torch.enable_grad():
        prefix_out = model(
            inputs_embeds=embed(prefix_ids),
            position_ids=torch.arange(PREFIX_LEN).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
        )
        forked = fork_prefix_cache(prefix_out.past_key_values, 1)
        hidden = model(
            inputs_embeds=embed(suffix_ids),
            attention_mask=torch.ones((1, PREFIX_LEN + SUFFIX_LEN), dtype=torch.long),
            position_ids=torch.arange(PREFIX_LEN, PREFIX_LEN + SUFFIX_LEN).unsqueeze(0),
            past_key_values=forked,
            use_cache=False,
        ).last_hidden_state[:, -1]
        hidden.float().sum().backward()
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()
    assert parameter.grad.abs().max() > 0
    parameter.requires_grad_(False)


# --- review follow-ups: row isolation, fork reuse, short prefix, continuation ---


def _embed(model, ids):
    return model.get_input_embeddings()(ids).detach().requires_grad_(True)


def _dense_rows(model, probe, prefix_ids, suffix_rows):
    """Dense control: every candidate row carries its own full sequence."""
    rows = suffix_rows.shape[0]
    full = torch.cat([prefix_ids.repeat(rows, 1), suffix_rows], dim=1)
    embeds = _embed(model, full)
    positions = torch.arange(full.shape[1]).unsqueeze(0).repeat(rows, 1)
    hidden = model(inputs_embeds=embeds, position_ids=positions).last_hidden_state[
        :, -1
    ]
    loss = probe(hidden.float()).sum()
    loss.backward()
    return float(loss.detach()), embeds.grad, rows


def _branch_rows(model, probe, prefix_ids, suffix_rows, functional=True):
    """One cached prefix pass, then one forked suffix pass for all rows."""
    rows = suffix_rows.shape[0]
    cache = (
        functional_hybrid_cache(model.config)
        if functional
        else DynamicCache(config=model.config)
    )
    prefix_embeds = _embed(model, prefix_ids)
    model(
        inputs_embeds=prefix_embeds,
        position_ids=torch.arange(prefix_ids.shape[1]).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    suffix_embeds = _embed(model, suffix_rows)
    forked = fork_prefix_cache(cache, rows)
    total = prefix_ids.shape[1] + suffix_rows.shape[1]
    hidden = model(
        inputs_embeds=suffix_embeds,
        attention_mask=torch.ones((rows, total), dtype=torch.long),
        position_ids=(
            torch.arange(prefix_ids.shape[1], total).unsqueeze(0).repeat(rows, 1)
        ),
        past_key_values=forked,
        use_cache=False,
    ).last_hidden_state[:, -1]
    loss = probe(hidden.float()).sum()
    loss.backward()
    return float(loss.detach()), prefix_embeds.grad, suffix_embeds.grad, rows


def test_functional_branch_matches_dense_with_distinct_suffix_rows():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(40, PREFIX_LEN)
    suffix_rows = torch.cat(
        [_ids(41, SUFFIX_LEN), _ids(42, SUFFIX_LEN), _ids(43, SUFFIX_LEN)]
    )
    dense_loss, dense_grad, rows = _dense_rows(model, probe, prefix_ids, suffix_rows)
    branch_loss, prefix_grad, suffix_grad, branch_rows = _branch_rows(
        model, probe, prefix_ids, suffix_rows
    )
    assert rows == branch_rows == ROWS
    assert branch_loss == pytest.approx(dense_loss, abs=TOL)
    assert prefix_grad is not None and torch.isfinite(prefix_grad).all()
    dense_prefix = dense_grad[:, :PREFIX_LEN].sum(dim=0, keepdim=True)
    assert torch.allclose(prefix_grad, dense_prefix, atol=TOL, rtol=TOL)
    assert torch.allclose(suffix_grad, dense_grad[:, PREFIX_LEN:], atol=TOL, rtol=TOL)


def test_two_forks_from_one_prefix_stay_independent():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(50, PREFIX_LEN)
    suffix_a = _ids(51, SUFFIX_LEN)
    suffix_b = _ids(52, SUFFIX_LEN)
    cache = functional_hybrid_cache(model.config)
    prefix_embeds = _embed(model, prefix_ids)
    model(
        inputs_embeds=prefix_embeds,
        position_ids=torch.arange(PREFIX_LEN).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    before = []
    for layer in cache.layers:
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if isinstance(states, dict):
                before.extend((name, i, t.detach().clone()) for i, t in states.items())
        keys = getattr(layer, "keys", None)
        if torch.is_tensor(keys) and keys.numel():
            before.append(("keys", 0, keys.detach().clone()))
            before.append(("values", 0, layer.values.detach().clone()))

    losses = []
    for suffix in (suffix_a, suffix_b):
        forked = fork_prefix_cache(cache, 1)
        suffix_embeds = _embed(model, suffix)
        total = PREFIX_LEN + suffix.shape[1]
        hidden = model(
            inputs_embeds=suffix_embeds,
            attention_mask=torch.ones((1, total), dtype=torch.long),
            position_ids=torch.arange(PREFIX_LEN, total).unsqueeze(0),
            past_key_values=forked,
            use_cache=False,
        ).last_hidden_state[:, -1]
        loss = probe(hidden.float()).sum()
        loss.backward(retain_graph=True)
        losses.append((loss, suffix_embeds.grad))
    after = []
    for layer in cache.layers:
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if isinstance(states, dict):
                after.extend((name, i, t.detach().clone()) for i, t in states.items())
        keys = getattr(layer, "keys", None)
        if torch.is_tensor(keys) and keys.numel():
            after.append(("keys", 0, keys.detach().clone()))
            after.append(("values", 0, layer.values.detach().clone()))
    assert [(n, i) for n, i, _ in before] == [(n, i) for n, i, _ in after]
    for (name, index, old), (_, _, new) in zip(before, after):
        assert torch.equal(old, new), f"prefix {name}[{index}] changed across forks"

    dense_total_prefix = None
    for suffix, (branch_loss, suffix_grad) in zip((suffix_a, suffix_b), losses):
        suffix_rows = suffix
        dense_loss, dense_grad, _ = _dense_rows(model, probe, prefix_ids, suffix_rows)
        assert float(branch_loss.detach()) == pytest.approx(dense_loss, abs=TOL)
        assert torch.allclose(
            suffix_grad, dense_grad[:, PREFIX_LEN:], atol=TOL, rtol=TOL
        )
        dense_prefix = dense_grad[:, :PREFIX_LEN].sum(dim=0, keepdim=True)
        dense_total_prefix = (
            dense_prefix
            if dense_total_prefix is None
            else dense_total_prefix + dense_prefix
        )
    assert prefix_embeds.grad is not None
    assert torch.allclose(prefix_embeds.grad, dense_total_prefix, atol=TOL, rtol=TOL)


def test_short_prefix_below_conv_kernel():
    assert PREFIX_LEN >= 4, "fixture assumption"
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(60, 2)
    suffix_ids = _ids(61, 4)
    dense_loss, dense_grad, _ = _dense_rows(model, probe, prefix_ids, suffix_ids)
    branch_loss, prefix_grad, suffix_grad, _ = _branch_rows(
        model, probe, prefix_ids, suffix_ids
    )
    assert branch_loss == pytest.approx(dense_loss, abs=TOL)
    assert torch.allclose(
        prefix_grad, dense_grad[:, :2].sum(dim=0, keepdim=True), atol=TOL, rtol=TOL
    )
    assert torch.allclose(suffix_grad, dense_grad[:, 2:], atol=TOL, rtol=TOL)


def test_one_token_suffix():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(70, PREFIX_LEN)
    suffix_ids = _ids(71, 1)
    dense_loss, dense_grad, _ = _dense_rows(model, probe, prefix_ids, suffix_ids)
    branch_loss, prefix_grad, suffix_grad, _ = _branch_rows(
        model, probe, prefix_ids, suffix_ids
    )
    assert branch_loss == pytest.approx(dense_loss, abs=TOL)
    assert torch.allclose(
        prefix_grad, dense_grad[:, :PREFIX_LEN].sum(0, keepdim=True), atol=TOL, rtol=TOL
    )
    assert torch.allclose(suffix_grad, dense_grad[:, PREFIX_LEN:], atol=TOL, rtol=TOL)


def test_multi_step_cached_continuation_matches_dense():
    model = _tiny_model().model
    probe = _probe(model.config.hidden_size)
    prefix_ids = _ids(80, PREFIX_LEN)
    chunk_a = _ids(81, 5)
    chunk_b = _ids(82, 3)
    full = torch.cat([prefix_ids, chunk_a, chunk_b], dim=1)
    dense_embeds = _embed(model, full)
    dense_hidden = model(
        inputs_embeds=dense_embeds,
        position_ids=torch.arange(full.shape[1]).unsqueeze(0),
    ).last_hidden_state[:, -1]
    dense_loss = float(probe(dense_hidden.float()).sum().detach())

    cache = functional_hybrid_cache(model.config)
    prefix_embeds = _embed(model, prefix_ids)
    model(
        inputs_embeds=prefix_embeds,
        position_ids=torch.arange(prefix_ids.shape[1]).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    hidden = None
    for chunk, start in (
        (chunk_a, PREFIX_LEN),
        (chunk_b, PREFIX_LEN + chunk_a.shape[1]),
    ):
        chunk_embeds = _embed(model, chunk)
        total = start + chunk.shape[1]
        hidden = model(
            inputs_embeds=chunk_embeds,
            attention_mask=torch.ones((1, total), dtype=torch.long),
            position_ids=torch.arange(start, total).unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state[:, -1]
    branch_loss = float(probe(hidden.float()).sum().detach())
    assert branch_loss == pytest.approx(dense_loss, abs=TOL)


def test_cached_conv_window_does_not_retain_full_prefill_storage():
    model = _tiny_model().model
    cache = functional_hybrid_cache(model.config)
    prefix_embeds = _embed(model, _ids(90, PREFIX_LEN))
    model(
        inputs_embeds=prefix_embeds,
        position_ids=torch.arange(PREFIX_LEN).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
    )
    checked = 0
    for layer in cache.layers:
        if not isinstance(layer, FunctionalLinearAttentionLayer):
            continue
        for state in layer.conv_states.values():
            assert state.shape[-1] == 4
            assert (
                state.untyped_storage().nbytes() == state.numel() * state.element_size()
            )
            checked += 1
        for state in layer.recurrent_states.values():
            assert (
                state.untyped_storage().nbytes() == state.numel() * state.element_size()
            )
            checked += 1
    assert checked > 0


def test_functional_cache_guards_unverified_transformers(monkeypatch):
    import transformers

    assert FunctionalLinearAttentionLayer.is_compileable is False
    monkeypatch.setattr(transformers, "__version__", "5.22.0")
    with pytest.raises(RuntimeError, match="verified against transformers"):
        functional_hybrid_cache(_tiny_model().model.config)
