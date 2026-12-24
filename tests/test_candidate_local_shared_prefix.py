"""Offline checks for the shared-prefix candidate-local representation.

A tiny CPU Qwen3 model compares the shared-prefix path with the dense matched
control.  These tests check the properties the training path relies on:
candidate isolation, local positions, order invariance, candidate-batch
invariance, gradient flow through the cached prefix, and determinism.  They do
not require bitwise agreement with the dense path in bf16; the comparison here
is fp32, where the two paths compute the same function.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from model.scripts import train_candidate_local_matched as matched  # noqa: E402

VOCAB = 128


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        return [2 + (byte % (VOCAB - 4)) for byte in str(text).encode()]


def _model():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    return Qwen3ForCausalLM(config).eval()


def _item(k=4):
    return {
        "id": "shared-prefix-item",
        "state": "state text",
        "instr": "choose one",
        "texts": [f"candidate {index} text" for index in range(k)],
        "gold": 1,
        "q_type": "choice",
    }


def _args():
    return dict(
        candidate_batch=2,
        pad_id=0,
        max_ctx=256,
        device=torch.device("cpu"),
        grad=False,
    )


@pytest.fixture(scope="module")
def tiny():
    model = _model()
    tokenizer = _CharTokenizer()
    head_tokens, suffixes = matched.encode_candidate_texts(tokenizer, _item())
    return model.model, tokenizer, head_tokens, suffixes


def test_shared_prefix_matches_dense_independent_in_fp32(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    dense, _ = matched.dense_independent_states(
        backbone, head_tokens, suffixes, [0, 1, 2, 3], **_args()
    )
    shared, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    assert torch.allclose(shared[0], dense, atol=1e-4, rtol=0)


def test_candidates_stay_isolated(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    base, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    changed = [list(value) for value in suffixes]
    changed[3] = tokenizer.encode("a completely different candidate")
    other, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, changed, [[0, 1, 2, 3]], **_args()
    )
    assert torch.allclose(base[0][:3], other[0][:3], atol=1e-6, rtol=0)
    assert not torch.allclose(base[0][3], other[0][3], atol=1e-4, rtol=0)


def test_positions_start_after_the_shared_head(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    # A candidate's state must not depend on the length of earlier candidates.
    short, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    longer = [list(value) for value in suffixes]
    longer[0] = longer[0] + tokenizer.encode(" extra words")
    grown, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, longer, [[0, 1, 2, 3]], **_args()
    )
    assert torch.allclose(short[0][1:], grown[0][1:], atol=1e-6, rtol=0)
    dense, _ = matched.dense_independent_states(
        backbone, head_tokens, longer, [0, 1, 2, 3], **_args()
    )
    # An offset of zero instead of the head length would fail this comparison.
    assert torch.allclose(grown[0], dense, atol=1e-4, rtol=0)


def test_order_and_candidate_batch_invariance(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    one, _, _ = matched.shared_prefix_order_states(
        backbone,
        head_tokens,
        suffixes,
        [[0, 1, 2, 3]],
        **{**_args(), "candidate_batch": 1},
    )
    batched, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    assert torch.allclose(one[0], batched[0], atol=1e-5, rtol=0)
    reverse_order = [3, 2, 1, 0]
    reversed_states, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [reverse_order], **_args()
    )
    natural = torch.empty_like(reversed_states[0])
    for slot, index in enumerate(reverse_order):
        natural[index] = reversed_states[0][slot]
    assert torch.allclose(natural, batched[0], atol=1e-5, rtol=0)


def test_one_prefix_cache_serves_several_orders(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    orders = [[0, 1, 2, 3], [3, 2, 1, 0]]
    reused, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, orders, **_args()
    )
    for order, states in zip(orders, reused):
        fresh, _, _ = matched.shared_prefix_order_states(
            backbone, head_tokens, suffixes, [order], **_args()
        )
        assert torch.allclose(states, fresh[0], atol=1e-5, rtol=0)


def test_gradient_flows_through_the_cached_prefix_across_orders(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    backbone.zero_grad(set_to_none=True)
    cache, prefix_len = matched.begin_shared_prefix(
        backbone, head_tokens, device=torch.device("cpu"), grad=True
    )
    rows = min(_args()["candidate_batch"], len(suffixes))
    cache.batch_repeat_interleave(rows)
    # Keep references to the repeated prefix K/V tensors.  Suffix-token
    # embeddings and backbone parameters also receive gradients, so only these
    # cached tensors prove the prefix itself is on the graph.  Crop rebinds the
    # cache attributes, so the references must be taken before the forward.
    retained = [
        (layer.keys, layer.values) for layer in cache.layers
    ]
    for keys, values in retained:
        keys.retain_grad()
        values.retain_grad()
    first, _, _ = matched.shared_prefix_states_from_cache(
        backbone,
        cache,
        suffixes,
        [0, 1, 2, 3],
        prefix_len,
        **{**_args(), "grad": True, "cache_scaled": True},
    )
    second, _, _ = matched.shared_prefix_states_from_cache(
        backbone,
        cache,
        suffixes,
        [3, 2, 1, 0],
        prefix_len,
        **{**_args(), "grad": True, "cache_scaled": True},
    )
    (first.square().sum() + second.square().sum()).backward()
    prefix_grads = [tensor.grad for pair in retained for tensor in pair]
    assert any(
        grad is not None and float(grad.abs().sum()) > 0 for grad in prefix_grads
    ), "no gradient reached the cached prefix"
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
        for parameter in backbone.parameters()
    )


def test_shared_prefix_is_deterministic(tiny):
    backbone, tokenizer, head_tokens, suffixes = tiny
    first, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    second, _, _ = matched.shared_prefix_order_states(
        backbone, head_tokens, suffixes, [[0, 1, 2, 3]], **_args()
    )
    assert torch.equal(first[0], second[0])
