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


def _two_items(tokenizer):
    first = _item(4)
    first["id"] = "shared-prefix-item-a"
    second = {
        "id": "shared-prefix-item-b",
        "state": "a noticeably longer state text for the second item",
        "instr": "pick exactly one option",
        "texts": [f"second item candidate {index}" for index in range(3)],
        "gold": 2,
        "q_type": "choice",
    }
    encoded = [matched.encode_candidate_texts(tokenizer, item) for item in (first, second)]
    heads = [head for head, _ in encoded]
    suffixes = [suffix for _, suffix in encoded]
    assert len(heads[0]) != len(heads[1])
    return heads, suffixes


def test_batched_shared_prefix_matches_per_item_path(tiny):
    backbone, tokenizer, _, _ = tiny
    heads, suffixes = _two_items(tokenizer)
    orders = [[[0, 1, 2, 3], [3, 2, 1, 0]], [[2, 0, 1]]]
    batched, resources, _ = matched.shared_prefix_batch_order_states(
        backbone,
        heads,
        suffixes,
        orders,
        row_batch=4,
        pad_id=0,
        max_ctx=256,
        device=torch.device("cpu"),
        grad=False,
    )
    for item, (head, item_suffixes, item_orders) in enumerate(zip(heads, suffixes, orders)):
        for order_index, order in enumerate(item_orders):
            expected, _, _ = matched.shared_prefix_order_states(
                backbone,
                head,
                item_suffixes,
                [order],
                candidate_batch=2,
                pad_id=0,
                max_ctx=256,
                device=torch.device("cpu"),
                grad=False,
            )
            assert torch.allclose(batched[item][order_index], expected[0], atol=1e-4, rtol=0)
            assert resources[item][order_index]["tokens"] == (
                (len(head) if order_index == 0 else 0)
                + sum(len(item_suffixes[n]) for n in order)
            )


def test_batched_shared_prefix_row_batch_invariance(tiny):
    backbone, tokenizer, _, _ = tiny
    heads, suffixes = _two_items(tokenizer)
    orders = [[[0, 1, 2, 3], [1, 0, 3, 2]], [[2, 0, 1], [0, 2, 1]]]
    small, _, _ = matched.shared_prefix_batch_order_states(
        backbone, heads, suffixes, orders, row_batch=1,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=False,
    )
    large, _, _ = matched.shared_prefix_batch_order_states(
        backbone, heads, suffixes, orders, row_batch=32,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=False,
    )
    for item in range(2):
        for order_index in range(2):
            assert torch.allclose(small[item][order_index], large[item][order_index], atol=1e-5, rtol=0)


def test_batched_shared_prefix_keeps_items_and_candidates_isolated(tiny):
    backbone, tokenizer, _, _ = tiny
    heads, suffixes = _two_items(tokenizer)
    orders = [[[0, 1, 2, 3]], [[2, 0, 1]]]
    base, _, _ = matched.shared_prefix_batch_order_states(
        backbone, heads, suffixes, orders, row_batch=8,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=False,
    )
    changed = [list(values) for values in suffixes]
    changed[1][0] = tokenizer.encode("an entirely different second candidate")
    other, _, _ = matched.shared_prefix_batch_order_states(
        backbone, heads, changed, orders, row_batch=8,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=False,
    )
    assert torch.allclose(base[0][0], other[0][0], atol=1e-6, rtol=0)
    # In item B's order [2, 0, 1], display slots 0 and 2 are unchanged.
    assert torch.allclose(base[1][0][[0, 2]], other[1][0][[0, 2]], atol=1e-6, rtol=0)
    assert not torch.allclose(base[1][0][1], other[1][0][1], atol=1e-4, rtol=0)


def test_batched_shared_prefix_gradient_matches_per_item_path(tiny):
    backbone, tokenizer, _, _ = tiny
    heads, suffixes = _two_items(tokenizer)
    orders = [[[0, 1, 2, 3], [3, 2, 1, 0]], [[2, 0, 1]]]
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    backbone.zero_grad(set_to_none=True)
    for head, item_suffixes, item_orders in zip(heads, suffixes, orders):
        states, _, _ = matched.shared_prefix_order_states(
            backbone, head, item_suffixes, item_orders,
            candidate_batch=2, pad_id=0, max_ctx=256,
            device=torch.device("cpu"), grad=True,
        )
        sum(value.square().sum() for value in states).backward()
    expected = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in backbone.parameters()
    ]
    backbone.zero_grad(set_to_none=True)
    batched, _, _ = matched.shared_prefix_batch_order_states(
        backbone, heads, suffixes, orders, row_batch=8,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=True,
    )
    (sum(value.square().sum() for item in batched for value in item)).backward()
    for parameter, reference in zip(backbone.parameters(), expected):
        if reference is None:
            assert parameter.grad is None
            continue
        assert parameter.grad is not None
        assert torch.allclose(parameter.grad, reference, atol=2e-4, rtol=1e-4), (
            "batched gradient differs from the per-item path"
        )


def test_batched_dense_matches_per_item_path(tiny):
    backbone, tokenizer, _, _ = tiny
    heads, suffixes = _two_items(tokenizer)
    orders = [[[0, 1, 2, 3], [3, 2, 1, 0]], [[2, 0, 1]]]
    batched, _, _ = matched.dense_batch_order_states(
        backbone, heads, suffixes, orders, row_batch=3,
        pad_id=0, max_ctx=256, device=torch.device("cpu"), grad=False,
    )
    for item, (head, item_suffixes, item_orders) in enumerate(zip(heads, suffixes, orders)):
        for order_index, order in enumerate(item_orders):
            expected, _ = matched.dense_independent_states(
                backbone, head, item_suffixes, order,
                candidate_batch=2, pad_id=0, max_ctx=256,
                device=torch.device("cpu"), grad=False,
            )
            assert torch.allclose(batched[item][order_index], expected, atol=1e-4, rtol=0)



def _bare_model(backbone, tokenizer, representation, execution):
    from model.src.isolated_scalar_head import ScalarHead

    torch.manual_seed(0)
    model = object.__new__(matched.CandidateLocalModel)
    model.backbone = backbone
    model.tok = tokenizer
    model.representation = representation
    model.execution = execution
    model.candidate_batch = 2
    model.row_batch = 4
    model.max_ctx = 256
    model.device = torch.device("cpu")
    model.head = ScalarHead(32)
    return model


@pytest.mark.parametrize(
    "representation",
    [matched.SHARED_PREFIX_REPRESENTATION, matched.DENSE_REPRESENTATION],
)
def test_model_batched_scores_match_item_execution(tiny, representation):
    backbone, tokenizer, _, _ = tiny
    first = _item(4)
    second = {
        "id": "shared-prefix-item-b",
        "state": "a longer second state",
        "instr": "choose",
        "texts": ["alpha", "beta", "gamma"],
        "gold": 2,
        "q_type": "choice",
    }
    entries = [
        (first, [[0, 1, 2, 3], [3, 2, 1, 0]]),
        (second, [[2, 0, 1], [0, 2, 1]]),
    ]
    torch.manual_seed(0)
    head_state = None
    outputs = {}
    for execution in ("item", "batched"):
        model = _bare_model(backbone, tokenizer, representation, execution)
        if head_state is None:
            head_state = {k: v.clone() for k, v in model.head.state_dict().items()}
        else:
            model.head.load_state_dict(head_state)
        outputs[execution] = model.scores_batch_many(entries, grad=False)
    for (item_scores, item_resources), (batch_scores, batch_resources) in zip(
        outputs["item"], outputs["batched"]
    ):
        for left, right in zip(item_scores, batch_scores):
            assert torch.allclose(left, right, atol=1e-4, rtol=0)
        assert [entry["tokens"] for entry in item_resources] == [
            entry["tokens"] for entry in batch_resources
        ]
