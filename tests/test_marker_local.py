"""Marker+Tree hybrid audit: candidate-local marker representation and cost.

The hybrid proposal has two separable claims.  This file pins the mechanical
one: candidate-local marker states can be produced by a shared-prefix local
encoding, and the optional set interaction is only end-to-end equivariant
when the states are candidate-local.  It does not assert an accuracy gain.
"""

from __future__ import annotations

import hashlib

import pytest

torch = pytest.importorskip("torch")

from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml
from model.scripts import lmhead_pilot as lp


class _FakeReader:
    """Deterministic states that depend on token, position and visibility."""

    def __init__(self) -> None:
        import types

        import torch

        self.device = torch.device("cpu")
        self.model = types.SimpleNamespace(dtype=torch.float64)
        self.max_ctx = 100000
        self.tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)

    def enc(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i] % 97 + 1 for i in range(1 + len(text) % 3)]

    def hidden(self, ids, attention_mask=None, position_ids=None):
        import torch

        tokens = ids[0].to(torch.float64)
        positions = position_ids[0].to(torch.float64)
        base = torch.stack([tokens, positions, torch.ones_like(tokens)], dim=-1)
        visible = attention_mask[0, 0] == 0
        context = (base.unsqueeze(0) * visible.unsqueeze(-1)).sum(dim=1)
        return torch.cat([base, context], dim=-1).unsqueeze(0)


def _layout(texts, order=None, mask="marker_local"):
    ids = lh.stable_ids(len(texts))
    order = list(range(len(texts))) if order is None else list(order)
    if mask == "marker_local":
        return ml.layout_marker_local("S", "Q", texts, ids, order)
    return lh.layout_list_score("S", "Q", texts, ids, order, mask)


def test_marker_local_is_the_candidate_prefix_of_cand_tree():
    texts = ["alpha", "beta", "gamma"]
    ids = lh.stable_ids(3)
    local = ml.layout_marker_local("S", "Q", texts, ids, [0, 1, 2])
    tree = lh.layout_list_score("S", "Q", texts, ids, [0, 1, 2], "cand_tree")
    expected = "State: S\nQuestion: Q\nCandidates:\n" + "".join(
        f"{ids[i]}. {texts[i]}\n" for i in range(3)
    )
    assert local.text() == expected
    assert tree.text().startswith(expected)
    assert [s.role for s in local.segments] == ["context", "cand", "cand", "cand"]
    assert local.mask == "marker_local"


def test_marker_local_blocks_see_head_and_own_candidate_only():
    lay = _layout(["alpha", "beta", "gamma"])
    roles = [s.role for s in lay.segments]
    sees, start = ml.candidate_attention_spec(roles, [1] * len(roles))
    cands = [i for i, r in enumerate(roles) if r == "cand"]
    head = list(range(cands[0]))
    for cand in cands:
        assert sees[cand] == head + [cand]
    assert start[cands[0]] == start[cands[1]] == start[cands[2]]


def test_candidate_local_positions_reset_and_follow_own_length():
    lay = _layout(["alpha", "beta", "gamma"])
    roles = [s.role for s in lay.segments]
    lens = [5, 3, 7, 4]
    _sees, start = ml.candidate_attention_spec(roles, lens)
    cands = [i for i, r in enumerate(roles) if r == "cand"]
    assert start[cands[0]] == start[cands[1]] == start[cands[2]] == 5
    assert lens[1:] == [3, 7, 4]


@pytest.mark.feature_guard(ml.MARKER_LOCAL_ISOLATION_SWITCH)
def test_marker_local_isolation_guard_is_load_bearing():
    """Disabling isolation makes candidate blocks see earlier candidates."""
    lay = _layout(["alpha", "beta", "gamma"])
    roles = [s.role for s in lay.segments]
    sees, _ = ml.candidate_attention_spec(roles, [1] * len(roles))
    cands = [i for i, r in enumerate(roles) if r == "cand"]
    assert cands[1] not in sees[cands[2]]


def test_marker_local_states_are_candidate_local_and_permutation_aligned():
    torch = pytest.importorskip("torch")
    texts = ["alpha", "beta", "gamma"]
    canonical = _layout(texts)
    permuted = _layout(texts, order=(2, 0, 1))
    base = ml.candidate_states(lp, _FakeReader(), canonical)
    other = ml.candidate_states(lp, _FakeReader(), permuted)
    natural = [None, None, None]
    for slot, cand in enumerate((2, 0, 1)):
        natural[cand] = other[slot]
    assert torch.allclose(base, torch.stack(natural), atol=1e-12)


def test_changing_one_candidate_does_not_move_other_marker_states():
    pytest.importorskip("torch")
    base = ml.candidate_states(lp, _FakeReader(), _layout(["alpha", "beta", "gamma"]))
    changed = ml.candidate_states(
        lp, _FakeReader(), _layout(["alpha", "BETA-CHANGED", "gamma"])
    )
    diff = (base - changed).abs().max(-1).values
    assert float(diff[0]) == 0.0
    assert float(diff[1]) > 0.0
    assert float(diff[2]) == 0.0


def test_marker_local_equals_cand_tree_candidate_state_not_slot_state():
    """The isolated candidate representation already exists in cand_tree.

    P0-C reads the cand_tree *slot* states, which see every candidate, so its
    isolated arm is not the candidate-local marker state.  Reading the
    candidate-end positions instead gives the marker-local state.
    """
    torch = pytest.importorskip("torch")
    texts = ["alpha", "beta", "gamma"]
    reader = _FakeReader()
    local = _layout(texts)
    tree = _layout(texts, mask="cand_tree")
    local_end = ml.candidate_states(lp, reader, local)
    tree_end = ml.candidate_states_from_cand_tree(lp, reader, tree)
    assert torch.allclose(local_end, tree_end, atol=1e-12)
    # The P0-C slot states are not candidate-local: they see all candidates.
    tree_slots = _tree_slot_states(reader, tree)
    assert not torch.allclose(local_end, tree_slots)


def _tree_slot_states(reader, layout):
    from model.evaluation.state_extraction import slot_hidden_states
    from model.scripts import lmhead_pilot as lp

    return slot_hidden_states(lp, reader, layout, layout.mask)


def test_cand_tree_slot_sees_all_candidates_but_local_candidate_does_not():
    """Direct visibility distinction between P0-C and the hybrid state."""
    texts = ["alpha", "beta", "gamma"]
    tree = _layout(texts, mask="cand_tree")
    local = _layout(texts)
    tree_vis = lh.visible_candidates(tree)
    assert all(seen == {0, 1, 2} for seen in tree_vis.values())
    roles = [s.role for s in local.segments]
    sees, _ = ml.candidate_attention_spec(roles, [1] * len(roles))
    for i in ml.candidate_indices(local):
        assert len([j for j in sees[i] if roles[j] == "cand"]) == 1


def test_set_head_is_only_end_to_end_equivariant_with_local_states():
    torch = pytest.importorskip("torch")
    from model.src.set_head import SetHead

    torch.manual_seed(0)
    head = SetHead(6, width=6, layers=1, heads=2, ffn=12).eval()
    reader = _FakeReader()
    texts = ["alpha", "beta", "gamma"]
    order = [2, 0, 1]
    valid = torch.ones(1, 3, dtype=torch.bool)
    local = ml.candidate_states(lp, reader, _layout(texts))
    local_p = ml.candidate_states(lp, reader, _layout(texts, order=order))
    # Map local states to natural order before the head.
    natural_p = torch.empty_like(local_p)
    for slot, cand in enumerate(order):
        natural_p[cand] = local_p[slot]
    with torch.no_grad():
        assert torch.allclose(
            head(local.unsqueeze(0).float(), valid),
            head(natural_p.unsqueeze(0).float(), valid),
            atol=1e-10,
        )
    # Tree slot states are not candidate-local: changing one candidate moves
    # every slot, so the same equivariant head receives a different set.
    tree = _layout(texts, mask="cand_tree")
    tree_changed = _layout(["alpha", "BETA-CHANGED", "gamma"], mask="cand_tree")
    a = _tree_slot_states(reader, tree)
    b = _tree_slot_states(reader, tree_changed)
    assert not torch.allclose(a[0], b[0])
    assert not torch.allclose(a[2], b[2])


def test_shared_prefix_cost_is_linear_in_candidates_for_fixed_prefix():
    small = ml.shared_prefix_cost(200, [30] * 32)
    large = ml.shared_prefix_cost(200, [30] * 256)
    assert large.processed_tokens - small.processed_tokens == 224 * 30
    assert large.attention_pairs > small.attention_pairs
    assert large.forwards == small.forwards == 2
    dense = ml.dense_reference_pairs(200, [30] * 256)
    assert dense > large.attention_pairs * 10
    assert ml.shared_prefix_cost(200, [30]).attention_pairs == (
        200 * 201 // 2 + (230 * 231 // 2 - 200 * 201 // 2)
    )


def test_dense_reference_mask_matches_spec():
    torch = pytest.importorskip("torch")
    lay = _layout(["alpha", "beta", "gamma"])
    from model.scripts import lmhead_pilot as lp

    reader = _FakeReader()
    _ids, spans = lp.tokenize_layout(reader, lay)
    bias, pos = ml.layout_attention(
        lay, spans, dtype=reader.model.dtype, device=reader.device
    )
    sees, start = ml.candidate_attention_spec(
        [s.role for s in lay.segments], [e - b for b, e in spans]
    )
    visible = bias[0, 0] == 0
    for i, (begin, end) in enumerate(spans):
        for j, (ob, oe) in enumerate(spans):
            block = visible[begin:end, ob:oe]
            if i == j:
                width = end - begin
                expected = torch.tril(torch.ones(width, width, dtype=torch.bool))
                assert torch.equal(block, expected), (i, j)
            else:
                assert bool(block.all()) == (j in sees[i]), (i, j)
        assert pos[0, begin].item() == start[i]


def test_layout_rejects_wrong_mask_for_dense_extraction():
    torch = pytest.importorskip("torch")
    lay = _layout(["a", "b"], mask="cand_tree")
    with pytest.raises(ValueError, match="not 'marker_local'"):
        ml.layout_attention(
            lay, [(0, 1)] * len(lay.segments), dtype=torch.float32, device="cpu"
        )


def test_attention_spec_rejects_bad_layout():
    with pytest.raises(ValueError, match="needs candidates"):
        ml.candidate_attention_spec(["context"], [1])
    with pytest.raises(ValueError, match="only head and candidates"):
        ml.candidate_attention_spec(["context", "cand", "slot"], [1, 1, 1])


def test_parity_metrics_reports_exact_and_per_row_errors():
    reference = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    candidate = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
    metrics = ml.parity_metrics(reference, candidate)
    assert not metrics["exact"]
    assert metrics["exact_rows"] == 1
    assert metrics["rows"] == 2
    assert metrics["max_abs"] == 1.0
    assert metrics["per_row_max_abs"] == [0.0, 1.0]


def test_shared_prefix_rejects_invalid_order_and_shape():
    with pytest.raises(ValueError, match="permutation"):
        ml.shared_prefix_candidate_states(
            lp,
            _FakeReader(),
            "S",
            "Q",
            ["a", "b"],
            ["A", "B"],
            display_to_natural=[0, 0],
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        ml.parity_metrics(torch.zeros(2, 3), torch.zeros(3, 3))
    with pytest.raises(ValueError, match="nonempty"):
        ml.parity_metrics(torch.zeros(0, 3), torch.zeros(0, 3))
    with pytest.raises(ValueError, match="dtype mismatch"):
        ml.parity_metrics(torch.zeros(2, 3, dtype=torch.bfloat16), torch.zeros(2, 3))


class _TinyCharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text):
        return [2 + (byte % 61) for byte in text.encode()]


class _TinyReader:
    def __init__(self, model):
        self.model = model
        self.tok = _TinyCharTokenizer()
        self.device = torch.device("cpu")
        self.max_ctx = 4096
        self.is_hybrid = False

    def enc(self, text):
        return self.tok.encode(text)

    def hidden(self, ids, attention_mask=None, position_ids=None):
        return self.model.model(
            input_ids=ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        ).last_hidden_state

    def raw(self, **kwargs):
        return self.model.model(**kwargs)


def _tiny_qwen3_reader():
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=4096,
        rope_theta=10000.0,
    )
    torch.manual_seed(0)
    return _TinyReader(transformers.Qwen3ForCausalLM(config).eval())


def test_tiny_qwen3_shared_prefix_matches_dense_in_display_order():
    reader = _tiny_qwen3_reader()
    texts = ["alpha", "beta-long", "gamma"]
    ids = lh.stable_ids(len(texts))
    order = [2, 0, 1]
    layout = ml.layout_marker_local("S", "Q", texts, ids, order)
    with torch.no_grad():
        dense = ml.candidate_states(lp, reader, layout)
        shared = ml.shared_prefix_candidate_states(
            lp,
            reader,
            "S",
            "Q",
            texts,
            ids,
            chunk=2,
            check_boundary=True,
            display_to_natural=order,
        )
    metrics = ml.parity_metrics(dense, shared)
    assert metrics["max_abs"] < 1e-5, metrics
