"""P0-C unit tests: equivariance, masks, padding, variable K/length, fp32/bf16 ties."""
import math, random
import pytest

torch = pytest.importorskip("torch")

from model.src.set_head import SetHead
from model.src.isolated_scalar_head import ScalarHead
from model.evaluation.position_bias import attention_spec

def test_attention_spec_cand_tree_equivariance():
    # Candidates isolated: same start pos regardless of order, sees only head+self
    roles = ["context","cand","cand","cand","slot","slot","slot"]
    lens = [10,5,7,6,1,1,1]
    sees, start = attention_spec(roles, lens, "cand_tree")
    # All cands start at head_len
    assert start[1]==start[2]==start[3]==10
    for i in [1,2,3]:
        assert sees[i]==[0,i]
    # Permuting cand order shouldn't change set of cand starts/sees (multiset)
    roles2 = ["context","cand","cand","cand","slot","slot","slot"]
    lens2 = [10,6,5,7,1,1,1]
    sees2, start2 = attention_spec(roles2, lens2, "cand_tree")
    assert start2[1]==start2[2]==start2[3]==10

def test_tree_vs_cand_tree_differ():
    roles = ["context","cand","cand","slot","slot"]
    lens = [5,4,6,1,1]
    _, start_tree = attention_spec(roles, lens, "tree")
    _, start_cand = attention_spec(roles, lens, "cand_tree")
    assert start_tree[2] != start_cand[2]

def _fake_states(B,K,H, seed=0):
    g=torch.Generator(); g.manual_seed(seed)
    return torch.randn(B,K,H, generator=g)

def test_set_head_permutation_equivariant_fp32():
    H=32
    head=SetHead(H, width=16, layers=1, heads=2, ffn=32)
    head.eval()
    states=_fake_states(2,5,H)
    valid=torch.ones(2,5,dtype=torch.bool)
    perm=torch.tensor([2,0,4,1,3])
    with torch.no_grad():
        logits=head(states, valid)
        logits_p=head(states[:,perm], valid[:,perm])
        # permuting input permutes logits
        assert torch.allclose(logits[:,perm], logits_p, atol=1e-5)

def test_scalar_head_permutation_equivariant():
    H=16
    head=ScalarHead(H); head.eval()
    states=_fake_states(1,4,H)
    valid=torch.ones(1,4,dtype=torch.bool)
    perm=torch.tensor([3,1,0,2])
    with torch.no_grad():
        l=head(states, valid)
        lp=head(states[:,perm], valid[:,perm])
        assert torch.allclose(l[:,perm], lp, atol=1e-6)

def test_padding_masked_inf():
    H=16
    for Head in [lambda: SetHead(H,width=16,layers=1,heads=2,ffn=32), lambda: ScalarHead(H)]:
        h=Head(); h.eval()
        states=_fake_states(1,4,H)
        valid=torch.tensor([[True,True,False,False]])
        with torch.no_grad():
            logits=h(states, valid)
            assert logits[0,2]==float("-inf") and logits[0,3]==float("-inf")
            # valid logits not inf
            assert torch.isfinite(logits[0,0]) and torch.isfinite(logits[0,1])

def test_variable_K_and_length():
    H=16
    head=SetHead(H,width=16,layers=1,heads=2,ffn=32); head.eval()
    for K in [2,5,8]:
        states=_fake_states(1,K,H)
        valid=torch.ones(1,K,dtype=torch.bool)
        with torch.no_grad():
            logits=head(states, valid)
            assert logits.shape==(1,K)

def test_bf16_tie_tolerance():
    # Near-tie logits may flip tie-break across perm; ensure diff bounded
    H=16
    head=SetHead(H,width=16,layers=1,heads=2,ffn=32); head.eval()
    states=torch.zeros(1,3,H)
    valid=torch.ones(1,3,dtype=torch.bool)
    with torch.no_grad():
        l_fp32=head(states, valid)
        l_bf16=head(states.bfloat16(), valid)
        assert torch.allclose(l_fp32, l_bf16.float(), atol=1e-2)


def test_cand_tree_candidate_local_positions_on_permutation():
    """Candidate-local positions reset per candidate and are invariant to order."""
    from model.evaluation.position_bias import attention_spec
    # head + 3 candidates with variable lengths + judge + slots
    roles=["context","cand","cand","cand","context","slot","slot","slot"]
    lens=[9,4,7,5,3,1,1,1]
    sees,start=attention_spec(roles,lens,"cand_tree")
    # All candidates share head_len, independent of their order/length
    assert start[1]==start[2]==start[3]==9
    for i in [1,2,3]:
        assert sees[i]==[0,i]
    # Permute candidate lengths (same multiset): starts must remain head_len
    lens_p=[9,7,5,4,3,1,1,1]
    sees_p,start_p=attention_spec(roles,lens_p,"cand_tree")
    assert start_p[1]==start_p[2]==start_p[3]==9
    # Judge starts after the *longest* candidate, a multiset property, not order
    assert start_p[4]==start[4]==9+7
    # Slots see head + all candidates + judge + self
    for i in [5,6,7]:
        assert sees[i]==[0,1,2,3,4,i]


# ---- train/eval representation parity -------------------------------------
#
# The 2x2 factorial is only valid when the cache a head trains on has the same
# representation the evaluator scores.  The first correction used
# extract_panel2_states.py (panel-2 option-end states) for the causal cache but
# layout_list_score(..., "tree") slot states at evaluation time, so the causal
# arms measured a train/eval mismatch rather than a causal baseline.  These
# tests compare the actual extraction function with the actual evaluator
# function under a deterministic fake reader.


class _FakeReader:
    """Deterministic hidden states that depend on token, position and visibility."""

    def __init__(self):
        import types

        self.device = torch.device("cpu")
        self.model = types.SimpleNamespace(dtype=torch.float64)
        self.max_ctx = 100000

    def enc(self, text):
        # Stable, variable-length tokenisation; repeated text repeats ids.
        digest = __import__("hashlib").sha256(text.encode("utf-8")).digest()
        return [digest[i] % 97 + 1 for i in range(1 + len(text) % 3)]

    def hidden(self, ids, attention_mask=None, position_ids=None):
        tokens = ids[0].to(torch.float64)
        positions = position_ids[0].to(torch.float64)
        base = torch.stack(
            [tokens, positions, torch.ones_like(tokens)], dim=-1
        )
        visible = attention_mask[0, 0] == 0
        context = (base.unsqueeze(0) * visible.unsqueeze(-1)).sum(dim=1)
        return torch.cat([base, context], dim=-1).unsqueeze(0)


def _p0c_rows():
    return [
        {
            "id": "row-a",
            "state": "State A",
            "instr": "Pick one",
            "texts": ["alpha", "beta", "gamma"],
            "gold": 1,
        },
        {
            "id": "row-b",
            "state": "State B",
            "instr": "Pick one",
            "texts": ["delta", "epsilon"],
            "gold": 0,
        },
    ]


def test_extract_and_eval_states_match_for_both_masks(monkeypatch):
    from model.scripts import extract_p0c_states as extractor
    from model.scripts import p0c_equiv_eval as evaluator

    monkeypatch.setattr(extractor.lp, "Reader", lambda *a, **k: _FakeReader())
    rows = _p0c_rows()
    for mask in ("tree", "cand_tree"):
        cache = extractor.extract("fake", rows, "cpu", mask)
        for row in rows:
            d2n = list(range(len(row["texts"])))
            evaluated = evaluator.slot_states(
                _FakeReader(), row["state"], row["instr"], row["texts"], d2n, mask
            )
            assert torch.allclose(cache[row["id"]][0], evaluated, atol=1e-12), (
                mask,
                row["id"],
            )


def test_tree_and_cand_tree_states_differ_for_multitoken_candidates():
    from model.scripts import p0c_equiv_eval as evaluator

    rows = _p0c_rows()
    row = rows[0]
    d2n = list(range(len(row["texts"])))
    tree = evaluator.slot_states(
        _FakeReader(), row["state"], row["instr"], row["texts"], d2n, "tree"
    )
    isolated = evaluator.slot_states(
        _FakeReader(), row["state"], row["instr"], row["texts"], d2n, "cand_tree"
    )
    assert not torch.allclose(tree, isolated)


def test_shared_extractor_rejects_layout_mask_mismatch():
    from model.evaluation import lmhead_readout as lh
    from model.evaluation.state_extraction import slot_hidden_states
    from model.scripts import lmhead_pilot as lp

    layout = lh.layout_list_score(
        "S", "Q", ["a", "b"], lh.stable_ids(2), [0, 1], "cand_tree"
    )
    with pytest.raises(ValueError, match="refusing to read a different representation"):
        slot_hidden_states(lp, _FakeReader(), layout, "tree")


def test_cand_tree_slot_states_are_permutation_aligned():
    from model.evaluation import lmhead_readout as lh
    from model.evaluation.state_extraction import slot_hidden_states
    from model.scripts import lmhead_pilot as lp

    texts = ["alpha", "beta", "gamma"]
    ids = lh.stable_ids(len(texts))
    canonical = lh.layout_list_score("S", "Q", texts, ids, [0, 1, 2], "cand_tree")
    permuted = lh.layout_list_score("S", "Q", texts, ids, [2, 0, 1], "cand_tree")
    base = slot_hidden_states(lp, _FakeReader(), canonical, "cand_tree")
    other = slot_hidden_states(lp, _FakeReader(), permuted, "cand_tree")
    # Slots follow display order [2, 0, 1]; map them back to natural order.
    natural = [None, None, None]
    for slot, cand in enumerate([2, 0, 1]):
        natural[cand] = other[slot]
    assert torch.allclose(base, torch.stack(natural), atol=1e-12)


def test_shared_cand_tree_matches_legacy_cand_tree_hidden():
    """The isolated cache's semantics are unchanged, so it stays valid."""
    from model.evaluation import lmhead_readout as lh
    from model.evaluation.state_extraction import slot_hidden_states
    from model.scripts import lmhead_pilot as lp
    from model.scripts.position_bias_probe import cand_tree_hidden

    layout = lh.layout_list_score(
        "S", "Q", ["alpha", "beta", "gamma"], lh.stable_ids(3), [2, 0, 1],
        "cand_tree",
    )
    legacy = cand_tree_hidden(lp, _FakeReader(), layout)
    shared = slot_hidden_states(lp, _FakeReader(), layout, "cand_tree")
    assert torch.equal(legacy, shared)


def test_legacy_helper_does_not_produce_tree_states_for_a_tree_layout():
    """Why a naive `--mask tree` repair would have kept the mismatch."""
    from model.evaluation import lmhead_readout as lh
    from model.evaluation.state_extraction import slot_hidden_states
    from model.scripts import lmhead_pilot as lp
    from model.scripts.position_bias_probe import cand_tree_hidden

    layout = lh.layout_list_score(
        "S", "Q", ["alpha", "beta", "gamma"], lh.stable_ids(3), [0, 1, 2],
        "tree",
    )
    legacy = cand_tree_hidden(lp, _FakeReader(), layout)
    tree = slot_hidden_states(lp, _FakeReader(), layout, "tree")
    assert not torch.allclose(legacy, tree)
