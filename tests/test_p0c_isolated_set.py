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
