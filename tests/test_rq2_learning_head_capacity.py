"""Panel-2 learned-head code capacity for the learning-strategy study.

CPU-only regression tests: K=32/64/128/256 are supported, legacy 84-code
checkpoints load into the same first rows without changing their predictions,
and K above capacity is refused with a diagnostic instead of truncating.
"""

import pytest

torch = pytest.importorskip("torch")

from model.scripts.rq2_learning_study import Heads, MAX_CODES, load_head_state  # noqa: E402


def test_max_codes_covers_invariance_battery():
    assert MAX_CODES >= 256


@pytest.mark.parametrize("k", [32, 64, 128, 256])
def test_panel2_head_scores_every_k_in_battery(k):
    head = Heads("panel2", 8, 42)
    assert head.codes.shape == (MAX_CODES, 8)
    assert head.bias.shape == (MAX_CODES,)
    h = torch.arange(8, dtype=torch.float32) / 8.0
    z = head.panel2(h, k)
    assert z.shape == (k,)
    assert torch.isfinite(z).all()
    # codes beyond the first k must not influence the k-option vector
    head.codes.data[k:] = 1e3
    assert torch.allclose(head.panel2(h, k), z)


def test_legacy_84_code_checkpoint_widens_without_changing_legacy_rows():
    legacy = Heads("panel2", 8, 7)
    legacy_state = {
        name: value[:84].clone() for name, value in legacy.state_dict().items()
    }
    assert legacy_state["codes"].shape == (84, 8)
    current = Heads("panel2", 8, 42)
    initial = {name: value.clone() for name, value in current.state_dict().items()}
    load_head_state(current, legacy_state)
    assert current.codes.shape == (MAX_CODES, 8)
    assert torch.equal(current.codes[:84], legacy.codes[:84])
    assert torch.equal(current.bias[:84], legacy.bias[:84])
    assert torch.equal(current.codes[84:], initial["codes"][84:])
    # legacy K<=84 predictions are exactly preserved
    h = torch.linspace(-1.0, 1.0, 8)
    for k in (32, 64, 84):
        assert torch.allclose(current.panel2(h, k), legacy.panel2(h, k), atol=0, rtol=0)
    # widened capacity works for K=128/256 (rows >=84 stay at seeded init)
    for k in (128, 256):
        assert current.panel2(h, k).shape == (k,)


def test_over_capacity_is_refused_with_diagnostic():
    head = Heads("panel2", 8, 42)
    h = torch.zeros(8)
    with pytest.raises(ValueError, match=f"capacity {MAX_CODES} is smaller than k=257"):
        head.panel2(h, 257)
    # caller diagnostic pattern used by probes remains intact
    try:
        head.panel2(h, 300)
    except ValueError as exc:
        msg = f"refused: {exc}"
        assert msg.startswith("refused: panel2 head capacity")
        assert "k=300" in msg
    else:
        raise AssertionError("over-capacity Panel-2 score was not refused")


def test_incompatible_legacy_or_wider_state_is_refused():
    head = Heads("panel2", 8, 42)
    state = head.state_dict()
    bad = {
        "codes": torch.zeros(MAX_CODES + 1, 8),
        "bias": state["bias"],
    }
    with pytest.raises(ValueError, match="not compatible with capacity"):
        load_head_state(head, bad)
    with pytest.raises(ValueError, match="head state keys mismatch"):
        load_head_state(head, {"codes": state["codes"]})


def test_marker_head_is_unaffected():
    head = Heads("marker_causal", 8, 42)
    assert "codes" not in head.state_dict()
    h = torch.ones(8)
    z = head.marker(h)
    assert z.shape == ()
    load_head_state(head, head.state_dict())
    assert torch.equal(head.marker(h), z)
