"""``score_item`` across readouts on a tiny random Qwen3 with a toy tokenizer (CPU)."""

from __future__ import annotations

import math
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, Qwen3Config

from model.src import readout_ops as ro
from model.src import unified_runner as ur
from model.src.unified_arch import ContextBudgetError

SPECIAL = {" yes": 280, " no": 281, "yes": 282, "no": 283}


class ToyTok:
    unk_token_id = 0
    pad_token_id = 1

    def encode(self, text, add_special_tokens=False):
        if text in SPECIAL:
            return [SPECIAL[text]]
        if re.fullmatch(r" ?.", text):
            return [3 + ord(text[-1]) % 120]
        return [140 + ord(c) % 140 for c in text]

    def convert_tokens_to_ids(self, token):
        return SPECIAL.get(token)


def reader(window=24000, strict=True):
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=300,
        max_position_embeddings=32768,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return ur.UnifiedReader(
        AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa"),
        ToyTok(),
        window,
        strict,
    )


def make_item(k, q_type="choice"):
    opts = tuple((f"o{i}", f"candidate number {i} text") for i in range(k))
    return ur.Item("item-1", q_type, "A situation.", "Which is right?", opts)


@pytest.mark.parametrize("readout", ["pointwise", "panel2", "chain", "tree"])
@pytest.mark.parametrize("order", ["canonical", "reverse", "shuffle"])
def test_every_readout_returns_k_finite_natural_order_scores(readout, order):
    r = reader()
    res = ur.score_item(r, make_item(6), readout, order)
    assert len(res.scores) == 6 and all(
        math.isfinite(x) and abs(x) < 1e6 for x in res.scores
    )
    assert res.readout == readout and res.n_tokens > 0


def test_measured_cost_matches_the_declared_spec():
    r = reader()
    k = 7
    pw = ur.score_item(r, make_item(k), "pointwise", chunk=4)
    assert (pw.n_calls, pw.n_sequences) == (2, k)
    for name in ("panel2", "chain", "tree"):
        res = ur.score_item(r, make_item(k), name)
        assert (res.n_calls, res.n_sequences) == (1, 1), name


def test_pointwise_is_independent_of_the_other_candidates_and_the_order():
    r = reader()
    a = ur.score_item(r, make_item(5), "pointwise", "canonical").scores
    b = ur.score_item(r, make_item(5), "pointwise", "reverse").scores
    assert a == pytest.approx(b, abs=1e-5)
    item = make_item(5)
    swapped = ur.Item(
        item.item_id,
        item.q_type,
        item.state,
        item.instructions,
        item.options[:4] + (("o4", "something else entirely"),),
    )
    c = ur.score_item(r, swapped, "pointwise").scores
    assert c[:4] == pytest.approx(
        a[:4], abs=1e-5
    )  # unchanged candidate scores do not move


def test_set_aware_readouts_do_move_when_another_candidate_changes():
    r = reader()
    item = make_item(5)
    changed = ur.Item(
        item.item_id,
        item.q_type,
        item.state,
        item.instructions,
        item.options[:4] + (("o4", "something else entirely"),),
    )
    for name in ("panel2", "chain", "tree"):
        a, b = (
            ur.score_item(r, item, name).scores,
            ur.score_item(r, changed, name).scores,
        )
        assert max(abs(x - y) for x, y in zip(a[:4], b[:4])) > 1e-4, name


@pytest.mark.parametrize("readout", ["pointwise", "panel2", "chain", "tree"])
def test_over_window_raises_before_any_forward(readout):
    r = reader(window=60)
    called = []
    handle = ro.bare_backbone(r.model).register_forward_pre_hook(
        lambda m, a, k: called.append(1) or None, with_kwargs=True
    )
    with pytest.raises(ContextBudgetError, match="refusing to truncate"):
        ur.score_item(r, make_item(6), readout)
    handle.remove()
    assert called == []


def test_panel2_past_code_capacity_raises_and_does_not_fall_back():
    r = reader()
    with pytest.raises(ValueError, match="single-token codes"):
        ur.score_item(r, make_item(300), "panel2")


def test_strict_flag_catches_a_second_forward_and_can_be_switched_off(monkeypatch):
    def two_forwards(reader_, item, readout, order, template):
        ids = torch.tensor([[5, 6, 7]])
        ro.encode(reader_.model, ids)
        ro.encode(reader_.model, ids)
        return [0.0] * len(item.options), 6

    monkeypatch.setattr(ur, "_list_readout", two_forwards)
    with pytest.raises(ro.JointForwardViolation):
        ur.score_item(reader(strict=True), make_item(4), "chain")
    assert len(ur.score_item(reader(strict=False), make_item(4), "chain").scores) == 4


def test_noul_requires_exactly_no_and_yes():
    r = reader()
    item = ur.Item("n1", "noul", "s", "q", (("no", "No"), ("yes", "Yes")))
    assert len(ur.score_item(r, item, "pointwise").scores) == 2
    with pytest.raises(ValueError, match="exactly the two"):
        ur.score_item(r, make_item(3, "noul"), "pointwise")


def test_joint_marker_and_pairwise_are_refused_by_the_frozen_runner():
    for name in ("joint_marker", "pairwise"):
        with pytest.raises(ValueError, match="not a frozen LM-head readout"):
            ur.score_item(reader(), make_item(3), name)


def test_k256_one_forward_tree_and_chain_run_and_stay_within_one_sequence():
    r = reader()
    short = ur.Item(
        "k256", "choice", "s", "q", tuple((f"o{i}", f"t{i}") for i in range(256))
    )
    for name in ("chain", "tree"):
        res = ur.score_item(r, short, name)
        assert len(res.scores) == 256 and (res.n_calls, res.n_sequences) == (1, 1)


def test_panel2_codes_are_scanned_once_per_size_and_prefixes_are_reused(monkeypatch):
    r = reader()
    calls = []
    real = ur.lh.select_single_token_codes
    monkeypatch.setattr(ur.lh, "select_single_token_codes", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    for _ in range(3):
        ur.score_item(r, make_item(40), "panel2")
    ur.score_item(r, make_item(10), "panel2")
    assert calls == [40]  # one scan; the K=10 call reuses the K=40 prefix
    assert r.codes(10) == r.codes(40)[:10]
