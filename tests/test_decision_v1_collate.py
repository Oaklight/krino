"""Collator tests: shapes, padding/masking, position correctness, order, missing labels."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN, collate_decision_v1
from tests._decision_v1_stub import StubTokenizer


def _tokenizer():
    tok = StubTokenizer()
    tok.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return tok


def test_batch_with_variable_candidate_counts_has_right_shapes():
    tok = _tokenizer()
    items = [
        DecisionV1Item(id="a", context="ctx1", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(
            id="b", context="ctx2", candidates=["x", "y", "z", "w"], target={"type": "hard_choice", "index": 2}
        ),
    ]
    batch = collate_decision_v1(items, tok)

    assert batch.input_ids.shape[0] == 2
    assert batch.candidate_positions.shape == (2, 4)
    assert batch.candidate_mask.shape == (2, 4)
    assert batch.target_probs.shape == (2, 4)
    assert batch.decision_positions.shape == (2,)
    assert batch.abstain_labels.shape == (2,)
    assert batch.abstain_mask.shape == (2,)
    assert batch.ids == ["a", "b"]

    # row 0 only has 2 real candidates
    assert batch.candidate_mask[0].tolist() == [True, True, False, False]
    assert batch.candidate_mask[1].tolist() == [True, True, True, True]


def test_padding_is_masked_out_of_attention():
    tok = _tokenizer()
    items = [
        DecisionV1Item(id="short", context="a", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(
            id="long",
            context="a much longer piece of context text here",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
        ),
    ]
    batch = collate_decision_v1(items, tok)
    short_len = int(batch.attention_mask[0].sum())
    long_len = int(batch.attention_mask[1].sum())
    assert short_len < batch.input_ids.shape[1]
    assert long_len <= batch.input_ids.shape[1]
    # padded positions carry pad_token_id and 0 attention
    pad_region = batch.attention_mask[0, short_len:]
    assert bool((pad_region == 0).all())
    assert bool((batch.input_ids[0, short_len:] == tok.pad_token_id).all())


def test_candidate_and_decision_positions_point_at_the_right_tokens():
    tok = _tokenizer()
    cend_id = tok.convert_tokens_to_ids(DEFAULT_CEND_TOKEN)
    decide_id = tok.convert_tokens_to_ids(DEFAULT_DECIDE_TOKEN)
    item = DecisionV1Item(id="a", context="ctx", candidates=["aa", "bbb"], target={"type": "hard_choice", "index": 0})
    batch = collate_decision_v1([item], tok)

    ids = batch.input_ids[0].tolist()
    for position in batch.candidate_positions[0][batch.candidate_mask[0]].tolist():
        assert ids[position] == cend_id
    assert ids[int(batch.decision_positions[0])] == decide_id
    # decision token is the very last real (non-pad) token
    length = int(batch.attention_mask[0].sum())
    assert int(batch.decision_positions[0]) == length - 1


def test_hard_choice_target_is_one_hot():
    tok = _tokenizer()
    item = DecisionV1Item(id="a", context="c", candidates=["x", "y", "z"], target={"type": "hard_choice", "index": 1})
    batch = collate_decision_v1([item], tok)
    assert batch.target_probs[0].tolist() == [0.0, 1.0, 0.0]
    assert batch.target_mask[0].tolist() == [True, True, True]


def test_soft_distribution_target_sums_to_one_over_valid_slots():
    tok = _tokenizer()
    item = DecisionV1Item(
        id="a", context="c", candidates=["x", "y"], target={"type": "soft_distribution", "probs": [0.25, 0.75]}
    )
    batch = collate_decision_v1([item], tok)
    assert torch.allclose(batch.target_probs[0, :2].sum(), torch.tensor(1.0))
    assert batch.target_probs[0].tolist() == pytest.approx([0.25, 0.75])


def test_missing_abstain_label_is_masked_not_negative():
    tok = _tokenizer()
    items = [
        DecisionV1Item(id="no_label", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0}),
        DecisionV1Item(
            id="not_abstaining",
            context="c",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
            abstain=False,
        ),
        DecisionV1Item(
            id="abstaining",
            context="c",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
            abstain=True,
        ),
    ]
    batch = collate_decision_v1(items, tok)
    assert batch.abstain_mask.tolist() == [False, True, True]
    assert batch.abstain_labels[1].item() == 0.0
    assert batch.abstain_labels[2].item() == 1.0
    # the unlabeled row's abstain_labels value must never be read as a real label
    # (it is forced to 0 but excluded by abstain_mask -- checked at the loss level too)


def test_candidate_order_permutation_tracks_positions_and_targets_correctly():
    tok = _tokenizer()
    candidates = ["aa", "bbb", "c"]
    forward = DecisionV1Item(id="f", context="ctx", candidates=candidates, target={"type": "hard_choice", "index": 2})
    permuted_candidates = [candidates[2], candidates[0], candidates[1]]
    reversed_item = DecisionV1Item(
        id="r", context="ctx", candidates=permuted_candidates, target={"type": "hard_choice", "index": 0}
    )

    batch = collate_decision_v1([forward, reversed_item], tok)
    cend_id = tok.convert_tokens_to_ids(DEFAULT_CEND_TOKEN)

    # both items select candidate text "c"; each batch row's target points at
    # the [CEND] position that actually follows "c"'s tokens, regardless of
    # where in the candidate list "c" was placed.
    for row, target_text in [(0, "c"), (1, "c")]:
        target_idx = int(batch.target_probs[row].argmax())
        position = int(batch.candidate_positions[row, target_idx])
        ids = batch.input_ids[row].tolist()
        assert ids[position] == cend_id
        expected_token = tok(target_text)["input_ids"]
        assert ids[position - len(expected_token) : position] == expected_token


def test_missing_special_tokens_raise_clear_error():
    tok = StubTokenizer()  # [CEND]/[DECIDE] never added
    item = DecisionV1Item(id="a", context="c", candidates=["x", "y"], target={"type": "hard_choice", "index": 0})
    with pytest.raises(ValueError, match=r"\[CEND\]"):
        collate_decision_v1([item], tok)
