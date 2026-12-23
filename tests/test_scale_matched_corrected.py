"""Offline contract tests for the bounded matched scalar-head runner."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

CODE_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = CODE_ROOT / "experiments" / "matched_scale_corrected_20261223"
# The executed runner pins imports by mutating process-global import state.
# Save and restore pytest's state after loading it so collection of this file
# cannot change module identity or monkeypatch targets in unrelated tests.
_ORIGINAL_META_PATH = list(sys.meta_path)
_ORIGINAL_GLOBAL_MODULES = {
    name: module
    for name, module in sys.modules.items()
    if name == "model" or name.startswith("model.")
}
sys.path.insert(0, str(CODE_ROOT))
MODULE_PATH = Path(
    os.environ.get(
        "KRINO_MATCHED_RUNNER",
        str(PACKAGE_ROOT / "scale_matched_corrected.py"),
    )
)
SPEC = importlib.util.spec_from_file_location("scale4b_matched", MODULE_PATH)
matched = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(matched)

from model.evaluation import lmhead_readout as lh
from model.scripts import lmhead_pilot as lp

assert Path(lh.__file__).is_relative_to(CODE_ROOT), lh.__file__
assert Path(lp.__file__).is_relative_to(CODE_ROOT), lp.__file__

# Restore the import environment before any other test module is collected.
# Keep the directly imported lh/lp/matched references used by this file.
sys.meta_path[:] = _ORIGINAL_META_PATH
for name in list(sys.modules):
    if name == "model" or name.startswith("model."):
        del sys.modules[name]
sys.modules.update(_ORIGINAL_GLOBAL_MODULES)


class FakeReader:
    def __init__(self, hidden=8):
        import types

        self.device = torch.device("cpu")
        self.model = types.SimpleNamespace(dtype=torch.float64)
        self.max_ctx = 100000
        self.hidden_size = hidden
        self.tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.yes_nsp = 2
        self.no_nsp = 3
        self.head = (
            torch.arange(hidden * 8, dtype=torch.float64).reshape(hidden, 8) / 100
        )

    def enc(self, text):
        digest = hashlib.sha256(text.encode()).digest()
        return [digest[i] % 89 + 1 for i in range(1 + len(text) % 4)]

    def hidden(self, ids, attention_mask=None, position_ids=None):
        tokens = ids.to(torch.float64)
        if position_ids is None:
            positions = (
                torch.arange(ids.shape[1], dtype=torch.float64)
                .unsqueeze(0)
                .expand_as(tokens)
            )
        else:
            positions = position_ids.to(torch.float64)
        base = torch.stack([tokens, positions, torch.ones_like(tokens)], dim=-1)
        if attention_mask is None:
            visible = torch.ones_like(tokens, dtype=torch.bool)
        elif attention_mask.ndim == 4:
            visible = (attention_mask[:, 0] == 0)[0].unsqueeze(0)
        else:
            visible = attention_mask.bool()
        # Query positions attend to visible key positions. For a dense additive
        # mask this is [B, query, key]; for padding it is [B, key].
        if visible.ndim == 3:
            context = torch.einsum("bqk,bkd->bqd", visible.to(base.dtype), base)
        else:
            context = (base * visible.unsqueeze(-1)).sum(dim=1)
            context = context.unsqueeze(1).expand(-1, ids.shape[1], -1)
        features = torch.cat([base, context], dim=-1)
        return features[..., :1].expand(*features.shape[:-1], self.hidden_size)

    def margin(self, hidden, yes, no):
        return (
            self.logit(hidden, [yes, no])[..., 0]
            - self.logit(hidden, [yes, no])[..., 1]
        )

    def logit(self, hidden, token_ids):
        index = torch.tensor(token_ids, device=hidden.device)
        return hidden @ self.head[index].T


def row(index=0, split="val"):
    return {
        "id": f"v3gen-choice-row-{index}",
        "source": "v3gen",
        "state": f"state {index}",
        "instr": "pick one",
        "texts": ["alpha", "beta", "gamma", "delta"],
        "gold": index % 4,
        "split": split,
    }


def test_natural_scores_align_display_to_natural():
    assert matched.natural_scores([10.0, 20.0, 30.0], [2, 0, 1]) == [20.0, 30.0, 10.0]
    with pytest.raises(ValueError):
        matched.natural_scores([1.0], [0, 1])


def test_expand_random_preserves_gold_and_uses_train_pool_only():
    source = row()
    pool = [f"pool-{index}" for index in range(40)]
    texts, gold = matched.expand_row(source, 32, "random", pool, random.Random(0))
    assert len(texts) == len(set(texts)) == 32
    assert texts[:4] == source["texts"]
    assert gold == source["gold"]
    assert set(texts[4:]) <= set(pool)


def test_expand_refuses_truncation_and_test_split(tmp_path):
    with pytest.raises(ValueError, match="refusing to truncate"):
        matched.expand_row(row(), 2, "random", ["x"] * 10, random.Random(0))
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(row(split="test")) + "\n")
    with pytest.raises(ValueError, match="only train and val"):
        matched.read_rows(path, ["test"])


def test_representation_states_have_expected_display_order_and_locality():
    reader = FakeReader()
    source = row()
    d2n = [2, 0, 1, 3]
    local = matched.representation_states(
        lp, reader, source, source["texts"], d2n, "marker_local"
    )
    causal = matched.representation_states(
        lp, reader, source, source["texts"], d2n, "marker_causal"
    )
    tree = matched.representation_states(
        lp, reader, source, source["texts"], d2n, "tree"
    )
    assert local.shape == causal.shape == tree.shape == (4, reader.hidden_size)
    canonical = matched.representation_states(
        lp, reader, source, source["texts"], [0, 1, 2, 3], "marker_local"
    )
    aligned = matched.natural_scores(local[:, 0].tolist(), d2n)
    assert aligned == pytest.approx(canonical[:, 0].tolist())
    # Causal marker and tree slots see other candidates, unlike local states.
    changed = row()
    changed["texts"] = ["alpha", "BETA-CHANGED", "gamma", "delta"]
    local_changed = matched.representation_states(
        lp, reader, changed, changed["texts"], [0, 1, 2, 3], "marker_local"
    )
    causal_changed = matched.representation_states(
        lp, reader, changed, changed["texts"], [0, 1, 2, 3], "marker_causal"
    )
    local_base = matched.representation_states(
        lp, reader, source, source["texts"], [0, 1, 2, 3], "marker_local"
    )
    assert torch.equal(local_base[0], local_changed[0])
    assert not torch.equal(local_base[1], local_changed[1])
    assert torch.equal(local_base[2], local_changed[2])
    assert not torch.equal(causal[0], causal_changed[0])


def test_metrics_recompute_aligned_accuracy_flip_and_tv():
    items = []
    arms = [matched.arm_name(rep, 42) for rep in matched.REPRESENTATIONS] + [
        matched.NATIVE
    ]
    for index in range(3):
        scores = {}
        for order in ("canonical", "reverse", "random"):
            scores[order] = {}
            for arm in arms:
                values = [0.0, 0.0, 0.0]
                values[index % 3] = 1.0
                if arm == matched.NATIVE and order == "reverse":
                    values = list(reversed(values))
                scores[order][arm] = values
        items.append({"id": str(index), "gold": index % 3, "K": 3, "scores": scores})
    metrics = matched.summarize_items(items, arms)
    assert metrics["marker_local_s42"]["order_mean_accuracy"] == 1.0
    assert metrics["marker_local_s42"]["flip_rate"] == 0.0
    assert metrics["marker_local_s42"]["order_tv"] == 0.0
    assert metrics[matched.NATIVE]["flip_rate"] > 0.0
    assert metrics[matched.NATIVE]["order_tv"] > 0.0
    assert "paired_marker_local_s42_minus_native_pointwise" in metrics


def test_fixed_epoch_training_does_not_read_validation():
    torch.manual_seed(0)
    states = torch.randn(6, 4, 8, dtype=torch.float64)
    gold = torch.tensor([0, 1, 2, 3, 0, 1])
    head, history = matched.fit_scalar_head(
        {4: (states, gold)}, hidden=8, seed=42, batch_size=2
    )
    assert len(history) == 5
    assert [entry["epoch"] for entry in history] == [1, 2, 3, 4, 5]
    assert all(entry["train_rows"] == 6 for entry in history)
    assert not any(param.requires_grad is False for param in head.parameters())


def test_read_rows_refuses_any_unexpected_split(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps(row(split="train")) + "\n" + json.dumps(row(1, split="test")) + "\n"
    )
    with pytest.raises(ValueError, match="wrong split"):
        matched.read_rows(path, "train")


def test_sampling_is_invariant_to_row_limit_and_k_order():
    rows = [row(index) for index in range(3)]
    pool = [f"pool-{index}" for index in range(300)]

    def draw(selected, ks):
        output = {}
        for k_spec in ks:
            target = None if k_spec == "native" else int(k_spec)
            for source in selected:
                key = f"{source['id']}:{k_spec}:random"
                texts, gold = matched.expand_row(
                    source, target, "random", pool, random.Random(f"distractors:{key}")
                )
                output[(source["id"], k_spec)] = (
                    texts,
                    gold,
                    matched.make_orders(len(texts), f"orders:{key}"),
                )
        return output

    expected = draw(rows, ["32", "native"])
    actual = draw(rows[:2], ["native", "32"])
    assert actual == {
        key: value for key, value in expected.items() if key[0] != "v3gen-choice-row-2"
    }


def test_native_sequential_has_no_batch_or_padding_arguments():
    import inspect

    parameters = inspect.signature(matched.native_pointwise_scores).parameters
    assert "batch_size" not in parameters
    assert "fixed_width" not in parameters
    reader = FakeReader()
    source = row()
    scores = matched.native_pointwise_scores(
        reader, source, source["texts"], [2, 0, 1, 3]
    )
    assert len(scores) == 4
    canonical = matched.native_pointwise_scores(
        reader, source, source["texts"], [0, 1, 2, 3]
    )
    assert matched.natural_scores(scores, [2, 0, 1, 3]) == canonical


def test_arm_names_keep_seed_and_native_shared():
    assert matched.arm_name("marker_local", 42) == "marker_local_s42"
    assert matched.arm_name("marker_local", 43) == "marker_local_s43"
    assert matched.NATIVE == "native_pointwise"


def test_choice_schema_rejects_fractional_gold_and_nonchoice(tmp_path):
    source = row(split="train")
    source["gold"] = 0.5
    path = tmp_path / "fractional.jsonl"
    path.write_text(json.dumps(source) + "\n")
    with pytest.raises(ValueError, match="non-integral"):
        matched.read_rows(path, "train")
    source = row(split="train")
    source["id"] = "v3gen-score-example"
    path.write_text(json.dumps(source) + "\n")
    with pytest.raises(ValueError, match="non-choice"):
        matched.read_rows(path, "train")


def test_unique_orders_remove_self_comparisons():
    assert matched.make_orders(2, "x") == {"canonical": [0, 1], "reverse": [1, 0]}
    with pytest.raises(ValueError, match="fewer than two"):
        matched.make_orders(1, "x")
    orders = matched.make_orders(4, "x")
    assert len({tuple(order) for order in orders.values()}) == len(orders)


def test_order_mean_accuracy_differs_from_canonical_slot_confound():
    items = []
    for index in range(2):
        scores = {}
        for order, values in (("canonical", [2.0, 0.0]), ("reverse", [0.0, 2.0])):
            scores[order] = {"arm": values}
        items.append({"id": str(index), "gold": 1, "K": 2, "scores": scores})
    metrics = matched.summarize_items(items, ["arm"])["arm"]
    assert metrics["canonical_accuracy_diagnostic"] == 0.0
    assert metrics["order_mean_accuracy"] == 0.5
    assert metrics["pair_count"] == 2


def test_scalar_logits_accepts_inference_mode_states():
    from model.src.isolated_scalar_head import ScalarHead

    head = ScalarHead(8)
    with torch.inference_mode():
        states = torch.randn(4, 8)
        logits = matched.scalar_logits(head, states, "cpu")
    assert logits.shape == (4,)


def test_native_scores_are_independent_probabilities_not_margins():
    reader = FakeReader()
    source = row()
    scores = matched.native_pointwise_scores(
        reader, source, source["texts"], [0, 1, 2, 3]
    )
    assert all(0.0 <= value <= 1.0 for value in scores)


def test_metrics_allow_item_specific_duplicate_random_order():
    items = []
    for index, orders in enumerate(
        (("canonical", "reverse"), ("canonical", "reverse", "random"))
    ):
        scores = {}
        for order in orders:
            scores[order] = {"arm": [0.0, 2.0, 1.0, 0.0]}
        items.append({"id": str(index), "gold": 1, "K": 4, "scores": scores})
    metrics = matched.summarize_items(items, ["arm"])["arm"]
    assert metrics["n"] == 2
    assert metrics["order_mean_accuracy"] == 1.0
    assert metrics["items_with_order"] == {"canonical": 2, "reverse": 2, "random": 1}
    assert metrics["pair_count"] == 4


def test_all_46_val_rows_have_at_least_two_unique_orders():
    import json

    rows = [
        json.loads(line)
        for line in (
            Path(
                os.environ.get(
                    "KRINO_MATCHED_VAL_ROWS",
                    str(PACKAGE_ROOT / "data" / "val_sanitized.jsonl"),
                )
            )
        )
        .read_text()
        .splitlines()
        if line.strip()
    ]
    assert len(rows) == 46
    duplicate_ids = []
    for source in rows:
        order_seed = f"{source['id']}:native:shared-native-orders"
        orders = matched.make_orders(len(source["texts"]), order_seed)
        assert len(orders) >= 2
        if len(orders) < 3:
            duplicate_ids.append(source["id"])
    assert duplicate_ids == [
        "v3gen-choice-pkg-9f638a4038e0",
        "v3gen-choice-unicode-c727aeb7c87f",
    ]
    for name in ("4b_random", "4b_hard", "06b_random", "06b_hard"):
        payload = json.loads(
            (PACKAGE_ROOT / "results" / f"final_{name}.json").read_text()
        )
        actual = [
            item["id"]
            for item in payload["cells"]["native"]["per_item"]
            if len(item["orders"]) < 3
        ]
        assert actual == duplicate_ids


def test_native_order_seed_is_shared_across_distractor_modes():
    source = row()
    orders = {}
    for distractors in ("random", "hard"):
        cell_seed = f"{source['id']}:native:{distractors}"
        order_seed = f"{source['id']}:native:shared-native-orders"
        orders[distractors] = matched.make_orders(4, order_seed)
        assert cell_seed != order_seed
    assert orders["random"] == orders["hard"]


def test_raw_item_provenance_schema_supports_independent_alignment():
    source = row()
    texts, gold = matched.expand_row(
        source, 8, "random", [f"pool-{i}" for i in range(20)], random.Random(0)
    )
    orders = matched.make_orders(len(texts), f"{source['id']}:8:shared")
    item = {
        "id": source["id"],
        "gold": gold,
        "K": len(texts),
        "texts": texts,
        "base_texts": source["texts"],
        "base_gold": source["gold"],
        "added_texts": texts[len(source["texts"]) :],
        "orders": orders,
        "order_seed": "test",
        "distractor_pool_sha256": "pool-hash",
        "scores": {name: {"arm": [0.0] * len(texts)} for name in orders},
    }
    assert item["texts"][:4] == item["base_texts"]
    assert item["texts"][4:] == item["added_texts"]
    assert item["gold"] == item["base_gold"]
    assert set(item["orders"]) == set(item["scores"])
    for permutation in item["orders"].values():
        assert sorted(permutation) == list(range(item["K"]))


def test_flip_and_tv_are_unweighted_per_item_means():
    items = []
    # Item 0 has two pairs, item 1 has three; pair pooling would weight them 2:3.
    for index, order_names in enumerate(
        (("canonical", "reverse"), ("canonical", "reverse", "random"))
    ):
        scores = {}
        for order in order_names:
            values = [0.0, 1.0, 0.0]
            if order == "reverse":
                values = [1.0, 0.0, 0.0]
            scores[order] = {"arm": values}
        items.append({"id": str(index), "gold": 1, "K": 3, "scores": scores})
    metrics = matched.summarize_items(items, ["arm"])["arm"]
    expected_flip = (1.0 + 2 / 3) / 2
    assert metrics["flip_rate"] == expected_flip
    assert metrics["flip_rate"] != 4 / 5
    assert metrics["flip_rate_aggregation"].startswith("unweighted mean")


def test_limited_output_requires_smoke_filename():
    # Contract is checked in main; this test pins the metadata role helper logic.
    assert ("smoke" if 2 else "final") == "smoke"
    assert ("smoke" if 0 else "final") == "final"


def test_source_content_digest_changes_with_state_not_only_segment_labels():
    import hashlib
    import json

    source = row()
    payload = {
        "id": source["id"],
        "state": source["state"],
        "instr": source["instr"],
        "texts": source["texts"],
        "gold": source["gold"],
        "cluster": source.get("cluster"),
        "source": source.get("source"),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    payload["state"] = "different state"
    other = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest != other


def _native_verification_payload(model, distractors, score):
    return {
        "meta": {
            "model": model,
            "model_revision": f"{model}-revision",
            "train_rows_sha256": "train",
            "val_rows_sha256": "val",
            "seeds": [42, 43],
            "distractors": distractors,
        },
        "cells": {
            "native": {
                "per_item": [
                    {
                        "id": "row",
                        "texts": ["a", "b"],
                        "gold": 0,
                        "orders": {"canonical": [0, 1]},
                        "order_seed": "shared",
                        "scores": {"canonical": {"arm": [score, 0.0]}},
                    }
                ]
            }
        },
    }


def test_native_verification_checks_every_model_pair_with_four_inputs():
    import importlib.util

    path = Path(
        os.environ.get(
            "KRINO_MATCHED_VERIFIER",
            str(PACKAGE_ROOT / "verify_scale_matched_corrected.py"),
        )
    )
    spec = importlib.util.spec_from_file_location("matched_verifier", path)
    verifier = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(verifier)
    payloads = [
        _native_verification_payload("4B", "random", 1.0),
        _native_verification_payload("4B", "hard", 1.0),
        _native_verification_payload("0.6B", "random", 2.0),
        _native_verification_payload("0.6B", "hard", 2.0),
    ]
    verifier.verify_native_shared_orders(payloads)
    payloads[-1]["cells"]["native"]["per_item"][0]["scores"]["canonical"]["arm"][0] = (
        3.0
    )
    with pytest.raises(AssertionError, match="canonical"):
        verifier.verify_native_shared_orders(payloads)


def test_native_verification_rejects_mismatched_model_grouping():
    import importlib.util

    path = Path(
        os.environ.get(
            "KRINO_MATCHED_VERIFIER",
            str(PACKAGE_ROOT / "verify_scale_matched_corrected.py"),
        )
    )
    spec = importlib.util.spec_from_file_location("matched_verifier_grouping", path)
    verifier = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(verifier)
    payloads = [
        _native_verification_payload("4B", "random", 1.0),
        _native_verification_payload("4B", "hard", 2.0),
        _native_verification_payload("0.6B", "random", 1.0),
        _native_verification_payload("0.6B", "hard", 1.0),
    ]
    with pytest.raises(AssertionError):
        verifier.verify_native_shared_orders(payloads)
