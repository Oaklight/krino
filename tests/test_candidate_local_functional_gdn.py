"""Matched candidate-local training through a functional Qwen3.5 GDN cache.

The default lane is CPU with reference kernels.  On a host with fused kernels
installed, set ``KRINO_TEST_DEVICE=cuda:0`` to exercise that lane explicitly;
otherwise the known CPU fused-dispatch issue (#273) skips these tests rather
than being misreported as a functional-cache regression.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
qwen35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from model.scripts import train_candidate_local_matched as matched
from model.src.functional_hybrid_cache import FunctionalLinearAttentionLayer
from model.src.isolated_scalar_head import ScalarHead

VOCAB = 128
TOL = 2e-4


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def encode(self, text, add_special_tokens=False):
        return [2 + (byte % (VOCAB - 4)) for byte in str(text).encode()]


def _device():
    requested = os.environ.get("KRINO_TEST_DEVICE")
    device = torch.device(requested or "cpu")
    if device.type == "cpu" and (
        importlib.util.find_spec("causal_conv1d") or importlib.util.find_spec("fla")
    ):
        pytest.skip(
            "CPU fused-kernel dispatch is the separate known issue #273; "
            "set KRINO_TEST_DEVICE=cuda:0 for the fused lane"
        )
    return device


def _tiny_model(device):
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
    return qwen35.Qwen3_5ForCausalLM(config).eval().float().to(device)


def _item():
    return {
        "id": "functional-gdn-item",
        "state": "a state with enough text for a shared prefix",
        "instr": "choose exactly one candidate",
        "texts": [
            "alpha",
            "a considerably longer beta candidate",
            "gamma candidate",
            "delta",
            "epsilon candidate with additional words",
        ],
        "gold": 2,
        "q_type": "choice",
    }


@pytest.fixture
def tiny():
    device = _device()
    full = _tiny_model(device)
    tokenizer = _CharTokenizer()
    item = _item()
    head, suffixes = matched.encode_candidate_texts(tokenizer, item)
    assert min(map(len, suffixes)) > 1
    return full, full.model, tokenizer, item, head, suffixes, device


def _args(device, *, grad=False, candidate_batch=2):
    return {
        "candidate_batch": candidate_batch,
        "pad_id": 0,
        "max_ctx": 256,
        "device": device,
        "grad": grad,
    }


def _mock_tiny_snapshot(monkeypatch, tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir(exist_ok=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tiny.safetensors").write_bytes(b"tiny functional-GDN fixture")
    monkeypatch.setattr(
        matched, "resolve_model_snapshot", lambda _model_id: (snapshot, "tiny-revision")
    )

    def load(_model_name, *, device, dtype, freeze):
        assert dtype == torch.float32
        return _tiny_model(torch.device(device)), _CharTokenizer()

    monkeypatch.setattr(matched, "load_causal_lm", load)


def _constructed_model(monkeypatch, tmp_path, device, *, arm="frozen", lora_layers=2):
    _mock_tiny_snapshot(monkeypatch, tmp_path)
    return matched.CandidateLocalModel(
        arm,
        "tiny",
        str(device),
        "float32",
        7,
        lora_rank=2,
        lora_alpha=4,
        lora_layers=lora_layers,
        candidate_batch=2,
        gradient_checkpointing=True,
        representation=matched.FUNCTIONAL_GDN_REPRESENTATION,
    )


def _natural(states, order):
    natural = torch.empty_like(states)
    for slot, candidate in enumerate(order):
        natural[int(candidate)] = states[slot]
    return natural


def _cache_snapshot(cache):
    snapshot = []
    for layer in cache.layers:
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None)
            if isinstance(states, dict):
                snapshot.extend(
                    (name, index, tensor.detach().clone())
                    for index, tensor in states.items()
                )
        keys = getattr(layer, "keys", None)
        if torch.is_tensor(keys) and keys.numel():
            snapshot.append(("keys", 0, keys.detach().clone()))
            snapshot.append(("values", 0, layer.values.detach().clone()))
    return snapshot


def test_functional_matches_dense_states_scores_and_top1(tiny):
    _full, backbone, _, _item, head_tokens, suffixes, device = tiny
    orders = [list(range(5)), list(reversed(range(5))), [2, 0, 4, 1, 3]]
    functional, resources, combined = matched.functional_gdn_order_states(
        backbone, head_tokens, suffixes, orders, **_args(device)
    )
    torch.manual_seed(7)
    head = ScalarHead(32).to(device=device, dtype=torch.float32)
    natural_functional = []
    natural_dense = []
    for order, states, resource in zip(orders, functional, resources):
        dense, _ = matched.dense_independent_states(
            backbone, head_tokens, suffixes, order, **_args(device)
        )
        assert torch.allclose(states, dense, atol=TOL, rtol=0)
        valid = torch.ones((1, 5), dtype=torch.bool, device=device)
        with torch.no_grad():
            functional_scores = head(states.unsqueeze(0).float(), valid)[0]
            dense_scores = head(dense.unsqueeze(0).float(), valid)[0]
        assert torch.allclose(functional_scores, dense_scores, atol=TOL, rtol=0)
        assert int(functional_scores.argmax()) == int(dense_scores.argmax())
        natural_functional.append(_natural(states, order))
        natural_dense.append(_natural(dense, order))
        assert resource["representation"] == matched.FUNCTIONAL_GDN_REPRESENTATION
        assert resource["suffix_forwards"] == 3
    for states in natural_functional[1:]:
        assert torch.allclose(states, natural_functional[0], atol=TOL, rtol=0)
    for states in natural_dense[1:]:
        assert torch.allclose(states, natural_dense[0], atol=TOL, rtol=0)
    assert resources[0]["prefix_forwards"] == 1
    assert all(resource["prefix_forwards"] == 0 for resource in resources[1:])
    assert combined["prefix_forwards"] == 1
    assert combined["suffix_forwards"] == 9
    assert combined["orders"] == 3


def test_candidate_batch_changes_do_not_mutate_prefix(tiny):
    _, backbone, _, _, head_tokens, suffixes, device = tiny
    orders = [list(range(5)), list(reversed(range(5))), [2, 0, 4, 1, 3]]
    cache, prefix_len = matched.begin_functional_gdn_prefix(
        backbone, head_tokens, device=device, grad=False
    )
    assert any(
        isinstance(layer, FunctionalLinearAttentionLayer) for layer in cache.layers
    )
    before = _cache_snapshot(cache)
    outputs = []
    for order, batch in zip(orders, (1, 2, 5)):
        states, resource = matched.functional_gdn_states_from_cache(
            backbone,
            cache,
            suffixes,
            order,
            prefix_len,
            **_args(device, candidate_batch=batch),
        )
        dense, _ = matched.dense_independent_states(
            backbone,
            head_tokens,
            suffixes,
            order,
            **_args(device, candidate_batch=batch),
        )
        assert torch.allclose(states, dense, atol=TOL, rtol=0)
        outputs.append(_natural(states, order))
        assert resource["suffix_forwards"] == (5 + batch - 1) // batch
        assert resource["max_sequence_tokens"] == prefix_len + max(map(len, suffixes))
    after = _cache_snapshot(cache)
    assert [(name, index) for name, index, _ in before] == [
        (name, index) for name, index, _ in after
    ]
    for (_, _, old), (_, _, new) in zip(before, after):
        assert torch.equal(old, new), "suffix fork mutated the shared prefix"
    for states in outputs[1:]:
        assert torch.allclose(states, outputs[0], atol=TOL, rtol=0)


def test_backward_reaches_prefix_and_gdn_parameters(tiny):
    _, backbone, _, _, head_tokens, suffixes, device = tiny
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    backbone.zero_grad(set_to_none=True)
    cache, prefix_len = matched.begin_functional_gdn_prefix(
        backbone, head_tokens, device=device, grad=True
    )
    linear = next(
        layer
        for layer in cache.layers
        if isinstance(layer, FunctionalLinearAttentionLayer)
    )
    retained = linear.recurrent_states[0]
    retained.retain_grad()
    orders = [list(range(5)), list(reversed(range(5)))]
    states = [
        matched.functional_gdn_states_from_cache(
            backbone,
            cache,
            suffixes,
            order,
            prefix_len,
            **_args(device, grad=True),
        )[0]
        for order in orders
    ]
    loss = sum(value.square().sum() for value in states)
    loss.backward()
    assert retained.grad is not None
    assert torch.isfinite(retained.grad).all()
    assert float(retained.grad.abs().sum()) > 0
    gradient = backbone.layers[0].linear_attn.out_proj.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0


def test_one_token_suffix_group_is_refused_before_cached_decode(tiny):
    _, backbone, _, _, head_tokens, _, device = tiny
    cache, prefix_len = matched.begin_functional_gdn_prefix(
        backbone, head_tokens, device=device, grad=True
    )
    with pytest.raises(ValueError, match="one-token suffix groups"):
        matched.functional_gdn_states_from_cache(
            backbone,
            cache,
            [[2], [3]],
            [0, 1],
            prefix_len,
            **_args(device, grad=True),
        )


def test_mixed_one_token_suffix_batch_matches_dense_and_backpropagates(tiny):
    _, backbone, _, _, head_tokens, _, device = tiny
    for parameter in backbone.parameters():
        parameter.requires_grad_(True)
    backbone.zero_grad(set_to_none=True)
    cache, prefix_len = matched.begin_functional_gdn_prefix(
        backbone, head_tokens, device=device, grad=True
    )
    suffixes = [[2], [3, 4]]
    functional, _ = matched.functional_gdn_states_from_cache(
        backbone,
        cache,
        suffixes,
        [0, 1],
        prefix_len,
        **_args(device, grad=True),
    )
    dense, _ = matched.dense_independent_states(
        backbone, head_tokens, suffixes, [0, 1], **_args(device, grad=True)
    )
    assert torch.allclose(functional, dense, atol=TOL, rtol=0)
    functional.square().sum().backward()
    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and float(parameter.grad.abs().sum()) > 0
        for parameter in backbone.parameters()
    )


def test_functional_parity_uses_matched_dense_reference(monkeypatch, tmp_path):
    device = _device()
    model = _constructed_model(monkeypatch, tmp_path, device)
    row = matched._parity_case(model, None, _item(), 1e-3)
    assert row["reference"] == "matched_dense_independent_causal_v2"
    assert row["status"] == "PASS"
    assert row["representation_flips"] == 0
    assert row["order_flips"] == 0
    assert row["reference_order_flips"] == 0


def test_functional_batched_execution_is_refused_before_model_load():
    with pytest.raises(ValueError, match="item execution only"):
        matched.CandidateLocalModel(
            "frozen",
            "unused",
            "cpu",
            "float32",
            0,
            representation=matched.FUNCTIONAL_GDN_REPRESENTATION,
            execution="batched",
        )


def test_functional_parity_requires_explicit_tolerance(tmp_path):
    args = matched.build_parser().parse_args(
        [
            "parity",
            "--plan",
            str(tmp_path / "missing.jsonl"),
            "--plan-sha256",
            "0" * 64,
            "--role",
            "train",
            "--dtype",
            "float32",
            "--representation",
            matched.FUNCTIONAL_GDN_REPRESENTATION,
            "--outdir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="explicit --tolerance"):
        matched.parity_command(args)


def test_control_defaults_to_native_and_accepts_functional():
    parser = matched.build_parser()
    base = [
        "control",
        "--plan",
        "unused",
        "--plan-sha256",
        "0" * 64,
        "--role",
        "train",
        "--outdir",
        "unused",
    ]
    assert (
        parser.parse_args(base).representation == matched.SHARED_PREFIX_REPRESENTATION
    )
    assert (
        parser.parse_args(
            base + ["--representation", matched.FUNCTIONAL_GDN_REPRESENTATION]
        ).representation
        == matched.FUNCTIONAL_GDN_REPRESENTATION
    )


def test_direct_model_scores_many_reuses_one_prefix(monkeypatch, tmp_path):
    device = _device()
    model = _constructed_model(monkeypatch, tmp_path, device)
    item = _item()
    orders = [list(range(5)), list(reversed(range(5)))]
    real_begin = matched.begin_functional_gdn_prefix
    calls = []

    def counted_begin(*args, **kwargs):
        calls.append(1)
        return real_begin(*args, **kwargs)

    monkeypatch.setattr(matched, "begin_functional_gdn_prefix", counted_begin)
    scores, resources = model.scores_many(item, orders, grad=False)
    assert len(calls) == 1
    assert resources[0]["prefix_forwards"] == 1
    assert resources[1]["prefix_forwards"] == 0
    head_tokens, suffixes = matched.encode_candidate_texts(model.tok, item)
    for order, actual in zip(orders, scores):
        dense, _ = matched.dense_independent_states(
            model.backbone, head_tokens, suffixes, order, **_args(device)
        )
        with torch.no_grad():
            expected = model._head_scores(dense, order)
        assert torch.allclose(actual, expected, atol=TOL, rtol=0)


def test_direct_lora_scope_uses_only_projections_in_selected_layers(
    monkeypatch, tmp_path
):
    device = _device()
    model = _constructed_model(monkeypatch, tmp_path, device, arm="lora", lora_layers=1)
    assert tuple(model.lora_cfg["targets"]) == matched.ATTENTION_LORA_TARGETS
    adapted = model.adaptation_state()
    assert adapted
    assert all("layers.3." in key for key in adapted)
    assert not any("in_proj" in key for key in adapted)


def test_direct_lora_optimizer_and_checkpoint_round_trip(monkeypatch, tmp_path):
    device = _device()
    model = _constructed_model(monkeypatch, tmp_path, device, arm="lora", lora_layers=2)
    assert set(model.lora_cfg["targets"]) == set(matched.FUNCTIONAL_GDN_LORA_TARGETS)
    assert model.gradient_checkpointing_requested
    assert not model.gradient_checkpointing
    adapted = model.adaptation_state()
    assert any("layers.2." in key for key in adapted)
    assert any("layers.3." in key for key in adapted)
    item = _item()
    orders = [list(range(5)), list(reversed(range(5)))]
    scores, _ = model.scores_many(item, orders, grad=True)
    loss, _, _ = matched.permutation_loss(scores, item["gold"], 0.5)
    loss.backward()
    for layer_index in (2, 3):
        gradients = [
            parameter.grad
            for name, parameter in model.backbone.named_parameters()
            if f"layers.{layer_index}." in name and "lora_" in name
        ]
        assert any(
            gradient is not None
            and torch.isfinite(gradient).all()
            and float(gradient.abs().sum()) > 0
            for gradient in gradients
        )
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.trainable
    )
    optimizers, _ = matched.build_optimizers(
        model, head_lr=1e-3, backbone_lr=1e-3, weight_decay=0.0
    )
    before = {key: value.clone() for key, value in model.adaptation_state().items()}
    assert float(matched.optimizer_step(model, optimizers, 1.0)) > 0
    after = model.adaptation_state()
    assert any(not torch.equal(before[key], after[key]) for key in before)
    model.set_mode(False)
    expected, _ = model.scores(item, list(range(5)), grad=False)
    checkpoint = tmp_path / "functional-lora.pt"
    digest = matched.save_checkpoint(
        model,
        checkpoint,
        step=1,
        train_report={"sha256": "train", "role": "train"},
        selection_report={"sha256": "selection", "role": "model_selection"},
        selection_metrics={"macro_nll": float(loss.detach())},
        schedule_report={"manifest_sha256": "manifest", "content_sha256": "content"},
    )
    assert digest == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    restored, payload = matched.load_checkpoint(
        checkpoint, device=str(device), candidate_batch=2
    )
    assert payload["config"]["representation"] == matched.FUNCTIONAL_GDN_REPRESENTATION
    assert restored.lora_cfg["targets"] == model.lora_cfg["targets"]
    actual, _ = restored.scores(item, list(range(5)), grad=False)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=0)
    for key, value in restored.adaptation_state().items():
        assert torch.equal(value, after[key].cpu())


def test_functional_control_command_runs_direct_models(monkeypatch, tmp_path):
    device = _device()
    _mock_tiny_snapshot(monkeypatch, tmp_path)
    choice = _item()
    noul = dict(
        choice, id="functional-noul", q_type="noul", texts=["no", "yes"], gold=1
    )
    score = dict(
        choice,
        id="functional-score",
        q_type="score",
        texts=["Level 0: low", "Level 1: high"],
        gold=1,
    )
    items = [noul, choice, score]
    monkeypatch.setattr(
        matched,
        "load_plan",
        lambda *args, **kwargs: (items, {"sha256": "fixture"}),
    )
    out = tmp_path / "control"
    args = matched.build_parser().parse_args(
        [
            "control",
            "--plan",
            "unused",
            "--plan-sha256",
            "0" * 64,
            "--role",
            "train",
            "--items",
            "1",
            "--control-ks",
            "4",
            "--repeats",
            "1",
            "--representation",
            matched.FUNCTIONAL_GDN_REPRESENTATION,
            "--model",
            "tiny",
            "--device",
            str(device),
            "--dtype",
            "float32",
            "--seed",
            "7",
            "--candidate-batch",
            "2",
            "--outdir",
            str(out),
        ]
    )
    assert matched.control_command(args) == 0
    result = json.loads((out / "control.json").read_text())
    assert result["status"] == "DIAGNOSTIC"
    assert result["representation"] == matched.FUNCTIONAL_GDN_REPRESENTATION
    assert result["model"]["representation"] == matched.FUNCTIONAL_GDN_REPRESENTATION
    assert result["rows"] == 4
    assert all(
        row["shared_resource"]["representation"]
        == matched.FUNCTIONAL_GDN_REPRESENTATION
        for row in result["cases"]
    )
