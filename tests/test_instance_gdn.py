"""Instance-owned GDN forward and functional cache regression."""
import copy
import os

import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from model.src.functional_hybrid_cache import functional_hybrid_cache
from model.src.instance_gdn import install_instance_gdn

DEVICE = os.getenv("KRINO_TEST_DEVICE", "cpu")


def make_layer():
    config = Qwen3_5TextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=4,
        linear_value_head_dim=4, linear_conv_kernel_dim=4, layer_types=["linear_attention"])
    return config, qwen.Qwen3_5GatedDeltaNet(config, 0).to(DEVICE)


@pytest.mark.parametrize("patch_before_install", [False, True])
def test_instance_forward_backward_and_global_independence(monkeypatch, patch_before_install):
    torch.manual_seed(7)
    config, reference = make_layer()
    local = copy.deepcopy(reference)
    if not patch_before_install:
        install_instance_gdn(local)
    x = torch.randn(2, 5, 16, device=DEVICE, requires_grad=True)
    expected = reference(x)
    expected_grads = torch.autograd.grad(expected.square().sum(), (x, *reference.parameters()))
    def fail(*args, **kwargs):
        raise AssertionError("global dispatch reached")
    for name in ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
        monkeypatch.setattr(qwen, name, fail)
    if patch_before_install:
        install_instance_gdn(local)
    actual = local(x)
    grads = torch.autograd.grad(actual.square().sum(), (x, *local.parameters()))
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)
    for a, b in zip(grads, expected_grads):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-3)
    cache = functional_hybrid_cache(config)
    first = local(x[:, :3], cache_params=cache)
    saved = cache.get_recurrent_state(0)
    saved_conv = cache.get_conv_state(0)
    snapshot = saved.detach().clone()
    conv_snapshot = saved_conv.detach().clone()
    second = local(x[:, 3:4], cache_params=cache)
    third = local(x[:, 4:], cache_params=cache)
    torch.testing.assert_close(torch.cat((first, second, third), 1), actual, atol=3e-5, rtol=3e-4)
    assert saved.data_ptr() != cache.get_recurrent_state(0).data_ptr()
    assert saved_conv.data_ptr() != cache.get_conv_state(0).data_ptr()
    torch.testing.assert_close(saved, snapshot)
    torch.testing.assert_close(saved_conv, conv_snapshot)
    torch.autograd.grad((first.square().sum() + second.square().sum() + third.square().sum()), (x, *local.parameters()))
    with pytest.raises(ValueError):
        local(x, cache_params=__import__("transformers").DynamicCache(config=config))
    with pytest.raises(ValueError):
        local(x, cu_seq_lens_q=torch.tensor([0, 5]))
