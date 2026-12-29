"""Isolated tests for explicit eager GDN primitives."""
import os
import pytest
torch = pytest.importorskip("torch")
import torch.nn.functional as F
from model.src.functional_gdn_primitives import causal_conv_step, recurrent_delta_rule

DEVICE = os.environ.get("KRINO_TEST_DEVICE", "cpu")


def test_convolution_segmented_and_backward():
    torch.manual_seed(10)
    x = torch.randn(2, 3, 7, device=DEVICE, requires_grad=True)
    w = torch.randn(3, 4, device=DEVICE, requires_grad=True)
    state = torch.randn(2, 3, 4, device=DEVICE, requires_grad=True)
    snapshot = state.detach().clone()
    out, final = causal_conv_step(x, state, w)
    a, fork = causal_conv_step(x[..., :3], state, w)
    b, segmented = causal_conv_step(x[..., 3:], fork, w)
    reference = F.silu(F.conv1d(torch.cat((state, x), -1), w[:, None], groups=3)[..., -7:])
    torch.testing.assert_close(out, reference)
    torch.testing.assert_close(torch.cat((a, b), -1), out)
    torch.testing.assert_close(segmented, final)
    torch.testing.assert_close(state, snapshot)
    grads = torch.autograd.grad(out.sum() + final.sum(), (x, w, state), retain_graph=True)
    other = torch.autograd.grad(a.sum() + b.sum() + segmented.sum(), (x, w, state))
    for left, right in zip(grads, other):
        torch.testing.assert_close(left, right)


def test_delta_reference_backward_and_fork_isolation():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module
    # Unwrap the reference before invoking it so installed dynamic kernels cannot dispatch.
    reference = module.torch_recurrent_gated_delta_rule
    while hasattr(reference, "__wrapped__"):
        reference = reference.__wrapped__
    torch.manual_seed(11)
    shapes = [(2, 5, 2, 3), (2, 5, 2, 3), (2, 5, 2, 4), (2, 5, 2), (2, 5, 2), (2, 2, 3, 4)]
    inputs = [torch.randn(s, device=DEVICE, requires_grad=True) for s in shapes]
    q, k, v, g, beta, state = inputs
    before = state.detach().clone()
    actual, final = recurrent_delta_rule(q, k, v, g, beta, state)
    expected, expected_final = reference(q, k, v, g, beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(final, expected_final, atol=2e-6, rtol=2e-5)
    first, fork = recurrent_delta_rule(q[:, :2], k[:, :2], v[:, :2], g[:, :2], beta[:, :2], state)
    second, end = recurrent_delta_rule(q[:, 2:], k[:, 2:], v[:, 2:], g[:, 2:], beta[:, 2:], fork)
    torch.testing.assert_close(torch.cat((first, second), 1), actual)
    torch.testing.assert_close(end, final)
    torch.testing.assert_close(state, before)
    grads = torch.autograd.grad(actual.sum() + final.sum(), inputs, retain_graph=True)
    refs = torch.autograd.grad(expected.sum() + expected_final.sum(), inputs)
    for left, right in zip(grads, refs):
        torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)


def test_invalid_shapes():
    with pytest.raises(ValueError):
        causal_conv_step(torch.zeros(1, 2, 0), torch.zeros(1, 2, 3), torch.zeros(2, 3))
    with pytest.raises(ValueError):
        recurrent_delta_rule(torch.zeros(1, 0, 2, 3), torch.zeros(1, 0, 2, 3), torch.zeros(1, 0, 2, 4), torch.zeros(1, 0, 2), torch.zeros(1, 0, 2))
