#!/usr/bin/env python3
"""Read-only LSA compatibility and small-K profile on a CUDA device.

Runs the exact archived LSA/SGLang sources. It does not train a model or alter
source files. Forward timings are diagnostic on this device, not SM70 claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

import torch

LSA_ROOT = Path("results/lsa_compat_profile_20261225/sources/lsa-sm70")
SGLANG_ROOT = Path("results/lsa_compat_profile_20261225/sources/sglang/python")
sys.path.insert(0, str(LSA_ROOT))
sys.path.insert(0, str(SGLANG_ROOT))

from lsa_sm70.reference import build_buckets, read as reference_read
from lsa_sm70.selection import select_lists
from lsa_sm70.kernels import select_lists_triton


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(rows: int, dim: int, seed: int, device: str = "cuda", grad: bool = False) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randn(rows, dim, generator=generator).to(device)
    values = values / values.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return values.requires_grad_(grad)


def dense_gather(q, keys, values, lists, lengths, scale):
    rows, heads, dim = q.shape
    kv_heads = keys.shape[1]
    group = heads // kv_heads
    out = torch.zeros(rows, heads, values.shape[-1], dtype=torch.float32, device=q.device)
    for row in range(rows):
        count = int(lengths[row])
        slots = lists[row, :count].long()
        k = keys[slots].float()
        v = values[slots].float()
        query = q[row].float().view(kv_heads, group, dim)
        logits = torch.einsum("kgd,jkd->jkg", query, k) * scale
        probs = torch.softmax(logits, dim=0)
        merged = torch.einsum("jkg,jkd->kgd", probs, v)
        out[row] = merged.reshape(heads, -1)
    return out


def timed(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return {"median_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples), "samples_ms": samples}


def install_minimal_sglang_namespaces():
    """Avoid unrelated package-init dependencies; load the exact kernel module."""
    for name, relative in (
        ("sglang", "sglang"),
        ("sglang.kernels", "sglang/kernels"),
        ("sglang.kernels.ops", "sglang/kernels/ops"),
        ("sglang.kernels.ops.attention", "sglang/kernels/ops/attention"),
        ("sglang.srt", "sglang/srt"),
        ("sglang.srt.utils", "sglang/srt/utils"),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(SGLANG_ROOT / relative)]
        sys.modules[name] = module
    utils = sys.modules["sglang.srt.utils"]
    utils.get_device_core_count = lambda device_index=0: torch.cuda.get_device_properties(device_index).multi_processor_count
    utils.is_gfx95_supported = lambda: False
    utils.is_gfx1250_supported = lambda: False
    utils.is_hip = lambda: False


def backward_probe(fn, tensors):
    try:
        result = fn()
        requires = bool(getattr(result, "requires_grad", False))
        grad_fn = type(getattr(result, "grad_fn", None)).__name__ if getattr(result, "grad_fn", None) is not None else None
        record = {"forward_ok": True, "output_requires_grad": requires, "grad_fn": grad_fn}
        if not requires:
            record.update({"backward_ok": False, "error": "output does not require grad and has no grad_fn"})
            return record
        result.float().square().mean().backward()
        record["backward_ok"] = True
        record["gradient_nonzero"] = {name: bool(tensor.grad is not None and bool(tensor.grad.abs().sum())) for name, tensor in tensors.items()}
        return record
    except Exception as error:
        return {"forward_ok": False, "backward_ok": False, "error_type": type(error).__name__, "error": str(error)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", default="64,128,256,512,1024")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()
    contexts = [int(value) for value in args.contexts.split(",")]
    device = torch.device("cuda:0")
    capability = torch.cuda.get_device_capability(device)
    report = {
        "schema": "krino.lsa_compat_profile/v1",
        "device": {"name": "generic CUDA device", "capability": list(capability), "target_capability": [7, 0], "architecture_match": capability == (7, 0)},
        "torch_version": torch.__version__,
        "triton_version": __import__("triton").__version__,
        "sources": {
            "lsa_root": str(LSA_ROOT),
            "lsa_head": "ea9264aaee22f8f62d60082fa09841f1a56ccfcf",
            "sglang_root": str(SGLANG_ROOT),
            "sglang_head": "acdd659c5727f1eab80c3d16b87821fb92094e9d",
            "files": {str(path.relative_to(LSA_ROOT)): sha(path) for path in sorted(LSA_ROOT.glob("lsa_sm70/*.py"))},
            "decode_attention_sha256": sha(SGLANG_ROOT / "sglang/kernels/ops/attention/decode_attention.py"),
        },
        "backward": {},
        "small_k": [],
        "limitations": [],
    }
    index_dim = 16
    head_dim = 64
    kv_heads = 2
    query_heads = 4
    scale = head_dim ** -0.5
    sizes = dict(pool_size=4, bucket_size=8, bucket_cap=16, cluster_block_size=64)

    # Pure torch selection has integer outputs by design; test the differentiable gather separately.
    keys = unit(64, index_dim, 10)
    queries = unit(4, index_dim, 11, grad=True)
    positions = torch.arange(60, 64, device=device, dtype=torch.int64)
    buckets = build_buckets(keys, **sizes)
    report["backward"]["torch_selection"] = backward_probe(
        lambda: select_lists(queries, positions, buckets, top_p=4, top_k=8, sink_size=2, window_size=16, use_kernels=False),
        {"index_queries": queries},
    )
    report["backward"]["triton_selection"] = backward_probe(
        lambda: select_lists_triton(queries, positions, buckets, top_p=4, top_k=8, sink_size=2, window_size=16),
        {"index_queries": queries},
    )

    install_minimal_sglang_namespaces()
    from lsa_sm70.read import lsa_sparse_read

    q = unit(4 * query_heads, head_dim, 12, grad=True).view(4, query_heads, head_dim)
    q.retain_grad()
    k_buffer = unit(64 * kv_heads, head_dim, 13, grad=True).view(64, kv_heads, head_dim)
    k_buffer.retain_grad()
    v_buffer = unit(64 * kv_heads, head_dim, 14, grad=True).view(64, kv_heads, head_dim)
    v_buffer.retain_grad()
    lists = torch.tensor([[0, 1, 2, -1], [3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13, 14]], device=device, dtype=torch.int32)
    lengths = torch.tensor([3, 4, 4, 4], device=device, dtype=torch.int32)
    report["backward"]["sglang_decode_read"] = backward_probe(
        lambda: lsa_sparse_read(q, k_buffer, v_buffer, lists, lengths, scale),
        {"q": q, "k_buffer": k_buffer, "v_buffer": v_buffer},
    )
    report["backward"]["torch_dense_gather"] = backward_probe(
        lambda: dense_gather(q, k_buffer, v_buffer, lists, lengths, scale),
        {"q": q, "k_buffer": k_buffer, "v_buffer": v_buffer},
    )

    for context in contexts:
        keys = unit(context, index_dim, 100 + context)
        queries = unit(args.batch, index_dim, 200 + context)
        positions = torch.arange(context - args.batch, context, device=device, dtype=torch.int64)
        buckets = build_buckets(keys, **sizes)
        top_p = min(4, max(1, buckets.bucket_centroids.shape[0]))
        top_k = min(8, context)
        window = min(16, context)
        sink = min(2, context)
        row = {"context": context, "batch": args.batch, "bucket_count": int(buckets.bucket_centroids.shape[0]), "top_p": top_p, "top_k": top_k, "window_size": window, "sink_size": sink}
        row["build_buckets"] = timed(lambda: build_buckets(keys, **sizes), iters=args.iters)
        row["torch_select"] = timed(lambda: select_lists(queries, positions, buckets, top_p=top_p, top_k=top_k, sink_size=sink, window_size=window, use_kernels=False), iters=args.iters)
        row["triton_select"] = timed(lambda: select_lists_triton(queries, positions, buckets, top_p=top_p, top_k=top_k, sink_size=sink, window_size=window), iters=args.iters)
        lists, lengths = select_lists_triton(queries, positions, buckets, top_p=top_p, top_k=top_k, sink_size=sink, window_size=window)
        expected, expected_lengths = reference_read(queries.cpu(), positions.cpu(), build_buckets(keys.cpu(), **sizes), top_p=top_p, top_k=top_k, sink_size=sink, window_size=window)
        row["selection_matches_reference"] = bool(torch.equal(lists.cpu(), expected) and torch.equal(lengths.cpu(), expected_lengths))
        attention_q = unit(args.batch * query_heads, head_dim, 300 + context).view(args.batch, query_heads, head_dim)
        attention_k = unit(context * kv_heads, head_dim, 400 + context).view(context, kv_heads, head_dim)
        attention_v = unit(context * kv_heads, head_dim, 500 + context).view(context, kv_heads, head_dim)
        row["sglang_read"] = timed(lambda: lsa_sparse_read(attention_q, attention_k, attention_v, lists, lengths, scale), iters=args.iters)
        row["torch_gather"] = timed(lambda: dense_gather(attention_q, attention_k, attention_v, lists, lengths, scale), iters=args.iters)
        with torch.no_grad():
            actual = lsa_sparse_read(attention_q, attention_k, attention_v, lists, lengths, scale)
            expected_out = dense_gather(attention_q, attention_k, attention_v, lists, lengths, scale)
        row["read_max_abs_diff"] = float((actual.float() - expected_out).abs().max())
        row["read_allclose_2e-2"] = bool(torch.allclose(actual.float(), expected_out, atol=2e-2, rtol=2e-2))
        report["small_k"].append(row)
        print(json.dumps(row), flush=True)

    report["limitations"] = [
        "The archived LSA package targets SM70/V100; this probe runs on SM90 and is not an SM70 validation.",
        "The SGLang package initializer was bypassed only to avoid unrelated missing dependencies; the exact decode_attention.py kernel module was executed.",
        "Integer selection outputs and decode forward outputs have no autograd graph in the executed versions; no backward kernel compatibility is claimed.",
        "Small-K timings are diagnostic on the probe device and are not directly comparable to the archived V100 measurements.",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(args.out), "backward": report["backward"], "rows": len(report["small_k"])}), flush=True)


if __name__ == "__main__":
    main()
