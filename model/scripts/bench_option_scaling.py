"""Latency and peak-memory scaling of large option sets, by layout, on synthetic token tensors.

Compares, for one item with a ``--context-tokens`` context and K options of
``--option-tokens`` tokens each (random ids; no data, no accuracy):

  joint          Decision V1: one forward over context + K * (option + [CEND]) + [DECIDE]
                 on the bare backbone, K marker states gathered (what training/serving uses).
  joint_legacy   the v0 CausalLM path: same sequence, LM-head logits for every position and
                 ``output_hidden_states=True`` (kept to show the memory it costs at large K).
  pointwise      K independent forwards of ``context + option`` in micro-batches of
                 ``--pointwise-chunk`` (the native-reranker layout; options never see each other).
  pointwise_prefix
                 the context encoded once, its KV cache repeated for each micro-batch of options
                 (shared-prefix layout; options still never see each other).

Every cell is timed with CUDA events after warmup and reports peak allocated GiB. A cell
that does not fit the model window is recorded as ``over_window`` and not run; a cell that
runs out of memory is recorded as ``oom``. Nothing is truncated to make a cell run.

    CUDA_VISIBLE_DEVICES=7 python -m model.scripts.bench_option_scaling --output OUT.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics

import torch

from model.src.joint_decision_model import load_joint_backbone
from model.src.joint_variants import load_bare_backbone
from model.src.option_budget import option_budget

MARKERS = ["[CEND]", "[DECIDE]"]


def _timed(fn, warmup: int, reps: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return {
        "ms_p50": times[len(times) // 2],
        "ms_mean": statistics.fmean(times),
        "peak_total_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_activation_gib": (torch.cuda.max_memory_allocated() - base) / 2**30,
    }


def _joint_inputs(k, ctx, opt, cend, decide, vocab, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.randint(5, vocab - 3, (1, ctx + k * (opt + 1) + 1), generator=g)
    pos = ctx + (torch.arange(k) + 1) * (opt + 1) - 1
    ids[0, pos] = cend
    ids[0, -1] = decide
    return ids.to(device), pos.view(1, k).to(device)


@torch.no_grad()
def run_cell(layout, model, extra, k, ctx, opt, args, device):
    vocab = model.get_input_embeddings().weight.shape[0]
    cend, decide = extra["cend"], extra["decide"]
    if layout in ("joint", "joint_legacy"):
        ids, pos = _joint_inputs(k, ctx, opt, cend, decide, vocab, device)
        mask = torch.ones_like(ids)
        if layout == "joint":
            def fn():
                h = model(input_ids=ids, attention_mask=mask).last_hidden_state
                return torch.gather(h, 1, pos.unsqueeze(-1).expand(1, k, h.shape[-1]))
        else:
            def fn():
                h = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
                return torch.gather(h, 1, pos.unsqueeze(-1).expand(1, k, h.shape[-1]))
        return _timed(fn, args.warmup, args.reps)

    g = torch.Generator(device="cpu").manual_seed(1)
    context = torch.randint(5, vocab - 3, (1, ctx), generator=g).to(device)
    options = torch.randint(5, vocab - 3, (k, opt + 1), generator=g).to(device)
    chunk = args.pointwise_chunk
    if layout == "pointwise":
        def fn():
            for i in range(0, k, chunk):
                o = options[i : i + chunk]
                ids = torch.cat([context.expand(o.shape[0], -1), o], dim=1)
                model(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state[:, -1]
        return _timed(fn, args.warmup, args.reps)

    def fn():  # pointwise_prefix
        prefix = model(input_ids=context, attention_mask=torch.ones_like(context), use_cache=True)
        for i in range(0, k, chunk):
            o = options[i : i + chunk]
            cache = copy.deepcopy(prefix.past_key_values)
            cache.batch_repeat_interleave(o.shape[0])
            full = torch.ones(o.shape[0], ctx + o.shape[1], dtype=torch.long, device=device)
            model(input_ids=o, attention_mask=full, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    return _timed(fn, args.warmup, args.reps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 8, 32, 64, 128, 255, 256, 512])
    ap.add_argument("--context-tokens", type=int, default=1024)
    ap.add_argument("--option-tokens", type=int, nargs="+", default=[16])
    ap.add_argument("--layouts", nargs="+", default=["joint", "joint_legacy", "pointwise", "pointwise_prefix"])
    ap.add_argument("--pointwise-chunk", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    device = "cuda"
    dtype = torch.bfloat16
    rows = []
    loaders = {}
    bare, tok, mids, info = load_bare_backbone(args.model, MARKERS, dtype, device)
    window = int(bare.config.max_position_embeddings)
    loaders["bare"] = (bare.eval(), {"cend": mids[0], "decide": mids[1]})
    if "joint_legacy" in args.layouts:
        lm, _, cend, decide = load_joint_backbone(args.model, dtype=dtype, device=device)
        loaders["legacy"] = (lm.eval(), {"cend": cend, "decide": decide})

    for opt in args.option_tokens:
        for k in args.ks:
            b = option_budget(args.context_tokens, [opt] * k)
            for layout in args.layouts:
                row = {
                    "layout": layout, "k": k, "context_tokens": args.context_tokens, "option_tokens": opt,
                    "joint_tokens": b.joint_tokens, "window": window,
                    "forwards": b.pointwise_forwards if layout.startswith("pointwise") else 1,
                    "attention_pairs": {
                        "joint": b.joint_attention_pairs, "joint_legacy": b.joint_attention_pairs,
                        "pointwise": b.pointwise_attention_pairs, "pointwise_prefix": b.shared_prefix_attention_pairs,
                    }[layout],
                }
                if b.joint_tokens > window and layout.startswith("joint"):
                    row["status"] = "over_window"
                else:
                    model, extra = loaders["legacy" if layout == "joint_legacy" else "bare"]
                    try:
                        row.update(run_cell(layout, model, extra, k, args.context_tokens, opt, args, device))
                        row["status"] = "ok"
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        row["status"] = "oom"
                    except Exception as exc:  # recorded, not hidden
                        torch.cuda.empty_cache()
                        row["status"] = f"error: {type(exc).__name__}: {str(exc)[:200]}"
                rows.append(row)
                print({x: (round(v, 2) if isinstance(v, float) else v) for x, v in row.items() if x != "attention_pairs"}, flush=True)

    out = {
        "model": args.model, "dtype": "bfloat16", "window_max_position_embeddings": window,
        "attn_implementation": getattr(bare.config, "_attn_implementation", None),
        "device_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "warmup": args.warmup, "reps": args.reps, "pointwise_chunk": args.pointwise_chunk,
        "note": "synthetic random token ids; latency and memory only, no accuracy",
        "results": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
