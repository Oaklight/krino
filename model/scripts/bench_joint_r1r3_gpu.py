"""Single-forward latency / throughput / memory benchmark for the R1-R3 variants.

Measures the model forward plus readout on synthetic token tensors (random
ids, ``[CEND]`` after every candidate, ``[DECIDE]`` last), so tokenizer and
collation time are excluded and no data is touched. Timing uses CUDA events
after a warmup, with ``torch.cuda.synchronize`` around each measurement; the
older ``bench_decision_v1_latency`` uses ``perf_counter`` without a sync and
must not be used for GPU numbers.

Variants (same backbone weights, bf16):
  frozen_linear   r1 head      frozen backbone
  frozen_joint    r2 head      frozen backbone
  lora_joint      r3           LoRA adapters live (unmerged)
  lora_merged     r3           adapters folded into the base weights
  legacy_v0       v0 JointDecisionModel: CausalLM with LM-head logits and
                  output_hidden_states (kept to quantify what the bare
                  backbone saves; it is NOT one of the matrix arms)

Every measured call asserts the backbone ran exactly once. Latency numbers
here are for the readout path and say nothing about accuracy.

    python -m model.scripts.bench_joint_r1r3_gpu --output OUT.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch

from model.src.joint_decision_model import JointDecisionModel, load_joint_backbone
from model.src.joint_variants import ARMS, build_arm_model, load_bare_backbone
from model.src.lora import merge_lora
from model.training.joint_r1r3 import collect_provenance

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARKERS = ["[CEND]", "[DECIDE]"]
CAND_TOKENS = 16
LORA = {
    "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "rank": 16,
    "alpha": 32,
    "dropout": 0.0,
    "last_n_layers": 8,
}


def make_inputs(
    batch: int,
    n_cand: int,
    seq_len: int,
    cend_id: int,
    decide_id: int,
    vocab: int,
    device,
    seed: int = 0,
):
    """Random ids with the decision-v1 layout; the context fills whatever the candidates leave."""
    tail = n_cand * (CAND_TOKENS + 1) + 1
    ctx = seq_len - tail
    if ctx < 1:
        raise ValueError(f"seq_len {seq_len} cannot hold {n_cand} candidates ({tail} tail tokens)")
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, min(vocab, 100000), (batch, seq_len), generator=g)
    positions = [ctx + (j + 1) * (CAND_TOKENS + 1) - 1 for j in range(n_cand)]
    for p in positions:
        ids[:, p] = cend_id
    ids[:, -1] = decide_id
    return (
        ids.to(device),
        torch.ones(batch, seq_len, dtype=torch.long, device=device),
        torch.tensor(positions, device=device).unsqueeze(0).expand(batch, -1).contiguous(),
        torch.ones(batch, n_cand, dtype=torch.bool, device=device),
        torch.full((batch,), seq_len - 1, dtype=torch.long, device=device),
    )


def _count_forwards(backbone: torch.nn.Module):
    counter = {"n": 0}
    handle = backbone.register_forward_hook(lambda *_: counter.__setitem__("n", counter["n"] + 1))
    return counter, handle


@torch.no_grad()
def measure(model, backbone, inputs, warmup: int, reps: int) -> dict:
    counter, handle = _count_forwards(backbone)
    try:
        for _ in range(warmup):
            model(*inputs)
        torch.cuda.synchronize()
        counter["n"] = 0
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            model(*inputs)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        if counter["n"] != reps:
            raise AssertionError(f"backbone ran {counter['n']} times for {reps} calls: not single-forward")
        peak = torch.cuda.max_memory_allocated()
    finally:
        handle.remove()
    times.sort()
    batch = inputs[0].shape[0]
    return {
        "forward_ms_p50": times[len(times) // 2],
        "forward_ms_p95": times[min(len(times) - 1, int(0.95 * len(times)))],
        "forward_ms_mean": statistics.fmean(times),
        "items_per_s": batch / (statistics.fmean(times) / 1000),
        "tokens_per_s": batch * inputs[0].shape[1] / (statistics.fmean(times) / 1000),
        "peak_activation_gib": (peak - base_mem) / 2**30,
        "peak_total_gib": peak / 2**30,
        "backbone_calls_per_forward": counter["n"] // reps,
    }


def run(args) -> dict:
    device = "cuda"
    dtype = torch.bfloat16
    rows = []
    grid = [(b, n, s) for s in args.seq_lens for n in args.candidate_counts for b in args.batch_sizes]

    def bench_variant(name, model, backbone, cend_id, decide_id, vocab):
        for b, n, s in grid:
            if n * (CAND_TOKENS + 1) + 2 > s:
                continue  # candidates alone would not fit; cell is not defined
            try:
                inputs = make_inputs(b, n, s, cend_id, decide_id, vocab, device)
                row = measure(model, backbone, inputs, args.warmup, args.reps)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = {"error": "oom"}
            rows.append(
                {
                    "variant": name,
                    "batch_size": b,
                    "num_candidates": n,
                    "seq_len": s,
                    "reps": args.reps,
                    **row,
                }
            )
            print(
                name,
                b,
                n,
                s,
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()},
                flush=True,
            )

    def fresh_bare():
        return load_bare_backbone(args.model, MARKERS, dtype, device)

    for name, arm in (("frozen_linear", "r1"), ("frozen_joint", "r2")):
        backbone, tok, mids, info = fresh_bare()
        model = build_arm_model(ARMS[arm], backbone, info["hidden_size"], mids, seed=0, device=device)
        bench_variant(name, model.eval(), backbone, mids[0], mids[1], len(tok))
        del model, backbone
        torch.cuda.empty_cache()

    backbone, tok, mids, info = fresh_bare()
    model = build_arm_model(
        ARMS["r3"],
        backbone,
        info["hidden_size"],
        mids,
        seed=0,
        lora=LORA,
        device=device,
    )
    bench_variant("lora_joint", model.eval(), backbone, mids[0], mids[1], len(tok))
    merged = merge_lora(model.backbone)
    bench_variant("lora_merged", model.eval(), backbone, mids[0], mids[1], len(tok))
    del model, backbone
    torch.cuda.empty_cache()

    if not args.skip_legacy:
        lm, tok, cend_id, decide_id = load_joint_backbone(args.model, dtype=dtype, device=device)
        legacy = JointDecisionModel(lm, lm.config.hidden_size, abstention=False).to(device).eval()
        bench_variant("legacy_v0", legacy, lm, cend_id, decide_id, len(tok))

    return {
        "model": args.model,
        "dtype": "bfloat16",
        "merged_lora_layers": merged,
        "candidate_tokens_each": CAND_TOKENS,
        "warmup": args.warmup,
        "reps": args.reps,
        "device_name": torch.cuda.get_device_name(0),
        "provenance": collect_provenance(REPO_ROOT),
        "note": "readout-path latency on synthetic token tensors; no accuracy or data involved",
        "results": rows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--candidate-counts", type=int, nargs="+", default=[4, 8, 32])
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--skip-legacy", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        print("CUDA required", file=sys.stderr)
        return 2
    out = run(args)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
