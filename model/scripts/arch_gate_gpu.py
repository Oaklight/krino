#!/usr/bin/env python3
"""GPU gate for the unified readouts on a real checkpoint: parity, stability, latency, memory.

One process, one device, one backbone, bf16 unless a cell says otherwise. Every cell runs the same
exact-length synthetic items through ``model.src.unified_runner.score_item``; nothing here times
an estimate. Appends one JSON line per cell so a crash keeps what finished.

Cells
-----
``cost``     per (K, readout): p50/p95 latency (CUDA-synchronised, tokenisation included), items/s,
             tokens/s, peak activation memory, backbone calls and sequences, token count.
``stable``   per (K, readout): top-1 agreement and Spearman between canonical, reverse and shuffled
             display orders (pointwise is the order-free control).
``parity``   bf16 vs fp32 scores on the same items, and tree one-forward vs the exact replicated
             fallback in both precisions.

Items have exactly ``--option-tokens`` tokens per option and ``--state-tokens`` of state, built from
single-token words, so token length is controlled, not assumed (asserted per item).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.src import readout_ops as ro
from model.src import unified_runner as ur
from model.src.backbone import load_causal_lm
from model.src.unified_arch import READOUTS, ContextBudgetError

MODELS = {"base": "Qwen/Qwen3-0.6B-Base", "reranker": "Qwen/Qwen3-Reranker-0.6B"}
LIST_READOUTS = ("pointwise", "panel2", "chain", "tree")
WORDS = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "harbor", "island", "jungle", "kettle", "lantern", "meadow", "nectar", "orchid", "pebble", "quartz", "river", "summit", "timber", "umbra", "velvet", "willow", "xenon", "yonder", "zephyr", "anchor", "beacon", "canyon", "dune", "falcon", "glacier", "horizon", "iris", "jasper", "kernel", "lagoon", "marble", "nomad", "oasis", "prairie", "quiver", "raven", "saddle", "tundra"]


def single_token_words(tok) -> tuple[list[str], list[str]]:
    """``(first, rest)``: ``first`` words are one token bare and spaced, ``rest`` one token spaced.

    Joined as ``first rest rest ...`` the text has exactly one token per word.
    """

    def n(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    rest = [w for w in WORDS if n(f" {w}") == 1]
    first = [w for w in rest if n(w) == 1]
    if len(first) < 3 or len(rest) < 12:
        raise RuntimeError(f"too few single-token words (first={len(first)}, rest={len(rest)})")
    return first, rest


def exact_text(tok, words: tuple[list[str], list[str]], n: int, rng: random.Random) -> str:
    first, rest = words
    text = " ".join([rng.choice(first)] + [rng.choice(rest) for _ in range(n - 1)])
    got = len(tok.encode(text, add_special_tokens=False))
    if got != n:
        raise AssertionError(f"exact_text built {got} tokens, wanted {n}")
    return text


def make_item(
    tok, words, k: int, state_tokens: int, option_tokens: int, seed: int
) -> ur.Item:
    rng = random.Random(f"{seed}:{k}")
    state = exact_text(tok, words, state_tokens, rng)
    seen, opts = set(), []
    while len(opts) < k:
        t = exact_text(tok, words, option_tokens, rng)
        if t not in seen:
            seen.add(t)
            opts.append((f"o{len(opts)}", t))
    return ur.Item(
        f"gate-{seed}-{k}", "choice", state, "Which option is correct?", tuple(opts)
    )


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(q * len(xs)) - 1)]


def spearman(a: list[float], b: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        for i, j in enumerate(order):
            r[j] = float(i)
        return r

    ra, rb = rank(a), rank(b)
    ma, mb = statistics.fmean(ra), statistics.fmean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float("nan")


def argmax(v: list[float]) -> int:
    return max(range(len(v)), key=v.__getitem__)


def sync() -> None:
    torch.cuda.synchronize()


def emit(fh, **row) -> None:
    fh.write(json.dumps(row, sort_keys=True) + "\n")
    fh.flush()


def guarded(fn):
    try:
        return {"status": "ok", **fn()}
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        return {"status": "oom", "detail": str(exc)[:160]}
    except ContextBudgetError as exc:
        return {"status": "over_window", "detail": str(exc)[:200]}
    except ValueError as exc:  # panel-2 code capacity: refusal, never a fallback
        return {"status": "refused", "detail": str(exc)[:200]}


def cost_cell(reader, item, readout, reps, budget_s):
    ur.score_item(reader, item, readout)  # warmup 1
    ur.score_item(reader, item, readout)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times, last = [], None
    deadline = time.perf_counter() + budget_s
    for i in range(reps):
        sync()
        t0 = time.perf_counter()
        last = ur.score_item(reader, item, readout)
        sync()
        times.append(time.perf_counter() - t0)
        if i >= 4 and time.perf_counter() > deadline:
            break
    p50 = statistics.median(times)
    return {
        "reps": len(times),
        "p50_ms": p50 * 1e3,
        "p95_ms": pct(times, 0.95) * 1e3,
        "min_ms": min(times) * 1e3,
        "items_per_s": 1 / p50,
        "tokens_per_s": last.n_tokens / p50,
        "n_tokens": last.n_tokens,
        "calls": last.n_calls,
        "sequences": last.n_sequences,
        "peak_act_gib": (torch.cuda.max_memory_allocated() - base) / 2**30,
    }


def stable_cell(reader, item, readout):
    runs = {
        o: ur.score_item(reader, item, readout, o).scores
        for o in ("canonical", "reverse", "shuffle")
    }
    c = runs["canonical"]
    return {
        "top1_agree_reverse": float(argmax(c) == argmax(runs["reverse"])),
        "top1_agree_shuffle": float(argmax(c) == argmax(runs["shuffle"])),
        "spearman_reverse": spearman(c, runs["reverse"]),
        "spearman_shuffle": spearman(c, runs["shuffle"]),
        "score_std": statistics.pstdev(c),
    }


def load(family: str, dtype):
    model, tok = load_causal_lm(MODELS[family], device="cuda", dtype=dtype)
    return model, tok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=sorted(MODELS), required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 8, 32, 128, 256, 512])
    ap.add_argument("--readouts", nargs="+", default=list(LIST_READOUTS))
    ap.add_argument("--state-tokens", type=int, default=128)
    ap.add_argument("--option-tokens", type=int, default=16)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--cell-budget-s", type=float, default=60.0)
    ap.add_argument("--stability-items", type=int, default=8)
    ap.add_argument("--parity-ks", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--parity-items", type=int, default=4)
    ap.add_argument("--skip-cost", action="store_true", help="parity and stability only (safe on a shared GPU)")
    ap.add_argument("--code-commit", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for r in args.readouts:
        if r not in READOUTS or r not in LIST_READOUTS:
            raise SystemExit(f"readout {r!r} not supported by the frozen gate")

    model, tok = load(args.family, torch.bfloat16)
    reader = ur.UnifiedReader(model, tok)
    words = single_token_words(tok)
    meta = {
        "family": args.family,
        "model": MODELS[args.family],
        "dtype": "bfloat16",
        "code_commit": args.code_commit,
        "attn_implementation": ro.attn_implementation(model),
        "torch": torch.__version__,
        "window": reader.window,
        "state_tokens": args.state_tokens,
        "option_tokens": args.option_tokens,
        "devices": 1,
        "weights_dtype_param0": str(next(model.parameters()).dtype),
    }
    if meta["attn_implementation"] != "sdpa":
        raise SystemExit(
            f"tree guard: attention is {meta['attn_implementation']}, expected sdpa"
        )
    out = open(args.output, "a")
    emit(out, cell="meta", **meta)

    for k in args.ks:
        item = make_item(tok, words, k, args.state_tokens, args.option_tokens, 0)
        for readout in args.readouts:
            if not args.skip_cost:
                res = guarded(
                    lambda: cost_cell(reader, item, readout, args.reps, args.cell_budget_s)
                )
                emit(out, cell="cost", family=args.family, k=k, readout=readout, **res)
                print(
                    "cost",
                    args.family,
                    k,
                    readout,
                    res.get("status"),
                    round(res.get("p50_ms", 0), 1),
                    flush=True,
                )
            n_items = (
                args.stability_items if k <= 128 else max(2, args.stability_items // 4)
            )
            rows = []
            for s in range(n_items):
                it = make_item(
                    tok, words, k, args.state_tokens, args.option_tokens, 100 + s
                )
                r = guarded(lambda: stable_cell(reader, it, readout))
                if r["status"] != "ok":
                    rows = [r]
                    break
                rows.append(r)
            if rows[0]["status"] != "ok":
                emit(
                    out,
                    cell="stable",
                    family=args.family,
                    k=k,
                    readout=readout,
                    **rows[0],
                )
            else:
                agg = {
                    key: statistics.fmean(r[key] for r in rows)
                    for key in rows[0]
                    if key != "status"
                }
                emit(
                    out,
                    cell="stable",
                    family=args.family,
                    k=k,
                    readout=readout,
                    status="ok",
                    n_items=len(rows),
                    **agg,
                )
            torch.cuda.empty_cache()

    # parity: tree vs exact replicated fallback, and bf16 vs fp32 end to end
    del reader
    models = {"bfloat16": model}
    del model
    gc.collect()
    models["float32"], _ = load(args.family, torch.float32)
    for dtype_name, m in models.items():
        rd = ur.UnifiedReader(m, tok)
        for k in args.parity_ks:
            item = make_item(tok, words, k, args.state_tokens, args.option_tokens, 7)
            names = ur.lh.stable_ids(k)
            layout = ur.lh.layout_list_score(
                item.state,
                item.instructions,
                [t for _, t in item.options],
                names,
                list(range(k)),
                "tree",
            )
            ids, spans = ur._tokenize(rd, layout)
            slots = layout.slot_indices()
            prefix = spans[slots[0]][0]
            widths = [spans[i][1] - spans[i][0] for i in slots]
            with torch.no_grad():
                a = ro.forward_tree(m, ids, prefix, widths)
                b = ro.forward_tree_replicated(m, ids, prefix, widths, chunk=16)
            za = ro.yes_no_margin(a, rd.weight, rd.yes_sp, rd.no_sp)
            zb = ro.yes_no_margin(b, rd.weight, rd.yes_sp, rd.no_sp)
            emit(
                out,
                cell="parity_tree_vs_replicated",
                family=args.family,
                dtype=dtype_name,
                k=k,
                max_abs_hidden=float((a.float() - b.float()).abs().max()),
                max_abs_margin=float((za - zb).abs().max()),
                margin_scale=float(zb.abs().max()),
                top1_agree=float(argmax(za.tolist()) == argmax(zb.tolist())),
            )
    r16, r32 = (
        ur.UnifiedReader(models["bfloat16"], tok),
        ur.UnifiedReader(models["float32"], tok),
    )
    for k in args.parity_ks:
        for readout in args.readouts:
            diffs, agree, spear = [], [], []
            for s in range(args.parity_items):
                it = make_item(
                    tok, words, k, args.state_tokens, args.option_tokens, 200 + s
                )
                res = guarded(
                    lambda: {
                        "a": ur.score_item(r16, it, readout).scores,
                        "b": ur.score_item(r32, it, readout).scores,
                    }
                )
                if res["status"] != "ok":
                    emit(
                        out,
                        cell="parity_bf16_vs_fp32",
                        family=args.family,
                        k=k,
                        readout=readout,
                        **res,
                    )
                    break
                a, b = res["a"], res["b"]
                diffs.append(
                    max(abs(x - y) for x, y in zip(a, b))
                    / max(1e-9, max(abs(y) for y in b))
                )
                agree.append(float(argmax(a) == argmax(b)))
                spear.append(spearman(a, b))
            else:
                emit(
                    out,
                    cell="parity_bf16_vs_fp32",
                    family=args.family,
                    k=k,
                    readout=readout,
                    status="ok",
                    n_items=len(diffs),
                    max_rel_diff=max(diffs),
                    top1_agree=statistics.fmean(agree),
                    spearman=statistics.fmean(spear),
                )
    emit(out, cell="done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
