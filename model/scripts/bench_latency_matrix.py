#!/usr/bin/env python3
"""Latency/length matrix for the 0.6B readout arms: inference, training, quality.

Modes (one process, one GPU, run in this order):

``validate``  Equivalence checks the optimised variants depend on: a shared
              prefix KV cache and a padded batch reproduce the sequential
              prompts, the tree mask reproduces the pilot's, and exact-length
              text really has the stated length.
``matrix``    Inference latency over context x per-option length x K for the
              native pointwise scorer, panel-2, marker, list-then-score chain
              and tree, and the full pairwise pipeline (tree + top-3 + six
              comparison forwards) with two labelled optimisations.
``train``     One optimiser step at K=256: forward, backward and optimiser
              time and peak memory for chain, tree and the joint marker, with
              and without gradient checkpointing.  Never a training run.
``quality``   Pairwise top-3 recall, order sensitivity and chain-vs-tree on
              JevBench and on K-expanded items.
``report``    Markdown tables from the JSONL a prior run wrote.

Every arm is the pilot's own function (``lmhead_pilot``), wrapped in a reader
that counts the backbone forwards, the tokens it actually processed (padding
included), tokenisation time and GPU event time.  Nothing here times an
estimate.  Latency depends on shapes, not on the words, so each cell times one
seeded synthetic item repeatedly; the tokenised prompt is rebuilt every
repetition because tokenisation is part of end-to-end latency.

"Forward" cost is never "training" cost: ``train`` measures its own steps.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lmhead_pilot as lp  # noqa: E402

from model.evaluation import latency_matrix as lm  # noqa: E402
from model.evaluation import lmhead_readout as lh  # noqa: E402
from model.evaluation import marker_local as ml  # noqa: E402
from model.evaluation.run_provenance import environment_info  # noqa: E402
from model.scripts.position_bias_probe import cand_tree_hidden  # noqa: E402
from model.src.reranker_prompt import INSTRUCTION, PREFIX, SUFFIX  # noqa: E402

CONTROL = {"arm": "panel2", "ctx": 1024, "option_tokens": 64, "k": 8}

#: Reporting token counts for the marker-local arms, computed once per cell.
#: The runner's own tokenization is already timed; re-tokenizing the same
#: prompt to fill ``real_tokens`` would be a reporting artifact.
_REAL_TOKENS_CACHE: dict[tuple[str, str, int], int] = {}


def _cached_real_tokens(key: tuple[str, str, int], compute) -> int:
    if key not in _REAL_TOKENS_CACHE:
        _REAL_TOKENS_CACHE[key] = int(compute())
    return _REAL_TOKENS_CACHE[key]


# --------------------------------------------------------------------------
# Instrumented reader
# --------------------------------------------------------------------------


class TimedReader(lp.Reader):
    """The pilot's Reader plus counters for forwards, tokens and time."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.reset()

    def reset(self) -> None:
        self.enc_s = 0.0
        self.enc_calls = 0
        self.enc_tokens = 0
        self.events: list[tuple[Any, Any]] = []
        self.shapes: list[tuple[int, int]] = []

    def enc(self, text: str) -> list[int]:
        t0 = time.perf_counter()
        out = super().enc(text)
        self.enc_s += time.perf_counter() - t0
        self.enc_calls += 1
        self.enc_tokens += len(out)
        return out

    def raw(self, **kw):
        """One backbone call, counted and timed with CUDA events."""
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        ids = kw["input_ids"]
        self.shapes.append((int(ids.shape[0]), int(ids.shape[1])))
        start.record()
        with torch.inference_mode():
            out = self.model.model(**kw)
        end.record()
        self.events.append((start, end))
        return out

    def hidden(self, ids, attention_mask=None, position_ids=None):  # noqa: D401
        return self.raw(input_ids=ids, attention_mask=attention_mask, position_ids=position_ids).last_hidden_state

    def gpu_ms(self) -> float:
        return float(sum(s.elapsed_time(e) for s, e in self.events))

    def processed_tokens(self) -> int:
        return sum(b * n for b, n in self.shapes)

    def sequences(self) -> int:
        return sum(b for b, _ in self.shapes)


def sync() -> None:
    torch.cuda.synchronize()


@dataclass
class Inp:
    id: str
    state: str
    instr: str
    texts: list[str]


# --------------------------------------------------------------------------
# Arm runners.  Each returns {"real_tokens", "stages"?, "scores"}.
# --------------------------------------------------------------------------


def run_native(r: TimedReader, inp: Inp, check: bool = False) -> dict[str, Any]:
    opts = [(chr(65 + i) if i < 26 else str(i), t) for i, t in enumerate(inp.texts)]
    scores, tokens, _ = lp.native_from_options(r, inp.state, inp.instr, opts)
    return {"real_tokens": tokens, "scores": scores}


def run_native_prefixkv(r: TimedReader, inp: Inp, check: bool = False, chunk: int = 16) -> dict[str, Any]:
    """Native pointwise scoring with the query's KV cache shared across candidates.

    The pointwise prompt is ``PREFIX + body + SUFFIX`` with the candidate last
    in ``body``, so ``PREFIX`` and the instruction/query part of ``body`` are
    identical for every candidate.  Valid only while ``enc(body)`` equals the
    concatenation of the two parts' encodings (checked on the warm run).
    """
    from model.src.reranker_prompt import build_query_doc

    head = f"<Instruct>: {INSTRUCTION}\n<Query>: {inp.state}\n\nQuestion: {inp.instr}\n<Document>:"
    prefix = r.enc(PREFIX) + r.enc(head)
    tail_ids = r.enc(SUFFIX)
    suffixes = []
    for i, text in enumerate(inp.texts):
        label = chr(65 + i) if i < 26 else str(i)
        rest = f" Answer option {label}: {text}"
        suffixes.append(r.enc(rest) + tail_ids)
        if check and i < 3:
            body = build_query_doc(inp.state, inp.instr, "choice", label, text)
            if r.enc(PREFIX) + r.enc(body) + tail_ids != prefix + suffixes[-1]:
                raise RuntimeError("native prefix/suffix tokenisation boundary is unstable")
    lh.check_budget(len(prefix) + max(len(s) for s in suffixes), r.max_ctx, "native prefix-KV prompt")
    pad = r.tok.pad_token_id or 0
    h = lm.prefix_kv_last_hidden(r.raw, prefix, suffixes, pad, r.device, chunk=chunk)
    scores = r.margin(h, r.yes_nsp, r.no_nsp).tolist()
    real = len(prefix) + sum(len(s) for s in suffixes)
    return {"real_tokens": real, "scores": scores}


def run_panel2(r, inp, check=False):
    scores, tokens, _ = lp.arm_panel2(r, inp.id, inp.state, inp.instr, inp.texts, "canonical", "plain")
    return {"real_tokens": tokens, "scores": scores}


def run_marker_local(r: TimedReader, inp: Inp, check: bool = False) -> dict[str, Any]:
    """Candidate-local marker states through one shared-prefix pass.

    This is the efficient form of the proposed Marker+Tree local encoding.
    The dense one-sequence version remains the correctness reference.  The
    matrix times both paths and records their score parity separately.
    """
    k = len(inp.texts)
    ids_ = lh.stable_ids(k)
    hidden = ml.shared_prefix_candidate_states(
        lp, r, inp.state, inp.instr, inp.texts, ids_, chunk=16,
        check_boundary=check, display_to_natural=list(range(k)),
    )
    margins = r.margin(hidden, r.yes_sp, r.no_sp).tolist()
    key = ("marker_local", inp.id, k)
    real_tokens = _cached_real_tokens(
        key,
        lambda: len(r.enc(ml.head_text(inp.state, inp.instr)))
        + sum(
            len(r.enc(ml.candidate_text(ids_, inp.texts, n))) for n in range(k)
        ),
    )
    return {"real_tokens": real_tokens, "scores": margins}


def run_marker_local_dense(r: TimedReader, inp: Inp, check: bool = False) -> dict[str, Any]:
    """Dense one-sequence candidate-local reference (correctness only).

    This arm materialises the full candidate-local additive mask so the cost
    of the preserved dense formulation is measured rather than estimated.
    """
    k = len(inp.texts)
    ids_ = lh.stable_ids(k)
    layout = ml.layout_marker_local(inp.state, inp.instr, inp.texts, ids_, list(range(k)))
    hidden = ml.candidate_states(lp, r, layout)
    margins = r.margin(hidden, r.yes_sp, r.no_sp).tolist()
    key = ("marker_local_dense", inp.id, k)
    real_tokens = _cached_real_tokens(
        key,
        lambda: sum(e - b for b, e in lp.tokenize_layout(r, layout)[1]),
    )
    return {"real_tokens": real_tokens, "scores": margins}


def run_cand_tree(r: TimedReader, inp: Inp, check: bool = False) -> dict[str, Any]:
    """The trained candidate-wise Tree layout, not the slot-only tree.

    Uses the same ``layout_list_score(..., "cand_tree")`` construction and
    additive-mask forward as the position-bias probe and training path.
    """
    k = len(inp.texts)
    d2n = list(range(k))
    layout = lh.layout_list_score(inp.state, inp.instr, inp.texts, lh.stable_ids(k), d2n, "cand_tree")
    hidden = cand_tree_hidden(lp, r, layout)
    margins = r.margin(hidden, r.yes_sp, r.no_sp).tolist()
    scores = [0.0] * k
    for seg_index, value in zip(layout.slot_indices(), margins):
        scores[layout.segments[seg_index].cand] = value
    return {"real_tokens": sum(e - b for b, e in lp.tokenize_layout(r, layout)[1]), "scores": scores}


def _marker(arm):
    def run(r, inp, check=False):
        scores, tokens, _ = lp.arm_marker(r, inp.id, inp.state, inp.instr, inp.texts, "canonical", arm)
        return {"real_tokens": tokens, "scores": scores}

    return run


def _pair_setup(r: TimedReader, inp: Inp):
    k = len(inp.texts)
    codes = lp.cached_codes(r, k, "space")
    block = lh._option_block(inp.texts, codes)  # canonical order: display == natural
    code_id = {nat: r.enc(f" {codes[nat]}")[0] for nat in range(k)}
    return codes, block, code_id


def _pair_margins(r, h, comps, code_id):
    idx = torch.tensor([[code_id[x], code_id[y]] for x, y in comps], device=h.device)
    z = (r.head[idx] * h[:, None, :]).sum(-1).float()
    return (z[:, 0] - z[:, 1]).tolist()


def _pair_prompts(inp, codes, block, comps):
    return [lm.pairwise_prompt_parts(inp.state, inp.instr, block, codes[x], codes[y]) for x, y in comps]


def run_pairwise(variant: str):
    def run(r: TimedReader, inp: Inp, check: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        base, tok1, _ = lp.arm_marker(r, inp.id, inp.state, inp.instr, inp.texts, "canonical", "list_score_tree")
        sync()
        t1 = time.perf_counter()
        if variant == "full":
            scores, tok2, _ = lp.arm_pairwise(r, inp.id, inp.state, inp.instr, inp.texts, "canonical", base)
        else:
            short = lm.shortlist(base)
            comps = lm.comparison_pairs(short)
            codes, block, code_id = _pair_setup(r, inp)
            parts = _pair_prompts(inp, codes, block, comps)
            pad = r.tok.pad_token_id or 0
            if variant == "batched":
                seqs = [r.enc(p + s) for p, s in parts]
                for ids in seqs:
                    lh.check_budget(len(ids), r.max_ctx, "pairwise")
                h = lm.batched_last_hidden(r.raw, seqs, pad, r.device)
                tok2 = sum(len(s) for s in seqs)
            else:
                pre = r.enc(parts[0][0])
                sufs = [r.enc(s) for _, s in parts]
                if check and r.enc(parts[0][0] + parts[0][1]) != pre + sufs[0]:
                    raise RuntimeError("pairwise prefix/suffix tokenisation boundary is unstable")
                lh.check_budget(len(pre) + max(len(s) for s in sufs), r.max_ctx, "pairwise")
                h = lm.prefix_kv_last_hidden(r.raw, pre, sufs, pad, r.device)
                tok2 = len(pre) + sum(len(s) for s in sufs)
            margins = _pair_margins(r, h, comps, code_id)
            scores = lm.finalize_pairwise(base, short, comps, margins)
        sync()
        t2 = time.perf_counter()
        return {
            "real_tokens": tok1 + tok2,
            "scores": scores,
            "margins": margins if variant != "full" else None,
            "stages": {"tree_ms": (t1 - t0) * 1e3, "comparisons_ms": (t2 - t1) * 1e3},
        }

    return run


RUNNERS = {
    "native": run_native,
    "native_prefixkv": run_native_prefixkv,
    "panel2": run_panel2,
    "marker_causal": _marker("marker_causal"),
    "marker_local": run_marker_local,
    "marker_local_dense": run_marker_local_dense,
    "list_score_chain": _marker("list_score_chain"),
    "list_score_tree": _marker("list_score_tree"),
    "list_score_cand_tree": run_cand_tree,
    "pairwise_full": run_pairwise("full"),
    "pairwise_batched": run_pairwise("batched"),
    "pairwise_prefixkv": run_pairwise("prefixkv"),
}

# What each arm's boundary between shared context and per-candidate work is.
KV_ASSUMPTIONS = {
    "native": "no KV reuse; K independent prompts, padded batches of 16 (left pad), one backbone call per 16",
    "native_prefixkv": "PREFIX+instruction+query KV computed once and copied per batch of 16 candidates; boundary token-checked",
    "panel2": "one sequence, no cache",
    "marker_causal": "one sequence, no cache",
    "marker_local": "one shared prefix pass, then K candidate rows over its KV/fork",
    "marker_local_dense": "one dense sequence with the candidate-local additive mask",
    "list_score_chain": "one sequence, no cache",
    "list_score_tree": "one sequence with a custom 4D mask (leaves the fused causal kernel)",
    "list_score_cand_tree": "one sequence with the candidate-wise additive tree bias used by the trained readout",
    "pairwise_full": "tree forward, then 6 sequential full-prompt forwards (list re-encoded and re-run each time)",
    "pairwise_batched": "tree forward, then the 6 full prompts in one right-padded batch; no cache",
    "pairwise_prefixkv": "tree forward, then the shared list prompt once and the 6 suffixes in one batch over its KV (expanded x6)",
}


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def run_once(r: TimedReader, arm: str, inp: Inp, check: bool = False) -> dict[str, Any]:
    r.reset()
    sync()
    torch.cuda.reset_peak_memory_stats(r.device)
    t0 = time.perf_counter()
    info = RUNNERS[arm](r, inp, check)
    sync()
    wall = (time.perf_counter() - t0) * 1e3
    gpu = r.gpu_ms()
    tok = r.enc_s * 1e3
    return {
        "wall_ms": wall,
        "tokenize_ms": tok,
        "gpu_backbone_ms": gpu,
        "host_other_ms": max(0.0, wall - tok - gpu),
        "backbone_calls": len(r.shapes),
        "sequences": r.sequences(),
        "processed_tokens": r.processed_tokens(),
        "real_tokens": info["real_tokens"],
        "max_call_tokens": max((b * n for b, n in r.shapes), default=0),
        "peak_vram_gib": torch.cuda.max_memory_allocated(r.device) / 2**30,
        "stages": info.get("stages"),
        "scores": info["scores"],
        "margins": info.get("margins"),
    }


def kernel_ms(r: TimedReader, arm: str, inp: Inp) -> float | None:
    """Summed device time (kernels, memcpy, memset) of one extra repetition."""
    from torch.profiler import ProfilerActivity, profile

    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run_once(r, arm, inp)
        total = 0.0
        for e in prof.key_averages():
            total += getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0))
        return total / 1e3
    except Exception:  # profiler failures must not void a timing cell
        return None


def split_for(r: TimedReader, arm: str, inp: Inp, row: dict[str, Any]) -> dict[str, int]:
    """Prefill (shared list/context) vs suffix (slot / comparison / candidate) tokens."""
    k = len(inp.texts)
    d2n = list(range(k))
    ids_ = lh.stable_ids(k)
    if arm.startswith("native"):
        head = f"<Instruct>: {INSTRUCTION}\n<Query>: {inp.state}\n\nQuestion: {inp.instr}\n<Document>:"
        shared = len(r.enc(PREFIX)) + len(r.enc(head))
        if arm == "native":
            return {"prefill_tokens": shared * k, "suffix_tokens": row["real_tokens"] - shared * k}
        return {"prefill_tokens": shared, "suffix_tokens": row["real_tokens"] - shared}
    if arm in ("marker_local", "marker_local_dense"):
        lay = ml.layout_marker_local(inp.state, inp.instr, inp.texts, ids_, d2n)
    elif arm == "panel2":
        codes = lp.cached_codes(r, k, "space")
        lay = lh.layout_panel2(inp.state, inp.instr, inp.texts, codes, d2n, "plain")
    elif arm == "marker_causal":
        lay = lh.layout_marker_causal(inp.state, inp.instr, inp.texts, ids_, d2n)
    elif arm == "list_score_cand_tree":
        lay = lh.layout_list_score(inp.state, inp.instr, inp.texts, ids_, d2n, "cand_tree")
    else:
        mask = "causal" if arm == "list_score_chain" else "tree"
        lay = lh.layout_list_score(inp.state, inp.instr, inp.texts, ids_, d2n, mask)
    if arm.startswith("pairwise"):
        lay = lh.layout_list_score(inp.state, inp.instr, inp.texts, ids_, d2n, "tree")
    _, spans = lp.tokenize_layout(r, lay)
    s = lm.split_layout_tokens(lay, spans)
    if not arm.startswith("pairwise"):
        return {"prefill_tokens": s["prefill_tokens"], "suffix_tokens": s["suffix_tokens"]}
    # pairwise: tree split plus the comparison prompts (6 prompts, list repeated or shared).
    codes = lp.cached_codes(r, k, "space")
    block = lh._option_block(inp.texts, codes)
    pre = len(r.enc(lm.pairwise_prompt_parts(inp.state, inp.instr, block, codes[0], codes[-1])[0]))
    suf = len(r.enc(lm.pairwise_prompt_parts(inp.state, inp.instr, block, codes[0], codes[-1])[1]))
    n = min(lm.SHORTLIST * (lm.SHORTLIST - 1), k * (k - 1))
    shared = arm == "pairwise_prefixkv"
    return {
        "prefill_tokens": s["prefill_tokens"] + (pre if shared else n * pre),
        "suffix_tokens": s["suffix_tokens"] + n * suf,
    }


def score_parity(dense_scores: Any, shared_scores: Any) -> dict[str, Any]:
    """Compare matched dense/shared scores without declaring a tolerance.

    Args:
        dense_scores: Scores from the preserved dense reference.
        shared_scores: Scores from the shared-prefix path in the same order.

    Returns:
        Exact/tolerance measurements and an explicit quality-claim decision.
    """
    import torch

    dense = torch.tensor(dense_scores, dtype=torch.float64)
    shared = torch.tensor(shared_scores, dtype=torch.float64)
    if dense.shape != shared.shape or dense.ndim != 1 or not dense.numel():
        raise ValueError("score parity needs equally sized nonempty score vectors")
    if not bool(torch.isfinite(dense).all()) or not bool(torch.isfinite(shared).all()):
        raise ValueError("score parity needs finite score vectors")
    difference = (dense - shared).abs()
    dense_prediction = lh.argmax_first(dense.tolist())
    shared_prediction = lh.argmax_first(shared.tolist())
    return {
        "compared": True,
        "exact_scores": bool(torch.equal(dense, shared)),
        "max_abs_score_diff": float(difference.max()),
        "mean_abs_score_diff": float(difference.mean()),
        "dense_prediction": dense_prediction,
        "shared_prediction": shared_prediction,
        "prediction_equal": dense_prediction == shared_prediction,
        "quality_claim_allowed": False,
        "reason": "No acceptance tolerance is registered for this cell.",
    }


def measure_cell(r: TimedReader, spec: dict[str, Any], args) -> dict[str, Any]:
    arm = spec["arm"]
    row = {k: spec[k] for k in ("arm", "ctx", "option_tokens", "k", "est_tokens")}
    row["kv_assumption"] = KV_ASSUMPTIONS[arm]
    try:
        vocab = r.vocab
        cell = lm.build_cell_inputs(vocab, spec["ctx"], spec["option_tokens"], spec["k"], seed=1)
        inp = Inp(f"cell-{spec['ctx']}-{spec['option_tokens']}-{spec['k']}", cell["state"], cell["instr"], cell["texts"])
        first = run_once(r, arm, inp, check=True)  # warm: shapes, allocator, code cache
    except lh.PromptTooLong as exc:
        return {**row, "status": "window", "error": str(exc)[:200]}
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        return {**row, "status": "oom", "error": str(exc)[:160]}
    except ValueError as exc:
        return {**row, "status": "capacity", "error": str(exc)[:200]}
    except RuntimeError as exc:
        return {**row, "status": "error", "error": str(exc)[:200]}
    if arm in ("marker_local", "marker_local_dense"):
        try:
            dense_info = run_once(r, "marker_local_dense", inp, check=True)
            shared_info = run_once(r, "marker_local", inp, check=True)
            row["prediction_parity"] = score_parity(
                dense_info["scores"], shared_info["scores"]
            )
            row["parity_status"] = "ok"
        except lh.PromptTooLong as exc:
            row["parity_status"] = "window"
            row["parity_error"] = str(exc)[:200]
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            row["parity_status"] = "oom"
            row["parity_error"] = str(exc)[:160]
        except (ValueError, RuntimeError) as exc:
            row["parity_status"] = "error"
            row["parity_error"] = str(exc)[:200]
    reps = lm.choose_reps(first["wall_ms"] / 1e3, args.cell_budget_s, args.min_reps, args.max_reps)
    samples = []
    try:
        for _ in range(reps):
            samples.append(run_once(r, arm, inp))
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        return {**row, "status": "oom", "error": str(exc)[:160]}
    last = samples[-1]
    row.update(
        status="ok",
        n_reps=len(samples),
        wall_ms=lm.summarise([s["wall_ms"] for s in samples]),
        tokenize_ms=lm.summarise([s["tokenize_ms"] for s in samples]),
        gpu_backbone_ms=lm.summarise([s["gpu_backbone_ms"] for s in samples]),
        host_other_ms=lm.summarise([s["host_other_ms"] for s in samples]),
        backbone_calls=last["backbone_calls"],
        sequences=last["sequences"],
        processed_tokens=last["processed_tokens"],
        real_tokens=last["real_tokens"],
        max_call_tokens=last["max_call_tokens"],
        peak_vram_gib=max(s["peak_vram_gib"] for s in samples),
        cold_first_ms=first["wall_ms"],
        loadavg_1m=os.getloadavg()[0],
    )
    p50 = row["wall_ms"]["p50"] / 1e3
    row["throughput"] = {
        "processed_tokens_per_s": row["processed_tokens"] / p50,
        "items_per_s": 1.0 / p50,
        "options_per_s": spec["k"] / p50,
    }
    if last["stages"]:
        row["stage_tree_ms"] = lm.summarise([s["stages"]["tree_ms"] for s in samples])
        row["stage_comparisons_ms"] = lm.summarise([s["stages"]["comparisons_ms"] for s in samples])
    row.update(split_for(r, arm, inp, last))
    if p50 <= args.profile_max_s:
        row["gpu_kernel_ms"] = kernel_ms(r, arm, inp)
    del samples, inp, cell
    gc.collect()
    torch.cuda.empty_cache()
    return row


def hardware_record(device: str) -> dict[str, Any]:
    """Pinned card identity without hostnames: model, driver, a UUID digest."""
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                f"--id={os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]}",
                "--query-gpu=name,uuid,driver_version,clocks.max.sm,clocks.sm,power.limit,ecc.mode.current,persistence_mode",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip().split(", ")
    except Exception:
        q = []
    rec = {
        "gpu_name": props.name,
        "gpu_total_gib": round(props.total_memory / 2**30, 1),
        "sm_count": props.multi_processor_count,
        "compute_capability": f"{props.major}.{props.minor}",
        "cuda_runtime": torch.version.cuda,
        "uuid_sha8": hashlib.sha256(q[1].encode()).hexdigest()[:8] if len(q) > 1 else None,
    }
    if len(q) >= 8:
        rec.update(driver=q[2], max_sm_clock=q[3], sm_clock_at_start=q[4], power_limit=q[5], ecc=q[6], persistence=q[7])
    return rec


def make_reader(args) -> TimedReader:
    r = TimedReader(args.model, args.device, None, args.dtype)
    impl = getattr(r.model.config, "_attn_implementation", "unknown")
    if impl != "sdpa":
        # The tree arms pass a boolean 4D mask.  SDPA reads it as allow/deny;
        # eager attention ADDS it to the scores and would silently mask nothing.
        raise RuntimeError(f"attention implementation is {impl!r}; the boolean tree mask is only valid under 'sdpa'")
    adapter = getattr(args, "adapter", None)
    if adapter:
        r.adapter_sha256 = merge_adapter(r.model, adapter)
    r.vocab = lm.single_token_words(r.enc)
    return r


def merge_adapter(model, path) -> str:
    """Merge a LoRA-factors-only adapter (as saved by the position-bias trainer) into the base weights.

    A merged adapter has the same shapes and kernels as the base, so it costs the same per
    forward; only quality differs.  The digest of the file is returned for provenance.
    """
    import hashlib

    import torch

    from model.src import lora

    raw = Path(path).read_bytes()
    blob = torch.load(__import__("io").BytesIO(raw), map_location="cpu")
    c = blob["cfg"]
    lora.inject_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=c["rank"],
                     alpha=c["alpha"], last_n_layers=c["last_n_layers"])
    want = {k for k in model.state_dict() if "lora_" in k}
    if want != set(blob["state"]):
        raise RuntimeError("adapter keys do not match the rebuilt graph")
    model.load_state_dict(blob["state"], strict=False)
    lora.merge_lora(model)
    return hashlib.sha256(raw).hexdigest()


def completed_cell_key(row: dict[str, Any]) -> tuple[str, int, int, int] | None:
    """Return a resumable cell key only when its evidence schema is current.

    Args:
        row: One prior matrix JSONL record.

    Returns:
        Cell identity, or None for metadata, controls, failed primary cells,
        and marker-local rows without a completed parity comparison.
    """
    if row.get("control") or row.get("meta") or row.get("meta_end"):
        return None
    if row.get("status") != "ok":
        return None
    arm = row["arm"]
    if arm in ("marker_local", "marker_local_dense"):
        parity = row.get("prediction_parity")
        if row.get("parity_status") != "ok":
            return None
        if not isinstance(parity, dict) or parity.get("compared") is not True:
            return None
    return arm, row["ctx"], row["option_tokens"], row["k"]


def mode_matrix(args) -> None:
    r = make_reader(args)
    out = Path(args.output)
    done = set()
    if args.resume and out.exists():
        for line in out.read_text().splitlines():
            key = completed_cell_key(json.loads(line))
            if key is not None:
                done.add(key)
    meta = {
        "meta": True,
        "env": environment_info(),
        "hardware": hardware_record(args.device),
        "code_commit": args.code_commit,
        "model": args.model,
        "adapter_sha256": getattr(r, "adapter_sha256", None),
        "dtype": args.dtype,
        "attn_implementation": getattr(r.model.config, "_attn_implementation", "unknown"),
        "max_position_embeddings": r.max_ctx,
        "weights_gib": torch.cuda.memory_allocated(r.device) / 2**30,
        "grid": {"ctx": args.ctx, "option_tokens": args.opt, "k": args.ks},
        "cell_budget_s": args.cell_budget_s,
        "min_reps": args.min_reps,
        "max_reps": args.max_reps,
        "native_token_cap": args.native_token_cap,
        "arm_budget_s": args.arm_budget_s,
        "native_chunk": 16,
        "batch_size_items": 1,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with out.open("a") as fh:
        fh.write(json.dumps(meta) + "\n")

        def emit(row: dict[str, Any]) -> None:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if row.get("status") == "ok":
                print(
                    f"{row['arm']:18s} ctx={row['ctx']:5d} c={row['option_tokens']:3d} K={row['k']:3d} "
                    f"p50={row['wall_ms']['p50']:9.1f}ms n={row['n_reps']:2d} calls={row['backbone_calls']:3d} "
                    f"tok={row['processed_tokens']:8d} vram={row['peak_vram_gib']:5.1f}",
                    flush=True,
                )
            else:
                print(f"{row['arm']:18s} ctx={row['ctx']:5d} c={row['option_tokens']:3d} K={row['k']:3d} {row['status']}", flush=True)

        plan = lm.plan_matrix(args.arms, args.ctx, args.opt, args.ks, args.native_token_cap)
        arms_seen: list[str] = []
        arm_t0: dict[str, float] = {}
        for spec in plan:
            arm = spec["arm"]
            if arm not in arm_t0:
                arm_t0[arm] = time.time()
                arms_seen.append(arm)
                c = measure_cell(r, {**CONTROL, "est_tokens": 0}, args)
                emit({**c, "control": True, "before_arm": arm})
            key = (arm, spec["ctx"], spec["option_tokens"], spec["k"])
            if key in done:
                continue
            if spec["omitted"]:
                emit({**{k: spec[k] for k in ("arm", "ctx", "option_tokens", "k", "est_tokens")}, "status": "omitted", "error": spec["omitted"]})
                continue
            if time.time() - arm_t0[arm] > args.arm_budget_s:
                emit(
                    {
                        **{k: spec[k] for k in ("arm", "ctx", "option_tokens", "k", "est_tokens")},
                        "status": "omitted",
                        "error": f"bounded: arm budget {args.arm_budget_s}s exhausted before this cell (cheapest-first order)",
                    }
                )
                continue
            emit(measure_cell(r, spec, args))
        c = measure_cell(r, {**CONTROL, "est_tokens": 0}, args)
        emit({**c, "control": True, "before_arm": "end"})
        fh.write(json.dumps({"meta_end": True, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "hardware_end": hardware_record(args.device)}) + "\n")


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------


def mode_validate(args) -> None:
    r = make_reader(args)
    res: dict[str, Any] = {"attn_implementation": r.model.config._attn_implementation, "hardware": hardware_record(args.device), "env": environment_info(), "code_commit": args.code_commit}
    # 1. exact lengths with the real tokenizer
    exact = []
    for ctx, c, k in [(128, 16, 4), (1024, 64, 8), (8192, 256, 4)]:
        cell = lm.build_cell_inputs(r.vocab, ctx, c, k, seed=5)
        got_ctx = len(r.enc(cell["state"])) + len(r.enc(cell["instr"]))
        got_c = [len(r.enc(t)) for t in cell["texts"]]
        exact.append({"ctx": ctx, "got_ctx": got_ctx, "option_tokens": c, "got_option_min": min(got_c), "got_option_max": max(got_c)})
    res["exact_lengths"] = exact
    # 2. optimised variants vs their baselines on real (synthetic) items
    pairs = []
    for ctx, c, k in [(128, 16, 8), (1024, 64, 8), (1024, 16, 32), (4096, 64, 8)]:
        cell = lm.build_cell_inputs(r.vocab, ctx, c, k, seed=9)
        inp = Inp(f"v-{ctx}-{c}-{k}", cell["state"], cell["instr"], cell["texts"])
        full = run_once(r, "pairwise_full", inp, check=True)
        row = {"ctx": ctx, "option_tokens": c, "k": k}
        # Sequential reference for the comparison margins, from the full prompts.
        short = lm.shortlist(run_once(r, "list_score_tree", inp)["scores"])
        comps = lm.comparison_pairs(short)
        codes, block, code_id = _pair_setup(r, inp)
        ref = []
        for (x, y), (pre, suf) in zip(comps, _pair_prompts(inp, codes, block, comps)):
            ids = r.enc(pre + suf)
            h = lp.forward_causal(r, ids, [len(ids) - 1])
            ref.append(float(_pair_margins(r, h, [(x, y)], code_id)[0]))
        row["reference_margin_range"] = max(ref) - min(ref)
        for name in ("pairwise_batched", "pairwise_prefixkv"):
            alt = run_once(r, name, inp, check=True)
            row[name] = {
                "same_winner": lh.argmax_first(alt["scores"]) == lh.argmax_first(full["scores"]),
                "max_abs_margin_diff_vs_sequential": max(abs(a - b) for a, b in zip(alt["margins"], ref)),
            }
        nat = run_once(r, "native", inp, check=True)
        kv = run_once(r, "native_prefixkv", inp, check=True)
        # bf16 noise floor: the same native scores with a different batch shape.
        opts = [(chr(65 + i) if i < 26 else str(i), t) for i, t in enumerate(inp.texts)]
        small = lp.native_from_options(r, inp.state, inp.instr, opts, chunk=4)[0]
        row["native_prefixkv"] = {
            "same_argmax": lh.argmax_first(nat["scores"]) == lh.argmax_first(kv["scores"]),
            "max_abs_margin_diff": max(abs(a - b) for a, b in zip(nat["scores"], kv["scores"])),
            "noise_floor_chunk16_vs_chunk4": max(abs(a - b) for a, b in zip(nat["scores"], small)),
            "margin_range": max(nat["scores"]) - min(nat["scores"]),
        }
        pairs.append(row)
    res["variant_equivalence"] = pairs
    # 3. profiler device time vs CUDA events on a plain cell
    cell = lm.build_cell_inputs(r.vocab, 1024, 64, 32, seed=3)
    inp = Inp("prof", cell["state"], cell["instr"], cell["texts"])
    run_once(r, "list_score_chain", inp)
    one = run_once(r, "list_score_chain", inp)
    res["profiler_vs_events"] = {
        "events_gpu_ms": one["gpu_backbone_ms"],
        "profiler_device_ms_first": kernel_ms(r, "list_score_chain", inp),
        "profiler_device_ms_second": kernel_ms(r, "list_score_chain", inp),
        "wall_ms": one["wall_ms"],
    }
    Path(args.output).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


# --------------------------------------------------------------------------
# train: one optimiser step at K=256
# --------------------------------------------------------------------------


class _Tok:
    def __init__(self, tok, max_ctx):
        self.tok, self.max_ctx = tok, max_ctx

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False)


def train_cell(model, tk, head_ids, vocab, spec, args) -> dict[str, Any]:
    import torch.nn.functional as F

    arm, ctx, c, k, ckpt = spec["arm"], spec["ctx"], spec["option_tokens"], spec["k"], spec["checkpointing"]
    row = {**spec}
    cell = lm.build_cell_inputs(vocab, ctx, c, k, seed=2)
    ids_ = lh.stable_ids(k)
    d2n = list(range(k))
    try:
        if arm == "marker_causal":
            lay = lh.layout_marker_causal(cell["state"], cell["instr"], cell["texts"], ids_, d2n)
        else:
            lay = lh.layout_list_score(
                cell["state"], cell["instr"], cell["texts"], ids_, d2n, "tree" if arm == "list_score_tree" else "causal"
            )
        t0 = time.perf_counter()
        ids, spans = lp.tokenize_layout(tk, lay)
        row["tokenize_ms"] = (time.perf_counter() - t0) * 1e3
    except lh.PromptTooLong as exc:
        return {**row, "status": "window", "error": str(exc)[:160]}
    slots = lay.slot_indices()
    slot_last = [spans[i][1] - 1 for i in slots]
    dev = next(model.parameters()).device
    tensor = torch.tensor([ids], device=dev)
    mask = pos = None
    if lay.mask == "tree":
        prefix_len = spans[slots[0]][0]
        m, p = lm.tree_mask_positions(prefix_len, [spans[i] for i in slots], len(ids), dev)
        mask, pos = m[None, None], torch.tensor([p], device=dev)
    row.update(tokens=len(ids), real_slots=len(slots), **lm.split_layout_tokens(lay, spans))
    gold = torch.tensor([0], device=dev)
    head = model.get_output_embeddings().weight

    def forward_loss():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(input_ids=tensor, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state[0]
            z = (h[slot_last] @ head[head_ids].T.to(h.dtype)).float()
        margins = (z[:, 0] - z[:, 1])[None]
        return F.cross_entropy(margins, gold)

    try:
        if ckpt:
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
        # forward-only reference in the same precision regime
        with torch.no_grad():
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            forward_loss()
            s.record()
            forward_loss()
            e.record()
            torch.cuda.synchronize()
            row["fwd_nograd_ms"] = s.elapsed_time(e)
        steps = []
        for i in range(1 + args.train_reps):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            w0 = time.perf_counter()
            ev[0].record()
            loss = forward_loss()
            ev[1].record()
            loss.backward()
            ev[2].record()
            opt.step()
            opt.zero_grad(set_to_none=True)
            ev[3].record()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - w0) * 1e3
            if i == 0:
                continue  # warm-up step allocates optimiser state
            steps.append(
                {
                    "fwd_ms": ev[0].elapsed_time(ev[1]),
                    "bwd_ms": ev[1].elapsed_time(ev[2]),
                    "opt_ms": ev[2].elapsed_time(ev[3]),
                    "step_wall_ms": wall,
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "loss": float(loss),
                }
            )
        row.update(
            status="ok",
            steps=len(steps),
            fwd_ms=lm.summarise([s["fwd_ms"] for s in steps]),
            bwd_ms=lm.summarise([s["bwd_ms"] for s in steps]),
            opt_ms=lm.summarise([s["opt_ms"] for s in steps]),
            step_wall_ms=lm.summarise([s["step_wall_ms"] for s in steps]),
            peak_gib=max(s["peak_gib"] for s in steps),
            resident_after_step_gib=torch.cuda.memory_allocated() / 2**30,
            loss_finite=all(s["loss"] == s["loss"] and abs(s["loss"]) < 1e6 for s in steps),
        )
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="oom", error=str(exc)[:160])
    finally:
        del tensor, mask, pos
        opt = None
        for p in model.parameters():
            p.grad = None
        gc.collect()
        torch.cuda.empty_cache()
    return row


def mode_train(args) -> None:
    from model.src.backbone import load_causal_lm

    model, tok = load_causal_lm(args.model, device=args.device, dtype=torch.float32, freeze=False)
    impl = getattr(model.config, "_attn_implementation", "unknown")
    if impl != "sdpa":
        raise RuntimeError(f"attention implementation is {impl!r}; the boolean tree mask is only valid under 'sdpa'")
    for p in model.parameters():
        p.requires_grad_(True)
    tk = _Tok(tok, int(model.config.max_position_embeddings))
    vocab = lm.single_token_words(tk.enc)
    yes_sp, no_sp = tk.enc(" yes")[0], tk.enc(" no")[0]
    out = Path(args.output)
    meta = {
        "meta": True,
        "env": environment_info(),
        "hardware": hardware_record(args.device),
        "code_commit": args.code_commit,
        "model": args.model,
        "attn_implementation": impl,
        "regime": "fp32 master weights, bf16 autocast, AdamW(fused), full fine-tune, batch = 1 item, one optimiser step",
        "lora": "not measured: peft is not installed in the benchmark environment",
        "k": args.train_k,
        "weights_resident_gib": torch.cuda.memory_allocated() / 2**30,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with out.open("a") as fh:
        fh.write(json.dumps(meta) + "\n")
        for ctx in args.ctx:
            for c in args.opt:
                for arm in args.train_arms:
                    for ckpt in (False, True):
                        spec = {"arm": arm, "ctx": ctx, "option_tokens": c, "k": args.train_k, "checkpointing": ckpt}
                        row = train_cell(model, tk, [yes_sp, no_sp], vocab, spec, args)
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        if row["status"] == "ok":
                            print(
                                f"{arm:17s} ctx={ctx:5d} c={c:3d} ckpt={int(ckpt)} tok={row['tokens']:6d} "
                                f"fwd={row['fwd_ms']['p50']:7.0f} bwd={row['bwd_ms']['p50']:7.0f} opt={row['opt_ms']['p50']:5.0f}ms "
                                f"peak={row['peak_gib']:5.1f}GiB",
                                flush=True,
                            )
                        else:
                            print(f"{arm:17s} ctx={ctx:5d} c={c:3d} ckpt={int(ckpt)} {row['status']}", flush=True)


# --------------------------------------------------------------------------
# quality: pairwise top-3 recall, order sensitivity, chain vs tree
# --------------------------------------------------------------------------


def quality_sets(args):
    from model.evaluation.panel2 import options_for

    items = lp.load_items(args)
    natural = []
    for it in items:
        pr = options_for(it)
        if pr:
            natural.append((it, pr[0], pr[1]))
    out = {"natural": natural}
    dpool = lp.dev_pool(args.dev_path)
    expanded = []
    for it in items:
        if it.question.get("type") != "choice":
            continue
        texts0, gold0 = options_for(it)
        pool = lp.distractor_pool({it.id}) + dpool
        try:
            texts, gold, _ = lh.build_k_item(texts0, gold0, pool, args.quality_k, lp.seed_for(it.id))
        except ValueError:
            continue
        expanded.append((it, texts, gold))
    out[f"k{args.quality_k}"] = expanded
    return out


def mode_quality(args) -> None:
    r = make_reader(args)
    sets = quality_sets(args)
    orders = ["canonical", "reverse", "shuffle"]
    arms = ["list_score_chain", "list_score_tree", "panel2", "pairwise"]
    results: dict[str, Any] = {
        "hardware": hardware_record(args.device),
        "env": environment_info(),
        "code_commit": args.code_commit,
        "shortlist": lm.SHORTLIST,
        "sets": {},
    }
    for set_name, rows in sets.items():
        per: dict[str, Any] = {"n_items": len(rows), "by_order": {}}
        preds: dict[str, dict[str, list[int]]] = {a: {o: [] for o in orders} for a in arms}
        tree_ok: dict[str, list[bool]] = {o: [] for o in orders}
        pair_ok: dict[str, list[bool]] = {o: [] for o in orders}
        pair_pref_agree = {o: [] for o in orders}
        for it, texts, gold in rows:
            instr = it.question["instructions"]
            for o in orders:
                sc = {}
                sc["list_score_chain"] = lp.arm_marker(r, it.id, it.state, instr, texts, o, "list_score_chain")[0]
                sc["list_score_tree"] = lp.arm_marker(r, it.id, it.state, instr, texts, o, "list_score_tree")[0]
                try:
                    sc["panel2"] = lp.arm_panel2(r, it.id, it.state, instr, texts, o, "plain")[0]
                except ValueError:
                    sc["panel2"] = [0.0] * len(texts)
                sc["pairwise"] = lp.arm_pairwise(r, it.id, it.state, instr, texts, o, sc["list_score_tree"])[0]
                for a in arms:
                    preds[a][o].append(lh.argmax_first(sc[a]))
                sc_by = per["by_order"].setdefault(o, {a: {"n": 0, "correct": 0, "top3": 0, "rank_sum": 0} for a in arms})
                for a in arms:
                    cell = sc_by[a]
                    cell["n"] += 1
                    cell["correct"] += int(lh.argmax_first(sc[a]) == gold)
                    cell["top3"] += int(lm.top_m_hit(sc[a], gold, lm.SHORTLIST))
                    cell["rank_sum"] += lm.gold_rank(sc[a], gold)
                tree_ok[o].append(lh.argmax_first(sc["list_score_tree"]) == gold)
                pair_ok[o].append(lh.argmax_first(sc["pairwise"]) == gold)
        for o in orders:
            for a in arms:
                cell = per["by_order"][o][a]
                n = cell["n"]
                lo, hi = lh.wilson_interval(cell["correct"], n)
                cell.update(accuracy=cell["correct"] / n, wilson95=[lo, hi], top3_recall=cell["top3"] / n, mean_gold_rank=cell["rank_sum"] / n)
            b = sum(p and not t for p, t in zip(pair_ok[o], tree_ok[o]))
            c_ = sum(t and not p for p, t in zip(pair_ok[o], tree_ok[o]))
            per["by_order"][o]["pairwise_vs_tree"] = {"pairwise_only_correct": b, "tree_only_correct": c_, "mcnemar_p": lh.mcnemar_exact(b, c_)}
        # Position-bias-controlled order sensitivity: share of items on which every order picks one natural candidate.
        per["order_agreement"] = {a: lm.order_agreement([preds[a][o] for o in orders]) for a in arms}
        per["canonical_vs_reverse_agreement"] = {a: lm.pairwise_agreement(preds[a]["canonical"], preds[a]["reverse"]) for a in arms}
        results["sets"][set_name] = per
        print(set_name, json.dumps({o: {a: round(per["by_order"][o][a]["accuracy"], 3) for a in arms} for o in orders}), flush=True)
    Path(args.output).write_text(json.dumps(results, indent=2))


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def mode_report(args) -> None:
    rows = [json.loads(line) for line in Path(args.output).read_text().splitlines() if line.strip()]
    cells = [d for d in rows if d.get("arm") and not d.get("control")]
    lines = []
    for arm in args.arms:
        sub = [d for d in cells if d["arm"] == arm]
        if not sub:
            continue
        lines.append(f"\n### {arm}\n")
        lines.append("| ctx | opt | K | status | p50 ms | p95 ms | n | calls | proc tok | VRAM GiB |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for d in sorted(sub, key=lambda d: (d["ctx"], d["option_tokens"], d["k"])):
            if d["status"] == "ok":
                lines.append(
                    f"| {d['ctx']} | {d['option_tokens']} | {d['k']} | ok | {d['wall_ms']['p50']:.1f} | {d['wall_ms']['p95']:.1f} | "
                    f"{d['n_reps']} | {d['backbone_calls']} | {d['processed_tokens']} | {d['peak_vram_gib']:.1f} |"
                )
            else:
                lines.append(f"| {d['ctx']} | {d['option_tokens']} | {d['k']} | {d['status']} | | | | | | |")
    print("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["validate", "matrix", "train", "quality", "report"])
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--adapter", default=None, help="LoRA adapter.pt to merge before timing (provenance: sha256 is recorded)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--output", required=True)
    p.add_argument("--code-commit", default="unresolved")
    p.add_argument("--arms", default=",".join(lm.INFER_ARMS), type=lambda s: s.split(","))
    p.add_argument("--ctx", default=",".join(map(str, lm.CTX_LENS)), type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--opt", default=",".join(map(str, lm.OPT_LENS)), type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--ks", default=",".join(map(str, lm.KS)), type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--cell-budget-s", type=float, default=20.0, help="timed seconds per cell after the warm run")
    p.add_argument("--min-reps", type=int, default=3)
    p.add_argument("--max-reps", type=int, default=20)
    p.add_argument("--arm-budget-s", type=float, default=3600.0)
    p.add_argument("--native-token-cap", type=int, default=5_000_000)
    p.add_argument("--profile-max-s", type=float, default=10.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train-k", type=int, default=256)
    p.add_argument("--train-reps", type=int, default=3)
    p.add_argument("--train-arms", default="list_score_chain,list_score_tree,marker_causal", type=lambda s: s.split(","))
    p.add_argument("--quality-k", type=int, default=32)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--dev-path", default="data/benchmarks/dev/dev_800.jsonl")
    args = p.parse_args()
    {"validate": mode_validate, "matrix": mode_matrix, "train": mode_train, "quality": mode_quality, "report": mode_report}[args.mode](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
