"""Helpers for the latency/length matrix: grid, exact-length text, summaries.

Torch is imported lazily and only by the tensor helpers at the bottom, so the
grid, the statistics and the pairwise bookkeeping are testable on a laptop.

Design notes the benchmark depends on:

* **Exact lengths.**  Text is built from words that are single tokens both
  bare and with a leading space, so ``n`` words are exactly ``n`` tokens and the
  cell axes (context, per-option content, K) mean what they say.  Ids, codes,
  slots and wrapper text add tokens on top; those are reported from the real
  tokenised prompt, never from the axis value.
* **Shape-only content.**  Latency depends on shapes, not on what the words
  say, so one seeded synthetic item per cell is timed repeatedly.
* **Honest limits.**  A cell the model cannot run (window, code capacity,
  OOM) is recorded with that status; nothing is truncated or silently capped.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from model.evaluation import lmhead_readout as lh

CTX_LENS = (128, 1024, 4096, 8192)
OPT_LENS = (16, 64, 128, 256)
KS = (2, 8, 32, 64, 128, 256, 512)
INSTR_TOKENS = 24
SHORTLIST = 3

INFER_ARMS = (
    "native",
    "native_prefixkv",
    "panel2",
    "marker_causal",
    "marker_local",
    "marker_local_dense",
    "list_score_chain",
    "list_score_tree",
    "list_score_cand_tree",
    "pairwise_full",
    "pairwise_batched",
    "pairwise_prefixkv",
)
PAIRWISE_ARMS = ("pairwise_full", "pairwise_batched", "pairwise_prefixkv")

# Wrapper tokens per sequence / per candidate, for planning only.  Measured
# token counts in the results come from the tokenised prompts, not from here.
_NATIVE_WRAPPER = 95
_PER_CAND = {
    "panel2": 6,
    "marker_causal": 20,
    "marker_local": 20,
    "marker_local_dense": 20,
    "list_score_chain": 14,
    "list_score_tree": 14,
    "list_score_cand_tree": 14,
}

WORDS = tuple(
    """the of and to in is you that it he was for on are as with his they at be this from
    have or by one had not but what all were when we there can an your which their said if do
    will each about how up out them then she many some so these would other into has more her
    two like him see time could no make than first been its who now people my made over did
    down only way find use may water long little very after words called just where most know
    get through back much before go good new write our used me man too any day same right look
    think also around another came come work three word must because does part even place well
    such here take why things help put years different away again off went old number great tell
    men say small every found still between name should home big give air line set own under read
    last never us left end along while might next sound below saw something thought both few those
    always looked show large often together asked house world going want school important until
    form food keep children feet land side without boy once animal life enough took sometimes four
    head above kind began almost live page got earth need far hand high year mother light country
    father let night picture being study second soon story since white ever paper hard near sentence
    better best across during today however sure knew try told young sun thing whole hear example
    heard several change answer room sea against top turned learn point city play toward five using
    himself usually money seen car morning body upon family later turn move face door cut done group
    true leave color red friend pretty fall river plan table price dark deep open check order stone
    field south north east west rain wind snow storm bridge garden window mountain forest island
    engine signal budget market policy review report review safety record method design source
    result sample market budget budget""".split()
)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sample")
    if not 0 <= q <= 100:
        raise ValueError("q must be within [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def summarise(values: Sequence[float]) -> dict[str, Any]:
    """n, min, p50, p95, max, mean.  ``p95_reliable`` is False below 20 samples."""
    if not values:
        return {"n": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None, "p95_reliable": False}
    return {
        "n": len(values),
        "min": float(min(values)),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": float(max(values)),
        "mean": float(sum(values) / len(values)),
        "p95_reliable": len(values) >= 20,
    }


def choose_reps(first_s: float, budget_s: float, min_reps: int = 3, max_reps: int = 20) -> int:
    """Timed repetitions that fit ``budget_s`` given one observed run."""
    if min_reps < 1 or max_reps < min_reps:
        raise ValueError("need 1 <= min_reps <= max_reps")
    fit = int(budget_s // max(first_s, 1e-9))
    return max(min_reps, min(max_reps, fit))


# --------------------------------------------------------------------------
# Exact-length synthetic content
# --------------------------------------------------------------------------


def single_token_words(enc, words: Sequence[str] = WORDS) -> list[str]:
    """Words that are one token bare and one token after a space (unique)."""
    out: list[str] = []
    seen: set[str] = set()
    for w in words:
        if w in seen:
            continue
        seen.add(w)
        if len(enc(w)) == 1 and len(enc(" " + w)) == 1:
            out.append(w)
    if len(out) < 50:
        raise ValueError(f"only {len(out)} single-token words; cannot build exact-length text")
    return out


def make_text(n_tokens: int, seed: int, vocab: Sequence[str]) -> str:
    """``n_tokens`` single-token words joined by spaces (exactly n tokens)."""
    if n_tokens < 1:
        raise ValueError("n_tokens must be positive")
    rng = random.Random(seed)
    return " ".join(rng.choice(vocab) for _ in range(n_tokens))


def build_cell_inputs(
    vocab: Sequence[str],
    ctx: int,
    option_tokens: int,
    k: int,
    seed: int,
    instr_tokens: int = INSTR_TOKENS,
) -> dict[str, Any]:
    """State + question summing to ``ctx`` tokens and ``k`` unique options."""
    if ctx <= instr_tokens:
        raise ValueError("ctx must exceed the instruction length")
    state = make_text(ctx - instr_tokens, seed * 7919 + 1, vocab)
    instr = make_text(instr_tokens, seed * 7919 + 2, vocab)
    texts: list[str] = []
    seen: set[str] = set()
    for i in range(k):
        for attempt in range(50):
            text = make_text(option_tokens, (seed * 104729 + i) * 53 + attempt, vocab)
            if text not in seen:
                break
        else:  # pragma: no cover - vocabulary too small for this length
            raise ValueError("could not draw a unique option text")
        seen.add(text)
        texts.append(text)
    return {
        "state": state,
        "instr": instr,
        "texts": texts,
        "ctx_tokens": ctx,
        "option_tokens": option_tokens,
        "k": k,
    }


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def estimate_tokens(arm: str, ctx: int, option_tokens: int, k: int) -> int:
    """Approximate processed tokens for planning and budgeting only."""
    if arm == "native":
        return k * (ctx + option_tokens + _NATIVE_WRAPPER)
    if arm == "native_prefixkv":
        return ctx + _NATIVE_WRAPPER + k * (option_tokens + 20)
    if arm in _PER_CAND:
        return ctx + 30 + k * (option_tokens + _PER_CAND[arm])
    if arm in PAIRWISE_ARMS:
        tree = estimate_tokens("list_score_tree", ctx, option_tokens, k)
        listing = estimate_tokens("panel2", ctx, option_tokens, k)
        repeats = 1 if arm == "pairwise_prefixkv" else min(SHORTLIST * (SHORTLIST - 1), k * (k - 1))
        return tree + listing * repeats + 6 * 24
    raise ValueError(f"unknown arm {arm!r}")


def plan_matrix(
    arms: Sequence[str],
    ctxs: Sequence[int],
    option_lens: Sequence[int],
    ks: Sequence[int],
    native_token_cap: int | None = None,
) -> list[dict[str, Any]]:
    """Every (arm, ctx, c, k) cell with its estimate; cheapest first per arm.

    A cell is ``omitted`` only for a stated budget reason.  Cells the model
    cannot run (window, capacity) stay planned: the run records the real
    refusal rather than assuming it.
    """
    cells: list[dict[str, Any]] = []
    for arm in arms:
        if arm not in INFER_ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        group = []
        for ctx in ctxs:
            for c in option_lens:
                for k in ks:
                    est = estimate_tokens(arm, ctx, c, k)
                    cell = {"arm": arm, "ctx": ctx, "option_tokens": c, "k": k, "est_tokens": est, "omitted": None}
                    if arm.startswith("native") and native_token_cap is not None and est > native_token_cap:
                        cell["omitted"] = f"bounded: estimated {est} tokens exceeds the native cap {native_token_cap}"
                    group.append(cell)
        group.sort(key=lambda c: (c["est_tokens"], c["ctx"], c["option_tokens"], c["k"]))
        cells.extend(group)
    return cells


# --------------------------------------------------------------------------
# Pairwise bookkeeping (shared by every pairwise variant)
# --------------------------------------------------------------------------


def shortlist(scores: Sequence[float], m: int = SHORTLIST) -> list[int]:
    """Top-``m`` natural indices by score, ties by lower index."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: min(m, len(scores))]


def comparison_pairs(short: Sequence[int]) -> list[tuple[int, int]]:
    """Ordered comparisons: every pair in both orders (6 for a shortlist of 3)."""
    out: list[tuple[int, int]] = []
    for a in range(len(short)):
        for b in range(a + 1, len(short)):
            out.append((short[a], short[b]))
            out.append((short[b], short[a]))
    return out


def pairwise_prompt_parts(state: str, instr: str, block: str, code_x: str, code_y: str) -> tuple[str, str]:
    """(shared prefix, comparison suffix).  Their join is the pilot's prompt."""
    prefix = f"State: {state}\nQuestion: {instr}\nOptions:\n{block}\n"
    suffix = f"Between {code_x} and {code_y}, the better answer is"
    return prefix, suffix


def finalize_pairwise(
    base_scores: Sequence[float],
    short: Sequence[int],
    comparisons: Sequence[tuple[int, int]],
    margins: Sequence[float],
) -> list[float]:
    """Round-robin winner gets a score above every base score.

    ``margins[n]`` is ``z_x - z_y`` for ``comparisons[n] == (x, y)``: the first
    named candidate gains it and the second loses it, exactly as in the pilot.
    """
    if len(comparisons) != len(margins):
        raise ValueError("one margin per comparison")
    wins = {i: 0.0 for i in short}
    for (x, y), m in zip(comparisons, margins):
        wins[x] += m
        wins[y] -= m
    scores = list(base_scores)
    top = max(short, key=lambda i: (wins[i], -i))
    scores[top] = max(base_scores) + 1.0
    return scores


# --------------------------------------------------------------------------
# Quality metrics for the pairwise pipeline
# --------------------------------------------------------------------------


def gold_rank(scores: Sequence[float], gold: int) -> int:
    """0 means the gold is ranked first (ties go to the lower index)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i)).index(gold)


def top_m_hit(scores: Sequence[float], gold: int, m: int = SHORTLIST) -> bool:
    return gold_rank(scores, gold) < m


def order_agreement(predictions: Sequence[Sequence[int]]) -> float:
    """Share of items on which every order picks the same natural candidate.

    ``predictions[o][i]`` is the natural index chosen for item ``i`` under
    order ``o``.
    """
    if not predictions or not predictions[0]:
        raise ValueError("need at least one order and one item")
    n = len(predictions[0])
    if any(len(p) != n for p in predictions):
        raise ValueError("orders must cover the same items")
    return sum(len({p[i] for p in predictions}) == 1 for i in range(n)) / n


def pairwise_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need equal, non-empty prediction lists")
    return sum(x == y for x, y in zip(a, b)) / len(a)


# --------------------------------------------------------------------------
# Token accounting
# --------------------------------------------------------------------------


def split_layout_tokens(layout: lh.Layout, spans: Sequence[tuple[int, int]]) -> dict[str, int]:
    """Prefill (list/context) versus suffix (slot) tokens of a tokenised layout."""
    total = spans[-1][1] if spans else 0
    if layout.arm == "panel2":
        return {"prefill_tokens": total, "suffix_tokens": 0, "total_tokens": total}
    if layout.arm in ("marker_local", "marker_local_dense"):
        prefill = spans[0][1]
        return {
            "prefill_tokens": prefill,
            "suffix_tokens": total - prefill,
            "total_tokens": total,
        }
    slot_set = set(layout.slot_indices())
    if layout.arm == "marker_causal":
        suffix = 0
        for i, seg in enumerate(layout.segments):
            if i in slot_set or (i - 1 in slot_set and seg.role == "context"):
                suffix += spans[i][1] - spans[i][0]
        return {"prefill_tokens": total - suffix, "suffix_tokens": suffix, "total_tokens": total}
    first = min(slot_set)
    prefill = spans[first][0]
    return {"prefill_tokens": prefill, "suffix_tokens": total - prefill, "total_tokens": total}


# --------------------------------------------------------------------------
# Tensor helpers (torch imported lazily)
# --------------------------------------------------------------------------


def tree_mask_positions(prefix_len: int, slot_spans: Sequence[tuple[int, int]], total: int, device):
    """Boolean tree mask and position ids: slots see the prefix and themselves."""
    import torch

    mask = torch.zeros(total, total, dtype=torch.bool, device=device)
    mask[:prefix_len, :prefix_len] = torch.tril(
        torch.ones(prefix_len, prefix_len, dtype=torch.bool, device=device)
    )
    positions = list(range(prefix_len))
    for start, end in slot_spans:
        width = end - start
        mask[start:end, :prefix_len] = True
        mask[start:end, start:end] = torch.tril(torch.ones(width, width, dtype=torch.bool, device=device))
        positions += list(range(prefix_len, prefix_len + width))
    return mask, positions


def right_pad(seqs: Sequence[Sequence[int]], pad_id: int, device):
    """Right-padded ids, 2D attention mask and true lengths."""
    import torch

    width = max(len(s) for s in seqs)
    ids = torch.tensor([list(s) + [pad_id] * (width - len(s)) for s in seqs], device=device)
    att = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=device)
    lens = torch.tensor([len(s) for s in seqs], device=device)
    return ids, att, lens


def batched_last_hidden(run_inner, seqs: Sequence[Sequence[int]], pad_id: int, device):
    """One forward over right-padded sequences; hidden at each last real token."""
    import torch

    ids, att, lens = right_pad(seqs, pad_id, device)
    out = run_inner(input_ids=ids, attention_mask=att)
    h = out.last_hidden_state
    return h[torch.arange(len(seqs), device=device), lens - 1]


def prefix_kv_last_hidden(
    run_inner,
    prefix: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    pad_id: int,
    device,
    chunk: int | None = None,
):
    """Shared-prefix forward once, then suffixes in batches over its KV.

    Valid for a causal decoder when every prompt is ``prefix + suffix_i`` at
    the token level: the prefix keys and values do not depend on the suffix.
    Each batch gets its own copy of the prefix cache expanded to the batch
    (memory cost: batch x prefix KV).  ``chunk=None`` puts every suffix in one
    batch.  Returns the hidden state at each suffix's last real token.
    """
    import copy

    import torch

    n = len(suffixes)
    size = n if not chunk else min(chunk, n)
    pre = torch.tensor([list(prefix)], device=device)
    base = run_inner(input_ids=pre, use_cache=True).past_key_values
    plen = len(prefix)
    pieces = []
    for start in range(0, n, size):
        part = suffixes[start : start + size]
        cache = base if size >= n else copy.deepcopy(base)
        expand_cache(cache, len(part))
        ids, att, lens = right_pad(part, pad_id, device)
        full_att = torch.cat([torch.ones(len(part), plen, dtype=att.dtype, device=device), att], dim=1)
        positions = (plen + torch.arange(ids.shape[1], device=device))[None].expand(len(part), -1)
        out = run_inner(
            input_ids=ids,
            attention_mask=full_att,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
        pieces.append(out.last_hidden_state[torch.arange(len(part), device=device), lens - 1])
        del cache, out
    return torch.cat(pieces, dim=0)


def expand_cache(cache, n: int) -> None:
    """Repeat a batch-1 KV cache ``n`` times in place."""
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(n)
        return
    for layer in getattr(cache, "layers", []):  # pragma: no cover - API variant
        layer.keys = layer.keys.repeat_interleave(n, dim=0)
        layer.values = layer.values.repeat_interleave(n, dim=0)
