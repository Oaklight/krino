"""Frozen zero-shot LM-head readout pilot for Qwen3-Reranker-0.6B.

Modes (one JSON output each):

``zeroshot``   Matched paired pilot on JevBench-public (231 items): every arm
               sees the same items, the same candidate order and the same
               token budget; heads ``retained`` and ``base`` share one backbone.
``ksweep``     K in {2,8,32,64,128,255,256,512} by growing items with
               distractors; exact score vector, latency and peak VRAM per arm.
``interaction``  Perturb one later candidate and measure how far every other
               candidate's score moves (causal arms must give exactly 0).
``validate``   Tree-mask equivalence against sequential causal forwards.
``limits``     Push K and candidate length until the context or memory stops
               the run, never truncating.

No training, no generation.  Reads use the backbone's final hidden state and
the selected head only at the read positions, so a 512-candidate prompt never
materialises a full-vocabulary logit tensor.
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from data.pipeline import load_jevbench
from model.evaluation import lmhead_readout as lh
from model.evaluation.dev_set import load_dev_set
from model.evaluation.jevbench import tier_from_id
from model.evaluation.panel2 import options_for
from model.evaluation.run_provenance import environment_info
from model.src.backbone import load_causal_lm
from model.src.reranker_prompt import PREFIX, SUFFIX, build_query_doc, get_options, yes_no_token_ids

SWEEP_KS = (2, 8, 32, 64, 128, 255, 256, 512)


# --------------------------------------------------------------------------
# Reader: backbone plus a swappable head
# --------------------------------------------------------------------------


class Reader:
    """Backbone hidden states and a head matrix applied only where read."""

    def __init__(
        self, model_id: str, device: str, base_head_id: str | None, dtype: str = "bfloat16"
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.model, self.tok = load_causal_lm(
            model_id, device=device, dtype=getattr(torch, dtype)
        )
        self.model.eval()
        self.max_ctx = int(self.model.config.max_position_embeddings)
        self.heads: dict[str, torch.Tensor] = {
            "retained": self.model.get_output_embeddings().weight.detach()
        }
        if base_head_id:
            root = Path(snapshot_download(base_head_id, local_files_only=True))
            with safe_open(str(root / "model.safetensors"), "pt") as handle:
                full = handle.get_tensor("model.embed_tokens.weight")
            rows = self.heads["retained"].shape[0]
            self.heads["base"] = full[:rows].to(device=device, dtype=getattr(torch, dtype))
        self.head = self.heads["retained"]
        self.yes_sp = self._one(" yes")
        self.no_sp = self._one(" no")
        self.yes_nsp, self.no_nsp = yes_no_token_ids(self.tok)

    def _one(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} is not one token: {ids}")
        return ids[0]

    def enc(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def hidden(self, ids: torch.Tensor, attention_mask=None, position_ids=None) -> torch.Tensor:
        out = self.model.model(
            input_ids=ids, attention_mask=attention_mask, position_ids=position_ids
        )
        return out.last_hidden_state

    def logit(self, h: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
        idx = torch.tensor(token_ids, device=h.device)
        return (h @ self.head[idx].T).float()

    def margin(self, h: torch.Tensor, yes: int, no: int) -> torch.Tensor:
        z = self.logit(h, [yes, no])
        return z[..., 0] - z[..., 1]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# Tokenised layouts
# --------------------------------------------------------------------------


def tokenize_layout(reader: Reader, layout: lh.Layout) -> tuple[list[int], list[tuple[int, int]]]:
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for seg in layout.segments:
        piece = reader.enc(seg.text)
        spans.append((len(ids), len(ids) + len(piece)))
        ids += piece
    lh.check_budget(len(ids), reader.max_ctx, f"{layout.arm} layout (k={layout.k})")
    return ids, spans


def forward_causal(reader: Reader, ids: list[int], read_positions: list[int]) -> torch.Tensor:
    tensor = torch.tensor([ids], device=reader.device)
    h = reader.hidden(tensor)[0]
    return h[read_positions]


def forward_tree(
    reader: Reader, ids: list[int], spans: list[tuple[int, int]], layout: lh.Layout
) -> torch.Tensor:
    """One forward; every slot attends to the shared prefix and itself only."""
    slots = layout.slot_indices()
    prefix_len = spans[slots[0]][0]
    total = len(ids)
    mask = torch.zeros(total, total, dtype=torch.bool, device=reader.device)
    mask[:prefix_len, :prefix_len] = torch.tril(
        torch.ones(prefix_len, prefix_len, dtype=torch.bool, device=reader.device)
    )
    positions = list(range(prefix_len))
    for seg_index in slots:
        start, end = spans[seg_index]
        width = end - start
        mask[start:end, :prefix_len] = True
        mask[start:end, start:end] = torch.tril(
            torch.ones(width, width, dtype=torch.bool, device=reader.device)
        )
        positions += list(range(prefix_len, prefix_len + width))
    tensor = torch.tensor([ids], device=reader.device)
    pos = torch.tensor([positions], device=reader.device)
    h = reader.hidden(tensor, attention_mask=mask[None, None], position_ids=pos)[0]
    return h[[spans[i][1] - 1 for i in slots]]


# --------------------------------------------------------------------------
# Arms.  Each returns (natural score vector, n_tokens, forwards).
# --------------------------------------------------------------------------


def seed_for(item_id: str) -> int:
    return zlib.crc32(item_id.encode())


def cached_codes(reader: Reader, k: int, form: str) -> list[str]:
    """Code selection scans the tokenizer; do it once per (k, form), not per item."""
    cache = reader.__dict__.setdefault("_code_cache", {})
    if (k, form) not in cache:
        cache[(k, form)] = lh.select_single_token_codes(reader.enc, k, form)
    return cache[(k, form)]


def arm_panel2(reader, item_id, state, instr, texts, order, template, form="space"):
    k = len(texts)
    codes = cached_codes(reader, k, form)
    d2n = lh.display_order(order, k, seed_for(item_id))
    layout = lh.layout_panel2(state, instr, texts, codes, d2n, template)
    ids, _ = tokenize_layout(reader, layout)
    h = forward_causal(reader, ids, [len(ids) - 1])[0]
    code_ids = [reader.enc(f" {c}" if form == "space" else c)[0] for c in codes]
    z = reader.logit(h, code_ids).tolist()
    return lh.remap_scores(z, d2n), len(ids), 1


def arm_marker(reader, item_id, state, instr, texts, order, arm):
    k = len(texts)
    ids_ = lh.stable_ids(k)
    d2n = lh.display_order(order, k, seed_for(item_id))
    if arm == "marker_causal":
        layout = lh.layout_marker_causal(state, instr, texts, ids_, d2n)
    else:
        mask = "tree" if arm == "list_score_tree" else "causal"
        layout = lh.layout_list_score(state, instr, texts, ids_, d2n, mask)
    ids, spans = tokenize_layout(reader, layout)
    slots = layout.slot_indices()
    if layout.mask == "tree":
        h = forward_tree(reader, ids, spans, layout)
    else:
        h = forward_causal(reader, ids, [spans[i][1] - 1 for i in slots])
    margins = reader.margin(h, reader.yes_sp, reader.no_sp).tolist()
    natural = [0.0] * k
    for seg_index, value in zip(slots, margins):
        natural[layout.segments[seg_index].cand] = value
    return natural, len(ids), 1


def arm_native(reader, item, chunk=16):
    state = item.state
    q = item.question
    options = get_options(item)
    prefix = reader.enc(PREFIX)
    suffix = reader.enc(SUFFIX)
    seqs = []
    for label, desc in options:
        body = reader.enc(build_query_doc(state, str(q.get("instructions", "")), q["type"], label, desc))
        seq = prefix + body + suffix
        lh.check_budget(len(seq), reader.max_ctx, "native prompt")
        seqs.append(seq)
    margins: list[float] = []
    pad = reader.tok.pad_token_id or 0
    for start in range(0, len(seqs), chunk):
        batch = seqs[start : start + chunk]
        width = max(len(s) for s in batch)
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in batch], device=reader.device)
        att = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in batch], device=reader.device)
        h = reader.hidden(ids, attention_mask=att)[:, -1]
        margins += reader.margin(h, reader.yes_nsp, reader.no_nsp).tolist()
    return margins, sum(len(s) for s in seqs), len(seqs)


def arm_verbal(reader, item_id, state, instr, texts, q_type, order):
    """B: semantic verbalizers.  Choice keeps panel-2 codes; noul answers
    yes/no; score reads the level digit."""
    k = len(texts)
    if q_type == "noul":
        prompt = f"State: {state}\nQuestion: {instr}\nAnswer (yes or no):"
        ids = reader.enc(prompt)
        lh.check_budget(len(ids), reader.max_ctx, "verbal noul")
        h = forward_causal(reader, ids, [len(ids) - 1])[0]
        z = reader.logit(h, [reader.no_sp, reader.yes_sp]).tolist()
        return z, len(ids), 1  # natural order is [no, yes]
    if q_type == "score":
        if k > 10:
            raise lh.PromptTooLong(f"score rubric with {k} levels exceeds one-digit verbalizer")
        d2n = lh.display_order(order, k, seed_for(item_id))
        body = "\n".join(f"Level {d}: {texts[n].split(': ', 1)[-1]}" for d, n in enumerate(d2n))
        prompt = f"State: {state}\nQuestion: {instr}\nRubric:\n{body}\nThe level is:"
        ids = reader.enc(prompt)
        lh.check_budget(len(ids), reader.max_ctx, "verbal score")
        h = forward_causal(reader, ids, [len(ids) - 1])[0]
        digit_ids = [reader.enc(f" {d}") for d in range(k)]
        digit = [d[-1] for d in digit_ids]  # " 3" is a space token then the digit
        z = reader.logit(h, digit).tolist()
        # Level d displayed at position d maps to natural index d2n[d].
        return lh.remap_scores(z, d2n), len(ids), 1
    return arm_panel2(reader, item_id, state, instr, texts, order, "plain")


def arm_pairwise(reader, item_id, state, instr, texts, order, base_scores, m=3):
    """F: bounded post-list comparison of the top-m shortlist (both orders)."""
    k = len(texts)
    codes = cached_codes(reader, k, "space")
    d2n = lh.display_order(order, k, seed_for(item_id))
    shown = [texts[i] for i in d2n]
    block = lh._option_block(shown, codes)
    code_of = {nat: codes[pos] for pos, nat in enumerate(d2n)}
    code_id = {nat: reader.enc(f" {code_of[nat]}")[0] for nat in range(k)}
    short = sorted(range(k), key=lambda i: (-base_scores[i], i))[: min(m, k)]
    wins = {i: 0.0 for i in short}
    tokens = forwards = 0
    for a in range(len(short)):
        for b in range(a + 1, len(short)):
            i, j = short[a], short[b]
            diff = 0.0
            for x, y in ((i, j), (j, i)):
                prompt = (
                    f"State: {state}\nQuestion: {instr}\nOptions:\n{block}\n"
                    f"Between {code_of[x]} and {code_of[y]}, the better answer is"
                )
                ids = reader.enc(prompt)
                lh.check_budget(len(ids), reader.max_ctx, "pairwise")
                h = forward_causal(reader, ids, [len(ids) - 1])[0]
                z = reader.logit(h, [code_id[x], code_id[y]]).tolist()
                diff += (z[0] - z[1]) * (1 if x == i else -1)
                tokens += len(ids)
                forwards += 1
            wins[i] += diff
            wins[j] -= diff
    scores = list(base_scores)
    top = max(short, key=lambda i: (wins[i], -i))
    big = max(base_scores) + 1.0
    scores[top] = big
    return scores, tokens, forwards


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def bucket(k: int) -> str:
    return "K=2" if k == 2 else ("K3-4" if k <= 4 else "K5+")


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    chance = sum(1 / r["k"] for r in rows) / n if n else 0.0
    conf = [r["conf"] for r in rows]
    lo, hi = lh.wilson_interval(correct, n)

    def acc(sel):
        sub = [r for r in rows if sel(r)]
        return {"correct": sum(r["correct"] for r in sub), "total": len(sub)}

    out = {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "wilson95": [lo, hi],
        "chance": chance,
        "cc": (correct / n - chance) / (1 - chance) if n else 0.0,
        "ece": lh.expected_calibration_error(conf, [bool(r["correct"]) for r in rows]),
        "mean_conf": sum(conf) / n if n else 0.0,
        "by_tier": {t: acc(lambda r, t=t: r["tier"] == t) for t in sorted({r["tier"] for r in rows})},
        "by_type": {t: acc(lambda r, t=t: r["type"] == t) for t in sorted({r["type"] for r in rows})},
        "by_k": {b: acc(lambda r, b=b: bucket(r["k"]) == b) for b in ("K=2", "K3-4", "K5+")},
        "mean_latency_s": sum(r["latency_s"] for r in rows) / n if n else 0.0,
        "mean_tokens": sum(r["tokens"] for r in rows) / n if n else 0.0,
        "mean_forwards": sum(r["forwards"] for r in rows) / n if n else 0.0,
        "exact_vectors": sum(r["vector_ok"] for r in rows),
    }
    return out


def make_row(item, k, gold, scores, tokens, forwards, elapsed, q_type=None):
    pred = lh.argmax_first(scores)
    probs = lh.softmax(scores)
    return {
        "id": item.id,
        "tier": tier_from_id(item.id),
        "type": q_type or item.question.get("type", "noul"),
        "k": k,
        "gold": gold,
        "pred": pred,
        "correct": int(pred == gold),
        "conf": probs[pred],
        "scores": [round(float(s), 4) for s in scores],
        "tokens": tokens,
        "forwards": forwards,
        "latency_s": elapsed,
        "vector_ok": int(lh.exact_vector_ok(scores, k)),
    }


#: When true, ``timed`` runs the call once untimed first.  A new sequence shape
#: pays a one-off kernel/allocator cost that would otherwise be billed to the
#: first arm that sees it, so latency cells are warm second calls.
WARM_TWICE = False


def timed(fn, *a, **kw):
    if WARM_TWICE:
        fn(*a, **kw)
    sync()
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    sync()
    return out, time.perf_counter() - t0


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------


def load_items(args) -> list[Any]:
    items = list(load_jevbench())
    return items[: args.max_items] if args.max_items else items


def prepared(items):
    out = []
    for item in items:
        pr = options_for(item)
        if pr is None:
            continue
        out.append((item, pr[0], pr[1]))
    return out


def run_config(reader, prep, arm, order, template="plain", head="retained", warm=3):
    reader.head = reader.heads[head]
    torch.cuda.reset_peak_memory_stats()
    rows = []
    prev_scores: dict[str, list[float]] = {}
    for n, (item, texts, gold) in enumerate(prep):
        q_type = item.question.get("type", "noul")
        instr = item.question["instructions"]
        k = len(texts)
        try:
            if arm == "native":
                (res, el) = timed(arm_native, reader, item)
                scores, tokens, fwd = res
                if k != len(scores):
                    raise ValueError("native option count differs from panel-2 rendering")
                natural = scores
            elif arm == "panel2":
                (res, el) = timed(arm_panel2, reader, item.id, item.state, instr, texts, order, template)
                natural, tokens, fwd = res
            elif arm == "verbal":
                (res, el) = timed(arm_verbal, reader, item.id, item.state, instr, texts, q_type, order)
                natural, tokens, fwd = res
            elif arm == "pairwise":
                (res, el) = timed(
                    arm_marker, reader, item.id, item.state, instr, texts, order, "list_score_tree"
                )
                base, tokens, fwd = res
                (res2, el2) = timed(arm_pairwise, reader, item.id, item.state, instr, texts, order, base)
                natural, t2, f2 = res2
                tokens += t2
                fwd += f2
                el += el2
            else:
                (res, el) = timed(arm_marker, reader, item.id, item.state, instr, texts, order, arm)
                natural, tokens, fwd = res
        except (lh.PromptTooLong, ValueError) as exc:
            rows.append({"id": item.id, "error": repr(exc)[:160]})
            continue
        if n >= warm or True:
            rows.append(make_row(item, k, gold, natural, tokens, fwd, el, q_type))
    ok = [r for r in rows if "error" not in r]
    summ = summarize_rows(ok)
    summ["errors"] = len(rows) - len(ok)
    summ["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return {"arm": arm, "order": order, "template": template, "head": head, "summary": summ, "rows": ok}


def mode_zeroshot(reader, args):
    prep = prepared(load_items(args))
    heads = [h for h in ("retained", "base") if h in reader.heads]
    configs = []
    for head in heads:
        for tmpl in lh.TEMPLATES:
            for order in ("canonical", "reverse"):
                configs.append(("panel2", order, tmpl, head))
        configs.append(("panel2", "shuffle", "plain", head))
        configs.append(("native", "canonical", "plain", head))
        for order in ("canonical", "reverse"):
            configs.append(("verbal", order, "plain", head))
        for arm in ("marker_causal", "list_score_chain", "list_score_tree", "pairwise"):
            for order in ("canonical", "reverse", "shuffle"):
                configs.append((arm, order, "list_then_score", head))
    # Warm the kernels so first-item latency is not billed to the first config.
    run_config(reader, prep[:4], "panel2", "canonical")
    results = []
    for arm, order, tmpl, head in configs:
        res = run_config(reader, prep, arm, order, "plain" if tmpl == "list_then_score" else tmpl, head)
        res["template"] = tmpl
        results.append(res)
        s = res["summary"]
        print(f"{head:8s} {arm:17s} {order:9s} {tmpl:15s} {s['correct']:3d}/{s['n']} cc={s['cc']:.3f} ece={s['ece']:.3f} lat={s['mean_latency_s']*1e3:.0f}ms", flush=True)
    return {"configs": results}


def distractor_pool(exclude_ids: set[str]) -> list[str]:
    pool: list[str] = []
    for item in load_jevbench():
        if item.id in exclude_ids:
            continue
        pr = options_for(item)
        if pr and item.question.get("type") == "choice":
            pool += pr[0]
    return pool


def dev_pool(path: str | None) -> list[str]:
    if not path or not Path(path).exists():
        return []
    out = []
    for item in load_dev_set(path):
        pr = options_for(item)
        if pr and item.question.get("type") == "choice":
            out += pr[0]
    return out


def sweep_items(args):
    items = [it for it in load_jevbench() if it.question.get("type") == "choice"]
    items = items[:: max(1, len(items) // args.sweep_items)][: args.sweep_items]
    return items


def mode_ksweep(reader, args):
    items = sweep_items(args)
    dpool = dev_pool(args.dev_path)
    results = []
    reader.head = reader.heads["retained"]
    for k in [int(x) for x in args.ks.split(",")]:
        for long_factor in (1, 4) if k <= 128 else (1,):
            for arm in args.arms.split(","):
                torch.cuda.reset_peak_memory_stats()
                rows, status, err = [], "ok", None
                for item in items:
                    pr = options_for(item)
                    texts0, gold0 = pr
                    pool = distractor_pool({item.id}) + dpool
                    try:
                        texts, gold, _ = lh.build_k_item(texts0, gold0, pool, k, seed_for(item.id), long_factor)
                    except ValueError as exc:
                        status, err = "pool_exhausted", str(exc)
                        break
                    try:
                        if arm == "native":
                            fake = type("I", (), {})()
                            fake.state, fake.question = item.state, {"type": "choice", "instructions": item.question["instructions"]}
                            opts = [(chr(65 + i) if i < 26 else str(i), t) for i, t in enumerate(texts)]
                            fake_get = opts
                            res, el = timed(native_from_options, reader, item.state, item.question["instructions"], opts)
                            natural, tokens, fwd = res
                        elif arm == "panel2":
                            res, el = timed(arm_panel2, reader, item.id, item.state, item.question["instructions"], texts, args.order, "plain")
                            natural, tokens, fwd = res
                        else:
                            res, el = timed(arm_marker, reader, item.id, item.state, item.question["instructions"], texts, args.order, arm)
                            natural, tokens, fwd = res
                    except lh.PromptTooLong as exc:
                        status, err = "prompt_too_long", str(exc)
                        break
                    except ValueError as exc:
                        status, err = "capacity", str(exc)
                        break
                    except torch.cuda.OutOfMemoryError as exc:
                        status, err = "oom", str(exc)[:120]
                        torch.cuda.empty_cache()
                        break
                    rows.append(make_row(item, k, gold, natural, tokens, fwd, el, "choice"))
                cell = {"k": k, "long_factor": long_factor, "arm": arm, "order": args.order, "status": status, "error": err}
                if rows:
                    cell["summary"] = summarize_rows(rows)
                    cell["summary"]["peak_vram_gib"] = torch.cuda.max_memory_allocated() / 2**30
                    cell["summary"]["gold_rank_mean"] = sum(
                        sorted(range(r["k"]), key=lambda i: -r["scores"][i]).index(r["gold"]) for r in rows
                    ) / len(rows)
                results.append(cell)
                s = cell.get("summary")
                print(f"K={k:4d} L={long_factor} {arm:17s} {status:15s}", (f"acc={s['accuracy']:.3f} lat={s['mean_latency_s']*1e3:.0f}ms vram={s['peak_vram_gib']:.1f}GiB tok={s['mean_tokens']:.0f}" if s else err), flush=True)
    return {"cells": results}


def native_from_options(reader, state, instr, options, chunk=16):
    prefix, suffix = reader.enc(PREFIX), reader.enc(SUFFIX)
    seqs = []
    for label, desc in options:
        body = reader.enc(build_query_doc(state, instr, "choice", label, desc))
        seq = prefix + body + suffix
        lh.check_budget(len(seq), reader.max_ctx, "native prompt")
        seqs.append(seq)
    pad = reader.tok.pad_token_id or 0
    margins: list[float] = []
    for start in range(0, len(seqs), chunk):
        batch = seqs[start : start + chunk]
        width = max(len(s) for s in batch)
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in batch], device=reader.device)
        att = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in batch], device=reader.device)
        h = reader.hidden(ids, attention_mask=att)[:, -1]
        margins += reader.margin(h, reader.yes_nsp, reader.no_nsp).tolist()
    return margins, sum(len(s) for s in seqs), len(seqs)


def mode_interaction(reader, args):
    """Replace the last displayed candidate; measure movement of the others."""
    items = sweep_items(args)
    dpool = dev_pool(args.dev_path)
    reader.head = reader.heads["retained"]
    out = []
    for k in [int(x) for x in args.ks.split(",")]:
        for arm in ("panel2", "marker_causal", "list_score_chain", "list_score_tree"):
            deltas, flips = [], 0
            for item in items:
                texts0, gold0 = options_for(item)
                pool = distractor_pool({item.id}) + dpool
                texts, gold, _ = lh.build_k_item(texts0, gold0, pool, k, seed_for(item.id))
                d2n = lh.display_order("canonical", k)
                last = d2n[-1]
                repl = next(t for t in pool if t not in set(texts))
                texts2 = list(texts)
                texts2[last] = repl
                if last == gold:
                    continue
                a = run_arm_scores(reader, arm, item, texts, args.order)
                b = run_arm_scores(reader, arm, item, texts2, args.order)
                deltas.append(lh.interaction_delta(a, b, last))
                flips += int(lh.argmax_first(a) != lh.argmax_first(b))
            out.append({"k": k, "arm": arm, "n": len(deltas), "max_delta": max(deltas, default=0.0),
                        "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
                        "zero_delta_items": sum(1 for d in deltas if d == 0.0), "argmax_flips": flips})
            print(out[-1], flush=True)
    return {"cells": out}


def run_arm_scores(reader, arm, item, texts, order):
    instr = item.question["instructions"]
    if arm == "panel2":
        return arm_panel2(reader, item.id, item.state, instr, texts, order, "plain")[0]
    return arm_marker(reader, item.id, item.state, instr, texts, order, arm)[0]


def mode_validate(reader, args):
    """Tree-mask equivalence: slot margins vs one sequential forward per slot."""
    reader.head = reader.heads["retained"]
    out = []
    items = sweep_items(args)[:6]
    for k in (4, 16, 64):
        diffs, ctl_diffs = [], []
        flips = 0
        for item in items:
            texts0, gold0 = options_for(item)
            pool = distractor_pool({item.id})
            texts, gold, _ = lh.build_k_item(texts0, gold0, pool, max(k, len(texts0)), seed_for(item.id))
            ids_ = lh.stable_ids(len(texts))
            d2n = lh.display_order("shuffle", len(texts), seed_for(item.id))
            layout = lh.layout_list_score(item.state, item.question["instructions"], texts, ids_, d2n, "tree")
            ids, spans = tokenize_layout(reader, layout)
            slots = layout.slot_indices()
            tree_h = forward_tree(reader, ids, spans, layout)
            tree_m = reader.margin(tree_h, reader.yes_sp, reader.no_sp)
            prefix_len = spans[slots[0]][0]
            seq_m = []
            for s in slots:
                one = ids[:prefix_len] + ids[spans[s][0]:spans[s][1]]
                hh = forward_causal(reader, one, [len(one) - 1])
                seq_m.append(float(reader.margin(hh, reader.yes_sp, reader.no_sp)[0]))
            seq_t = torch.tensor(seq_m, device=tree_m.device)
            diffs.append(float((tree_m - seq_t).abs().max()))
            # Negative control: the same tokens under a plain causal mask let
            # later slots see earlier slots, so they must NOT match.
            ctl_h = forward_causal(reader, ids, [spans[i][1] - 1 for i in slots])
            ctl = reader.margin(ctl_h, reader.yes_sp, reader.no_sp)
            ctl_diffs.append(float((ctl - seq_t).abs().max()))
            flips += int(int(tree_m.argmax()) != int(seq_t.argmax()))
        out.append({"k": k, "dtype": str(reader.model.dtype), "max_abs_margin_diff": max(diffs),
                    "mean_abs_margin_diff": sum(diffs) / len(diffs), "control_causal_max_diff": max(ctl_diffs), "argmax_flips": flips, "items": len(diffs)})
        print(out[-1], flush=True)
    return {"cells": out}


def mode_limits(reader, args):
    """Grow K (short candidates) and candidate length until something stops."""
    items = sweep_items(args)[:1]
    dpool = dev_pool(args.dev_path)
    reader.head = reader.heads["retained"]
    out = []
    item = items[0]
    texts0, gold0 = options_for(item)
    pool = distractor_pool({item.id}) + dpool
    for k in [int(x) for x in args.ks.split(",")]:
        for arm in args.arms.split(","):
            torch.cuda.reset_peak_memory_stats()
            cell = {"k": k, "arm": arm}
            try:
                texts, gold, _ = lh.build_k_item(texts0, gold0, pool, k, 1)
                res, el = timed(
                    arm_marker if arm != "panel2" else arm_panel2,
                    *( (reader, item.id, item.state, item.question["instructions"], texts, "canonical", arm)
                       if arm != "panel2" else (reader, item.id, item.state, item.question["instructions"], texts, "canonical", "plain")),
                )
                cell.update(status="ok", tokens=res[1], latency_s=el, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)
            except lh.PromptTooLong as exc:
                cell.update(status="prompt_too_long", error=str(exc)[:140])
            except ValueError as exc:
                cell.update(status="capacity_or_pool", error=str(exc)[:140])
            except torch.cuda.OutOfMemoryError as exc:
                cell.update(status="oom", error=str(exc)[:140])
                torch.cuda.empty_cache()
            out.append(cell)
            print(cell, flush=True)
    return {"cells": out}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["zeroshot", "ksweep", "interaction", "validate", "limits"])
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--base-head", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--no-base-head", action="store_true")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--ks", default=",".join(map(str, SWEEP_KS)))
    p.add_argument("--arms", default="native,panel2,marker_causal,list_score_chain,list_score_tree")
    p.add_argument("--order", default="canonical")
    p.add_argument("--sweep-items", type=int, default=20)
    p.add_argument("--dev-path", default="data/benchmarks/dev/dev_800.jsonl")
    p.add_argument("--code-commit", default="unresolved")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    global WARM_TWICE
    WARM_TWICE = args.mode in ("ksweep", "limits", "interaction")
    reader = Reader(
        args.model, args.device, None if args.no_base_head else args.base_head, args.dtype
    )
    started = time.time()
    body = {
        "zeroshot": mode_zeroshot,
        "ksweep": mode_ksweep,
        "interaction": mode_interaction,
        "validate": mode_validate,
        "limits": mode_limits,
    }[args.mode](reader, args)
    snap = Path(snapshot_download(args.model, local_files_only=True))
    payload = {
        "_provenance": {
            "model_id": args.model,
            "revision": snap.name,
            "mode": args.mode,
            "dtype": args.dtype,
            "device": args.device,
            "device_name": torch.cuda.get_device_name(reader.device),
            "code_commit": args.code_commit,
            "args": {k: v for k, v in vars(args).items() if k != "output"},
            "heads": list(reader.heads),
            "max_ctx": reader.max_ctx,
            "wall_s": time.time() - started,
            "env": environment_info(),
        },
        **body,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
