"""Inspect the LM head of Qwen3-Reranker-0.6B and the compatible Qwen3 base head.

Validates, rather than assumes, five things:

1. whether the checkpoints carry a separate ``lm_head.weight`` or tie it to the
   input embedding;
2. shapes and dtypes (vocab rows, hidden size) of the reranker, the base model
   and the post-trained model;
3. how far the reranker's embedding/head matrix moved from the base's, on the
   rows the readouts use;
4. whether swapping the base head onto the reranker backbone gives usable
   logits (top-1 agreement and code-logit correlation on probe prompts);
5. how many single-token codes the tokenizer offers (K=256 needs 256).

Run on the GPU host's interpreter, CPU only:

    python -m model.scripts.lmhead_inspect --output results/lmhead/inspect.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.pipeline import load_jevbench
from model.evaluation.lmhead_readout import (
    count_single_token_codes,
    select_single_token_codes,
)
from model.evaluation.panel2 import CODES, codes_for, glued_codes, options_for, render_panel2


def tensor_report(model_id: str) -> dict[str, Any]:
    root = Path(snapshot_download(model_id, local_files_only=True))
    out: dict[str, Any] = {"snapshot": root.name, "files": {}}
    with safe_open(str(root / "model.safetensors"), "pt") as handle:
        keys = list(handle.keys())
        for key in keys:
            if "embed" in key or "lm_head" in key or key == "model.norm.weight":
                piece = handle.get_slice(key)
                out["files"][key] = [piece.get_shape(), piece.get_dtype()]
        out["n_tensors"] = len(keys)
        out["has_lm_head_weight"] = "lm_head.weight" in keys
    cfg = json.loads((root / "config.json").read_text())
    out["config"] = {
        k: cfg.get(k)
        for k in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "tie_word_embeddings",
            "max_position_embeddings",
            "rope_theta",
            "torch_dtype",
        )
    }
    return out


def cosine_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=1)


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx = x.argsort().argsort().float()
    ry = y.argsort().argsort().float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm() + 1e-12))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", default="Qwen/Qwen3-Reranker-0.6B")
    parser.add_argument("--base", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--post", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--probe-items", type=int, default=12)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)

    report: dict[str, Any] = {"checkpoints": {}}
    for tag, mid in (("reranker", args.reranker), ("base", args.base), ("post", args.post)):
        try:
            report["checkpoints"][tag] = {"id": mid, **tensor_report(mid)}
        except Exception as exc:  # a missing local snapshot is a finding, not a crash
            report["checkpoints"][tag] = {"id": mid, "error": repr(exc)}

    rer = AutoModelForCausalLM.from_pretrained(args.reranker, dtype=torch.float32)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    tok_r = AutoTokenizer.from_pretrained(args.reranker)
    tok_b = AutoTokenizer.from_pretrained(args.base)

    w_r = rer.get_output_embeddings().weight.detach()
    w_b = base.get_output_embeddings().weight.detach()
    e_r = rer.get_input_embeddings().weight.detach()
    report["tie"] = {
        "reranker_head_is_input_embedding": w_r.data_ptr() == e_r.data_ptr(),
        "reranker_head_shape": list(w_r.shape),
        "base_head_shape": list(w_b.shape),
        "base_head_is_input_embedding": w_b.data_ptr()
        == base.get_input_embeddings().weight.detach().data_ptr(),
    }
    rows = w_r.shape[0]
    w_b_slice = w_b[:rows]
    cos = cosine_rows(w_r, w_b_slice)
    rel = (w_r - w_b_slice).norm(dim=1) / w_b_slice.norm(dim=1).clamp_min(1e-9)
    yes_id = tok_r.convert_tokens_to_ids("yes")
    no_id = tok_r.convert_tokens_to_ids("no")
    code_ids = [tok_r.encode(f" {c}", add_special_tokens=False)[0] for c in CODES]
    report["head_drift"] = {
        "rows_compared": rows,
        "base_rows_dropped": int(w_b.shape[0] - rows),
        "row_cosine_mean": float(cos.mean()),
        "row_cosine_min": float(cos.min()),
        "row_cosine_p05": float(cos.quantile(0.05)),
        "row_relative_l2_mean": float(rel.mean()),
        "yes_no_row_cosine": [float(cos[yes_id]), float(cos[no_id])],
        "code_row_cosine_mean": float(cos[code_ids].mean()),
        "code_row_cosine_min": float(cos[code_ids].min()),
        "final_norm_cosine": float(
            torch.nn.functional.cosine_similarity(
                rer.model.norm.weight.detach(), base.model.norm.weight.detach(), dim=0
            )
        ),
        "hidden_size_equal": rer.config.hidden_size == base.config.hidden_size,
    }
    vr, vb = tok_r.get_vocab(), tok_b.get_vocab()
    shared = {t: i for t, i in vr.items() if vb.get(t) == i}
    report["tokenizer"] = {
        "reranker_vocab": len(vr),
        "base_vocab": len(vb),
        "shared_token_id_pairs": len(shared),
        "reranker_tokens_not_identical_in_base": len(vr) - len(shared),
    }

    # Single-token code capacity.
    enc = lambda t: tok_r.encode(t, add_special_tokens=False)  # noqa: E731
    cap: dict[str, Any] = {"panel2_alphabet_size": len(CODES)}
    for form in ("space", "bare"):
        total = count_single_token_codes(enc, form)
        cap[form] = {"extended_pool_capacity": total, "k256_ok": total >= 256, "k512_ok": total >= 512}
        if total >= 256:
            sel = select_single_token_codes(enc, 256, form)
            cap[form]["first_84_are_panel2"] = sel[:84] == list(CODES)
            cap[form]["glued_with_period_in_256"] = len(glued_codes(tok_r, sel))
    cap["glued_panel2_codes"] = len(glued_codes(tok_r, CODES))
    report["code_capacity"] = cap

    # Probe: swap the base head onto the reranker backbone.
    items = [it for it in load_jevbench()][:: max(1, 231 // args.probe_items)][: args.probe_items]
    agree_top1, corr_codes, corr_margin = [], [], []
    top1_ret_in_codes, top1_base_in_codes, top1_rer_vs_base_model = [], [], []
    for item in items:
        prepared = options_for(item)
        if prepared is None:
            continue
        texts, _gold = prepared
        prompt = render_panel2(item.state, item.question["instructions"], texts, codes_for(len(texts)))
        ids = tok_r(prompt, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            h = rer.model(**ids).last_hidden_state[0, -1]
            z_ret = h @ w_r.T
            z_base_head = h @ w_b_slice.T
            hb = base.model(**ids).last_hidden_state[0, -1]
            z_base_model = hb @ w_b_slice.T
        agree_top1.append(int(z_ret.argmax() == z_base_head.argmax()))
        k = len(texts)
        cid = torch.tensor(code_ids[:k])
        a, b = z_ret[cid], z_base_head[cid]
        corr_codes.append(spearman(a, b) if k > 2 else float(a.argmax() == b.argmax()))
        corr_margin.append(float((z_ret[yes_id] - z_ret[no_id]) - (z_base_head[yes_id] - z_base_head[no_id])))
        top1_ret_in_codes.append(int(a.argmax()))
        top1_base_in_codes.append(int(b.argmax()))
        top1_rer_vs_base_model.append(int(z_ret[cid].argmax() == z_base_model[cid].argmax()))
    n = len(agree_top1)
    report["swap_probe"] = {
        "n_prompts": n,
        "full_vocab_top1_agree_ret_vs_basehead": sum(agree_top1) / n,
        "code_choice_agree_ret_vs_basehead": sum(
            int(a == b) for a, b in zip(top1_ret_in_codes, top1_base_in_codes)
        )
        / n,
        "code_logit_spearman_mean": sum(corr_codes) / n,
        "yes_no_margin_shift_mean_abs": sum(abs(x) for x in corr_margin) / n,
        "code_choice_agree_reranker_vs_base_model": sum(top1_rer_vs_base_model) / n,
        "note": "swap = reranker backbone hidden state times the base model's output matrix",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
