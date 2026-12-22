#!/usr/bin/env python3
"""Exact forward-token exposure for P0-A training plans (tokenizer only, no GPU).

Reconstructs each arm's plan with the same seed and 2 display orders per item,
renders the exact arm layout, and counts tokenizer positions.  Verifies the
reconstructed plan digest against each completed result.json.  These are
forward tokens; a backward pass costs extra, so equal steps are not equal
compute when K varies.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb
from model.evaluation import position_bias_data as pbd
from model.scripts import position_bias_train as tr

CONDS = {
    "marker_fixed32_s42": ("marker_causal", (32,), False),
    "marker_varK_s42": ("marker_causal", (8, 16, 32, 64, 128, 256), False),
    "marker_natural4_s42": ("marker_causal", (), True),
    "panel2_mixedK32_256_s42": ("panel2", (32, 256), False),
    "panel2_varK_s42": ("panel2", (8, 16, 32, 64, 128, 256), False),
    "panel2_natural4_s42": ("panel2", (), True),
    "marker_natural4_long_s42": ("marker_causal", (), True, 948),
    "panel2_natural4_long_s42": ("panel2", (), True, 483),
    "marker_causal_varK_s43": ("marker_causal", (8, 16, 32, 64, 128, 256), False, 200, 43),
    "marker_causal_natural4_long_s43": ("marker_causal", (), True, 974, 43),
    "panel2_varK_s43": ("panel2", (8, 16, 32, 64, 128, 256), False, 200, 43),
    "panel2_natural4_long_s43": ("panel2", (), True, 495, 43),
}


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--root", required=True, help="p0a_curriculum dir")
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    rows = [json.loads(x) for x in Path(args.rows).read_text().splitlines() if x.strip()]
    parts = pbd.split_rows(rows)
    out = {}
    for cond, spec in CONDS.items():
        arm, ks, natural_k = spec[:3]
        steps = spec[3] if len(spec) > 3 else args.steps
        seed = spec[4] if len(spec) > 4 else args.seed
        plan = tr.make_plan(parts["train"], steps, args.accum, ks, seed, natural_k=natural_k)
        digest = tr.plan_digest(plan)
        result_path = Path(args.root) / cond / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else None
        # Reconstruct hard/random choices (same RNG prefix as make_plan).
        modes = []
        for i in range(steps * args.accum):
            rng = random.Random(f"plan:{seed}:{i}")
            row = parts["train"][rng.randrange(len(parts["train"]))]
            rng.random()
            modes.append("hard" if rng.random() < 0.5 else "random")
        total_tokens = 0
        by_k = {}
        sequences = 0
        for item in plan:
            k = len(item["texts"])
            if arm == "marker_causal":
                for order in item["orders"]:
                    layout = lh.layout_marker_causal(item["state"], item["instr"], item["texts"],
                                                     lh.stable_ids(k), order)
                    n = sum(len(enc(seg.text)) for seg in layout.segments)
                    total_tokens += n
                    by_k[k] = by_k.get(k, 0) + n
                    sequences += 1
            elif arm == "panel2":
                codes = lh.select_single_token_codes(enc, k, "space")
                for order in item["orders"]:
                    layout = lh.layout_panel2(item["state"], item["instr"], item["texts"],
                                              codes, order, "plain")
                    n = sum(len(enc(seg.text)) for seg in layout.segments)
                    total_tokens += n
                    by_k[k] = by_k.get(k, 0) + n
                    sequences += 1
            else:
                raise ValueError(arm)
        out[cond] = {
            "arm": arm, "natural_k": natural_k, "explicit_ks": list(ks),
            "plan_sha256": digest,
            "result_plan_sha256": result.get("plan_sha256") if result else None,
            "plan_matches_result": bool(result and result.get("plan_sha256") == digest),
            "steps": steps, "accum": args.accum,
            "train_items_sampled": steps * args.accum,
            "unique_train_ids": len({it["id"] for it in plan}),
            "forward_sequences": sequences,
            "forward_tokens": total_tokens,
            "tokens_by_k": {str(k): by_k[k] for k in sorted(by_k)},
            "distractor_mode_counts": {m: modes.count(m) for m in ("hard", "random")},
            "wall_s": result.get("wall_s") if result else None,
            "peak_gb_final_step": (result.get("final") or {}).get("peak_gb") if result else None,
            "checkpoint_present": (Path(args.root) / cond / "adapter.pt").is_file(),
        }
        print(cond, total_tokens, len({it["id"] for it in plan}), out[cond]["plan_matches_result"])
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
