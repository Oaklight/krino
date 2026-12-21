#!/usr/bin/env python3
"""Cross-check the independent head scorer against the learning-study eval.

For one checkpoint and its 600-item natural-K predictions (canonical and
reversed order from model/scripts/rq2_learning_study.py), score the same rows
with rq2_head_probe.HeadScorer (the probe's unpadded causal path) and report
top-1 agreement, score differences and accuracy.

This verifies input parity (same items, same layouts/orders) and model parity
between two independent implementations.  The study evaluator pads forwards to
256-token buckets; the probe does not, so small bf16 near-tie differences are
expected and reported rather than hidden.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from model.scripts import rq2_head_probe as hp


def argmax(xs):
    return max(range(len(xs)), key=lambda i: (xs[i], -i))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--readout", required=True, choices=["marker_causal", "panel2"])
    p.add_argument("--rows", required=True)
    p.add_argument("--study-predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--padded", type=int, default=0, help="pad forwards to this bucket (study path); 0 = probe path")
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(args.rows).read_text().splitlines() if l.strip()]
    study = {}
    for l in Path(args.study_predictions).read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        sid = r["id"].split(":", 1)[1] if r["id"].startswith("corpus:") else r["id"]
        study[sid] = r

    import torch
    scorer = hp.HeadScorer(args.model, args.device, args.dtype, args.checkpoint, args.readout,
                           padded_bucket=(args.padded or None))
    common = [r for r in rows if r["id"] in study]
    print(f"rows {len(rows)} common with study predictions {len(common)}", flush=True)
    n = 0; agree_c = 0; agree_r = 0; max_c = 0.0; max_r = 0.0; acc_ours_c = 0; acc_ours_r = 0
    acc_peer_c = 0; acc_peer_r = 0; top_c = []; top_r = []
    with torch.no_grad():
        for r in common:
            k = len(r["texts"])
            sc, _ = scorer.score(args.readout, r["id"], r["state"], r["instr"], r["texts"], list(range(k)))
            sr, _ = scorer.score(args.readout, r["id"], r["state"], r["instr"], r["texts"], list(reversed(range(k))))
            pr = study[r["id"]]
            if len(pr["scores"]) != k:
                continue
            n += 1
            tc = argmax(sc); tc_p = argmax(pr["scores"])
            tr = argmax(sr); tr_p = argmax(pr["scores_rev"])
            agree_c += int(tc == tc_p); agree_r += int(tr == tr_p)
            gap_x = pr["gold"] if pr["gold"] < k else pr["gold"]
            acc_ours_c += int(tc == gap_x); acc_ours_r += int(tr == gap_x)
            acc_peer_c += int(tc_p == gap_x); acc_peer_r += int(tr_p == gap_x)
            dc = max(abs(a - b) for a, b in zip(sc, pr["scores"]))
            dr = max(abs(a - b) for a, b in zip(sr, pr["scores_rev"]))
            max_c = max(max_c, dc); max_r = max(max_r, dr)
            if tc != tc_p:
                top_c.append({"id": r["id"], "tier": r.get("q_type"), "ours": tc, "study": tc_p,
                              "gold": gap_x, "max_abs_score_diff": round(dc, 4)})
            if tr != tr_p:
                top_r.append({"id": r["id"], "tier": r.get("q_type"), "ours": tr, "study": tr_p,
                              "gold": gap_x, "max_abs_score_diff": round(dr, 4)})
    out: dict[str, Any] = {
        "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        "study_predictions_sha256": hashlib.sha256(Path(args.study_predictions).read_bytes()).hexdigest(),
        "rows_sha256": hashlib.sha256(Path(args.rows).read_bytes()).hexdigest(),
        "readout": args.readout, "n_compared": n,
        "canonical": {"top1_agree": agree_c, "top1_agree_rate": round(agree_c / n, 4) if n else None,
                      "max_abs_score_diff": max_c,
                      "acc_ours": round(acc_ours_c / n, 4) if n else None,
                      "acc_study": round(acc_peer_c / n, 4) if n else None, "disagreements": top_c[:20]},
        "reverse": {"top1_agree": agree_r, "top1_agree_rate": round(agree_r / n, 4) if n else None,
                    "max_abs_score_diff": max_r,
                    "acc_ours": round(acc_ours_r / n, 4) if n else None,
                    "acc_study": round(acc_peer_r / n, 4) if n else None, "disagreements": top_r[:20]},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_compared",)}, default=str) if False else
          f"n={n} canonical agree {agree_c}/{n} maxdiff {max_c:.4f} acc ours {out['canonical']['acc_ours']} study {out['canonical']['acc_study']} | reverse agree {agree_r}/{n} maxdiff {max_r:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
