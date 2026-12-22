"""P0-C state cache extraction with causal or isolated candidate states.
Reuses model/evaluation/lmhead_readout.layout_list_score + attention_spec.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.evaluation import lmhead_readout as lh
from model.scripts.position_bias_probe import cand_tree_hidden
from model.scripts import lmhead_pilot as lp

@torch.inference_mode()
def extract(model_id, rows, device, mask):
    reader = lp.Reader(model_id, device, None, "bfloat16")
    out = {}
    for i,row in enumerate(rows):
        texts = list(row["texts"])
        d2n = list(range(len(texts)))
        layout = lh.layout_list_score(row["state"], row["instr"], texts, lh.stable_ids(len(texts)), d2n, mask)
        h = cand_tree_hidden(lp, reader, layout)  # already [K, H] slot states
        out[row["id"]] = (h, len(texts), int(row["gold"]))
    return out

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mask", choices=["tree","cand_tree"], default="cand_tree")
    ap.add_argument("--out", required=True)
    a=ap.parse_args()
    rows=[json.loads(l) for l in open(a.rows)]
    # simple full-length extraction; variable-K handled per item
    res=extract(a.model, rows, a.device, a.mask)
    torch.save(res, a.out)
    print("saved", a.out, len(res))
