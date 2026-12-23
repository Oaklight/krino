"""P0-C state cache extraction with causal or isolated candidate states.

Both masks use one shared extractor (`model.evaluation.state_extraction`), so
the cache a head is trained on has exactly the representation that
`p0c_equiv_eval.py` scores.  ``--mask tree`` produces causal candidate states;
``--mask cand_tree`` produces candidate-isolated states.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.evaluation import lmhead_readout as lh  # noqa: E402
from model.evaluation.state_extraction import slot_hidden_states  # noqa: E402
from model.scripts import lmhead_pilot as lp  # noqa: E402


@torch.inference_mode()
def extract(model_id, rows, device, mask):
    reader = lp.Reader(model_id, device, None, "bfloat16")
    out = {}
    for row in rows:
        texts = list(row["texts"])
        d2n = list(range(len(texts)))
        layout = lh.layout_list_score(
            row["state"], row["instr"], texts, lh.stable_ids(len(texts)), d2n, mask
        )
        h = slot_hidden_states(lp, reader, layout, mask)  # [K, H] slot states
        out[row["id"]] = (h, len(texts), int(row["gold"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mask", choices=["tree", "cand_tree"], default="cand_tree")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.rows)]
    # simple full-length extraction; variable-K handled per item
    res = extract(a.model, rows, a.device, a.mask)
    torch.save(res, a.out)
    print("saved", a.out, len(res))
