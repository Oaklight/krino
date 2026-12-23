"""Matched frozen-head trainer for the marker-local pilot.

Forked from ``p0c_train.py`` with the hard-coded P0-C code root removed. The
optimization and val-only selection are unchanged so the new heads are
matched to the existing P0-C baseline heads.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.src.isolated_scalar_head import ScalarHead
from model.src.set_head import SetHead


def load_groups(cache, split):
    groups = {}
    for p in sorted(Path(cache).glob(f"states_{split}_K*_natural.npz")):
        with np.load(p, allow_pickle=False) as z:
            states = torch.from_numpy(z["states"]).view(torch.bfloat16).float()
            gold = torch.from_numpy(z["gold"]).long()
            ids = [str(x) for x in z["ids"]]
        k = int(p.stem.split("_K")[1].split("_")[0])
        groups[k] = {"states": states, "gold": gold, "ids": ids}
    if not groups:
        raise SystemExit(f"no cache split={split} in {cache}")
    return groups


def convert_isolated(src, rows_jsonl, outdir):
    data = torch.load(src, weights_only=False)
    rows = {}
    with open(rows_jsonl) as handle:
        for line in handle:
            r = json.loads(line)
            rows[r["id"]] = r
    by = {}
    for iid, (h, k, gold) in data.items():
        sp = rows[iid].get("split", "train")
        by.setdefault((sp, k), []).append((iid, h, int(gold)))
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for (sp, k), items in by.items():
        states = torch.stack([x[1] for x in items]).to(torch.bfloat16)
        np.savez(
            out / f"states_{sp}_K{k}_natural.npz",
            states=states.detach().cpu().view(torch.int16).numpy(),
            gold=np.array([x[2] for x in items], dtype=np.int64),
            ids=np.array([x[0] for x in items]),
        )
        print("wrote", sp, k, len(items), states.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--head", choices=["scalar", "set"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--selection-split", default="val", choices=["train", "val", "test"]
    )
    ap.add_argument("--final-split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--convert-isolated")
    ap.add_argument("--rows")
    ap.add_argument("--representation", default="marker_local")
    ap.add_argument("--rows-sha256", default="")
    a = ap.parse_args()
    if a.convert_isolated:
        convert_isolated(a.convert_isolated, a.rows, a.cache)
    torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    tr = load_groups(a.cache, "train")
    sel = load_groups(a.cache, a.selection_split)
    fin = load_groups(a.cache, a.final_split)
    H = next(iter(tr.values()))["states"].shape[-1]
    head = SetHead(H) if a.head == "set" else ScalarHead(H)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)

    def batches(groups, bs):
        for k, entry in groups.items():
            n = entry["states"].shape[0]
            idx = torch.randperm(n, generator=g)
            for s in range(0, n, bs):
                yield k, idx[s : s + bs]

    def evaluate(groups):
        head.eval()
        nll = 0.0
        correct = 0
        n = 0
        with torch.no_grad():
            for e in groups.values():
                st = e["states"]
                gold = e["gold"]
                for s in range(0, len(st), a.batch):
                    x = st[s : s + a.batch]
                    y = gold[s : s + a.batch]
                    valid = torch.ones(x.shape[:2], dtype=torch.bool)
                    logits = head(x, valid)
                    nll += float(F.cross_entropy(logits, y, reduction="sum"))
                    correct += int((logits.argmax(-1) == y).sum())
                    n += len(y)
        return {"nll": nll / max(n, 1), "accuracy": correct / max(n, 1), "n": n}

    best = None
    hist = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        head.train()
        run = 0.0
        seen = 0
        for k, idx in batches(tr, a.batch):
            e = tr[k]
            x = e["states"][idx]
            y = e["gold"][idx]
            valid = torch.ones(x.shape[:2], dtype=torch.bool)
            logits = head(x, valid)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += float(loss) * len(y)
            seen += len(y)
        sel_m = evaluate(sel)
        hist.append(
            {
                "epoch": ep,
                "train_nll": run / max(seen, 1),
                "selection_split": a.selection_split,
                **sel_m,
            }
        )
        print(json.dumps(hist[-1]), flush=True)
        if best is None or sel_m["nll"] < best["nll"]:
            best = {
                "nll": sel_m["nll"],
                "epoch": ep,
                "state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
            }
    head.load_state_dict(best["state"])
    # Selection used val only; final read on the held-apart split exactly once.
    final = evaluate(fin)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "cache": a.cache,
        "representation": a.representation,
        "seed": a.seed,
        "rows_sha256": a.rows_sha256,
        "train_rows": sum(v["states"].shape[0] for v in tr.values()),
        "selection_rows": sum(v["states"].shape[0] for v in sel.values()),
        "final_rows": sum(v["states"].shape[0] for v in fin.values()),
        "optimizer": "AdamW",
        "lr": a.lr,
        "weight_decay": 0.01,
        "batch": a.batch,
        "epochs_max": a.epochs,
        "selection_split": a.selection_split,
        "final_split": a.final_split,
    }
    torch.save(
        {
            "state_dict": best["state"],
            "head": a.head,
            "hidden": H,
            "epoch": best["epoch"],
            "selection_split": a.selection_split,
            "final_split": a.final_split,
            "eval": final,
            "provenance": provenance,
        },
        out,
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "head": a.head,
                "history": hist,
                "selected_epoch": best["epoch"],
                "selection_nll": best["nll"],
                "selection_split": a.selection_split,
                "final_split": a.final_split,
                "eval": final,
                "wall_s": round(time.time() - t0, 1),
                "provenance": provenance,
            },
            indent=2,
        )
    )
    print("DONE", a.out, final, flush=True)


if __name__ == "__main__":
    main()
