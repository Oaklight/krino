"""Train one LM-head decision arm under shuffled option order (LoRA).

Every arm sees the same plan (items, K, gold slots, orders), seed and step
budget; only the layout and mask differ.  Loss per item is symmetric CE over
two display orders (gold forced to a balanced slot, plus one random order)
plus a generalised-JS consistency term, both on canonical-remapped scores.

Data contract: ``model.evaluation.position_bias_data`` (manifest-bound rows,
V2 refused).  The ``test`` split is a protected holdout: it is never read here.
Gate the saved adapter with ``position_bias_probe --adapter ... --items-file``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb
from model.evaluation import position_bias_data as pbd

ARMS = ("panel2", "list_score_chain", "marker_causal", "list_score_cand_tree")
DEFAULT_KS = (8, 16, 32, 64)


def make_plan(rows: list[dict[str, Any]], steps: int, accum: int, ks: tuple[int, ...], seed: int,
              n_perm: int = 2, natural_k: bool = False):
    """Arm-independent training plan: ``steps*accum`` entries, a pure function of (rows, seed).

    ``natural_k=True`` uses each row's own candidate count instead of the ``ks``
    cycle; the rows must have a single natural K for the run to be well-defined.
    """
    pool = pbd.option_pool(rows)
    plan = []
    for i in range(steps * accum):
        rng = random.Random(f"plan:{seed}:{i}")
        row = rows[rng.randrange(len(rows))]
        k = len(row["texts"]) if natural_k else ks[i % len(ks)]
        base = list(row["texts"])
        if k < len(base):
            raise ValueError(f"k={k} < {len(base)} base candidates in {row['id']}")
        banned = set(base)
        local = [t for t in pool if t not in banned]
        if len(local) < k - len(base):
            raise ValueError("distractor pool too small for the requested K")
        if rng.random() < 0.5:
            texts, gold = pb.build_hard_item(base, int(row["gold"]), local, k)
        else:
            texts = base + rng.sample(local, k - len(base))
            gold = int(row["gold"])
        slot = rng.randrange(k)  # balanced in expectation; exact balance is checked in tests
        orders = pb.training_orders(k, gold, slot, n_perm, f"{seed}:{i}")
        plan.append({"id": row["id"], "k": k, "texts": texts, "gold": gold, "state": row["state"],
                     "instr": row["instr"], "orders": orders})
    return plan


def plan_digest(plan) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def save_adapter(model, path, cfg) -> None:
    import torch

    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    if not state:
        raise RuntimeError("no LoRA tensors to save")
    torch.save({"cfg": cfg, "state": state}, path)


def load_and_merge_adapter(model, path) -> int:
    """Rebuild the adapter graph, load every tensor (strict on lora keys), merge into the base weights."""
    import torch

    from model.src import lora

    blob = torch.load(path, map_location="cpu")
    c = blob["cfg"]
    lora.inject_lora(model, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=c["rank"],
                     alpha=c["alpha"], last_n_layers=c["last_n_layers"])
    want = {k for k in model.state_dict() if "lora_" in k}
    if want != set(blob["state"]):
        raise RuntimeError("adapter keys do not match the rebuilt graph")
    model.load_state_dict(blob["state"], strict=False)
    return lora.merge_lora(model)


class Trainee:
    def __init__(self, arm: str, model_id: str, device: str, dtype: str, lora_blocks: int, rank: int, alpha: int):
        import torch
        from model.src import lora

        from model.scripts import lmhead_pilot as lp

        self.torch, self.lp, self.arm = torch, lp, arm
        self.reader = lp.Reader(model_id, device, None, dtype)
        m = self.reader.model
        n_adapted = lora.inject_lora(m, targets=("q_proj", "k_proj", "v_proj", "o_proj"), rank=rank,
                                     alpha=alpha, last_n_layers=lora_blocks)
        for q in m.parameters():
            if not any(q is x for x in lora.lora_parameters(m)):
                q.requires_grad_(False)
        self.lora_cfg = {"rank": rank, "alpha": alpha, "last_n_layers": lora_blocks, "n_adapted": n_adapted}
        print("lora", self.lora_cfg, flush=True)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
        self.params = lora.lora_parameters(m)

    def scores(self, item: dict[str, Any], order: list[int], grad: bool):
        """Canonical (natural-order) score vector as a tensor."""
        torch, lp, reader = self.torch, self.lp, self.reader
        k = len(item["texts"])
        ids_ = lh.stable_ids(k)
        st, ins, tx = item["state"], item["instr"], item["texts"]
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            if self.arm == "list_score_cand_tree":
                from model.scripts.position_bias_probe import cand_tree_hidden

                layout = lh.layout_list_score(st, ins, tx, ids_, order, "cand_tree")
                h = cand_tree_hidden(lp, reader, layout, grad=True)
                slots = layout.slot_indices()
                z = reader.margin(h, reader.yes_sp, reader.no_sp)
            elif self.arm == "panel2":
                codes = lp.cached_codes(reader, k, "space")
                layout = lh.layout_panel2(st, ins, tx, codes, order, "plain")
                tok, _ = lp.tokenize_layout(reader, layout)
                h = reader.model.model(input_ids=torch.tensor([tok], device=reader.device)).last_hidden_state[0, -1]
                code_ids = [reader.enc(f" {c}")[0] for c in codes]
                z = reader.logit(h, code_ids)  # display slot s shows codes[s]
                slots = list(range(k))
                # panel2 scores are per display slot; remap below via order
                return self._remap(z, order, layout=None)
            else:
                layout = (lh.layout_marker_causal(st, ins, tx, ids_, order) if self.arm == "marker_causal"
                          else lh.layout_list_score(st, ins, tx, ids_, order, "causal"))
                tok, spans = lp.tokenize_layout(reader, layout)
                hs = reader.model.model(input_ids=torch.tensor([tok], device=reader.device)).last_hidden_state[0]
                slots = layout.slot_indices()
                z = reader.margin(hs[[spans[i][1] - 1 for i in slots]], reader.yes_sp, reader.no_sp)
        return self._remap(z, order, layout, slots)

    def _remap(self, z, order, layout, slots=None):
        torch = self.torch
        k = len(order)
        out = [None] * k
        if layout is None:
            for s, cand in enumerate(order):
                out[cand] = z[s]
        else:
            for s, seg_index in enumerate(slots):
                out[layout.segments[seg_index].cand] = z[s]
        return torch.stack(out).float()


def item_loss(trainee: Trainee, item: dict[str, Any], lam: float):
    torch = trainee.torch
    s = [trainee.scores(item, o, grad=True) for o in item["orders"]]
    logp = [torch.log_softmax(x, -1) for x in s]
    ce = -torch.stack([lp_[item["gold"]] for lp_ in logp]).mean()
    probs = torch.stack([lp_.exp() for lp_ in logp])
    mean = probs.mean(0)
    ent = lambda p: -(p * (p + 1e-12).log()).sum(-1)
    js = ent(mean) - ent(probs).mean()
    return ce + lam * js, float(ce), float(js), int(s[0].argmax() == item["gold"])


def evaluate(trainee: Trainee, rows, ks, n, seed, pool_rows=None):
    """Quick sanity: accuracy and top-1 agreement across two orders on ``val``.

    Distractors come from ``pool_rows`` when supplied (normally the train
    split), never from the validation rows themselves.
    """
    torch = trainee.torch
    out = {}
    pool = pbd.option_pool(rows if pool_rows is None else pool_rows)
    for k in ks:
        acc = agree = tot = 0
        for r in rows[:n]:
            base = list(r["texts"])
            local = [t for t in pool if t not in set(base)]
            if len(local) < k - len(base):
                continue
            rng = random.Random(f"val:{seed}:{r['id']}:{k}")
            item = {"state": r["state"], "instr": r["instr"], "texts": base + rng.sample(local, k - len(base)),
                    "gold": int(r["gold"])}
            kk = len(item["texts"])
            tops = []
            for o in (list(range(kk)), list(reversed(range(kk)))):
                tops.append(int(trainee.scores(item, o, grad=False).argmax()))
            acc += tops[0] == item["gold"]
            agree += tops[0] == tops[1]
            tot += 1
        out[str(k)] = {"n": tot, "acc": acc / max(tot, 1), "top1_agree_canon_vs_reverse": agree / max(tot, 1)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--rows", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)),
                   help="comma-separated K values, or 'natural' for each row's own K")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lam", type=float, default=0.5, help="consistency weight")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lora-blocks", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--outdir", required=True)
    p.add_argument("--code-commit", default="unresolved")
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args(argv)

    loaded = pbd.load_rows(args.rows, args.manifest, smoke=args.smoke)
    parts = pbd.split_rows(loaded["rows"])
    raw_ks = [x for x in args.ks.split(",") if x]
    natural_k = raw_ks == ["natural"]
    if "natural" in raw_ks and not natural_k:
        p.error("--ks natural cannot be combined with explicit K values")
    ks = () if natural_k else tuple(int(x) for x in raw_ks)
    if natural_k and len({len(r["texts"]) for r in parts["train"]}) != 1:
        p.error("--ks natural requires one natural candidate count in the train split")
    plan = make_plan(parts["train"], args.steps, args.accum, ks, args.seed, natural_k=natural_k)
    digest = plan_digest(plan)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"arm": args.arm, "plan_sha256": digest, "rows_sha256": loaded["rows_sha256"], "smoke": loaded["smoke"],
            "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test_protected": len(parts["test"]),
            "args": vars(args)}
    print(json.dumps({k: v for k, v in meta.items() if k != "args"}), flush=True)
    if args.plan_only:
        (out / "plan_meta.json").write_text(json.dumps(meta, indent=1))
        return 0

    import torch

    trainee = Trainee(args.arm, args.model, args.device, args.dtype, args.lora_blocks, args.rank, args.alpha)
    trainee.reader.model.train()
    opt = torch.optim.AdamW(trainee.params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / max(args.steps, 1))))
    log = (out / "train_log.jsonl").open("w")
    t0 = time.time()
    for step in range(args.steps):
        chunk = plan[step * args.accum:(step + 1) * args.accum]
        agg = {"loss": 0.0, "ce": 0.0, "js": 0.0, "acc": 0.0}
        for item in chunk:
            loss, ce, js, ok = item_loss(trainee, item, args.lam)
            (loss / len(chunk)).backward()
            agg["loss"] += float(loss) / len(chunk)
            agg["ce"] += ce / len(chunk)
            agg["js"] += js / len(chunk)
            agg["acc"] += ok / len(chunk)
        gn = float(torch.nn.utils.clip_grad_norm_(trainee.params, 1.0))
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step, **agg, "grad_norm": gn, "k": [it["k"] for it in chunk],
               "elapsed_s": round(time.time() - t0, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 10 == 0:
            print(json.dumps(rec), flush=True)
    trainee.reader.model.eval()
    val_ks = ks or tuple(sorted({len(r["texts"]) for r in parts["train"]}))
    val = evaluate(trainee, parts["val"] or parts["train"][:20], val_ks, 20, args.seed,
                   pool_rows=parts["train"])
    save_adapter(trainee.reader.model, out / "adapter.pt", trainee.lora_cfg)
    meta.update({"val_sanity": val, "wall_s": round(time.time() - t0, 1), "code_commit": args.code_commit,
                 "final": rec})
    (out / "result.json").write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps({"val_sanity": val, "wall_s": meta["wall_s"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
