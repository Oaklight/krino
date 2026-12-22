"""Matched cross-K and multi-order evaluation of saved RQ3 study checkpoints.

For every checkpoint in a runner manifest this writes, per eval item:
  - predictions.<order>.jsonl for each display order (canonical, reversed, seeded random orders)
  - cross_k.jsonl for deterministic natural-option subsets of choice items (gold included)
and a meta.json with the arm identity and file sha256s. V2-derived exploratory only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from model.scripts.rq2_contract_eval import subset_spec
from model.scripts.rq2_learning_study import StudyModel, parse_plan_report

DEFAULT_ORDERS = "canonical,reversed,rand0,rand1"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def order_indices(name: str, k: int, item_id: str) -> list[int]:
    """Display order over natural indices; random orders are deterministic per (name, item id)."""
    base = list(range(k))
    if name == "canonical":
        return base
    if name == "reversed":
        return list(reversed(base))
    if name.startswith("rand"):
        rng = random.Random(f"rq3-order:{name}:{item_id}")
        rng.shuffle(base)
        return base
    raise ValueError(f"unknown order {name}")


def write_jsonl(path: Path, recs: list[dict]) -> None:
    with path.open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner-json", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--orders", default=DEFAULT_ORDERS)
    p.add_argument("--cross-k-subsets", default="2,3,4")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    arms = {a["tag"]: a for a in json.loads(args.runner_json.read_text())["arms"]}
    arm = arms[args.tag]
    orders = [x for x in args.orders.split(",") if x]
    subsets = [int(x) for x in args.cross_k_subsets.split(",") if x]
    rows, report = parse_plan_report(args.plan, args.plan_sha256)
    items = [r for r in rows if r["split"] == "val"]
    if args.limit:
        items = items[: args.limit]
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(arm["checkpoint"], map_location="cpu", weights_only=False)
    model = StudyModel(arm["readout"], arm["strategy"], int(arm["seed"]), args.device, args.dtype)
    model.load_state(ckpt["state"])
    model.set_mode(False)
    t0 = time.time()

    per_order: dict[str, list[dict]] = {o: [] for o in orders}
    cross: list[dict] = []
    with torch.no_grad():
        for it in items:
            k = len(it["texts"])
            base = {
                "id": it["id"], "q_type": it["q_type"], "source": it["source"], "gold": int(it["gold"]),
                "k": k, "dup_option_text": len(set(it["texts"])) != len(it["texts"]),
            }
            for name in orders:
                sc = model.scores(it, order_indices(name, k, it["id"]), grad=False).detach().float().cpu().tolist()
                per_order[name].append({**base, "scores": sc})
            if it["q_type"] == "choice" and not base["dup_option_text"]:
                for k_sub in subsets:
                    spec = subset_spec(it, k_sub, seed=args.subset_seed)
                    if spec is None:
                        continue
                    sub = spec["item"]
                    sc = model.scores(sub, list(range(k_sub)), grad=False).detach().float().cpu().tolist()
                    cross.append({"id": it["id"], "k_sub": k_sub, "k_natural": k, "gold_natural": base["gold"],
                                  "indices": spec["indices"], "gold_in_subset": int(spec["gold_in_subset"]), "scores": sc})

    shas = {}
    for name in orders:
        fp = out / f"predictions.{name}.jsonl"
        write_jsonl(fp, per_order[name])
        shas[fp.name] = sha256_file(fp)
    fp = out / "cross_k.jsonl"
    write_jsonl(fp, cross)
    shas[fp.name] = sha256_file(fp)
    meta = {
        "schema": "krino.rq3_orders_k_eval/v1",
        "tag": args.tag, "arm": {k: arm[k] for k in ("tag", "readout", "strategy", "seed", "budget", "checkpoint") if k in arm},
        "checkpoint_sha256": sha256_file(Path(arm["checkpoint"])),
        "eval_plan": str(args.plan), "eval_plan_sha256": report["plan_sha256"],
        "orders": orders, "cross_k_subsets": subsets, "subset_seed": args.subset_seed,
        "n_items": len(items), "n_cross_k_rows": len(cross),
        "order_counts": {o: len(v) for o, v in per_order.items()},
        "file_sha256": shas, "wall_s": round(time.time() - t0, 1),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "scope": "V2-derived exploratory; not calibrated",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"tag": args.tag, "n_items": len(items), "n_cross_k_rows": len(cross), "wall_s": meta["wall_s"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
