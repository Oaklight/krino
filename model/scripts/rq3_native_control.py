#!/usr/bin/env python3
"""Pretrained native-readout controls on the RQ3 3,000-item instrument.

This is a self-contained equivalent of ``rq3_eval_orders_k.py --native-control``
from the RQ3 study tree (``981ccdd`` plus the control patch).  It uses the same
plan parser, item order, four display orders and cross-K subset selection, but
only the frozen backbone's own LM-head readout:

* Marker: yes/no margin at each candidate-local slot.
* Panel-2: code-token logits at the final position.

There is no trained head, no LoRA branch and no checkpoint state.  The source
checkpoint named in the runner is provenance for the paired fresh
frozen-head arm only; its weights are never loaded.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from model.evaluation import lmhead_readout as lh
from model.scripts import lmhead_pilot as lp

SCOPE = "V2-derived exploratory; not calibrated; no new training"


from model.scripts.rq3_native_common import (
    ORDERS,
    order_indices,
    parse_plan,
    sha256_file,
    subset_spec,
)


class NativeControlModel:
    """Frozen pretrained LM-head readout with no trainable state."""

    def __init__(self, readout: str, device: str, dtype: str) -> None:
        if readout not in ("marker_causal", "panel2"):
            raise ValueError(f"unsupported readout {readout!r}")
        self.readout = readout
        self.reader = lp.Reader("Qwen/Qwen3-Reranker-0.6B", device, None, dtype)
        self.model = self.reader.model
        for param in self.model.parameters():
            param.requires_grad_(False)

    def _forward(self, layout) -> tuple[torch.Tensor, list[tuple[int, int]], int]:
        reader = self.reader
        ids, spans = lp.tokenize_layout(reader, layout)
        n = len(ids)
        width = ((n + 255) // 256) * 256
        dev = reader.device
        tensor = torch.zeros((1, width), dtype=torch.long, device=dev)
        tensor[0, :n] = torch.tensor(ids, device=dev)
        am = torch.zeros((1, width), dtype=torch.long, device=dev)
        am[0, :n] = 1
        out = reader.model.model(input_ids=tensor, attention_mask=am)
        return out.last_hidden_state[0], spans, n

    def scores(self, item: dict[str, Any], order: list[int]) -> list[float]:
        reader = self.reader
        st, ins, tx = item["state"], item["instr"], item["texts"]
        k = len(tx)
        if self.readout == "marker_causal":
            layout = lh.layout_marker_causal(st, ins, tx, lh.stable_ids(k), order)
            hs, spans, _ = self._forward(layout)
            slots = layout.slot_indices()
            last = [spans[i][1] - 1 for i in slots]
            z = reader.margin(hs[last], reader.yes_sp, reader.no_sp)
        else:
            codes = lp.cached_codes(reader, k, "space")
            layout = lh.layout_panel2(st, ins, tx, codes, order, "plain")
            hs, _, n = self._forward(layout)
            h = hs[n - 1]
            code_ids = [reader.enc(f" {c}")[0] for c in codes]
            z = reader.logit(h, code_ids)
            out: list[float | None] = [None] * k
            for slot, cand in enumerate(order):
                out[cand] = float(z[slot])
            return [float(v) for v in out]
        out = [None] * k
        for slot, seg_index in enumerate(slots):
            out[layout.segments[seg_index].cand] = float(z[slot])
        return [float(v) for v in out]


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def run_control(
    arm: dict[str, Any],
    items: list[dict[str, Any]],
    out_dir: Path,
    device: str,
    dtype: str,
    limit: int = 0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if limit:
        items = items[:limit]
    model = NativeControlModel(arm["readout"], device, dtype)
    per_order: dict[str, list[dict[str, Any]]] = {o: [] for o in ORDERS}
    cross: list[dict[str, Any]] = []
    t0 = time.time()
    with torch.no_grad():
        for item in items:
            k = len(item["texts"])
            base = {
                "id": item["id"],
                "q_type": item["q_type"],
                "source": item["source"],
                "gold": int(item["gold"]),
                "k": k,
                "dup_option_text": len(set(item["texts"])) != len(item["texts"]),
            }
            for name in ORDERS:
                per_order[name].append(
                    {
                        **base,
                        "scores": model.scores(
                            item, order_indices(name, k, item["id"])
                        ),
                    }
                )
            if item["q_type"] == "choice" and not base["dup_option_text"]:
                for k_sub in (2, 3, 4):
                    spec = subset_spec(item, k_sub, seed=0)
                    if spec is None:
                        continue
                    sub = spec["item"]
                    cross.append(
                        {
                            "id": item["id"],
                            "k_sub": k_sub,
                            "k_natural": k,
                            "gold_natural": base["gold"],
                            "indices": spec["indices"],
                            "gold_in_subset": spec["gold_in_subset"],
                            "scores": model.scores(sub, list(range(k_sub))),
                        }
                    )
    shas = {}
    for name in ORDERS:
        path = out_dir / f"predictions.{name}.jsonl"
        write_jsonl(path, per_order[name])
        shas[path.name] = sha256_file(path)
    path = out_dir / "cross_k.jsonl"
    write_jsonl(path, cross)
    shas[path.name] = sha256_file(path)
    meta = {
        "schema": "krino.rq3_native_control/v1",
        "tag": f"native_{arm['readout']}_s{int(arm['seed'])}",
        "arm": {
            "tag": f"native_{arm['readout']}_s{int(arm['seed'])}",
            "readout": arm["readout"],
            "strategy": "native_pretrained",
            "seed": int(arm["seed"]),
            "budget": 0,
            "checkpoint": arm["checkpoint"],
        },
        "checkpoint_sha256": sha256_file(Path(arm["checkpoint"])),
        "eval_plan_sha256": run_control.plan_sha,
        "orders": list(ORDERS),
        "cross_k_subsets": [2, 3, 4],
        "subset_seed": 0,
        "n_items": len(items),
        "n_cross_k_rows": len(cross),
        "order_counts": {o: len(v) for o, v in per_order.items()},
        "file_sha256": shas,
        "wall_s": round(time.time() - t0, 1),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "scope": SCOPE,
        "control_init": {
            "kind": "pretrained_native_lm_head",
            "seed": int(arm["seed"]),
            "source_strategy": arm["strategy"],
            "source_checkpoint": arm["checkpoint"],
            "source_checkpoint_sha256": sha256_file(Path(arm["checkpoint"])),
        },
        "source_arm": {
            k: arm[k]
            for k in ("tag", "readout", "strategy", "seed", "budget", "checkpoint")
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(
        json.dumps(
            {
                "tag": meta["tag"],
                "n_items": len(items),
                "n_cross_k_rows": len(cross),
                "wall_s": meta["wall_s"],
            }
        ),
        flush=True,
    )
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runner-json", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    arms = {x["tag"]: x for x in json.loads(a.runner_json.read_text())["arms"]}
    arm = arms[a.tag]
    items, report = parse_plan(a.plan, a.plan_sha256)
    items = [it for it in items if it["split"] == "val"]
    run_control.plan_sha = report["plan_sha256"]
    run_control(arm, items, a.outdir, a.device, a.dtype, a.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
