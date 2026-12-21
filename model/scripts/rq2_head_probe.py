#!/usr/bin/env python3
"""Independent battery probe for learned-head checkpoints (frozen_head / joint).

Companion to position_bias_probe.py for the RQ2 learning-strategy checkpoints
written by model/scripts/rq2_learning_study.py:

  checkpoint.pt = {"cfg": {"readout", "strategy", ...}, "state": state}
  state keys: optional lora_* (joint/lora) and head.weight + head.bias (marker)
              or head.codes + head.bias (panel2); head tensors float32.

The probe builds the same layouts and battery as position_bias_probe.py
(layout_marker_causal / layout_panel2, battery orders from
position_bias.battery, same per-item log format and hashes).  The backbone
forward is unpadded causal, matching the probe's other arms; LoRA, when
present, is merged into the weights before scoring, and the learned head is
applied to the slot/final hidden state in float32.

``lora``-strategy checkpoints (adapter.pt, no head) are scored by
position_bias_probe.py --adapter directly; ``frozen`` (no checkpoint) by
position_bias_probe.py without --adapter.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from model.evaluation import lmhead_readout as lh
from model.evaluation import position_bias as pb
from model.scripts import position_bias_probe as probe


class HeadScorer:
    """score(arm, item_id, state, instr, texts, d2n) -> natural scores."""

    def __init__(self, model_id: str, device: str, dtype: str, checkpoint: str | Path | None,
                 readout: str, padded_bucket: int | None = None):
        from model.scripts import lmhead_pilot as lp
        import torch
        from model.src import lora

        self.lp = lp
        self.readout = readout
        self.padded_bucket = padded_bucket
        self.reader = lp.Reader(model_id, device, None, dtype)
        self.cfg: dict[str, Any] = {}
        self.head: dict[str, Any] = {}
        if checkpoint is not None:
            blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.cfg = blob.get("cfg", {}) or {}
            state = blob.get("state", blob)
            ck_readout = self.cfg.get("readout")
            if ck_readout and ck_readout != readout:
                raise ValueError(f"checkpoint readout {ck_readout!r} != requested {readout!r}")
            lora_state = {k: v for k, v in state.items() if "lora_" in k}
            if lora_state:
                lc = self.cfg.get("lora_cfg") or {"rank": 16, "alpha": 32, "last_n_layers": 8}
                lora.inject_lora(self.reader.model, targets=("q_proj", "k_proj", "v_proj", "o_proj"),
                                 rank=lc["rank"], alpha=lc["alpha"], last_n_layers=lc["last_n_layers"])
                full = self.reader.model.state_dict()
                self.reader.model.load_state_dict({k: v for k, v in lora_state.items() if k in full}, strict=False)
                lora.merge_lora(self.reader.model)
                self.reader.model.eval()
            self.head = {k[len("head."):]: v for k, v in state.items() if k.startswith("head.")}
            if not self.head and self.cfg.get("strategy") in ("frozen_head", "joint"):
                raise ValueError("head-strategy checkpoint has no head.* tensors")
            if self.head:
                for k in self.head:
                    self.head[k] = self.head[k].to(self.reader.device).float()
        if readout == "marker_causal":
            if self.head and "weight" not in self.head:
                raise ValueError("marker_causal checkpoint head lacks weight/bias")
        elif readout == "panel2":
            if self.head and ("codes" not in self.head or "bias" not in self.head):
                raise ValueError("panel2 checkpoint head lacks codes/bias")
        else:
            raise ValueError(f"unsupported readout {readout!r}")
        self.head_used = bool(self.head)

    def _padded_hidden(self, ids):
        import torch
        n = len(ids)
        width = ((n + self.padded_bucket - 1) // self.padded_bucket) * self.padded_bucket
        dev = self.reader.device
        tensor = torch.zeros((1, width), dtype=torch.long, device=dev)
        tensor[0, :n] = torch.tensor(ids, device=dev)
        am = torch.zeros((1, width), dtype=torch.long, device=dev)
        am[0, :n] = 1
        with torch.no_grad():
            out = self.reader.model.model(input_ids=tensor, attention_mask=am)
        return out.last_hidden_state[0], n

    def _marker(self, item_id, state, instr, texts, d2n):
        lp, reader = self.lp, self.reader
        k = len(texts)
        if self.head:
            layout = lh.layout_marker_causal(state, instr, texts, lh.stable_ids(k), d2n)
            ids, spans = lp.tokenize_layout(reader, layout)
            slots = layout.slot_indices()
            if self.padded_bucket:
                hs, _ = self._padded_hidden(ids)
                h = hs[[spans[i][1] - 1 for i in slots]]
            else:
                h = lp.forward_causal(reader, ids, [spans[i][1] - 1 for i in slots])
            z = (h.float() @ self.head["weight"].float()) + self.head["bias"].float()
            natural = [0.0] * k
            for seg_index, value in zip(slots, z.tolist()):
                natural[layout.segments[seg_index].cand] = value
            return natural, None
        if self.padded_bucket:
            layout = lh.layout_marker_causal(state, instr, texts, lh.stable_ids(k), d2n)
            ids, spans = lp.tokenize_layout(reader, layout)
            slots = layout.slot_indices()
            hs, _ = self._padded_hidden(ids)
            h = hs[[spans[i][1] - 1 for i in slots]]
            z = reader.margin(h, reader.yes_sp, reader.no_sp).tolist()
            natural = [0.0] * k
            for seg_index, value in zip(slots, z):
                natural[layout.segments[seg_index].cand] = value
            return natural, None
        natural, _, _ = lp.arm_marker(reader, item_id, state, instr, texts, d2n, "marker_causal")
        return natural, None

    def _panel2(self, item_id, state, instr, texts, d2n):
        lp, reader = self.lp, self.reader
        k = len(texts)
        if self.head:
            codes = lp.cached_codes(reader, k, "space")
            layout = lh.layout_panel2(state, instr, texts, codes, d2n, "plain")
            ids, _ = lp.tokenize_layout(reader, layout)
            if self.padded_bucket:
                hs, n = self._padded_hidden(ids)
                h = hs[n - 1]
            else:
                h = lp.forward_causal(reader, ids, [len(ids) - 1])[0]
            z = (self.head["codes"][:k].float() @ h.float()) + self.head["bias"][:k].float()
            return lh.remap_scores(z.tolist(), d2n), None
        if self.padded_bucket:
            codes = lp.cached_codes(reader, k, "space")
            layout = lh.layout_panel2(state, instr, texts, codes, d2n, "plain")
            ids, _ = lp.tokenize_layout(reader, layout)
            hs, n = self._padded_hidden(ids)
            h = hs[n - 1]
            code_ids = [reader.enc(" " + c)[0] for c in codes]
            z = reader.logit(h, code_ids).tolist()
            return lh.remap_scores(z, d2n), None
        natural, _, _ = lp.arm_panel2(reader, item_id, state, instr, texts, d2n, "plain")
        return natural, None

    def score(self, arm, item_id, state, instr, texts, d2n):
        if arm == "marker_causal":
            return self._marker(item_id, state, instr, texts, d2n)
        if arm == "panel2":
            return self._panel2(item_id, state, instr, texts, d2n)
        raise ValueError(f"unsupported arm {arm!r}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head", "--checkpoint", dest="checkpoint", required=True)
    p.add_argument("--readout", required=True, choices=["marker_causal", "panel2"])
    p.add_argument("--rows", required=True, help="flat rows JSONL (same as probe --exploratory-rows)")
    p.add_argument("--ks", default="natural,8,32,64,128,256")
    p.add_argument("--n-items", type=int, default=100)
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--distractors", default="random", choices=["random", "hard"])
    p.add_argument("--long-factor", type=int, default=1)
    p.add_argument("--budget-min", type=float, default=120.0)
    p.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--code-commit", default="unresolved")
    p.add_argument("--per-item-output", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    loaded = probe.load_exploratory_rows(args.rows)
    base_items = [
        {"id": r["id"], "state": r["state"], "instr": r["instr"], "texts": list(r["texts"]),
         "gold": int(r["gold"]),
         "group": {"tier": str(r.get("q_type", "exploratory")),
                   **({k: str(v) for k, v in r["group"].items()} if isinstance(r.get("group"), dict) else {})}}
        for r in loaded["rows"]
    ]
    pool = sorted({t for r in loaded["rows"] for t in r["texts"] if str(t).strip()})
    data_meta = {"kind": "exploratory_rows", "rows_sha256": loaded["rows_sha256"], "manifest_sha256": None,
                 "smoke": True, "n_items": len(base_items), "n_pool": len(pool), "exploratory": True}
    deadline = time.time() + 60 * args.budget_min
    scorer = HeadScorer(args.model, args.device, args.dtype, args.checkpoint, args.readout)
    from model.scripts import position_bias_probe as _p
    snap_name = None
    try:
        snap = Path(scorer.lp.snapshot_download(args.model, local_files_only=True))
        snap_name = snap.name
    except Exception:
        snap_name = None
    per_item_meta = probe.build_per_item_meta(
        args, model_revision=snap_name, data=data_meta,
        adapter_sha256=probe.file_sha256(args.checkpoint),
    )
    # adapter_sha256 in meta carries the checkpoint sha256 for head checkpoints
    per_item_meta["checkpoint_sha256"] = per_item_meta["adapter_sha256"]
    per_item_meta["head_used"] = scorer.head_used
    per_item_meta["readout"] = args.readout
    per_item_meta["config_sha256"] = probe.canonical_sha256(
        {k: v for k, v in per_item_meta.items() if k != "config_sha256"})
    result: dict[str, Any] = {"cells": [], "null": [], "exploratory": True, "data": data_meta,
                              "checkpoint": Path(args.checkpoint).name,
                              "checkpoint_sha256": probe.file_sha256(args.checkpoint),
                              "head_used": scorer.head_used,
                              "per_item": {"schema": probe.PER_ITEM_SCHEMA,
                                           "config_sha256": per_item_meta["config_sha256"]}}
    fh = open(args.per_item_output, "w", encoding="utf-8")
    probe.write_per_item_lines(fh, [per_item_meta]); fh.flush()
    for k_raw in [x for x in args.ks.split(",") if x]:
        if k_raw == "natural":
            items, status = base_items[:: max(1, len(base_items) // args.n_items)][: args.n_items], "ok"
        else:
            items, status = probe.grow(base_items, int(k_raw), args.distractors, args.long_factor, pool, args.n_items)
        cell = {"head": "retained", "arm": args.readout, "k": k_raw, "distractors": args.distractors,
                "long_factor": args.long_factor, "item_status": status}
        if not items:
            cell["status"] = status; result["cells"].append(cell); continue
        import torch
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            recs, st = probe.run_cell(scorer.score, args.readout, items, args.seed, args.n_random, deadline)
        except Exception as exc:  # noqa: BLE001
            cell["status"] = f"refused: {exc}"[:200]; result["cells"].append(cell); continue
        cell["status"] = st
        cell["wall_s"] = round(time.time() - t0, 3)
        if cuda:
            cell["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        if recs:
            lines = probe.per_item_records(recs, config_sha256=per_item_meta["config_sha256"], head="retained",
                                           arm=args.readout, k_cell=k_raw, distractors=args.distractors,
                                           long_factor=args.long_factor)
            probe.write_per_item_lines(fh, lines); fh.flush()
            cell["per_item_rows"] = len(lines)
        if len(recs) >= 2:
            summ = probe.summarize(recs, args.n_boot, None, False)
            cell.update(summ)
            cell["by_tier"] = {t: s["point"] for t, s in pb.subgroups(recs, "tier", 100).items()}
        result["cells"].append(cell)
        Path(args.output).with_suffix(".partial.json").write_text(json.dumps(result, indent=1, default=float))
        pt = cell.get("report", {}).get("point", {})
        print(args.readout, k_raw, cell["status"], {m: round(pt[m], 3) for m in ("accuracy", "top1_flip", "slot_tv") if m in pt}, flush=True)
    fh.close()
    result["_provenance"] = {"model_id": args.model, "revision": snap_name, "code_commit": args.code_commit,
                             "args": vars(args), "wall_min": round((time.time() - (deadline - 60 * args.budget_min)) / 60, 2),
                             "gates": [g.__dict__ for g in pb.GATES]}
    Path(args.output).write_text(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
