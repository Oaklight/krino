#!/usr/bin/env python3
"""Small-item smoke for the pretrained native RQ3 control.

Verifies that the control uses the frozen backbone's own LM-head readout by
comparing ``NativeControlModel`` against the existing ``lmhead_pilot`` native
arm path.  Also checks that no trainable head or adapter exists by
construction.  The comparison uses one shared model load per readout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from model.scripts import lmhead_pilot as lp
from model.scripts.rq3_native_common import parse_plan
from model.scripts.rq3_native_control import NativeControlModel


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--limit", type=int, default=8)
    a = p.parse_args()

    items, report = parse_plan(a.plan, a.plan_sha256)
    items = [it for it in items if it["split"] == "val"][: a.limit]
    results = []
    for readout in ("marker_causal", "panel2"):
        model = NativeControlModel(readout, a.device, a.dtype)
        if hasattr(model, "head") or hasattr(model, "lora_params"):
            raise SystemExit(
                "native control must not expose a trained head or LoRA params"
            )
        for it in items:
            order = list(range(len(it["texts"])))
            with torch.no_grad():
                got = model.scores(it, order)
                if readout == "marker_causal":
                    want, _, _ = lp.arm_marker(
                        model.reader,
                        it["id"],
                        it["state"],
                        it["instr"],
                        it["texts"],
                        order,
                        readout,
                    )
                else:
                    want, _, _ = lp.arm_panel2(
                        model.reader,
                        it["id"],
                        it["state"],
                        it["instr"],
                        it["texts"],
                        order,
                        "plain",
                    )
            results.append(
                {
                    "readout": readout,
                    "id": it["id"],
                    "q_type": it["q_type"],
                    "n": len(it["texts"]),
                    "native_vs_lp_max_abs": max(abs(x - y) for x, y in zip(got, want)),
                    "native_vs_lp_same_top1": max(range(len(got)), key=got.__getitem__)
                    == max(range(len(want)), key=want.__getitem__),
                }
            )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    payload = {
        "schema": "krino.rq3.native_control_smoke/1",
        "plan_sha256": report["plan_sha256"],
        "n_items_per_readout": len(items),
        "rows": results,
        "max_native_vs_lp": max(r["native_vs_lp_max_abs"] for r in results),
        "all_same_top1_vs_lp": all(r["native_vs_lp_same_top1"] for r in results),
    }
    a.out.write_text(json.dumps(payload, indent=1))
    print(
        json.dumps(
            {
                "max_native_vs_lp": payload["max_native_vs_lp"],
                "all_same_top1_vs_lp": payload["all_same_top1_vs_lp"],
            }
        )
    )
    return 0 if payload["all_same_top1_vs_lp"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
