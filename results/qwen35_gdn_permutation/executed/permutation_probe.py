#!/usr/bin/env python3
"""Bounded real-model permutation/JS probe for the functional GDN branch.

The probe has two pre-registered protocols on the same existing R5 fixture and
initial trainable state:

``native``
    Established candidate-local row orders with natural-index markers.  This is
    a control for the older protocol; zero JS is allowed and is not called a
    display-permutation result.
``display``
    Display-slot markers, so each order changes candidate text.  At least one
    item must exceed the recorded JS threshold in each arm, and every backward
    must be finite with nonzero GDN gradients.

Every item/arm uses all orders in one loss and one backward.  Raw display and
natural score vectors are written so an independent stdlib verifier can
recompute CE and generalized JS.  No optimizer step, quality claim, new data,
or full-plan scan is performed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pilot  # noqa: E402
from model.scripts.train_panel2_lora import build_rows  # noqa: E402

SCHEMA = "krino.qwen35_gdn_permutation_probe/v2"
PADDING_PROTOCOL = "one full candidate group per order; identical row set and maximum width across orders and arms"
JS_GATE_NATS = 1e-6
ARMS = ("dense_batched", "functional_gdn")
MODES = ("native", "display")


def sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def load_fixture(
    path: Path, expected_sha256: str, provenance_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read only the bounded fixture and bind it to its CPU-built provenance."""
    data = path.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise ValueError(f"fixture SHA-256 mismatch: {actual} != {expected_sha256}")
    provenance = json.loads(provenance_path.read_text())
    if provenance["fixture_sha256"] != actual:
        raise ValueError("fixture provenance hash mismatch")
    if provenance["source_sha256"] != pilot.R5_PLAN_PINS["train"]["sha256"]:
        raise ValueError("fixture is not derived from the registered R5 train plan")
    rows, _, _ = build_rows(data, noul_gold="role")
    metadata: dict[str, dict[str, Any]] = {}
    for line in data.splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        metadata.setdefault(str(record["row_id"]), record)
    items = [
        {
            "id": row.row_id,
            "state": row.state,
            "instr": row.instructions,
            "texts": list(row.texts),
            "gold": int(row.gold),
            "q_type": row.q_type,
            "source": row.source,
            "split": row.split,
            "group": metadata.get(row.row_id, {}).get("group"),
            "state_key": metadata.get(row.row_id, {}).get("state_key"),
        }
        for row in rows
    ]
    if [item["id"] for item in items] != provenance["row_ids"]:
        raise ValueError("fixture row order differs from provenance")
    if any(item["split"] != "train" for item in items):
        raise ValueError("fixture contains a non-train role")
    return items, provenance


def order_input_evidence(
    model: pilot.PilotModel,
    item: dict[str, Any],
    orders: Sequence[Sequence[int]],
    *,
    display_markers: bool,
) -> list[dict[str, Any]]:
    """Bind each order to actual token rows, widths, and natural text hashes."""
    records = []
    k = len(item["texts"])
    for order in orders:
        head, suffixes = pilot.encode_ordered_candidate_texts(
            model.tok, item, order, display_markers=display_markers
        )
        display_hashes = [
            sha256_bytes(json.dumps([head, *suffix], separators=(",", ":")).encode())
            for suffix in suffixes
        ]
        natural_hashes: list[str | None] = [None] * k
        for slot, candidate in enumerate(order):
            natural_hashes[int(candidate)] = display_hashes[slot]
        if any(value is None for value in natural_hashes):
            raise RuntimeError("order input remapping left a missing row")
        records.append(
            {
                "order": list(order),
                "suffix_width": max(len(tokens) for tokens in suffixes),
                "display_row_sha256": display_hashes,
                "natural_row_sha256": natural_hashes,
            }
        )
    widths = {record["suffix_width"] for record in records}
    if len(widths) != 1:
        raise RuntimeError("full-group order widths differ; refusing confounded probe")
    return records


def unique_orders(k: int, seed: str) -> list[list[int]]:
    """Return canonical, reverse, and (when distinct) one seeded random order."""
    canonical = list(range(k))
    reverse = list(reversed(canonical))
    orders = [canonical]
    if reverse != canonical:
        orders.append(reverse)
    random_order = list(canonical)
    random.Random(seed).shuffle(random_order)
    if random_order not in orders:
        orders.append(random_order)
    return orders


def _gradient_snapshot(model: pilot.PilotModel) -> dict[str, torch.Tensor]:
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_trainable.items()
        if parameter.grad is not None
    }


def _clear_gradients(model: pilot.PilotModel) -> None:
    for parameter in model.trainable:
        parameter.grad = None


def _gdn_names(model: pilot.PilotModel) -> set[str]:
    return {name for name in model.named_trainable if "linear_attn" in name}


def _finite_gradients(grads: dict[str, torch.Tensor]) -> bool:
    return bool(grads) and all(
        bool(torch.isfinite(value).all()) for value in grads.values()
    )


def run_item(
    model: pilot.PilotModel,
    item: dict[str, Any],
    mode: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run matched arms from the same initial state with one backward per arm."""
    orders = unique_orders(
        len(item["texts"]), f"permutation-probe:{args.seed}:{item['id']}"
    )
    display_markers = mode == "display"
    if args.candidate_batch < len(item["texts"]):
        raise ValueError(
            "the matched probe requires candidate_batch >= K for one full group"
        )
    order_inputs = order_input_evidence(
        model, item, orders, display_markers=display_markers
    )
    result: dict[str, Any] = {
        "id": item["id"],
        "q_type": item["q_type"],
        "gold": int(item["gold"]),
        "K": len(item["texts"]),
        "mode": mode,
        "orders": orders,
        "order_inputs": order_inputs,
        "arms": {},
    }
    snapshots: dict[str, dict[str, torch.Tensor]] = {}
    for arm in ARMS:
        model.restore_trainable(model.initial_state)
        model.set_mode(True)
        _clear_gradients(model)
        loss, diagnostics = pilot.batch_loss(
            arm,
            model,
            [(item, orders)],
            candidate_batch=args.candidate_batch,
            lam=args.lam,
            grad=True,
            record_diagnostics=True,
            display_markers=display_markers,
        )
        loss.backward()
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"non-finite loss for {item['id']}/{mode}/{arm}")
        grads = _gradient_snapshot(model)
        if not _finite_gradients(grads):
            raise FloatingPointError(
                f"non-finite gradient for {item['id']}/{mode}/{arm}"
            )
        snapshots[arm] = grads
        entry = diagnostics[0]
        result["arms"][arm] = {
            "loss": float(loss.detach()),
            "ce": entry["ce"],
            "js": entry["js"],
            "order_diagnostics": [entry],
            "gradient_finite": True,
            "gdn_gradient_nonzero": any(
                name in _gdn_names(model) and bool(torch.any(value != 0))
                for name, value in grads.items()
            ),
        }
    gdn_names = _gdn_names(model)
    dense_gdn = {
        name: value
        for name, value in snapshots["dense_batched"].items()
        if name in gdn_names
    }
    functional_gdn = {
        name: value
        for name, value in snapshots["functional_gdn"].items()
        if name in gdn_names
    }
    if set(dense_gdn) != set(functional_gdn) or not dense_gdn:
        raise RuntimeError("GDN gradient keys differ between arms")
    result["gdn_gradient_parity"] = pilot.gradient_stats(dense_gdn, functional_gdn)
    dense_scores = result["arms"]["dense_batched"]["order_diagnostics"][0]["orders"]
    functional_scores = result["arms"]["functional_gdn"]["order_diagnostics"][0][
        "orders"
    ]
    result["between_arm_max_abs_score_diff"] = max(
        abs(left - right)
        for dense_order, functional_order in zip(dense_scores, functional_scores)
        for left, right in zip(
            dense_order["natural_scores"], functional_order["natural_scores"]
        )
    )
    return result


def summarize(
    records: Sequence[dict[str, Any]], mode: str, lam: float
) -> dict[str, Any]:
    selected = [record for record in records if record["mode"] == mode]
    arms = {}
    for arm in ARMS:
        cells = [record["arms"][arm] for record in selected]
        js_values = [float(cell["js"]) for cell in cells]
        arms[arm] = {
            "items": len(cells),
            "max_js_nats": max(js_values),
            "mean_js_nats": sum(js_values) / len(js_values),
            "items_above_js_gate": sum(value > JS_GATE_NATS for value in js_values),
            "all_backward_finite": all(cell["gradient_finite"] for cell in cells),
            "all_gdn_gradients_nonzero": all(
                cell["gdn_gradient_nonzero"] for cell in cells
            ),
            "max_loss_ce_js_residual": max(
                abs(float(cell["loss"]) - (float(cell["ce"]) + lam * float(cell["js"])))
                for cell in cells
            ),
        }
    return {
        "items": len(selected),
        "arms": arms,
        "max_between_arm_abs_score_diff": max(
            float(record["between_arm_max_abs_score_diff"]) for record in selected
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-items", type=int, default=6)
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-layers", type=int, default=4)
    parser.add_argument("--out-public", type=Path, required=True)
    parser.add_argument("--out-private", type=Path, required=True)
    args = parser.parse_args()
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise SystemExit("the real-model probe requires CUDA")
    if args.lam != 0.5:
        raise SystemExit("the pre-registered probe requires lam=0.5")

    items, provenance = load_fixture(args.fixture, args.fixture_sha256, args.provenance)
    if args.max_items < 1 or args.max_items > len(items):
        raise SystemExit(f"--max-items must be between 1 and {len(items)}")
    items = items[: args.max_items]
    model = pilot.PilotModel(args.model, args.device, args)
    public: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": "bounded real-model permutation/JS probe; exploratory; no quality or speed claim",
        "model": {"id": args.model, "revision": model.revision},
        "env": pilot.env_info(),
        "implementation": {
            "permutation_probe.py": pilot.sha256_file(Path(__file__)),
            "pilot.py": pilot.sha256_file(Path(pilot.__file__)),
            "functional_hybrid_cache.py": pilot.sha256_file(
                ROOT / "model/src/functional_hybrid_cache.py"
            ),
        },
        "fixture": {
            "sha256": provenance["fixture_sha256"],
            "source_sha256": provenance["source_sha256"],
            "row_ids": provenance["row_ids"],
            "q_types": provenance["q_types"],
            "records": provenance["records"],
        },
        "config": {
            "seed": args.seed,
            "max_items": args.max_items,
            "candidate_batch": args.candidate_batch,
            "lam": args.lam,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_layers": args.lora_layers,
            "js_gate_nats": JS_GATE_NATS,
            "modes": list(MODES),
            "arms": list(ARMS),
            "backward_per_item_arm": 1,
            "optimizer_steps": 0,
            "padding_protocol": PADDING_PROTOCOL,
            "one_group_per_order": True,
        },
        "records": [],
        "status": "RUNNING",
        "blockers": [],
    }
    private: dict[str, Any] = {
        "pid": os.getpid(),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device),
        "argv": sys.argv,
        "paths": {"fixture": str(args.fixture), "provenance": str(args.provenance)},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        for mode in MODES:
            for item in items:
                record = run_item(model, item, mode, args)
                public["records"].append(record)
                print(
                    json.dumps(
                        {
                            "id": item["id"],
                            "mode": mode,
                            "arms": {arm: record["arms"][arm]["js"] for arm in ARMS},
                        }
                    ),
                    flush=True,
                )
        public["summary"] = {
            mode: summarize(public["records"], mode, args.lam) for mode in MODES
        }
        blockers = []
        for arm in ARMS:
            display = public["summary"]["display"]["arms"][arm]
            if display["items_above_js_gate"] < 1:
                blockers.append(
                    f"display/{arm}: no item exceeded JS gate {JS_GATE_NATS}"
                )
            if not display["all_backward_finite"]:
                blockers.append(f"display/{arm}: non-finite backward")
            if not display["all_gdn_gradients_nonzero"]:
                blockers.append(f"display/{arm}: zero GDN gradient")
        public["blockers"] = blockers
        public["status"] = "PASS" if not blockers else "BLOCKED"
    except Exception as error:  # noqa: BLE001 - preserve a bounded failure artifact
        public["status"] = "BLOCKED"
        public["blockers"] = [f"{type(error).__name__}: {error}"]
        public["summary"] = {
            mode: summarize(public["records"], mode, args.lam)
            for mode in MODES
            if any(record["mode"] == mode for record in public["records"])
        }
    private["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    private["peak_allocated_gib"] = (
        torch.cuda.max_memory_allocated(model.device) / 2**30
    )
    args.out_public.parent.mkdir(parents=True, exist_ok=True)
    args.out_private.parent.mkdir(parents=True, exist_ok=True)
    args.out_public.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    args.out_private.write_text(
        json.dumps({"public": public, "private": private}, indent=2, sort_keys=True)
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": public["status"],
                "blockers": public["blockers"],
                "summary": public.get("summary"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if public["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
