"""Run the R1-R3 controlled matrix (or a subset) on one pinned split.

Smoke (synthetic fixture, no real data, performance numbers are not evidence):

    python -m model.scripts.run_joint_r1r3 --fixture 96 --steps 4 --out-root OUT

Real data requires a pinned file and, for any scored evaluation, a verified
clean-heldout whitelist:

    python -m model.scripts.run_joint_r1r3 --data-jsonl F --data-sha256 SHA \
        --clean-whitelist W --out-root OUT

Without ``--clean-whitelist`` a real-data run trains but skips scored
evaluation, and ``comparative_conclusions_allowed`` stays false.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from data.decision_v1_split import (
    STATUS_SMOKE,
    STATUS_UNVERIFIED,
    build_fixture,
    build_split_manifest,
    gate_eval_data,
    hash_split,
    load_clean_whitelist,
    load_items_pinned,
)
from model.src.joint_variants import ARMS, load_bare_backbone
from model.training.joint_r1r3 import Budget, LoraConfig, run_arm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "model", "configs", "joint_r1r3_matrix.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument(
        "--arms",
        nargs="+",
        choices=sorted(ARMS),
        help="subset of arms (default: config)",
    )
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], help="override config dtype")
    ap.add_argument("--steps", type=int, help="override budget.steps (applies to every arm)")
    ap.add_argument("--batch-size", type=int, help="override budget.batch_size")
    ap.add_argument("--backbone", help="override config backbone (e.g. a local tiny model)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--fixture", type=int, metavar="N", help="synthetic smoke fixture with N items")
    src.add_argument(
        "--data-jsonl",
        help="decision-v1 JSONL with hard gold and metadata.teacher_probs",
    )
    ap.add_argument("--data-sha256", help="pinned sha256 of --data-jsonl")
    ap.add_argument("--clean-whitelist", help="verified clean-heldout id whitelist")
    args = ap.parse_args(argv)

    with open(args.config) as f:
        cfg = json.load(f)
    arms = args.arms or cfg["arms"]
    budget = Budget(**cfg["budget"])
    if args.steps:
        budget.steps = args.steps
    if args.batch_size:
        budget.batch_size = args.batch_size
    lora = LoraConfig(**cfg["lora"])
    dtype_name = args.dtype or cfg["dtype"]
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    if args.device == "cpu" and dtype is torch.bfloat16:
        print(
            "bfloat16 on CPU is pathologically slow; use --dtype float32",
            file=sys.stderr,
        )
        return 2

    # --- data: one pinned split shared by every arm
    split = cfg["split"]
    if args.fixture:
        items = build_fixture(args.fixture, seed=budget.seed)
        status, source = (
            STATUS_SMOKE,
            {"fixture": f"build_fixture(n={args.fixture}, seed={budget.seed})"},
        )
    else:
        if not args.data_sha256:
            print("--data-jsonl requires --data-sha256 (pinned bytes)", file=sys.stderr)
            return 2
        items, digest = load_items_pinned(args.data_jsonl, args.data_sha256)
        status, source = STATUS_UNVERIFIED, {args.data_jsonl: digest}
    if "r2_kl" in arms and any("teacher_probs" not in i.metadata for i in items):
        print(
            "r2_kl needs metadata.teacher_probs on every item (same item set for all arms)",
            file=sys.stderr,
        )
        return 2
    whitelist = load_clean_whitelist(args.clean_whitelist) if args.clean_whitelist else None
    if whitelist is not None and not args.fixture:
        # The whitelist defines the eval set; everything else is training data.
        val_items = [i for i in items if i.id in whitelist[0]]
        train_items = [i for i in items if i.id not in whitelist[0]]
        split = {
            "salt": "whitelist",
            "val_fraction": len(val_items) / max(len(items), 1),
        }
    else:
        train_items, val_items = hash_split(items, split["val_fraction"], split["salt"])
    manifest = build_split_manifest(
        train_items,
        val_items,
        status=status,
        salt=split["salt"],
        val_fraction=split["val_fraction"],
        source_sha256=source,
    )
    gate = gate_eval_data(manifest, train_items, val_items, whitelist)
    if not gate.scored_eval_allowed:
        print(f"scored evaluation BLOCKED: {gate.reason}", file=sys.stderr)
    elif not gate.comparative_conclusions_allowed:
        print(f"note: {gate.reason}", file=sys.stderr)

    os.makedirs(args.out_root, exist_ok=True)
    data_prov = {"manifest": manifest}
    with open(os.path.join(args.out_root, "split_manifest.json"), "w") as f:
        json.dump(
            {
                "manifest": manifest,
                "gate": gate.to_dict(),
                "matrix_config": cfg,
                "arms": arms,
            },
            f,
            indent=2,
            sort_keys=True,
        )

    # --- arms: sequential, fresh backbone each time
    for name in arms:
        backbone, tokenizer, marker_ids, info = load_bare_backbone(
            args.backbone or cfg["backbone"], cfg["markers"], dtype, args.device
        )
        info["dtype"] = dtype_name
        result = run_arm(
            name,
            backbone=backbone,
            tokenizer=tokenizer,
            marker_ids=marker_ids,
            backbone_info=info,
            train_items=train_items,
            val_items=val_items,
            budget=budget,
            lora=lora,
            train_markers=cfg["train_markers"],
            out_dir=os.path.join(args.out_root, name),
            device=args.device,
            data_provenance=data_prov,
            gate=gate.to_dict(),
            repo_root=REPO_ROOT,
        )
        m = result["metrics"]
        if m is None:
            shown = "eval blocked"
        else:
            shown = f"acc={m['accuracy']:.3f}" + (
                "" if gate.comparative_conclusions_allowed else " (smoke only, not evidence)"
            )
        print(
            f"{name}: loss {result['train']['first_loss']:.4f} -> {result['train']['last_loss']:.4f}, "
            f"trainable {result['config']['trainable']['total_trainable']}, {shown}"
        )
        del backbone
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
