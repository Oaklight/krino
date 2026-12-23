#!/usr/bin/env python3
"""Compute held-out raw per-task metrics for an R5 eval prediction JSONL.

Inference-only, CPU-only.  Reads the exact R5 eval plan and a prediction file
produced by ``rq1_r5_eval_predictions.py``, validates ids/q_type/gold/score
shapes, and computes the contract v1.0 raw metrics through
``model.evaluation.output_semantics`` plus the contract checks from
``model.scripts.rq2_contract_eval`` (risk-coverage and per-rubric ordinal
reliability).  It never fits a calibrator and reports no calibrated metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.evaluation import output_semantics as osem
from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_contract_eval as contract_eval
from model.scripts import rq2_post_calibration as pc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_predictions(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_report(
    plan_path: Path,
    plan_sha256: str,
    split: str,
    predictions_path: Path,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    bundle = gate.load_plan_bundle(plan_path, split=split, expected_sha256=plan_sha256)
    items = {str(item["id"]): item for item in bundle["items"]}
    predictions = load_predictions(predictions_path)
    seen: set[str] = set()
    for pred in predictions:
        rid = str(pred.get("id"))
        if rid in seen:
            raise ValueError(f"duplicate prediction id {rid!r}")
        seen.add(rid)
        if rid not in items:
            raise ValueError(f"prediction id {rid!r} not in plan")
        pc._check_prediction_record(pred, items[rid], "eval")
    missing = set(items) - seen
    if missing:
        raise ValueError(f"missing predictions for {len(missing)} plan items")
    plan_primary = {
        rid: {
            "texts": list(item["texts"]),
            "gold": int(item["gold"]),
            "source": str(item.get("source", "?")),
        }
        for rid, item in items.items()
    }
    by_id = {str(p["id"]): p for p in predictions}
    ordered = [by_id[rid] for rid in sorted(items)]
    contract = contract_eval.summarize_evaluation(
        ordered,
        plan_primary,
        scope="R5 v3 eval raw predictions (inference-only)",
        contract_version=osem.CONTRACT_VERSION,
        plan_counts={
            "plan_sha256": plan_sha256,
            "split": split,
            "masked_answerable_false": bundle.get("masked_total", 0),
        },
        bins=bins,
    )
    return {
        "schema": "krino.rq1_r5_raw_eval/1",
        "plan_sha256": plan_sha256,
        "split": split,
        "n_items": len(items),
        "n_predictions": len(predictions),
        "predictions_sha256": sha256_file(predictions_path),
        "calibration_stage": "raw_predictions_only_no_fit_apply",
        "per_task": contract["per_task"],
        "counts": contract["counts"],
        "contract_checks": contract["contract_checks"],
        "excluded_sensitivity": contract.get("excluded_sensitivity"),
        "mixed_diagnostic": contract["mixed_diagnostic"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args(argv)
    report = build_report(
        args.plan, args.plan_sha256, args.split, args.predictions, bins=args.bins
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "RAW_METRICS_WRITTEN",
                "n_items": report["n_items"],
                "per_task": {
                    task: {
                        key: value
                        for key, value in metrics.items()
                        if key
                        in (
                            "n",
                            "acc",
                            "nll_bernoulli",
                            "brier_bernoulli",
                            "ece_bernoulli",
                            "nll_categorical",
                            "brier_categorical",
                            "ece_top1",
                            "rps",
                            "level_mae",
                            "nll_level",
                            "brier_levels",
                            "ece_level",
                        )
                    }
                    for task, metrics in report["per_task"].items()
                },
                "out": str(args.out),
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
