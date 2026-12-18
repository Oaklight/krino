#!/usr/bin/env python3
"""Run novel multi-teacher generation in resumable rate-aware batches.

Each batch is an independent pipeline run with its own manifest, artifact
hashes, secret scan, cost/latency ledger and teacher reconciliation.  The
driver writes a plan-level manifest under the plan directory after every batch
so a large plan (for example 8K items) can be resumed and monitored.

The child command never receives API keys on its command line; it reads them
from --env-file or the environment.  No credentials are written to plan logs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.novel_decisions import atomic_write_json, sha256_file  # noqa: E402

PLAN_SCHEMA = "novel-multiteacher-plan-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def add_common_batch_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--plan-name", required=True)
    parser.add_argument("--target-items", type=int, default=8192)
    parser.add_argument("--batch-items", type=int, default=60)
    parser.add_argument("--base-seed", type=int, default=20261218)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--benchmark-dir", default=str(ROOT / "data" / "benchmarks"))
    parser.add_argument("--benchmark-file", action="append", default=[])
    parser.add_argument("--resolve", action="append", default=[])
    parser.add_argument("--local-drex-url", required=True)
    parser.add_argument("--generator-model", default="beam-1.0-fp8")
    parser.add_argument("--generator-max-tokens", type=int, default=8192)
    parser.add_argument("--generator-batch-size", type=int, default=12)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--local-drex-rate-rps", type=float, default=2.0)
    parser.add_argument("--commercial-drex-rate-rps", type=float, default=3.0)
    parser.add_argument("--jev-preview-rate-rps", type=float, default=8.0)
    parser.add_argument("--max-batch-retries", type=int, default=2)
    parser.add_argument(
        "--max-batches", type=int, default=0, help="0 means run until target_items"
    )
    parser.add_argument("--blocking-issue", action="append", default=[])
    parser.add_argument("--overwrite-plan", action="store_true")


def empty_plan(args: argparse.Namespace, plan_dir: Path) -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": PLAN_SCHEMA,
        "plan_name": args.plan_name,
        "plan_dir": str(plan_dir),
        "target_items": args.target_items,
        "batch_items": args.batch_items,
        "base_seed": args.base_seed,
        "status": "running",
        "process_pid": os.getpid(),
        "started_at": now,
        "updated_at": now,
        "started_monotonic": time.monotonic(),
        "accepted_items": 0,
        "completed_batches": 0,
        "current_batch_index": None,
        "current_batch_pid": None,
        "linear_disagreements": 0,
        "linear_teacher_label_records": 0,
        "generation_calls": 0,
        "counts": {
            "novel_items": 0,
            "teacher_label_records": 0,
            "reconciled": 0,
            "disagreements": 0,
            "generation_calls": 0,
            "gold_adjudication_queue": 0,
        },
        "teacher_totals": {},
        "rate_cost_totals": {},
        "exclusion_totals": {
            "benchmark_rows": 0,
            "benchmark_sources": 0,
            "benchmark_families": 0,
            "accepted": 0,
            "rejected_total": 0,
            "exact_state_hits": 0,
            "minhash_hits": 0,
            "rejected_by_reason": {},
        },
        "secret_scans": {"batches_checked": 0, "all_passed": True},
        "batches": [],
        "blocking_issues": list(args.blocking_issue),
        "last_error": None,
        "throughput": {"items_per_s": 0.0, "elapsed_s": 0.0},
    }


def aggregate_batch(
    plan: dict[str, Any], manifest: dict[str, Any], batch_entry: dict[str, Any]
) -> None:
    counts = manifest.get("counts") or {}
    plan["counts"]["novel_items"] += int(counts.get("novel_items") or 0)
    plan["counts"]["teacher_label_records"] += int(
        counts.get("teacher_label_records") or 0
    )
    plan["counts"]["reconciled"] += int(counts.get("reconciled") or 0)
    plan["counts"]["disagreements"] += int(counts.get("disagreements") or 0)
    plan["counts"]["generation_calls"] += int(counts.get("generation_calls") or 0)
    plan["counts"]["gold_adjudication_queue"] += int(
        counts.get("gold_adjudication_queue") or 0
    )
    plan["accepted_items"] += int(counts.get("novel_items") or 0)

    for teacher, stat in (
        (manifest.get("agreement") or {}).get("teacher_stats") or {}
    ).items():
        total = plan["teacher_totals"].setdefault(
            teacher,
            {
                "items": 0,
                "valid": 0,
                "failures": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "latency_sum_s": 0.0,
                "latency_max_s": 0.0,
            },
        )
        total["items"] += int(stat.get("items") or 0)
        total["valid"] += int(stat.get("valid") or 0)
        total["failures"] += int(stat.get("failures") or 0)
        total["tokens_in"] += int(stat.get("tokens_in") or 0)
        total["tokens_out"] += int(stat.get("tokens_out") or 0)
        total["cost_usd"] += float(stat.get("cost_usd") or 0.0)
        total["latency_sum_s"] += float(stat.get("latency_sum") or 0.0)
        if stat.get("latency_max_s") is not None:
            total["latency_max_s"] = max(
                total["latency_max_s"], float(stat["latency_max_s"])
            )

    for service, stat in (manifest.get("rate_cost") or {}).items():
        total = plan["rate_cost_totals"].setdefault(
            service,
            {
                "attempts_total": 0,
                "responses_ok": 0,
                "failures": 0,
                "retries": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "latency_weighted_sum_s": 0.0,
                "latency_max_s": 0.0,
            },
        )
        attempts = int(stat.get("attempts_total") or 0)
        total["attempts_total"] += attempts
        total["responses_ok"] += int(stat.get("responses_ok") or 0)
        total["failures"] += int(stat.get("failures") or 0)
        total["retries"] += int(stat.get("retries") or 0)
        total["tokens_in"] += int(stat.get("tokens_in") or 0)
        total["tokens_out"] += int(stat.get("tokens_out") or 0)
        total["cost_usd"] += float(stat.get("cost_usd") or 0.0)
        if stat.get("latency_mean_s") is not None:
            total["latency_weighted_sum_s"] += float(stat["latency_mean_s"]) * attempts
        if stat.get("latency_max_s") is not None:
            total["latency_max_s"] = max(
                total["latency_max_s"], float(stat["latency_max_s"])
            )

    exclusion = manifest.get("exclusion") or {}
    ex = plan["exclusion_totals"]
    ex["benchmark_rows"] = max(
        ex["benchmark_rows"], int(exclusion.get("benchmark_rows") or 0)
    )
    ex["benchmark_sources"] = max(
        ex["benchmark_sources"], len(exclusion.get("benchmark_sources") or [])
    )
    ex["benchmark_families"] = max(
        ex["benchmark_families"], len(exclusion.get("benchmark_families") or [])
    )
    ex["accepted"] += int(exclusion.get("accepted") or 0)
    ex["rejected_total"] += int(exclusion.get("rejected_total") or 0)
    ex["exact_state_hits"] += int(exclusion.get("exact_state_hits") or 0)
    ex["minhash_hits"] += int(exclusion.get("minhash_hits") or 0)
    for reason, count in (exclusion.get("rejected_by_reason") or {}).items():
        ex["rejected_by_reason"][reason] = int(
            ex["rejected_by_reason"].get(reason) or 0
        ) + int(count)

    scan = manifest.get("secret_scan") or {}
    plan["secret_scans"]["batches_checked"] += 1
    plan["secret_scans"]["all_passed"] = bool(
        plan["secret_scans"]["all_passed"] and scan.get("passed")
    )
    plan["completed_batches"] += 1
    plan["batches"].append(batch_entry)


def finalize_metrics(plan: dict[str, Any]) -> None:
    elapsed = time.monotonic() - float(
        plan.get("started_monotonic") or time.monotonic()
    )
    plan["elapsed_s"] = round(elapsed, 3)
    plan["throughput"] = {
        "items_per_s": round(plan["accepted_items"] / elapsed, 4)
        if elapsed > 0
        else 0.0,
        "elapsed_s": round(elapsed, 3),
    }
    for teacher, total in plan["teacher_totals"].items():
        items = total["items"]
        total["valid_rate"] = round(total["valid"] / items, 4) if items else None
        total["latency_mean_s"] = (
            round(total["latency_sum_s"] / items, 4) if items else None
        )
    for service, total in plan["rate_cost_totals"].items():
        attempts = total["attempts_total"]
        total["latency_mean_s"] = (
            round(total["latency_weighted_sum_s"] / attempts, 4) if attempts else None
        )
        total["cost_usd"] = round(total["cost_usd"], 8)
    plan["updated_at"] = utc_now()


def batch_command(
    args: argparse.Namespace, run_id: str, count: int, seed: int
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "generate_novel_multiteacher.py"),
        "--output-dir",
        args.output_root,
        "--run-id",
        run_id,
        "--count",
        str(count),
        "--seed",
        str(seed),
        "--benchmark-dir",
        args.benchmark_dir,
        "--local-drex-url",
        args.local_drex_url,
        "--generator-model",
        args.generator_model,
        "--generator-max-tokens",
        str(args.generator_max_tokens),
        "--generator-batch-size",
        str(args.generator_batch_size),
        "--max-workers",
        str(args.max_workers),
        "--timeout",
        str(args.timeout),
        "--local-drex-rate-rps",
        str(args.local_drex_rate_rps),
        "--commercial-drex-rate-rps",
        str(args.commercial_drex_rate_rps),
        "--jev-preview-rate-rps",
        str(args.jev_preview_rate_rps),
    ]
    if args.env_file:
        cmd.extend(["--env-file", args.env_file])
    for path in args.benchmark_file:
        cmd.extend(["--benchmark-file", path])
    for item in args.resolve:
        cmd.extend(["--resolve", item])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_batch_args(parser)
    args = parser.parse_args()
    output_root = Path(args.output_root)
    plan_dir = output_root / args.plan_name
    plan_dir.mkdir(parents=True, exist_ok=True)
    plan_path = plan_dir / "plan_manifest.json"
    if plan_path.exists() and not args.overwrite_plan:
        plan = load_json(plan_path)
        completed = int(plan.get("completed_batches") or 0)
        deduped = {}
        for entry in plan.get("batches", []):
            index = int(entry.get("index", -1))
            if 0 <= index < completed and index not in deduped:
                deduped[index] = entry
        plan["batches"] = [deduped[index] for index in sorted(deduped)]
        plan["process_pid"] = os.getpid()
        plan["started_monotonic"] = time.monotonic() - float(
            plan.get("elapsed_s") or 0.0
        )
        plan["status"] = "running"
        plan["last_error"] = None
    else:
        plan = empty_plan(args, plan_dir)
    logs_dir = plan_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    finalize_metrics(plan)
    atomic_write_json(plan_path, plan)

    while plan["accepted_items"] < args.target_items:
        if args.max_batches and plan["completed_batches"] >= args.max_batches:
            plan["status"] = "paused_batch_limit"
            finalize_metrics(plan)
            atomic_write_json(plan_path, plan)
            return 0
        batch_index = plan["completed_batches"]
        if batch_index >= len(plan["batches"]):
            remaining = args.target_items - plan["accepted_items"]
            batch_count = min(args.batch_items, remaining)
            run_id = f"{args.plan_name}/batch-{batch_index:05d}"
            batch_dir = plan_dir / f"batch-{batch_index:05d}"
            batch_manifest_path = batch_dir / "manifest.json"
            manifest_ok = False
            manifest = None
            if batch_manifest_path.exists():
                manifest = load_json(batch_manifest_path)
                stats = (manifest.get("agreement") or {}).get("teacher_stats") or {}
                manifest_ok = (
                    bool(manifest.get("secret_scan", {}).get("passed"))
                    and int((manifest.get("counts") or {}).get("novel_items") or 0)
                    == batch_count
                    and all(int(s.get("failures") or 0) == 0 for s in stats.values())
                )
            if manifest_ok:
                plan["batches"].append(
                    {
                        "index": batch_index,
                        "run_id": run_id,
                        "items": int(
                            manifest.get("counts", {}).get("novel_items") or 0
                        ),
                        "disagreements": int(
                            manifest.get("counts", {}).get("disagreements") or 0
                        ),
                        "manifest_sha256": sha256_file(batch_manifest_path),
                        "batch_dir": str(batch_dir),
                        "resumed": True,
                    }
                )
                aggregate_batch(plan, manifest, plan["batches"].pop())
                finalize_metrics(plan)
                atomic_write_json(plan_path, plan)
                continue

            last_error = None
            for attempt in range(max(1, args.max_batch_retries)):
                seed = args.base_seed + batch_index * 104729 + attempt * 7919
                cmd = batch_command(args, run_id, batch_count, seed)
                log_path = logs_dir / f"batch-{batch_index:05d}.log"
                plan["current_batch_index"] = batch_index
                plan["status"] = "running"
                with log_path.open("ab") as log_handle:
                    log_handle.write(
                        (
                            f"--- attempt {attempt + 1} at {utc_now()} count={batch_count} seed={seed} ---\n"
                        ).encode("utf-8")
                    )
                    proc = subprocess.Popen(
                        cmd, cwd=str(ROOT), stdout=log_handle, stderr=subprocess.STDOUT
                    )
                    plan["current_batch_pid"] = proc.pid
                    finalize_metrics(plan)
                    atomic_write_json(plan_path, plan)
                    returncode = proc.wait()
                plan["current_batch_pid"] = None
                plan["current_batch_index"] = None
                if returncode == 0 and batch_manifest_path.exists():
                    manifest = load_json(batch_manifest_path)
                    stats = (manifest.get("agreement") or {}).get("teacher_stats") or {}
                    complete = all(
                        int(s.get("failures") or 0) == 0 for s in stats.values()
                    )
                    if (
                        manifest.get("secret_scan", {}).get("passed")
                        and int(manifest.get("counts", {}).get("novel_items") or 0)
                        == batch_count
                        and complete
                    ):
                        entry = {
                            "index": batch_index,
                            "run_id": run_id,
                            "items": int(manifest["counts"]["novel_items"]),
                            "disagreements": int(manifest["counts"]["disagreements"]),
                            "manifest_sha256": sha256_file(batch_manifest_path),
                            "batch_dir": str(batch_dir),
                            "attempt": attempt + 1,
                            "seed": seed,
                            "resumed": False,
                        }
                        aggregate_batch(plan, manifest, entry)
                        plan["last_batch"] = {
                            "index": batch_index,
                            "run_id": run_id,
                            "items": entry["items"],
                            "manifest_sha256": entry["manifest_sha256"],
                            "seed": seed,
                        }
                        finalize_metrics(plan)
                        plan["status"] = (
                            "completed"
                            if plan["accepted_items"] >= args.target_items
                            else "running"
                        )
                        atomic_write_json(plan_path, plan)
                        print(
                            json.dumps(
                                {
                                    "plan": args.plan_name,
                                    "batch_index": batch_index,
                                    "batch_pid": proc.pid,
                                    "accepted_items": plan["accepted_items"],
                                    "target_items": args.target_items,
                                    "completed_batches": plan["completed_batches"],
                                    "status": plan["status"],
                                    "throughput": plan["throughput"],
                                },
                                sort_keys=True,
                            ),
                            flush=True,
                        )
                        last_error = None
                        break
                    last_error = "batch finished without a valid manifest"
                else:
                    last_error = f"batch exit code {returncode}"
                plan["last_error"] = last_error
                finalize_metrics(plan)
                atomic_write_json(plan_path, plan)
                time.sleep(min(30.0, 2.0**attempt))
            if last_error is not None:
                plan["status"] = "blocked"
                plan["blocking_issues"].append(f"batch {batch_index}: {last_error}")
                finalize_metrics(plan)
                atomic_write_json(plan_path, plan)
                print(
                    json.dumps(
                        {
                            "plan": args.plan_name,
                            "status": "blocked",
                            "error": last_error,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
                return 1
        else:
            # Resume path already loaded batches; mark complete if target reached.
            if plan["accepted_items"] >= args.target_items:
                plan["status"] = "completed"
                finalize_metrics(plan)
                atomic_write_json(plan_path, plan)
                return 0
            raise SystemExit(
                "plan state inconsistent: batches recorded but accepted_items below target"
            )
    finalize_metrics(plan)
    plan["status"] = "completed"
    atomic_write_json(plan_path, plan)
    print(
        json.dumps(
            {
                "plan": args.plan_name,
                "status": "completed",
                "accepted_items": plan["accepted_items"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
