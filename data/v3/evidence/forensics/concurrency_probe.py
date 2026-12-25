"""Bounded Rosetta gateway concurrency probe for the V3 generator rotation.

This measures transport capacity, not generation quality.  It uses the production
loopback-pinned tunnel transport (``data.v3.gateway``), the fail-closed generator
allowlist and the production ``ScaleClient`` limiter/retry policy.  Each logical
call sends a short nonce prompt with a small completion cap and stores only
status, timing and token counts.  No prompt text, completion text, endpoint or
API key is written.

Two rates are reported and must not be mixed:

* logical calls: one ``ScaleClient.chat`` invocation (a prompt-level request);
* HTTP attempts: every transport attempt, including retries.  The wave2
  ``requests_total`` counter is an HTTP-attempt counter.

The probe also records the executor size.  ``ScaleClient`` runs each blocking
POST in the event loop's default thread pool; on CPython that pool defaults to
``min(32, cpu_count + 4)`` threads, which can cap a high-worker run below its
configured concurrency.  ``--default-executor-check`` runs one level with the
untouched default pool so the cap is measured rather than assumed.

Run on the CPU host (the gateway tunnel is loopback there)::

    LLM_API_KEY=... PYTHONPATH=. python -m data.v3.evidence.forensics.concurrency_probe \
        --out results/v3_production/concurrency --default-executor-check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import statistics
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from data.generator_allowlist import require_allowed_generator  # noqa: E402
from data.generator_bakeoff import scale  # noqa: E402
from data.v3 import gen_stage as G  # noqa: E402

DEFAULT_MODELS = ("inkling-2-small", "ergo", "nemochonk-flash", "nemochonk-nano")


def default_executor_workers() -> int:
    """CPython's default ThreadPoolExecutor size for this interpreter."""
    return min(32, (os.cpu_count() or 1) + 4)


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 3)


def _counts(records: list[dict[str, Any]]) -> dict[str, Any]:
    calls = len(records)
    ok = [r for r in records if r["ok"]]
    attempts = [a for r in records for a in r["attempt_log"]]
    bad = [a for a in attempts if a["status"] != "200"]
    statuses: dict[str, int] = {}
    for a in bad:
        statuses[a["status"]] = statuses.get(a["status"], 0) + 1
    ok_attempt_lat = [a["latency_s"] for a in attempts if a["status"] == "200"]
    return {
        "logical_calls": calls,
        "logical_ok": len(ok),
        "logical_failed": calls - len(ok),
        "logical_failure_rate": round((calls - len(ok)) / calls, 4) if calls else None,
        "http_attempts": len(attempts),
        "http_2xx": len(attempts) - len(bad),
        "http_errors": len(bad),
        "http_error_rate": round(len(bad) / len(attempts), 4) if attempts else None,
        "http_error_statuses": statuses,
        "retries": len(attempts) - calls,
        "call_latency_s_p50": pct([r["latency_s"] for r in ok], 0.5),
        "call_latency_s_p95": pct([r["latency_s"] for r in ok], 0.95),
        "attempt_latency_s_p50": pct(ok_attempt_lat, 0.5),
        "attempt_latency_s_p95": pct(ok_attempt_lat, 0.95),
        "completion_tokens": sum(r["completion_tokens"] for r in records),
        "reasoning_tokens": sum(r["reasoning_tokens"] for r in records),
    }


def summarize(level: dict[str, Any], records: list[dict[str, Any]], client: scale.ScaleClient,
              elapsed_s: float, deadline_hit: bool) -> dict[str, Any]:
    out = {**level, "elapsed_s": round(elapsed_s, 3), "deadline_hit": deadline_hit,
           "planned_logical_calls": level["workers"] * level["requests_per_worker"]}
    out.update(_counts(records))
    out["logical_calls_per_s"] = round(out["logical_calls"] / elapsed_s, 3) if elapsed_s > 0 else None
    out["http_attempts_per_s"] = round(out["http_attempts"] / elapsed_s, 3) if elapsed_s > 0 else None
    per_model = {}
    for model in level["models"]:
        mine = [r for r in records if r["model"] == model]
        lim = client.limiters.get(model)
        per_model[model] = {
            **_counts(mine),
            "limit_now": None if lim is None else round(lim.limit, 2),
            "peak_inflight": None if lim is None else lim.peak,
            "limit_cuts": None if lim is None else lim.cuts,
            "breaker_trips": None if lim is None else lim.trips,
            "unavailable": bool(lim and lim.dead),
        }
    out["per_model"] = per_model
    out["fatal"] = client.fatal
    return out


async def run_level(level: dict[str, Any], post: Callable[[bytes], dict[str, Any]], *,
                    transport_limiter_owned: bool = False,
                    offline_transport: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one bounded level.  Returns (summary, per-call records without content)."""
    loop = asyncio.get_running_loop()
    executor = None
    if level["executor_workers"]:
        executor = ThreadPoolExecutor(max_workers=level["executor_workers"])
        loop.set_default_executor(executor)
    client = scale.ScaleClient(
        post,
        transport_limiter_owned=transport_limiter_owned,
        offline_transport=offline_transport,
        workers=level["workers"],
        initial_per_model=level["initial_per_model"],
        max_per_model=level["max_per_model"],
        timeout_s=level["timeout_s"],
        max_attempts=level["max_attempts"],
        metrics=scale.Metrics(),
    )
    records: list[dict[str, Any]] = []
    deadline = time.monotonic() + level["level_seconds"]
    stopped_early = False

    async def worker(wid: int) -> None:
        nonlocal stopped_early
        for seq in range(level["requests_per_worker"]):
            if time.monotonic() >= deadline:
                stopped_early = True
                return
            model = level["models"][(wid + seq) % len(level["models"])]
            prompt = f"Return exactly this token and nothing else: OK\nprobe={level['name']}-{wid}-{seq}"
            res = await client.chat(model, prompt, max_tokens=level["max_tokens"], temperature=0.0)
            records.append({
                "level": level["name"], "worker": wid, "seq": seq, "model": model,
                "ok": res.ok, "error": res.error, "attempts": res.attempts,
                "latency_s": round(res.latency_s, 3), "finish_reason": res.finish_reason,
                "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                "reasoning_tokens": res.reasoning_tokens,
                "attempt_log": [{"attempt": a["attempt"], "status": a["status"],
                                  "latency_s": round(a["latency_s"], 3)} for a in res.attempt_log],
            })

    started = time.monotonic()
    try:
        await asyncio.gather(*(worker(w) for w in range(level["workers"])))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    elapsed = time.monotonic() - started
    return summarize(level, records, client, elapsed, stopped_early), records


def build_levels(args: argparse.Namespace) -> list[dict[str, Any]]:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        require_allowed_generator(m)
    levels: list[dict[str, Any]] = []

    def add(name: str, model_list: list[str], workers: int, *, executor_workers: int | None, per_model_cap: int) -> None:
        levels.append({
            "name": name, "models": model_list, "workers": workers,
            "requests_per_worker": args.requests_per_worker,
            "initial_per_model": max(1, workers // max(1, len(model_list))),
            "max_per_model": per_model_cap,
            "executor_workers": executor_workers,
            "max_tokens": args.max_tokens, "timeout_s": args.timeout_s,
            "max_attempts": args.max_attempts, "level_seconds": args.level_seconds,
        })

    if not args.skip_per_model:
        for w in args.per_model_levels:
            for m in models:
                add(f"per_model_{m}_w{w}", [m], w, executor_workers=w, per_model_cap=w)
    if not args.skip_aggregate:
        for w in args.aggregate_levels:
            add(f"aggregate_w{w}", models, w, executor_workers=w, per_model_cap=w)
            if args.default_executor_check and w == max(args.aggregate_levels):
                add(f"aggregate_w{w}_default_executor", models, w, executor_workers=None, per_model_cap=w)
    return levels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="approved gateway ids; default is the wave2 rotation")
    ap.add_argument("--aggregate-levels", type=lambda s: [int(x) for x in s.split(",") if x], default=[8, 32, 64, 128])
    ap.add_argument("--per-model-levels", type=lambda s: [int(x) for x in s.split(",") if x], default=[32, 64])
    ap.add_argument("--requests-per-worker", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout-s", type=float, default=90.0)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--level-seconds", type=float, default=90.0)
    ap.add_argument("--default-executor-check", action="store_true")
    ap.add_argument("--skip-per-model", action="store_true")
    ap.add_argument("--skip-aggregate", action="store_true")
    args = ap.parse_args(argv)

    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set (pass it through the environment; it is never written to disk)")
    levels = build_levels(args)
    args.out.mkdir(parents=True, exist_ok=True)
    tc = G.TunnelGatewayClient(key)
    tc._timeout = args.timeout_s
    started = datetime.now(timezone.utc).isoformat()
    summaries: list[dict[str, Any]] = []
    with (args.out / "requests.jsonl").open("w") as req_f, (args.out / "levels.jsonl").open("w") as lvl_f:
        for level in levels:
            summary, records = asyncio.run(run_level(level, tc._post, transport_limiter_owned=True))
            summaries.append(summary)
            for r in records:
                req_f.write(json.dumps(r) + "\n")
            lvl_f.write(json.dumps(summary) + "\n")
            req_f.flush()
            lvl_f.flush()
            print(json.dumps({k: summary[k] for k in (
                "name", "workers", "executor_workers", "logical_calls", "http_attempts",
                "http_error_rate", "logical_failure_rate", "retries", "elapsed_s",
                "logical_calls_per_s", "http_attempts_per_s", "call_latency_s_p50",
                "call_latency_s_p95", "deadline_hit", "fatal")}), flush=True)
    out = {
        "schema": "krino.v3.concurrency_probe/v1",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "gateway_host": G.GATEWAY_HOST,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "default_executor_workers": default_executor_workers(),
        "config": {k: getattr(args, k) for k in (
            "models", "requests_per_worker", "max_tokens", "timeout_s", "max_attempts",
            "level_seconds", "aggregate_levels", "per_model_levels", "default_executor_check")},
        "levels": summaries,
        "notes": "Transport probe with short nonce prompts and a small completion cap. "
                 "Not a generation-quality or production-yield measurement. Logical calls and HTTP attempts differ.",
    }
    (args.out / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
