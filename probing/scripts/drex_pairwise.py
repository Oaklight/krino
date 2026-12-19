"""Matched three-way teacher comparison: commercial Drex vs self-hosted Drex (free) vs saved Jev.

The two Drex deployments are different models and are never merged:

=============  ===================  ======================  ==========================
target         gateway alias        upstream id it reports  nature
=============  ===================  ======================  ==========================
``commercial`` ``drex-v2.0``        ``drex-max-v2``         vendor API, paid per token
``free``       ``drex-v2.0-free``   ``drex-v2.0``           self-hosted Q4_K_M GGUF
=============  ===================  ======================  ==========================

Both targets are reached through the same gateway with the same payload builder, so
transport, prompts, criteria order and request order are identical.  Jev is the saved
``teacher_probs["jev"]`` (never re-queried).  Metrics reuse ``drex_pilot.summarise_type``
unchanged, so calibration and accuracy definitions are the same for every pair.

Subcommands (stdlib only):

``query``     send the sample to one target; logs raw responses, latency, usage.
              A paid target is capped at ``SMOKE_ROWS`` rows unless the operator
              passes ``--authorized-paid-rows`` (the owner's explicit approval).
``estimate``  token and request budget for a full paid run, from a paid smoke log.
``analyze``   matched three-way comparison, order reversal, latency, usage and a
              free-vs-historical-pilot reproducibility check.

Endpoint and key come from ``LLM_BASE_URL`` / ``LLM_API_KEY`` (or ``--base-url``);
neither is stored or printed.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drex_pilot as dp  # noqa: E402
from jev_client import JevClient  # noqa: E402

SMOKE_ROWS = 20
TARGETS: dict[str, dict[str, Any]] = {
    "commercial": {"alias": "drex-v2.0", "reports": "drex-max-v2", "paid": True},
    "free": {"alias": "drex-v2.0-free", "reports": "drex-v2.0", "paid": False},
}
MODELS = ("jev", "free", "commercial")
PAIRS = (("jev", "free"), ("jev", "commercial"), ("free", "commercial"))


# --------------------------------------------------------------------------
# query
# --------------------------------------------------------------------------

def check_identity(target: str, reported: str | None) -> None:
    """Abort if a response does not carry the id this target must report."""
    expected = TARGETS[target]["reports"]
    if reported is not None and reported != expected:
        raise SystemExit(f"identity drift on {target}: expected {expected!r}, got {reported!r}")


def one_request(client: JevClient, target: str, row: dict[str, Any], variant: str) -> dict[str, Any]:
    question = row["question"]
    payload_q = dp.api_question(question, reverse=variant == "reversed")
    record: dict[str, Any] = {"id": row["id"], "variant": variant, "target": target,
                              "alias": TARGETS[target]["alias"]}
    started = time.perf_counter()
    try:
        response = client.ask_raw(row["state"], {"q": payload_q}, model=TARGETS[target]["alias"])
        record["client_ms"] = round((time.perf_counter() - started) * 1000, 1)
        record["status"] = response.status
        body = response.body.decode("utf-8", errors="replace")
        if response.status != 200:
            record["error"] = body[:300]
            return record
        parsed = json.loads(body)
        record["model"] = parsed.get("model")
        record["usage"] = parsed.get("usage")
        record["response"] = parsed["answers"]["q"]
        record["parsed"] = dp.parse_answer(question, parsed["answers"]["q"], variant == "reversed")
        if record["parsed"]["probs"] is None:
            record["error"] = "unusable probabilities"
    except Exception as exc:  # noqa: BLE001 - logged, never swallowed silently
        record["client_ms"] = round((time.perf_counter() - started) * 1000, 1)
        record["status"] = None
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return record


def with_retry(client: JevClient, target: str, row: dict[str, Any], variant: str, retries: int) -> dict[str, Any]:
    record = one_request(client, target, row, variant)
    for attempt in range(retries):
        if record.get("status") is not None and record["status"] < 500:
            break
        if not record.get("error"):
            break
        time.sleep(2 * (attempt + 1))
        record = one_request(client, target, row, variant)
        record["retried"] = attempt + 1
    return record


def plan_jobs(rows: list[dict[str, Any]], done: set[tuple[str, str]], no_order: bool) -> list[tuple[dict[str, Any], str]]:
    jobs = []
    for row in rows:
        variants = ["original"] + (["reversed"] if row["question"]["type"] == "choice" and not no_order else [])
        jobs.extend((row, v) for v in variants if (row["id"], v) not in done)
    return jobs


def select_rows(rows: list[dict[str, Any]], limit: int, stratified: bool) -> list[dict[str, Any]]:
    if not limit:
        return rows
    return dp.stratified_head(rows, limit) if stratified else rows[:limit]


def paid_guard(target: str, n_rows: int, authorized_rows: int) -> None:
    """A paid target may not exceed the smoke size without explicit authorisation."""
    if TARGETS[target]["paid"] and n_rows > max(SMOKE_ROWS, authorized_rows):
        raise SystemExit(
            f"refusing {n_rows} rows on paid target {target!r}: cap is {SMOKE_ROWS} rows "
            "unless the owner authorised more (--authorized-paid-rows N)")


def cmd_query(args: argparse.Namespace) -> int:
    base = args.base_url or os.environ.get("LLM_BASE_URL")
    key = os.environ.get("LLM_API_KEY")
    rows = select_rows(dp.read_jsonl(Path(args.sample)), args.limit, args.stratified_limit)
    paid_guard(args.target, len(rows), args.authorized_paid_rows)
    out = Path(args.out)
    done: set[tuple[str, str]] = set()
    if out.exists():
        done = {(r["id"], r["variant"]) for r in dp.read_jsonl(out)
                if r.get("status") == 200 and not r.get("error") and r.get("target") == args.target}
    jobs = plan_jobs(rows, done, args.no_order)
    print(f"target {args.target} alias {TARGETS[args.target]['alias']} rows {len(rows)} "
          f"jobs {len(jobs)} (done {len(done)}) concurrency {args.concurrency}", flush=True)
    if args.dry_run:
        return 0
    if not base or not key:
        raise SystemExit("set LLM_BASE_URL and LLM_API_KEY (never stored in the repository)")
    client = JevClient(api_key=key, base_url=base.rstrip("/").removesuffix("/v1"), timeout=args.timeout)
    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(args.concurrency) as pool:
        for record in pool.map(lambda j: with_retry(client, args.target, *j, args.retries), jobs):
            record["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            errors += bool(record.get("error"))
            check_identity(args.target, record.get("model"))
    print(f"written {len(jobs)} records, errors {errors}")
    return 0


# --------------------------------------------------------------------------
# estimate
# --------------------------------------------------------------------------

def cmd_estimate(args: argparse.Namespace) -> int:
    rows = {r["id"]: r for r in dp.read_jsonl(Path(args.sample))}
    records = [r for r in dp.read_jsonl(Path(args.responses))
               if r.get("target") == "commercial" and r.get("status") == 200 and not r.get("error")]
    per_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for rec in records:
        use = rec.get("usage") or {}
        per_type[rows[rec["id"]]["question"]["type"]].append((use.get("input_tokens", 0), use.get("output_tokens", 0)))
    jobs = Counter()
    for row in rows.values():
        kind = row["question"]["type"]
        jobs[kind] += 2 if kind == "choice" else 1
    total_in = total_out = 0.0
    detail = {}
    for kind, n_jobs in sorted(jobs.items()):
        obs = per_type.get(kind, [])
        if not obs:
            detail[kind] = {"requests": n_jobs, "smoke_observations": 0, "note": "no smoke data"}
            continue
        mi, mo = statistics.fmean(o[0] for o in obs), statistics.fmean(o[1] for o in obs)
        total_in += mi * n_jobs
        total_out += mo * n_jobs
        detail[kind] = {"requests": n_jobs, "smoke_observations": len(obs),
                        "mean_input_tokens": round(mi, 1), "mean_output_tokens": round(mo, 1)}
    est: dict[str, Any] = {"schema": "paid-run-estimate/v1", "by_type": detail,
                           "total_requests": sum(jobs.values()),
                           "est_input_tokens": round(total_in), "est_output_tokens": round(total_out),
                           "basis": "smoke-run means per type x full-run request counts; the smoke rows are a stratified head, not a random draw"}
    if args.usd_per_mtok_in is not None and args.usd_per_mtok_out is not None:
        est["est_usd"] = round(total_in / 1e6 * args.usd_per_mtok_in + total_out / 1e6 * args.usd_per_mtok_out, 2)
        est["price_basis"] = "operator-supplied per-million-token prices"
    else:
        est["est_usd"] = None
        est["price_basis"] = "no price supplied; no price is recorded in the gateway or repository"
    print(json.dumps(est, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(est, indent=1) + "\n", encoding="utf-8")
    return 0


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------

def load_target(path: str | None, target: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not path or not Path(path).exists():
        return {}
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in dp.read_jsonl(Path(path)):
        if rec.get("target", target) == target:
            out[(rec["id"], rec["variant"])] = rec  # last record wins
    return out


def usable(rec: dict[str, Any] | None) -> bool:
    return bool(rec and rec.get("status") == 200 and not rec.get("error") and (rec.get("parsed") or {}).get("probs"))


def round2(vec: list[float]) -> list[float]:
    """Saved Jev precision: 2 decimals, renormalised (sensitivity analysis)."""
    r = [round(v, 2) for v in vec]
    s = sum(r)
    return [v / s for v in r] if s > 0 else vec


def build_items(rows: list[dict[str, Any]], recs: dict[str, dict[tuple[str, str], dict[str, Any]]],
                require: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    """Per-type matched items; a row is kept only if every model in ``require`` has a usable answer."""
    per_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        kind = row["question"]["type"]
        gold = dp.gold_index(row)
        if gold is None:
            continue
        item: dict[str, Any] = {"id": row["id"], "gold": gold, "source": row["source"], "jev": dp.jev_probs(row)}
        ok = True
        for name in ("free", "commercial"):
            rec = recs[name].get((row["id"], "original"))
            if usable(rec):
                item[name] = rec["parsed"]["probs"]
                rev = recs[name].get((row["id"], "reversed"))
                if kind == "choice" and usable(rev):
                    item[f"{name}_rev"] = rev["parsed"]["probs"]
            elif name in require:
                ok = False
        if ok and item["jev"] is not None:
            per_type[kind].append(item)
    return per_type


def pair_summary(kind: str, items: list[dict[str, Any]], a: str, b: str, transform=None) -> dict[str, Any]:
    """Run drex_pilot.summarise_type unchanged on (a, b); relabel its two slots."""
    f = transform or (lambda v: v)
    mapped = []
    for i in items:
        m = {"jev": f(i[a]), "drex": f(i[b]), "gold": i["gold"]}
        if i.get(f"{b}_rev"):
            m["drex_rev"] = f(i[f"{b}_rev"])
        mapped.append(m)
    raw = dp.summarise_type(kind, mapped)
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "jev":
            out[a] = v
        elif k == "drex":
            out[b] = v
        elif k == "paired_delta_drex_minus_jev":
            out[f"paired_delta_{b}_minus_{a}"] = v
        elif k == "drex_order_sensitivity":
            v = {kk: vv for kk, vv in v.items() if kk != "jev_order_sensitivity"}
            out[f"{b}_order_sensitivity"] = v
        else:
            out[k] = v
    return out


def standalone(kind: str, items: list[dict[str, Any]], name: str, transform=None) -> dict[str, Any]:
    f = transform or (lambda v: v)
    sub = [i for i in items if name in i]
    if not sub:
        return {"n": 0}
    hits = [int(dp.argmax(f(i[name])) == i["gold"]) for i in sub]
    confs = [max(f(i[name])) for i in sub]
    return {"n": len(sub), "gold_accuracy": dp.r4(statistics.fmean(hits)),
            "mean_nll_gold": dp.r4(statistics.fmean(dp.nll(f(i[name]), i["gold"]) for i in sub)),
            "mean_brier": dp.r4(statistics.fmean(dp.brier(f(i[name]), i["gold"]) for i in sub)),
            "ece_10bin": dp.r4(dp.ece(confs, hits)), "mean_top_confidence": dp.r4(statistics.fmean(confs))}


def order_block(items: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    rev = [i for i in items if i.get(f"{name}_rev")]
    if not rev:
        return None
    return {"n": len(rev),
            "argmax_flip_rate": dp.r4(statistics.fmean(float(dp.argmax(i[name]) != dp.argmax(i[f"{name}_rev"])) for i in rev)),
            "mean_total_variation": dp.r4(statistics.fmean(dp.tv(i[name], i[f"{name}_rev"]) for i in rev)),
            "gold_accuracy_original": dp.r4(statistics.fmean(float(dp.argmax(i[name]) == i["gold"]) for i in rev)),
            "gold_accuracy_reversed": dp.r4(statistics.fmean(float(dp.argmax(i[f"{name}_rev"]) == i["gold"]) for i in rev))}


def latency_usage(recs: dict[tuple[str, str], dict[str, Any]], rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in recs.values() if usable(r)]
    ms = [r["client_ms"] for r in ok if r.get("client_ms") is not None]
    pct = lambda q: dp.r4(sorted(ms)[min(len(ms) - 1, int(q * len(ms)))]) if ms else None  # noqa: E731
    by_type: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in ok:
        use = r.get("usage") or {}
        by_type[rows[r["id"]]["question"]["type"]].append((use.get("input_tokens", 0), use.get("output_tokens", 0)))
    return {
        "n_requests": len(recs), "n_errors": sum(1 for r in recs.values() if r.get("error")),
        "models_reported": sorted({r["model"] for r in recs.values() if r.get("model")}),
        "gateway_client_ms": {"p50": pct(0.5), "p95": pct(0.95), "mean": dp.r4(statistics.fmean(ms)) if ms else None},
        "input_tokens_total": sum(a for v in by_type.values() for a, _ in v),
        "output_tokens_total": sum(b for v in by_type.values() for _, b in v),
        "mean_tokens_per_request_by_type": {
            k: {"input": dp.r4(statistics.fmean(a for a, _ in v)), "output": dp.r4(statistics.fmean(b for _, b in v)), "n": len(v)}
            for k, v in sorted(by_type.items())},
    }


def reproducibility(new: dict[tuple[str, str], dict[str, Any]], old_path: str | None) -> dict[str, Any] | None:
    """Free-via-gateway now vs the historical pilot (same sample, same payload)."""
    if not old_path or not Path(old_path).exists():
        return None
    old = {(r["id"], r["variant"]): r for r in dp.read_jsonl(Path(old_path))}
    diffs, flips, identical, n = [], 0, 0, 0
    for key, rec in new.items():
        o = old.get(key)
        if not (usable(rec) and usable(o)):
            continue
        a, b = rec["parsed"]["probs"], o["parsed"]["probs"]
        if len(a) != len(b):
            continue
        n += 1
        d = max(abs(x - y) for x, y in zip(a, b))
        diffs.append(d)
        identical += d <= 1e-4 + 1e-9
        flips += dp.argmax(a) != dp.argmax(b)
    if not n:
        return {"n_compared": 0}
    diffs.sort()
    return {"n_compared": n, "identical_at_4dp": identical, "argmax_flips": flips,
            "max_abs_prob_diff": dp.r4(diffs[-1]), "p95_max_abs_prob_diff": dp.r4(diffs[int(0.95 * (n - 1))]),
            "mean_max_abs_prob_diff": dp.r4(statistics.fmean(diffs))}


def cmd_analyze(args: argparse.Namespace) -> int:
    rows = dp.read_jsonl(Path(args.sample))
    by_id = {r["id"]: r for r in rows}
    recs = {"free": load_target(args.free, "free"), "commercial": load_target(args.commercial, "commercial")}
    have = tuple(n for n in ("free", "commercial") if recs[n])
    matched = build_items(rows, recs, require=have)
    free_full = build_items(rows, recs, require=("free",)) if "free" in have else {}
    summary: dict[str, Any] = {
        "schema": "teacher-pairwise-summary/v1",
        "models_compared": ["jev"] + list(have),
        "n_sample_rows": len(rows),
        "matched_rows_by_type": {k: len(v) for k, v in sorted(matched.items())},
        "matched_rule": "a row is matched when every compared Drex target has a usable original-order answer and gold is on the option scale",
        "targets": {n: {"gateway_alias": TARGETS[n]["alias"], "upstream_id_expected": TARGETS[n]["reports"],
                        **latency_usage(recs[n], by_id)} for n in have},
        "per_type": {}, "per_type_2dp_sensitivity": {}, "order_reversal": {},
    }
    for kind, items in sorted(matched.items()):
        block: dict[str, Any] = {"n": len(items), "standalone": {m: standalone(kind, items, m) for m in ("jev",) + have}}
        block["pairs"] = {f"{b}_vs_{a}": pair_summary(kind, items, a, b) for a, b in PAIRS if a in ("jev",) + have and b in have}
        summary["per_type"][kind] = block
        summary["per_type_2dp_sensitivity"][kind] = {
            "standalone": {m: standalone(kind, items, m, round2) for m in ("jev",) + have},
            "pairs": {f"{b}_vs_{a}": pair_summary(kind, items, a, b, round2) for a, b in PAIRS if a in ("jev",) + have and b in have}}
        if kind == "choice":
            summary["order_reversal"] = {m: order_block(items, m) for m in have}
    if "free" in have:
        summary["free_on_full_sample"] = {
            "n_by_type": {k: len(v) for k, v in sorted(free_full.items())},
            "standalone": {k: standalone(k, v, "free") for k, v in sorted(free_full.items())},
            "pairs": {k: pair_summary(k, v, "jev", "free") for k, v in sorted(free_full.items())},
            "order_reversal": order_block(free_full.get("choice", []), "free")}
        summary["free_vs_historical_pilot"] = reproducibility(recs["free"], args.historical)
    summary["notes"] = [
        "Teacher agreement is not gold agreement.",
        "Jev is the saved 2-decimal teacher_probs['jev']; it is not re-queried, so its order sensitivity and latency are not measured.",
        "Commercial returns unrounded floats; free returns 4 decimals; Jev 2 decimals. The 2dp sensitivity block rounds every model to 2 decimals.",
        "Latency is gateway client time for both Drex targets; it is not a compute comparison.",
    ]
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"models": summary["models_compared"], "matched": summary["matched_rows_by_type"]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("query")
    q.add_argument("--target", choices=sorted(TARGETS), required=True)
    q.add_argument("--sample", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--base-url")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--stratified-limit", action="store_true")
    q.add_argument("--authorized-paid-rows", type=int, default=0,
                   help="rows the owner approved on a paid target; default: smoke cap only")
    q.add_argument("--concurrency", type=int, default=2)
    q.add_argument("--timeout", type=float, default=120.0)
    q.add_argument("--retries", type=int, default=2)
    q.add_argument("--no-order", action="store_true")
    q.add_argument("--dry-run", action="store_true")
    q.set_defaults(func=cmd_query)
    e = sub.add_parser("estimate")
    e.add_argument("--sample", required=True)
    e.add_argument("--responses", required=True)
    e.add_argument("--usd-per-mtok-in", type=float)
    e.add_argument("--usd-per-mtok-out", type=float)
    e.add_argument("--out")
    e.set_defaults(func=cmd_estimate)
    a = sub.add_parser("analyze")
    a.add_argument("--sample", required=True)
    a.add_argument("--free")
    a.add_argument("--commercial")
    a.add_argument("--historical")
    a.add_argument("--out", required=True)
    a.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
