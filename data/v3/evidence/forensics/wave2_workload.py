"""Per-domain workload accounting for the existing wave2 production ledgers.

Read-only.  Wave2 ran 8 deterministic shards on the CPU host through the
production ``scale_cli``/``gen_stage`` path.  This script attributes every
ledger record to its source domain by joining ``calls.jsonl`` keys
(``gen|pid|model``, ``repair|pid|model``, ``solve|pid|model|solver``) to the
shard's ``prompts.jsonl``, then reports request volume, errors, latency and
tokens by domain and phase.  No prompt text, completion text or credential is
read into the output.

This is the real production mix (3,000-token generation/repair calls, 1,500-token
solve calls), not the short-prompt transport probe in ``concurrency_probe.py``.  It does not run generation and it does not
change any licence or admission status.  Per-domain rates are shares of the
8-shard wall clock: all domains ran concurrently, so a domain's attempts per
second is a contribution to the overall rate, not a standalone domain rate.

Run on the CPU host::

    python3 data/v3/evidence/forensics/wave2_workload.py \
        --wave2-dir <path-to-wave2gen> \
        --out results/v3_production/wave2/domain_workload.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PHASES = ("gen", "repair", "solve")
DOMAINS = frozenset({"pkg", "unicode", "zone"})
PROMPT_ID = re.compile(r"^(choice|noul|score):([a-z]+)-")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 3)


def wilson(errors: int, attempts: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval for a binomial proportion, as percentages."""
    if not attempts:
        return None
    p = errors / attempts
    denom = 1 + z * z / attempts
    centre = (p + z * z / (2 * attempts)) / denom
    half = z * math.sqrt(p * (1 - p) / attempts + z * z / (4 * attempts * attempts)) / denom
    return [round(100 * max(0.0, centre - half), 2), round(100 * (centre + half), 2)]


def prompt_id_of(key: str) -> str:
    """``gen|pid|model`` / ``repair|pid|model`` / ``solve|pid|model|solver`` -> pid."""
    parts = key.split("|")
    if len(parts) < 2 or parts[0] not in PHASES:
        raise ValueError(f"unexpected ledger key: {key!r}")
    return parts[1]


def load(wave2_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return (prompt_id -> domain, call records, shard status by directory name)."""
    prompts: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    status: dict[str, dict[str, Any]] = {}
    shards = sorted(p for p in wave2_dir.glob("shard-*-of-*") if p.is_dir())
    if not shards:
        raise SystemExit(f"no shard directories under {wave2_dir}")
    for shard in shards:
        for p in read_jsonl(shard / "prompts.jsonl"):
            match = PROMPT_ID.match(p["prompt_id"])
            if not match:
                raise ValueError(f"unexpected prompt id: {p['prompt_id']!r}")
            if p["domain"] not in DOMAINS:
                raise ValueError(f"unknown domain {p['domain']!r} in {p['prompt_id']}")
            if match.group(2) != p["domain"]:
                raise ValueError(f"prompt id/domain mismatch: {p['prompt_id']} vs {p['domain']}")
            if p["prompt_id"] in prompts:
                raise ValueError(f"duplicate prompt id: {p['prompt_id']}")
            prompts[p["prompt_id"]] = p["domain"]
        for rec in read_jsonl(shard / "calls.jsonl"):
            rec["_shard"] = shard.name
            records.append(rec)
        status[shard.name] = json.loads((shard / "status.json").read_text())
    return prompts, records, status


def bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    attempts = [a for r in records for a in r["attempt_log"]]
    errors = [a for a in attempts if a["status"] != "200"]
    statuses = Counter(a["status"] for a in errors)
    ok_lat = [r["latency_s"] for r in records if r["ok"]]
    return {
        "logical_calls": len(records),
        "logical_ok": sum(1 for r in records if r["ok"]),
        "logical_failed": sum(1 for r in records if not r["ok"]),
        "http_attempts": len(attempts),
        "http_2xx": len(attempts) - len(errors),
        "http_errors": len(errors),
        "http_error_rate": round(len(errors) / len(attempts), 4) if attempts else None,
        "http_error_wilson95_pct": wilson(len(errors), len(attempts)),
        "http_error_statuses": dict(sorted(statuses.items())),
        "retries": sum(r["attempts"] - 1 for r in records),
        "call_latency_s_p50": percentile(ok_lat, 0.5),
        "call_latency_s_p95": percentile(ok_lat, 0.95),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in records),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in records),
        "reasoning_tokens": sum(r.get("reasoning_tokens", 0) for r in records),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wave2-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    prompts, records, status = load(args.wave2_dir)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_phase: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain_phase: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        domain = prompts[prompt_id_of(rec["key"])]
        rec["_domain"] = domain
        by_domain[domain].append(rec)
        by_phase[rec["phase"]].append(rec)
        by_domain_phase[(domain, rec["phase"])].append(rec)

    elapsed_max = max(s["elapsed_s"] for s in status.values())
    elapsed_by_shard = {name: s["elapsed_s"] for name, s in sorted(status.items())}
    total = bucket(records)
    out = {
        "schema": "krino.v3.wave2_domain_workload/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "wave2_dir": "wave2gen",
            "path_policy": "Shard directory names and hashes only; operator-local roots are omitted.",
            "shards": len(status),
            "shard_elapsed_s": elapsed_by_shard,
            "elapsed_s_max": elapsed_max,
            "prompts": len(prompts),
            "prompt_domains": dict(sorted(Counter(prompts.values()).items())),
            "ledger_records": len(records),
            "ledger_sha256_by_shard": {s.name: sha256(s / "calls.jsonl") for s in sorted(args.wave2_dir.glob("shard-*-of-*"))},
        },
        "overall": total,
        "overall_requests_per_s": round(total["http_attempts"] / elapsed_max, 3),
        "by_phase": {p: bucket(by_phase[p]) for p in PHASES},
        "by_domain": {},
        "notes": "Per-domain rates are shares of the shared 8-shard wall clock, not standalone domain rates. "
                 "Latency is from the real production mix (3,000-token generation/repair, 1,500-token solve). No prompt or completion text is emitted.",
    }
    for domain in sorted(by_domain):
        b = bucket(by_domain[domain])
        b["prompts"] = sum(1 for d in prompts.values() if d == domain)
        b["http_attempts_per_s_share"] = round(b["http_attempts"] / elapsed_max, 3)
        b["by_phase"] = {p: bucket(by_domain_phase[(domain, p)]) for p in PHASES if by_domain_phase[(domain, p)]}
        out["by_domain"][domain] = b

    assert total["http_attempts"] == sum(len(r["attempt_log"]) for r in records)
    assert total["logical_calls"] == sum(len(by_phase[p]) for p in PHASES)
    assert sum(b["logical_calls"] for b in out["by_domain"].values()) == total["logical_calls"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("overall", "overall_requests_per_s", "by_domain")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
