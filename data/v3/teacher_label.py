"""Teacher labeling for V3: per-teacher provenance, resumable ledger, provider breaker.

Teachers are never mixed or averaged here; every ledger line belongs to one teacher
and carries the alias sent, the response model id, usage as returned, and latency.
Cost is not computed: no price is known, so none is recorded.  A 402/429 or an
insufficient-credit body is terminal for that provider (no retry, remaining jobs
skipped and reported).  Other errors are logged once and are not retried in-run; a
rerun retries them because only status-200 lines count as done.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "probing" / "scripts"))
import drex_pilot as dp  # noqa: E402
from jev_client import JevClient  # noqa: E402

from data.v3.gateway import GATEWAY_HOST, TunnelTransport  # noqa: E402

TEACHERS: dict[str, dict[str, Any]] = {
    "jev": {"alias": "jev-preview", "reports": None, "paid": True},
    "commercial": {"alias": "drex-v2.0", "reports": "drex-max-v2", "paid": True},
    "free": {"alias": "drex-v2.0-free", "reports": "drex-v2.0", "paid": False},
}
TERMINAL_STATUS = {402, 429}
CREDIT_RE = re.compile(r"insufficient|credit|quota|balance|payment", re.I)
BREAKER_CONSECUTIVE = 8


class Breaker:
    def __init__(self) -> None:
        self.dead: dict[str, str] = {}
        self._streak: Counter[str] = Counter()
        self._lock = threading.Lock()

    def observe(self, teacher: str, status: int | None, body: str, ok: bool) -> None:
        with self._lock:
            if ok:
                self._streak[teacher] = 0
                return
            if status in TERMINAL_STATUS or (status is not None and status >= 400 and CREDIT_RE.search(body or "")):
                self.dead.setdefault(teacher, f"terminal HTTP {status}")
                return
            self._streak[teacher] += 1
            if self._streak[teacher] >= BREAKER_CONSECUTIVE:
                self.dead.setdefault(teacher, f"{BREAKER_CONSECUTIVE} consecutive errors (last status {status})")

    def is_dead(self, teacher: str) -> bool:
        return teacher in self.dead


def make_client(timeout: float = 60.0) -> JevClient:
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set (pass it on stdin to the job environment; never write it to disk)")
    return JevClient(api_key=key, base_url=f"https://{GATEWAY_HOST}", transport=TunnelTransport(), timeout=timeout)


def one_request(client: JevClient, teacher: str, row: dict[str, Any], variant: str) -> dict[str, Any]:
    q = row["question"]
    rev = variant == "reversed"
    rec: dict[str, Any] = {"id": row["id"], "variant": variant, "teacher": teacher,
                           "alias": TEACHERS[teacher]["alias"], "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    t0 = time.perf_counter()
    try:
        resp = client.ask_raw(row["state"], {"q": dp.api_question(q, reverse=rev)}, model=TEACHERS[teacher]["alias"])
        rec["client_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rec["status"] = resp.status
        body = resp.body.decode("utf-8", errors="replace")
        if resp.status != 200:
            rec["error"] = body[:300]
            return rec
        parsed = json.loads(body)
        rec["model"] = parsed.get("model")
        rec["usage"] = parsed.get("usage")
        rec["response"] = parsed["answers"]["q"]
        rec["parsed"] = dp.parse_answer(q, parsed["answers"]["q"], rev)
        exp = TEACHERS[teacher]["reports"]
        if exp and rec["model"] != exp:
            rec["error"] = f"identity drift: expected {exp!r}, got {rec['model']!r}"
        elif rec["parsed"]["probs"] is None:
            rec["error"] = "unusable probabilities"
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        rec["client_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        rec["status"] = None
        rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return rec


def plan_jobs(rows: list[dict[str, Any]], teachers: list[str], done: set[tuple[str, str, str]]):
    jobs = []
    for row in rows:
        variants = ["original"] + (["reversed"] if row["question"]["type"] == "choice" else [])
        for t in teachers:
            jobs.extend((t, row, v) for v in variants if (t, row["id"], v) not in done)
    return jobs


def load_done(ledger: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == 200 and not r.get("error"):
                    done.add((r["teacher"], r["id"], r["variant"]))
    return done


def run(rows: list[dict[str, Any]], teachers: list[str], ledger: Path, client: JevClient, workers: int = 3) -> dict[str, Any]:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    jobs = plan_jobs(rows, teachers, load_done(ledger))
    breaker, lock = Breaker(), threading.Lock()
    skipped: Counter[str] = Counter()
    sent: Counter[str] = Counter()
    fh = ledger.open("a", encoding="utf-8")

    def work(job):
        t, row, v = job
        if breaker.is_dead(t):
            with lock:
                skipped[t] += 1
            return
        rec = one_request(client, t, row, v)
        breaker.observe(t, rec.get("status"), rec.get("error", ""), not rec.get("error"))
        with lock:
            sent[t] += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, jobs))
    finally:
        fh.close()
    return {"planned_jobs": len(jobs), "requests_sent": dict(sent), "skipped_after_breaker": dict(skipped),
            "dead_providers": breaker.dead}


def summarise_ledger(ledger: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = out.setdefault(r["teacher"], {"alias": r["alias"], "ok": 0, "errors": 0, "models": Counter(),
                                          "by_type": Counter(), "in_tok": 0, "out_tok": 0})
        if r.get("status") == 200 and not r.get("error"):
            s["ok"] += 1
            s["models"][r.get("model")] += 1
            s["by_type"][r["response"].get("type")] += 1
            u = r.get("usage") or {}
            s["in_tok"] += u.get("input_tokens") or 0
            s["out_tok"] += u.get("output_tokens") or 0
        else:
            s["errors"] += 1
    return {t: {**v, "models": dict(v["models"]), "by_type": dict(v["by_type"])} for t, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--teachers", default="jev,commercial,free")
    ap.add_argument("--per-type", type=int, default=0, help="smoke: first N rows of each type")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    rows = dp.read_jsonl(Path(a.rows))
    if a.per_type:
        seen: Counter[str] = Counter()
        sub = []
        for r in rows:
            t = r["question"]["type"]
            if seen[t] < a.per_type:
                seen[t] += 1
                sub.append(r)
        rows = sub
    teachers = a.teachers.split(",")
    bad = [t for t in teachers if t not in TEACHERS]
    if bad:
        raise SystemExit(f"unknown teachers {bad}")
    ledger = Path(a.ledger)
    report = run(rows, teachers, ledger, make_client(), a.workers)
    report["ledger_summary"] = summarise_ledger(ledger)
    print(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
