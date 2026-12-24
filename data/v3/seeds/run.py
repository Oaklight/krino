"""CLI: build seed scenarios and run a bounded real generation/verification.

    python -m data.v3.seeds.run build --out DIR --wikidata 60 --pypi requests,flask --github-openapi FILE --k8s-openapi FILE
    python -m data.v3.seeds.run generate --dir DIR --n 180 --models ergo,nemochonk-nano --rate 12
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import adapters as A
from .derive import derive, summarize
from .schema import validate_question, validate_seed

TASK_MIX = {"choice": 0.45, "noul": 0.30, "score": 0.25}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _deny_hit(text: str, deny: list[str]) -> str | None:
    low = text.lower()
    for fam in deny:
        if fam.lower() in low:
            return fam
    return None


def cmd_build(a: argparse.Namespace) -> int:
    out = Path(a.out)
    seeds: list[dict[str, Any]] = []
    if a.seeds:
        seeds += _read_jsonl(Path(a.seeds))
    if a.wikidata:
        seeds += A.fetch_wikidata(a.wikidata)
    if a.pypi:
        seeds += A.fetch_pypi([x.strip() for x in a.pypi.split(",") if x.strip()])
    if a.github_openapi:
        spec = json.loads(Path(a.github_openapi).read_text())
        lic = (spec.get("info", {}).get("license", {}).get("name") or "").upper()
        if lic != "MIT":
            raise SystemExit(f"github openapi licence is {lic!r}, expected MIT")
        seeds += A.openapi_operation_seeds(
            spec, source_name="github_openapi", source_url="https://github.com/github/rest-api-description",
            source_revision="sha256:" + hashlib.sha256(Path(a.github_openapi).read_bytes()).hexdigest(),
            license_id="MIT", license_evidence_url="https://github.com/github/rest-api-description/blob/main/LICENSE",
            retrieved_at=a.retrieved_at, limit=a.openapi_limit)
    if a.k8s_openapi:
        spec = json.loads(Path(a.k8s_openapi).read_text())
        seeds += A.kubernetes_definition_seeds(
            spec, source_url="https://github.com/kubernetes/kubernetes/tree/master/api/openapi-spec",
            source_revision="sha256:" + hashlib.sha256(Path(a.k8s_openapi).read_bytes()).hexdigest(),
            license_evidence_url="https://github.com/kubernetes/kubernetes/blob/master/LICENSE",
            retrieved_at=a.retrieved_at, limit=a.openapi_limit)
    # license + schema gate
    bad = [(s.get("seed_id"), validate_seed(s)) for s in seeds]
    bad = [(sid, e) for sid, e in bad if e]
    if bad:
        raise SystemExit(f"seed validation failed for {len(bad)} records: {bad[:3]}")
    deny = json.loads(Path(a.denylist).read_text()) if a.denylist else []
    seeds = [s for s in seeds if not _deny_hit(s["source_name"], deny) and not _deny_hit(s["family"], deny)]
    per_task = {t: int(round(a.prompts * w)) for t, w in TASK_MIX.items()}
    questions = derive(seeds, per_task, seed=a.seed, max_template_share=a.max_template_share,
                       hide_table_sources={x.strip() for x in (a.knowledge_sources or "").split(",") if x.strip()})
    qbad = [(q.get("prompt_id"), validate_question(q)) for q in questions]
    qbad = [(p, e) for p, e in qbad if e]
    if qbad:
        raise SystemExit(f"question validation failed for {len(qbad)}: {qbad[:3]}")
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "seeds.jsonl", seeds)
    _write_jsonl(out / "prompts.jsonl", questions)
    report = {"prompts": len(questions), "seeds": len(seeds), "per_task_requested": per_task,
              "summary": summarize(questions), "seed_pool_sha256": hashlib.sha256(
                  "".join(sorted(s["seed_id"] for s in seeds)).encode()).hexdigest()}
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def build_chat_prompt(question: dict[str, Any]) -> str:
    return question["state"]


def _parse_answer(content: str) -> Any:
    s = content.strip()
    candidates = [s]
    if "{" in s and "}" in s:
        candidates.append(s[s.index("{"): s.rindex("}") + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and "answer" in obj:
            return obj["answer"]
        if isinstance(obj, (bool, int, float, str)):
            return obj
    import re
    m = re.search(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*"|true|false|null|-?\d+(?:\.\d+)?)', s)
    if m:
        try:
            return json.loads(m.group(1))
        except ValueError:
            pass
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    m = re.search(r"\b(true|false)\b", s, re.I)
    if m:
        return json.loads(m.group(1).lower())
    m = re.search(r'"([^"\n]{1,200})"', s)
    if m:
        return m.group(1)
    raise ValueError("unparseable answer")


def check_gold(question: dict[str, Any], answer: Any) -> bool:
    gold = question["gold"]
    if gold["kind"] != "program_gold":
        return False
    val, want = gold["value"], answer
    if isinstance(val, bool):
        return want is val or (isinstance(want, str) and want.lower() == str(val).lower())
    if isinstance(val, float):
        try:
            return abs(float(want) - val) <= 1e-4
        except (TypeError, ValueError):
            return False
    return want == val


async def _run(a: argparse.Namespace) -> int:
    from data.v3.gateway import TunnelTransport

    d = Path(a.dir)
    questions = _read_jsonl(d / "prompts.jsonl")
    previous: dict[str, dict[str, Any]] = {}
    gen_path = d / "generations.jsonl"
    if a.only_failures and gen_path.exists():
        for row in _read_jsonl(gen_path):
            previous[row["prompt_id"]] = row
        keep = {pid for pid, row in previous.items() if not row.get("exact_gold")}
        questions = [q for q in questions if q["prompt_id"] in keep]
    if a.n and a.n < len(questions):
        questions = questions[: a.n]
    key = os.environ.get("LLM_API_KEY")
    if not key:
        raise SystemExit("LLM_API_KEY not set")
    tt = TunnelTransport()
    url = "https://rosetta.service.oaklight.top/v1/chat/completions"
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    import urllib.error

    def post(body: bytes) -> dict[str, Any]:
        r = tt.post(url, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, body, a.timeout)
        if r.status != 200:
            raise urllib.error.HTTPError(url, r.status, "gateway", {}, None)
        return json.loads(r.body)

    sem = asyncio.Semaphore(a.rate)
    lock = asyncio.Lock()
    records: list[dict[str, Any]] = []
    errors: Counter = Counter()
    per_model: Counter = Counter()
    t0 = time.monotonic()

    async def one(i: int, q: dict[str, Any]) -> None:
        model = models[i % len(models)]
        payload: dict[str, Any] = {"model": model, "temperature": 0.0, "max_tokens": a.max_tokens,
                                   "messages": [{"role": "user", "content": build_chat_prompt(q)}]}
        if a.reasoning_effort:
            payload["reasoning_effort"] = a.reasoning_effort
        body = json.dumps(payload).encode()
        async with sem:
            started = time.monotonic()
            status, content, err = "ok", "", None
            try:
                resp = await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(None, post, body), a.timeout + 5)
                content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            except urllib.error.HTTPError as e:
                status, err = f"http_{e.code}", f"http_{e.code}"
            except Exception as e:
                status, err = "network", type(e).__name__
            dt = time.monotonic() - started
        ok, answer = False, None
        if status == "ok":
            try:
                answer = _parse_answer(content); ok = check_gold(q, answer)
            except Exception:
                status = "parse_error"
        async with lock:
            if err:
                errors[err] += 1
            else:
                per_model[model] += 1
            records.append({"prompt_id": q["prompt_id"], "task": q["task"], "model": model,
                            "template_id": q["template_id"], "source_name": q["source_name"],
                            "status": status, "exact_gold": ok, "answer": answer, "latency_s": round(dt, 3),
                            "gold": q["gold"]["value"], "provenance": q["provenance"]})

    await asyncio.gather(*(one(i, q) for i, q in enumerate(questions)))
    elapsed = time.monotonic() - t0
    if previous:
        merged = [r for r in previous.values() if r["prompt_id"] not in {x["prompt_id"] for x in records}]
        records = merged + records
    out = gen_path
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    ok_rows = [r for r in records if r["status"] == "ok"]
    lat = sorted(r["latency_s"] for r in ok_rows)
    by_model = {}
    for m in sorted(set(r["model"] for r in records)):
        rows = [r for r in records if r["model"] == m]
        by_model[m] = {"n": len(rows), "ok": sum(r["status"] == "ok" for r in rows),
                       "exact": sum(bool(r["exact_gold"]) for r in rows),
                       "errors": dict(Counter(r["status"] for r in rows if r["status"] != "ok"))}
    report = {"n": len(records), "model_requests_ok": sum(r["status"] == "ok" for r in records),
              "exact_gold": sum(bool(r["exact_gold"]) for r in records),
              "exact_yield": round(sum(bool(r["exact_gold"]) for r in records) / max(1, len(records)), 4),
              "errors": dict(errors), "by_model": by_model, "elapsed_s": round(elapsed, 1),
              "requests_per_min": round(len(records) / elapsed * 60, 1) if elapsed else None,
              "accepted_per_min": round(sum(bool(r["exact_gold"]) for r in records) / elapsed * 60, 1) if elapsed else None,
              "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
              "latency_p95_s": round(lat[max(0, int(0.95 * len(lat)) - 1)], 3) if lat else None,
              "by_task": {t: {"n": sum(r["task"] == t for r in records),
                              "exact": sum(bool(r["exact_gold"]) for r in records if r["task"] == t)}
                          for t in sorted(set(r["task"] for r in records))},
              "by_template_exact": {k: v for k, v in sorted(Counter(
                  r["template_id"] for r in records if r["exact_gold"]).items())}}
    (d / "generation_report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m data.v3.seeds.run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--seeds", help="existing seed JSONL")
    b.add_argument("--wikidata", type=int, default=0)
    b.add_argument("--pypi", default="")
    b.add_argument("--github-openapi")
    b.add_argument("--k8s-openapi")
    b.add_argument("--openapi-limit", type=int, default=400)
    b.add_argument("--denylist", help="JSON list of benchmark families")
    b.add_argument("--prompts", type=int, default=180)
    b.add_argument("--seed", type=int, default=20261224)
    b.add_argument("--max-template-share", type=float, default=0.30)
    b.add_argument("--retrieved-at", default="2026-12-24T00:00:00Z")
    b.add_argument("--knowledge-sources", default="", help="comma-separated source names whose attribute table is hidden")
    g = sub.add_parser("generate")
    g.add_argument("--dir", required=True)
    g.add_argument("--models", default="ergo,nemochonk-nano")
    g.add_argument("--n", type=int, default=0)
    g.add_argument("--rate", type=int, default=12)
    g.add_argument("--timeout", type=float, default=150.0)
    g.add_argument("--max-tokens", type=int, default=1024)
    g.add_argument("--only-failures", action="store_true", help="regenerate only prompts not exact_gold last run")
    g.add_argument("--reasoning-effort", default=None, help="optional gateway reasoning_effort value")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return cmd_build(a)
    return asyncio.run(_run(a))


if __name__ == "__main__":
    sys.exit(main())
