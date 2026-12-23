"""Run the generator bake-off.

    python -m data.generator_bakeoff.run build-prompts --out results/generator_bakeoff
    python -m data.generator_bakeoff.run tiny           --env-file <env>
    python -m data.generator_bakeoff.run run            --env-file <env> --out results/generator_bakeoff [--limit 1]
    python -m data.generator_bakeoff.run analyze        --out results/generator_bakeoff

Every gateway call appends one JSON line to ``calls.jsonl``.  ``analyze`` rebuilds all
metrics from ``prompts.jsonl`` plus ``calls.jsonl`` and nothing else, so the raw
file is the reproducibility artifact.  The run is resumable: a call already present
in ``calls.jsonl`` is replayed from it, not re-sent.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from data.generator_allowlist import ALLOWED_GENERATORS, require_allowed_generator

from . import prompts as P
from . import verify as V
from .client import CallResult, GatewayClient, load_gateway_env

GEN_MAX_TOKENS = 3000
SOLVE_MAX_TOKENS = 1500
GEN_TEMPERATURE = 0.7
SOLVE_TEMPERATURE = 0.0
MAX_CONTENT_CHARS = 6000


def request_fingerprint(text: str, max_tokens: int, temperature: float, extra: dict[str, Any] | None, *, model: str | None = None, phase: str | None = None) -> str:
    """Bind replay to the effective prompt and generation request, not only its key."""
    import hashlib
    payload = {"text": text, "max_tokens": max_tokens, "temperature": temperature,
               "request_extra": dict(extra or {}), "model": model, "phase": phase}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace one artifact without exposing partial bytes to readers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compact_legacy_backfills(
    files: list[Path], updates: dict[str, dict[str, Any]]
) -> dict[Path, bytes]:
    """Return ledger bytes with verified successful records replaced in place.

    Failed attempts remain unchanged history. A key may therefore occur more
    than once, but only its successful legacy record is eligible for migration.
    Conflicting successful history fails before any file is written.
    """
    output: dict[Path, bytes] = {}
    seen: set[str] = set()
    for path in files:
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            key = record["key"]
            updated = updates.get(key)
            if updated is None or not record.get("ok"):
                records.append(record)
                continue
            expected_fp = updated.get("request_sha256")
            if key in seen or not expected_fp or record.get("request_sha256") is not None:
                raise ValueError(f"legacy backfill requires one missing fingerprint for successful ledger key: {key}")
            comparable = dict(record)
            comparable["request_sha256"] = expected_fp
            comparable["fingerprint_provenance"] = "backfilled-from-current-request/v1"
            if comparable != updated:
                raise ValueError(f"conflicting legacy records for ledger key: {key}")
            records.append(updated)
            seen.add(key)
        output[path] = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        ).encode()
    if seen != set(updates):
        raise ValueError(f"legacy ledger keys missing during backfill: {sorted(set(updates) - seen)}")
    return output


class CallStore:
    """Append-only JSONL of gateway calls, with replay by key."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        rec = self.records.get(key)
        return rec if rec and rec.get("ok") else None

    def put(self, rec: dict[str, Any]) -> None:
        self.records[rec["key"]] = rec
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def backfill_legacy_record(self, key: str, updated: dict[str, Any]) -> dict[str, Any]:
        """Atomically replace one verified legacy record without appending a pair."""
        output = compact_legacy_backfills([self.path], {key: updated})
        atomic_write_bytes(self.path, output[self.path])
        self.records[key] = updated
        return updated


class Budget:
    def __init__(self, max_completion_tokens: int) -> None:
        self.cap, self.used = max_completion_tokens, 0

    def exhausted(self) -> bool:
        return self.used >= self.cap


async def _call(client, store, budget, *, key, phase, task, prompt_id, model, text, max_tokens, temperature, extra=None, backfill_legacy=False):
    cached = store.get(key)
    if cached:
        request_fp = request_fingerprint(text, max_tokens, temperature, extra, model=model, phase=phase)
        if cached.get("request_sha256") is None and backfill_legacy:
            updated = dict(cached)
            updated["request_sha256"] = request_fp
            updated["fingerprint_provenance"] = "backfilled-from-current-request/v1"
            return store.backfill_legacy_record(key, updated)
        if cached.get("request_sha256") != request_fp:
            raise ValueError(f"ledger key {key!r} exists with different request parameters; use a new prompt id or ledger")
        return cached
    if budget.exhausted():
        return {"key": key, "ok": False, "error": "token_budget", "attempts": 0, "content": ""}
    request_extra = {k: v for k, v in (extra or {}).items() if k == "reasoning_effort"}
    if request_extra:
        res: CallResult = await client.chat(model, text, max_tokens=max_tokens, temperature=temperature, extra=request_extra)
    else:
        res = await client.chat(model, text, max_tokens=max_tokens, temperature=temperature)
    budget.used += res.completion_tokens
    rec = {
        "key": key, "phase": phase, "task": task, "prompt_id": prompt_id, "model": model,
        "temperature": temperature, "max_tokens": max_tokens, "ok": res.ok, "error": res.error,
        "attempts": res.attempts, "attempt_log": res.attempt_log, "finish_reason": res.finish_reason,
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "reasoning_tokens": res.reasoning_tokens, "latency_s": round(res.latency_s, 3),
        "request_sha256": request_fingerprint(text, max_tokens, temperature, extra, model=model, phase=phase),
        "content": res.content[:MAX_CONTENT_CHARS], **(extra or {}),
    }
    store.put(rec)
    return rec


def needs_repair(task: str, verdict: dict[str, Any]) -> str | None:
    if not verdict["schema_ok"]:
        return verdict["schema_error"] or "schema"
    if task != "confounders" and not verdict.get("check_ok"):
        return f"check failed: {verdict.get('check_error')}"
    if task == "confounders" and not verdict.get("legacy_accepts"):
        return "fewer than two valid snake_case options"
    return None


def final_generation(task, prompt, gen_rec, repair_rec) -> tuple[dict | None, dict, bool, bool]:
    """Return ``(final_obj, verdict, repaired, strict)`` for one generation attempt chain."""
    obj, strict = V.parse_json_object(gen_rec.get("content", "")) if gen_rec.get("ok") else (None, False)
    verdict = V.verify(task, prompt, obj)
    if repair_rec and repair_rec.get("ok") and needs_repair(task, verdict):
        obj2, _ = V.parse_json_object(repair_rec.get("content", ""))
        verdict2 = V.verify(task, prompt, obj2)
        if not needs_repair(task, verdict2):
            return obj2, verdict2, True, strict
    return obj, verdict, False, strict


async def _generate_one(client, store, budget, prompt, model):
    task, pid = prompt["task"], prompt["prompt_id"]
    text = P.build_generation_prompt(prompt)
    gen = await _call(client, store, budget, key=f"gen|{pid}|{model}", phase="gen", task=task, prompt_id=pid, model=model,
                      text=text, max_tokens=GEN_MAX_TOKENS, temperature=GEN_TEMPERATURE)
    if not gen.get("ok"):
        return
    obj, _ = V.parse_json_object(gen["content"])
    reason = needs_repair(task, V.verify(task, prompt, obj))
    if reason:
        await _call(client, store, budget, key=f"repair|{pid}|{model}", phase="repair", task=task, prompt_id=pid, model=model,
                    text=P.build_repair_prompt(text, gen["content"], reason), max_tokens=GEN_MAX_TOKENS, temperature=GEN_TEMPERATURE)


async def _solve_one(client, store, budget, prompt, model, solver, item):
    task, pid = prompt["task"], prompt["prompt_id"]
    await _call(client, store, budget, key=f"solve|{pid}|{model}|{solver}", phase="solve", task=task, prompt_id=pid, model=solver,
                text=P.build_solve_prompt(task, prompt["state"], item), max_tokens=SOLVE_MAX_TOKENS, temperature=SOLVE_TEMPERATURE,
                extra={"generator": model})


def solver_for(models: list[str], generator: str, index: int) -> str:
    """Round-robin over the other five models so solver strength is spread evenly."""
    others = [m for m in models if m != generator]
    return others[index % len(others)]


async def run_all(prompts, models, store, client, budget, *, log=print):
    for m in models:
        require_allowed_generator(m)
    total = len(prompts) * len(models)
    done = 0

    async def gen(p, m):
        nonlocal done
        await _generate_one(client, store, budget, p, m)
        done += 1
        if done % 24 == 0 or done == total:
            log(f"generation {done}/{total}  completion_tokens={budget.used}  blocked={sorted(client.blocked)}")

    await asyncio.gather(*(gen(p, m) for p in prompts for m in models))

    index_in_task: dict[str, int] = {}
    jobs = []
    for p in prompts:
        idx = index_in_task[p["task"]] = index_in_task.get(p["task"], -1) + 1
        for m in models:
            gen_rec = store.records.get(f"gen|{p['prompt_id']}|{m}")
            if not gen_rec or not gen_rec.get("ok"):
                continue
            obj, verdict, _, _ = final_generation(p["task"], p, gen_rec, store.records.get(f"repair|{p['prompt_id']}|{m}"))
            if not verdict["schema_ok"] or (p["task"] != "confounders" and not verdict.get("check_ok")) or verdict.get("gold") is None:
                continue
            jobs.append(_solve_one(client, store, budget, p, m, solver_for(models, m, idx), verdict))
    log(f"solver calls: {len(jobs)}")
    await asyncio.gather(*jobs)
    log(f"done  completion_tokens={budget.used}  blocked={sorted(client.blocked)}")


async def tiny(client, models):
    """One minimal request per model with a small cap.  Prints status only."""
    for m in models:
        r = await client.chat(m, 'Reply with exactly this JSON and nothing else: {"ok": true}', max_tokens=600, temperature=0)
        print(f"{m:18s} ok={r.ok} latency={r.latency_s:.1f}s finish={r.finish_reason} completion_tokens={r.completion_tokens} content={r.content[:40]!r} error={r.error}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build-prompts", "tiny", "run", "analyze"])
    ap.add_argument("--out", default="results/generator_bakeoff")
    ap.add_argument("--env-file")
    ap.add_argument("--models", default=",".join(ALLOWED_GENERATORS))
    ap.add_argument("--limit", type=int, default=0, help="prompts per task (0 = all)")
    ap.add_argument("--max-completion-tokens", type=int, default=2_500_000)
    ap.add_argument("--global-concurrency", type=int, default=4)
    ap.add_argument("--reference-dir", help="directory of benchmark JSONL for the leakage scan (read only)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in args.models.split(",") if m]
    for m in models:
        require_allowed_generator(m)

    if args.cmd == "build-prompts":
        prompts = P.build_prompt_set()
        digest = P.write_prompt_set(prompts, out / "prompts.jsonl")
        manifest = {
            "prompt_set_sha256": digest,
            "n_prompts": len(prompts),
            "seed": P.SEED,
            "tasks": list(P.TASKS),
            "domains": sorted({p["domain"] for p in prompts}),
            "generator_models": list(ALLOWED_GENERATORS),
            "generation": {"max_tokens": GEN_MAX_TOKENS, "temperature": GEN_TEMPERATURE},
            "solve": {"max_tokens": SOLVE_MAX_TOKENS, "temperature": SOLVE_TEMPERATURE},
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        print(f"{len(prompts)} prompts  sha256={digest}")
        return 0

    if args.cmd == "analyze":
        from .metrics import analyze
        analyze(out, models, reference_dir=Path(args.reference_dir) if args.reference_dir else None)
        return 0

    url, key = load_gateway_env(args.env_file)
    client = GatewayClient(url, key, global_concurrency=args.global_concurrency)
    if args.cmd == "tiny":
        asyncio.run(tiny(client, models))
        return 0
    prompts = P.read_prompt_set(out / "prompts.jsonl")
    if args.limit:
        keep, seen = [], {}
        for p in prompts:
            seen[p["task"]] = seen.get(p["task"], 0) + 1
            if seen[p["task"]] <= args.limit:
                keep.append(p)
        prompts = keep
    store = CallStore(out / "calls.jsonl")
    asyncio.run(run_all(prompts, models, store, client, Budget(args.max_completion_tokens)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
